from __future__ import annotations
import array
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Sequence

class PageManager:
  """Unified fixed-size physical KV page allocator with O(1) free-list and radix-ready refcounting."""
  def __init__(self, num_pages:int, page_size:int=64, max_pages_per_seq:int=4096):
    if num_pages <= 0: raise ValueError(f"num_pages must be positive, got {num_pages}")
    if page_size <= 0 or (page_size & (page_size - 1)) != 0:
      raise ValueError(f"page_size must be a power of 2, got {page_size}")
    if max_pages_per_seq <= 0: raise ValueError(f"max_pages_per_seq must be positive, got {max_pages_per_seq}")
    self.num_pages = num_pages
    self.page_size = page_size
    self.page_shift = page_size.bit_length() - 1
    self.page_mask = page_size - 1
    self.max_pages_per_seq = max_pages_per_seq
    # Stack ordered so pop() hands out 0, 1, 2, ... deterministically in O(1).
    self._free: list[int] = list(range(num_pages - 1, -1, -1))
    self.refcount: list[int] = [0] * num_pages
    self.block_tables: dict[int, list[int]] = {}
    self.version: int = 0

  @property
  def num_free_pages(self) -> int: return len(self._free)

  @property
  def num_used_pages(self) -> int: return self.num_pages - len(self._free)

  @property
  def utilization(self) -> float: return self.num_used_pages / self.num_pages

  def logical_pages_for_tokens(self, n_tokens:int) -> int:
    if n_tokens <= 0: return 0
    return (n_tokens + self.page_mask) >> self.page_shift

  def get_block_table(self, slot:int) -> list[int]:
    return self.block_tables.get(slot, [])

  def pages_needed_for(self, slot:int, end_pos:int) -> int:
    need_total = self.logical_pages_for_tokens(end_pos)
    have = len(self.block_tables.get(slot, ()))
    return max(0, need_total - have)

  def has_capacity(self, needed_pages:int, watermark:int=0) -> bool:
    if needed_pages < 0 or watermark < 0: raise ValueError("needed_pages and watermark must be nonnegative")
    return len(self._free) >= needed_pages + watermark

  def _alloc_page(self) -> int:
    if not self._free: raise MemoryError("KV page pool exhausted")
    pg = self._free.pop()
    self.refcount[pg] = 1
    return pg

  def retain_page(self, page_id:int) -> None:
    if not 0 <= page_id < self.num_pages or self.refcount[page_id] <= 0:
      raise ValueError(f"cannot retain unallocated page {page_id}")
    self.refcount[page_id] += 1

  def release_page(self, page_id:int) -> bool:
    if not 0 <= page_id < self.num_pages or self.refcount[page_id] <= 0:
      raise ValueError(f"cannot release unallocated page {page_id}")
    self.refcount[page_id] -= 1
    if self.refcount[page_id] == 0:
      self._free.append(page_id)
      return True
    return False

  def allocate_for_range(self, slot:int, start_pos:int, end_pos:int) -> list[int]:
    """Ensures `slot` has physical pages allocated covering logical token range [0, end_pos)."""
    if start_pos < 0 or end_pos < start_pos:
      raise ValueError(f"invalid token range [{start_pos}, {end_pos})")
    need_total = self.logical_pages_for_tokens(end_pos)
    if need_total > self.max_pages_per_seq:
      raise ValueError(f"requested {need_total} logical pages exceeds max_pages_per_seq={self.max_pages_per_seq}")
    tbl = self.block_tables.setdefault(slot, [])
    missing = need_total - len(tbl)
    if missing <= 0: return tbl
    if len(self._free) < missing:
      raise MemoryError(f"insufficient KV pages for slot {slot}: need {missing}, free {len(self._free)}")
    for _ in range(missing):
      tbl.append(self._alloc_page())
    self.version += 1
    return tbl

  def share_prefix_pages(self, dst_slot:int, pages:Sequence[int]) -> list[int]:
    """Attaches existing refcounted prefix pages to `dst_slot` (copy-on-write radix sharing hook)."""
    if len(pages) > self.max_pages_per_seq:
      raise ValueError(f"shared prefix of {len(pages)} pages exceeds max_pages_per_seq={self.max_pages_per_seq}")
    if dst_slot in self.block_tables: self.free_slot(dst_slot)
    for pg in pages: self.retain_page(pg)
    tbl = list(pages)
    self.block_tables[dst_slot] = tbl
    self.version += 1
    return tbl

  def truncate_slot(self, slot:int, keep_tokens:int) -> int:
    """Releases tail pages beyond `keep_tokens` for `slot`, returning number of pages returned to free pool."""
    tbl = self.block_tables.get(slot)
    if not tbl: return 0
    keep_pages = self.logical_pages_for_tokens(keep_tokens)
    freed = 0
    mutated = len(tbl) > keep_pages
    while len(tbl) > keep_pages:
      if self.release_page(tbl.pop()): freed += 1
    if not tbl: self.block_tables.pop(slot, None)
    if mutated: self.version += 1
    return freed

  def free_slot(self, slot:int) -> int:
    """Releases all pages referenced by `slot`, returning the number of pages returned to the free pool."""
    tbl = self.block_tables.pop(slot, None)
    if not tbl: return 0
    freed = 0
    for pg in tbl:
      if self.release_page(pg): freed += 1
    self.version += 1
    return freed

  def unique_pages(self, slot:int) -> int:
    """Number of physical pages that would immediately return to the free pool if `slot` were freed."""
    return sum(1 for pg in self.block_tables.get(slot, ()) if self.refcount[pg] == 1)

  def evict_or_preempt_victim(self, needed_pages:int, active_slots:Sequence[int]=(), *,
                              cached_slots:Sequence[int]=(), watermark:int=0) -> list[int]:
    """Selects victim slots to evict (idle cached slots first, then most-recent active slots) to satisfy needed_pages + watermark."""
    deficit = (needed_pages + watermark) - len(self._free)
    if deficit <= 0: return []
    victims: list[int] = []
    # Track simulated refcounts so shared prefix pages become freeable once all referencing victims are selected.
    sim_rc: dict[int, int] = {}
    reclaimed = 0

    def _consider(slot:int) -> None:
      nonlocal reclaimed
      tbl = self.block_tables.get(slot)
      if not tbl: return
      victims.append(slot)
      for pg in tbl:
        rc = sim_rc.get(pg, self.refcount[pg]) - 1
        sim_rc[pg] = rc
        if rc == 0: reclaimed += 1

    # 1. Evict idle cached slots first (caller supplies LRU order).
    active_set = set(active_slots)
    for s in cached_slots:
      if s in active_set: continue
      _consider(s)
      if reclaimed >= deficit: return victims

    # 2. If still short, preempt active slots in reverse order (LIFO: youngest request first), keeping at least 1 active slot.
    for s in reversed(list(active_slots)[1:]):
      _consider(s)
      if reclaimed >= deficit: return victims
    return victims

  def fill_block_table_buf(self, slot_ids:Sequence[int], out_buf:Any, max_pages:int|None=None) -> None:
    """Writes `(len(slot_ids), max_pages)` int32 physical page IDs into `out_buf` (memoryview/bytearray/list)."""
    mp = self.max_pages_per_seq if max_pages is None else max_pages
    total = len(slot_ids) * mp
    if isinstance(out_buf, list):
      if len(out_buf) < total: raise ValueError(f"list out_buf too small: {len(out_buf)} < {total}")
      for bi, slot in enumerate(slot_ids):
        base = bi * mp
        tbl = self.block_tables.get(slot, ()) if slot >= 0 else ()
        n_copy = min(len(tbl), mp)
        for j in range(n_copy): out_buf[base + j] = tbl[j]
        for j in range(n_copy, mp): out_buf[base + j] = 0
      return
    arr = array.array("i", [0]) * total
    for bi, slot in enumerate(slot_ids):
      if slot < 0: continue
      tbl = self.block_tables.get(slot)
      if not tbl: continue
      base = bi * mp
      n_copy = min(len(tbl), mp)
      for j in range(n_copy): arr[base + j] = tbl[j]
    mv = memoryview(out_buf).cast("B")
    raw = memoryview(arr).cast("B")
    if len(mv) < len(raw): raise ValueError(f"byte out_buf too small: {len(mv)} < {len(raw)}")
    mv[:len(raw)] = raw
def coalesce_page_runs(pages:Sequence[int]) -> list[tuple[int, int, int]]:
  """Coalesces physical page IDs into `(phys_start, count, logical_start)` contiguous runs for minimal DMA calls."""
  if not pages: return []
  runs: list[tuple[int, int, int]] = []
  p_start = prev = pages[0]
  l_start = 0
  count = 1
  for i in range(1, len(pages)):
    pg = pages[i]
    if pg == prev + 1:
      prev = pg
      count += 1
    else:
      runs.append((p_start, count, l_start))
      p_start = prev = pg
      l_start = i
      count = 1
  runs.append((p_start, count, l_start))
  return runs

def _media_prefix(media_spans:tuple[Any, ...], length:int) -> tuple[Any, ...]:
  return tuple(m for m in media_spans if m[0] < length)

@dataclass(frozen=True)
class KVCacheSliceSpec:
  """Describes a KV or indexer cache tensor for compact D2H/H2D prefix caching."""
  tensor: Any
  seq_axis: int
  elems_per_page: int = 0  # > 0 for paged pools; 0 for contiguous per-slot buffers
  token_divisor: int = 1   # for non-paged buffers: elements = ceil(n_tokens / token_divisor)
  shape: tuple[int, ...]|None = None  # optional explicit logical shape (e.g. for 1D reloaded JIT cache buffers)

@dataclass
class RamPrefixEntry:
  """Immutable host-RAM snapshot of a cached token prefix (KV/indexer slices + optional recurrent states)."""
  tokens: tuple[int, ...]
  media_spans: tuple[Any, ...]
  n_pages: int
  kv_blobs: list[list[memoryview]]
  rec_blobs: list[list[memoryview]]
  nbytes: int
  pinned: bool = False

class RamPrefixCache:
  """Bounded host-RAM LRU prefix cache for idle slots and shared system prompts (stdlib only)."""
  def __init__(self, max_bytes:int=0):
    if max_bytes < 0: raise ValueError(f"max_bytes must be nonnegative, got {max_bytes}")
    self.max_bytes: int = int(max_bytes)
    self._entries: OrderedDict[tuple[tuple[int, ...], tuple[Any, ...]], RamPrefixEntry] = OrderedDict()
    self._total_bytes: int = 0
    self.hits: int = 0
    self.saves: int = 0
    self.evictions: int = 0
    self.skipped_oversize: int = 0

  @property
  def enabled(self) -> bool: return self.max_bytes > 0

  @property
  def total_bytes(self) -> int: return self._total_bytes

  @property
  def num_entries(self) -> int: return len(self._entries)

  def __len__(self) -> int: return len(self._entries)

  def _key(self, tokens:Sequence[int], media_spans:tuple[Any, ...]=()) -> tuple[tuple[int, ...], tuple[Any, ...]]:
    tok_t = tokens if isinstance(tokens, tuple) else tuple(tokens)
    return (tok_t, _media_prefix(media_spans, len(tok_t)))

  def contains(self, tokens:Sequence[int], media_spans:tuple[Any, ...]=()) -> bool:
    if not self.enabled or not self._entries: return False
    return self._key(tokens, media_spans) in self._entries

  def touch(self, tokens:Sequence[int], media_spans:tuple[Any, ...]=()) -> bool:
    if not self.enabled: return False
    key = self._key(tokens, media_spans)
    if key not in self._entries: return False
    self._entries.move_to_end(key)
    return True

  def touch_entry(self, entry:RamPrefixEntry) -> bool:
    return self.touch(entry.tokens, entry.media_spans)

  def record_hit(self, entry:RamPrefixEntry) -> None:
    self.hits += 1
    self.touch_entry(entry)

  def evict_for(self, needed_bytes:int, *, allow_pinned:bool=False) -> bool:
    """Evicts LRU entries (unpinned first) so `total_bytes + needed_bytes <= max_bytes`. Returns True if room is available."""
    if not self.enabled or needed_bytes > self.max_bytes: return False
    if self._total_bytes + needed_bytes <= self.max_bytes: return True
    if not allow_pinned:
      pinned_bytes = sum(e.nbytes for e in self._entries.values() if e.pinned)
      if pinned_bytes + needed_bytes > self.max_bytes: return False
    # Pass 1: evict unpinned entries in LRU order
    if self._total_bytes + needed_bytes > self.max_bytes:
      for k in list(self._entries.keys()):
        if self._total_bytes + needed_bytes <= self.max_bytes: break
        if not self._entries[k].pinned:
          ev = self._entries.pop(k)
          self._total_bytes -= ev.nbytes
          self.evictions += 1
    # Pass 2: evict pinned entries in LRU order only when explicitly allowed (e.g. inserting a new pinned system prompt)
    if allow_pinned and self._total_bytes + needed_bytes > self.max_bytes:
      while self._entries and self._total_bytes + needed_bytes > self.max_bytes:
        _, ev = self._entries.popitem(last=False)
        self._total_bytes -= ev.nbytes
        self.evictions += 1
    return self._total_bytes + needed_bytes <= self.max_bytes

  def put(self, entry:RamPrefixEntry) -> bool:
    """Inserts or updates `entry` under strict byte budget with LRU eviction. Returns True if cached."""
    if not self.enabled: return False
    if entry.nbytes < 0: raise ValueError(f"entry.nbytes must be nonnegative, got {entry.nbytes}")
    if entry.nbytes > self.max_bytes:
      self.skipped_oversize += 1
      return False
    key = self._key(entry.tokens, entry.media_spans)
    old = self._entries.get(key)
    pinned = entry.pinned or (old.pinned if old is not None else False)
    if old is not None:
      del self._entries[key]
      self._total_bytes -= old.nbytes
    if not self.evict_for(entry.nbytes, allow_pinned=pinned):
      if old is not None:
        self._entries[key] = old
        self._total_bytes += old.nbytes
      return False
    if pinned != entry.pinned:
      entry = RamPrefixEntry(entry.tokens, entry.media_spans, entry.n_pages, entry.kv_blobs, entry.rec_blobs, entry.nbytes, pinned=pinned)
    self._entries[key] = entry
    self._total_bytes += entry.nbytes
    self.saves += 1
    return True

  def find_longest_match(self, history:Sequence[int], media_spans:tuple[Any, ...]=(), *,
                         max_len:int|None=None, recurrent:bool=True, touch:bool=False) -> tuple[RamPrefixEntry|None, int]:
    """Finds the cached entry with the longest valid prefix match for `history[:limit]`."""
    if not self.enabled or not self._entries: return None, 0
    limit = len(history) if max_len is None else min(len(history), max_len)
    if limit <= 0: return None, 0
    best_key: tuple[tuple[int, ...], tuple[Any, ...]]|None = None
    best_entry: RamPrefixEntry|None = None
    best_n = 0
    h0 = history[0]
    if recurrent:
      # For recurrent GDN/PLE models, states cannot be rolled back mid-sequence: ONLY exact prefix match is valid!
      for key, entry in self._entries.items():
        e_toks = entry.tokens
        n = len(e_toks)
        if n < best_n or n == 0 or n > limit or e_toks[0] != h0: continue
        if all(a == b for a, b in zip(e_toks, history)) and _media_prefix(media_spans, n) == entry.media_spans:
          best_key, best_entry, best_n = key, entry, n
    else:
      for key, entry in self._entries.items():
        e_toks = entry.tokens
        if not e_toks or e_toks[0] != h0: continue
        cap = min(len(e_toks), limit)
        if cap < best_n: continue
        n = 0
        while n < cap and e_toks[n] == history[n]: n += 1
        if n < best_n or n == 0: continue
        if media_spans or entry.media_spans:
          cm, em = _media_prefix(media_spans, n), _media_prefix(entry.media_spans, n)
          if cm != em:
            # Clamp to the start of the first differing or split media span
            cut = n
            for i in range(max(len(cm), len(em))):
              if i >= len(cm): cut = min(cut, em[i][0]); break
              if i >= len(em): cut = min(cut, cm[i][0]); break
              if cm[i] != em[i]: cut = min(cut, cm[i][0], em[i][0]); break
            n = cut
            if n < best_n or n == 0: continue
        best_key, best_entry, best_n = key, entry, n
    if best_entry is not None and touch and best_key is not None:
      self._entries.move_to_end(best_key)
    return best_entry, best_n

  def clear(self) -> None:
    self._entries.clear()
    self._total_bytes = 0

  def stats(self) -> dict[str, int]:
    return {
      "ram_cache_max_bytes": self.max_bytes,
      "ram_cache_bytes": self._total_bytes,
      "ram_cache_entries": len(self._entries),
      "ram_cache_hits": self.hits,
      "ram_cache_saves": self.saves,
      "ram_cache_evictions": self.evictions,
      "ram_cache_skipped_oversize": self.skipped_oversize,
    }
