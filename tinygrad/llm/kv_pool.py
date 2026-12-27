from __future__ import annotations
import array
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
    return tbl

  def share_prefix_pages(self, dst_slot:int, pages:Sequence[int]) -> list[int]:
    """Attaches existing refcounted prefix pages to `dst_slot` (copy-on-write radix sharing hook)."""
    if len(pages) > self.max_pages_per_seq:
      raise ValueError(f"shared prefix of {len(pages)} pages exceeds max_pages_per_seq={self.max_pages_per_seq}")
    if dst_slot in self.block_tables: self.free_slot(dst_slot)
    for pg in pages: self.retain_page(pg)
    tbl = list(pages)
    self.block_tables[dst_slot] = tbl
    return tbl

  def truncate_slot(self, slot:int, keep_tokens:int) -> int:
    """Releases tail pages beyond `keep_tokens` for `slot`, returning number of pages returned to free pool."""
    tbl = self.block_tables.get(slot)
    if not tbl: return 0
    keep_pages = self.logical_pages_for_tokens(keep_tokens)
    freed = 0
    while len(tbl) > keep_pages:
      if self.release_page(tbl.pop()): freed += 1
    if not tbl: self.block_tables.pop(slot, None)
    return freed

  def free_slot(self, slot:int) -> int:
    """Releases all pages referenced by `slot`, returning the number of pages returned to the free pool."""
    tbl = self.block_tables.pop(slot, None)
    if not tbl: return 0
    freed = 0
    for pg in tbl:
      if self.release_page(pg): freed += 1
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
