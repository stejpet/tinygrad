from __future__ import annotations
import array, hashlib, json, os, queue, struct, sys, threading, time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Sequence

DISK_CACHE_MAGIC = b"TGKV"
DISK_CACHE_VERSION = 1
DISK_CACHE_EXT = ".kvcache"
_DISK_HEADER_STRUCT = struct.Struct("<4sII")
_MAX_DISK_META_BYTES = 64 * 1024 * 1024

def compute_disk_cache_fingerprint(meta:dict[str, Any]) -> str:
  """Computes a deterministic SHA-256 compatibility fingerprint for persistent disk prefix cache entries."""
  payload = {"format_version": DISK_CACHE_VERSION, **meta}
  raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
  return hashlib.sha256(raw).hexdigest()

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

  def cow_tail_page(self, slot:int, logical_idx:int) -> tuple[int, int]|None:
    """If `slot`'s `logical_idx` physical page is shared (refcount > 1), allocates a private copy
    and returns `(old_pg, new_pg)` so the caller can copy page contents before writing."""
    tbl = self.block_tables.get(slot)
    if tbl is None or not (0 <= logical_idx < len(tbl)): return None
    old_pg = tbl[logical_idx]
    if self.refcount[old_pg] <= 1: return None
    new_pg = self._alloc_page()
    self.release_page(old_pg)
    tbl[logical_idx] = new_pg
    self.version += 1
    return old_pg, new_pg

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

  def swap_slots(self, slot_a:int, slot_b:int) -> None:
    """Zero-copy swaps the page tables of two slots without moving any KV cache bytes."""
    if slot_a == slot_b: return
    ta = self.block_tables.pop(slot_a, None)
    tb = self.block_tables.pop(slot_b, None)
    if tb is not None: self.block_tables[slot_a] = tb
    if ta is not None: self.block_tables[slot_b] = ta
    self.version += 1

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
  """Immutable host-RAM snapshot of a cached token prefix (KV/indexer slices + optional recurrent & MTP states)."""
  tokens: tuple[int, ...]
  media_spans: tuple[Any, ...]
  n_pages: int
  kv_blobs: list[list[memoryview]]
  rec_blobs: list[list[memoryview]]
  nbytes: int
  pinned: bool = False
  hits: int = 0
  persisted: bool = False
  mtp_kv_blobs: list[list[memoryview]] = field(default_factory=list)
  mtp_rec_blobs: list[list[memoryview]] = field(default_factory=list)
  kv_codec: dict[str, Any]|None = None
  rec_checkpoints: list[tuple[int, tuple[Any, ...], list[list[memoryview]]]] = field(default_factory=list)


class _CorruptCacheFile(Exception):
  pass


class DiskPrefixStore:
  """Crash-safe, bounded, TTL-expiring persistent on-disk store for recurring system-prompt KV prefixes (stdlib only)."""
  def __init__(self, cache_dir:str|os.PathLike[str], fingerprint:str, *,
               max_bytes:int=4096 * 1024 * 1024, ttl_days:float=14.0,
               min_hits:int|None=None, min_tokens:int|None=None, cache_disk_all:bool|None=None,
               warn_fn:Callable[[str], None]|None=None):
    if max_bytes < 0: raise ValueError(f"max_bytes must be nonnegative, got {max_bytes}")
    if ttl_days < 0: raise ValueError(f"ttl_days must be nonnegative, got {ttl_days}")
    self.cache_dir: str = os.path.expanduser(os.fspath(cache_dir))
    self.fingerprint: str = str(fingerprint)
    self.max_bytes: int = int(max_bytes)
    self.ttl_days: float = float(ttl_days)
    self.ttl_seconds: float = self.ttl_days * 86400.0 if self.ttl_days > 0 else 0.0
    self.min_hits: int = max(1, int(os.environ.get("CACHE_DISK_MIN_HITS", "2")) if min_hits is None else int(min_hits))
    self.min_tokens: int = max(1, int(os.environ.get("CACHE_DISK_MIN_TOKENS", "256")) if min_tokens is None else int(min_tokens))
    self.cache_disk_all: bool = (bool(int(os.environ.get("CACHE_DISK_ALL", "0"))) if cache_disk_all is None else bool(cache_disk_all))
    self._warn_fn: Callable[[str], None] = warn_fn or (lambda msg: sys.stderr.write(msg + "\n"))
    self._lock = threading.Lock()
    self._write_q: queue.Queue[tuple[str, RamPrefixEntry]|None] = queue.Queue()
    self._pending_keys: set[str] = set()
    self._writer_thread: threading.Thread|None = None
    self._closed: bool = False
    self.loaded: int = 0
    self.saves: int = 0
    self.evictions: int = 0
    self.expired: int = 0
    self._disk_entries: int = 0
    self._disk_bytes: int = 0
    if self.enabled:
      os.makedirs(self.cache_dir, exist_ok=True)
      self._refresh_disk_usage()

  @property
  def enabled(self) -> bool: return bool(self.cache_dir) and self.max_bytes > 0

  @property
  def total_bytes(self) -> int:
    with self._lock: return self._disk_bytes

  @property
  def num_entries(self) -> int:
    with self._lock: return self._disk_entries

  def entry_key(self, tokens:Sequence[int]) -> str:
    h = hashlib.sha256()
    h.update(self.fingerprint.encode("utf-8"))
    h.update(b"\x00")
    arr = array.array("q", tokens)
    if sys.byteorder != "little": arr.byteswap()
    h.update(arr.tobytes())
    return h.hexdigest()[:32]

  def entry_path(self, tokens:Sequence[int]) -> str:
    return os.path.join(self.cache_dir, f"{self.entry_key(tokens)}{DISK_CACHE_EXT}")

  def is_eligible(self, entry:RamPrefixEntry) -> bool:
    if not self.enabled or entry.persisted or entry.media_spans: return False
    if not self.cache_disk_all and not entry.pinned: return False
    if len(entry.tokens) < self.min_tokens: return False
    if entry.hits < self.min_hits: return False
    if entry.nbytes <= 0 or entry.nbytes > self.max_bytes: return False
    return True

  def _warn(self, msg:str) -> None:
    try: self._warn_fn(msg)
    except Exception: pass

  def _unlink_safe(self, path:str) -> bool:
    try:
      os.unlink(path)
      return True
    except FileNotFoundError: return False
    except OSError: return False

  def _iter_cache_files(self) -> list[tuple[str, str, int, float]]:
    """Returns `(name, full_path, size_bytes, mtime)` for all `.kvcache` files in `cache_dir`."""
    out: list[tuple[str, str, int, float]] = []
    if not os.path.isdir(self.cache_dir): return out
    try:
      with os.scandir(self.cache_dir) as it:
        for de in it:
          if not de.name.endswith(DISK_CACHE_EXT) or not de.is_file(): continue
          try:
            st = de.stat()
            out.append((de.name, de.path, int(st.st_size), float(st.st_mtime)))
          except OSError: continue
    except OSError: pass
    return out

  def _cleanup_stale_temps(self) -> None:
    if not os.path.isdir(self.cache_dir): return
    tmp_suffix = DISK_CACHE_EXT + ".tmp"
    try:
      with os.scandir(self.cache_dir) as it:
        for de in it:
          if de.name.endswith(tmp_suffix) and de.is_file():
            self._unlink_safe(de.path)
    except OSError: pass

  def _refresh_disk_usage(self) -> tuple[int, int]:
    files = self._iter_cache_files()
    n = len(files)
    total = sum(sz for _, _, sz, _ in files)
    with self._lock:
      self._disk_entries = n
      self._disk_bytes = total
    return n, total

  def prune_expired(self, now:float|None=None) -> int:
    """Deletes `.kvcache` files whose `mtime` is older than `ttl_days`."""
    if not self.enabled or self.ttl_seconds <= 0.0: return 0
    cur_t = time.time() if now is None else float(now)
    cutoff = cur_t - self.ttl_seconds
    pruned = 0
    for _, path, _, mtime in self._iter_cache_files():
      if mtime < cutoff and self._unlink_safe(path):
        pruned += 1
    if pruned > 0:
      with self._lock: self.expired += pruned
      self._refresh_disk_usage()
    return pruned

  def touch(self, tokens:Sequence[int]) -> bool:
    """Updates file `mtime` on disk so active system prompts stay fresh against TTL expiry and LRU eviction."""
    if not self.enabled: return False
    path = self.entry_path(tokens)
    try:
      os.utime(path, None)
      return True
    except OSError: return False

  @staticmethod
  def _validate_shapes(shapes:Any) -> tuple[list[list[int]], int]:
    if not isinstance(shapes, list): raise _CorruptCacheFile("invalid blob shapes")
    out: list[list[int]] = []
    total = 0
    for row in shapes:
      if not isinstance(row, list): raise _CorruptCacheFile("invalid blob shape row")
      r_out: list[int] = []
      for sz in row:
        if not isinstance(sz, int) or isinstance(sz, bool) or sz < 0: raise _CorruptCacheFile("invalid blob size")
        r_out.append(sz)
        total += sz
      out.append(r_out)
    return out, total

  def _read_header(self, f:Any, file_size:int) -> tuple[dict[str, Any], int]:
    hdr = f.read(_DISK_HEADER_STRUCT.size)
    if len(hdr) != _DISK_HEADER_STRUCT.size: raise _CorruptCacheFile("truncated header")
    magic, ver, meta_len = _DISK_HEADER_STRUCT.unpack(hdr)
    if magic != DISK_CACHE_MAGIC: raise _CorruptCacheFile(f"bad magic {magic!r}")
    if ver != DISK_CACHE_VERSION: raise _CorruptCacheFile(f"unsupported version {ver}")
    if meta_len == 0 or meta_len > _MAX_DISK_META_BYTES: raise _CorruptCacheFile(f"invalid metadata length {meta_len}")
    if _DISK_HEADER_STRUCT.size + meta_len > file_size: raise _CorruptCacheFile("truncated metadata")
    raw_meta = f.read(meta_len)
    if len(raw_meta) != meta_len: raise _CorruptCacheFile("short metadata read")
    try: meta = json.loads(raw_meta.decode("utf-8"))
    except Exception as e: raise _CorruptCacheFile(f"invalid JSON metadata: {e}") from e
    if not isinstance(meta, dict): raise _CorruptCacheFile("metadata is not a JSON object")
    fp = meta.get("fingerprint")
    toks = meta.get("tokens")
    n_pages = meta.get("n_pages")
    data_bytes = meta.get("data_bytes")
    data_sha = meta.get("data_sha256")
    if not isinstance(fp, str) or not fp: raise _CorruptCacheFile("missing fingerprint")
    if not isinstance(toks, list) or not toks or not all(isinstance(t, int) and not isinstance(t, bool) for t in toks):
      raise _CorruptCacheFile("invalid tokens")
    if not isinstance(n_pages, int) or isinstance(n_pages, bool) or n_pages < 0: raise _CorruptCacheFile("invalid n_pages")
    if not isinstance(data_bytes, int) or isinstance(data_bytes, bool) or data_bytes < 0: raise _CorruptCacheFile("invalid data_bytes")
    if not isinstance(data_sha, str) or len(data_sha) != 64: raise _CorruptCacheFile("invalid data_sha256")
    _, kv_sum = self._validate_shapes(meta.get("kv_shapes"))
    _, rec_sum = self._validate_shapes(meta.get("rec_shapes"))
    _, mkv_sum = self._validate_shapes(meta.get("mtp_kv_shapes", []))
    _, mrec_sum = self._validate_shapes(meta.get("mtp_rec_shapes", []))
    if kv_sum + rec_sum + mkv_sum + mrec_sum != data_bytes: raise _CorruptCacheFile("blob shape sum != data_bytes")
    expected_file_size = _DISK_HEADER_STRUCT.size + meta_len + data_bytes
    if file_size != expected_file_size:
      raise _CorruptCacheFile(f"file size mismatch: {file_size} != {expected_file_size}")
    return meta, _DISK_HEADER_STRUCT.size + meta_len

  def _peek_fingerprint(self, path:str, file_size:int) -> str|None:
    try:
      with open(path, "rb") as f:
        meta, _ = self._read_header(f, file_size)
        return str(meta["fingerprint"])
    except Exception:
      return None

  def _load_entry_if_matching(self, path:str, file_size:int, *, max_entry_bytes:int|None=None) -> tuple[str, RamPrefixEntry|None]:
    """Returns `(status, entry)` where status is `'loaded'`, `'mismatch'`, `'over_cap'`, or `'corrupt'`."""
    try:
      with open(path, "rb") as f:
        meta, _ = self._read_header(f, file_size)
        if meta["fingerprint"] != self.fingerprint:
          return "mismatch", None
        data_bytes = int(meta["data_bytes"])
        if max_entry_bytes is not None and data_bytes > max_entry_bytes:
          return "over_cap", None
        buf = bytearray(data_bytes)
        got = f.readinto(buf) if data_bytes > 0 else 0
        if got != data_bytes: raise _CorruptCacheFile(f"short payload read: {got} != {data_bytes}")
        if hashlib.sha256(buf).hexdigest() != meta["data_sha256"]:
          raise _CorruptCacheFile("payload SHA-256 mismatch")
        mv = memoryview(buf)
        off = 0
        kv_blobs: list[list[memoryview]] = []
        for row in meta["kv_shapes"]:
          r_blobs: list[memoryview] = []
          for sz in row:
            r_blobs.append(mv[off:off + sz])
            off += sz
          kv_blobs.append(r_blobs)
        rec_blobs: list[list[memoryview]] = []
        for row in meta["rec_shapes"]:
          r_blobs = []
          for sz in row:
            r_blobs.append(mv[off:off + sz])
            off += sz
          rec_blobs.append(r_blobs)
        mtp_kv_blobs: list[list[memoryview]] = []
        for row in meta.get("mtp_kv_shapes", ()):
          r_blobs = []
          for sz in row:
            r_blobs.append(mv[off:off + sz])
            off += sz
          mtp_kv_blobs.append(r_blobs)
        mtp_rec_blobs: list[list[memoryview]] = []
        for row in meta.get("mtp_rec_shapes", ()):
          r_blobs = []
          for sz in row:
            r_blobs.append(mv[off:off + sz])
            off += sz
          mtp_rec_blobs.append(r_blobs)
        entry = RamPrefixEntry(
          tokens=tuple(meta["tokens"]),
          media_spans=(),
          n_pages=int(meta["n_pages"]),
          kv_blobs=kv_blobs,
          rec_blobs=rec_blobs,
          nbytes=data_bytes,
          pinned=True,
          hits=max(self.min_hits, 2),
          persisted=True,
          mtp_kv_blobs=mtp_kv_blobs,
          mtp_rec_blobs=mtp_rec_blobs,
          kv_codec=meta.get("kv_codec"),
        )
        return "loaded", entry
    except _CorruptCacheFile as e:
      self._unlink_safe(path)
      self._warn(f"warning: removed corrupt disk prefix cache file {path} ({e})")
      return "corrupt", None
    except OSError as e:
      self._warn(f"warning: failed reading disk prefix cache file {path} ({e})")
      return "corrupt", None

  def preload_into(self, ram_cache:RamPrefixCache, *, max_preload_bytes:int|None=None) -> tuple[int, int, int, int]:
    """Preloads matching non-expired entries (MRU first) into `ram_cache` up to `min(ram_cache.max_bytes // 2, self.max_bytes)`.
    Returns `(loaded_count, matching_count, loaded_bytes, pruned_expired_count)`."""
    if not self.enabled: return 0, 0, 0, 0
    os.makedirs(self.cache_dir, exist_ok=True)
    self._cleanup_stale_temps()
    pruned = self.prune_expired()
    cap = min(ram_cache.max_bytes // 2, self.max_bytes)
    if max_preload_bytes is not None: cap = min(cap, max(0, int(max_preload_bytes)))
    files = sorted(self._iter_cache_files(), key=lambda x: x[3], reverse=True)
    matching = 0
    selected_bytes = 0
    selected: list[tuple[str, RamPrefixEntry]] = []
    for _, path, sz, _ in files:
      remaining = max(0, cap - selected_bytes) if ram_cache.enabled and cap > 0 else 0
      status, entry = self._load_entry_if_matching(path, sz, max_entry_bytes=remaining)
      if status == "mismatch" or status == "corrupt": continue
      matching += 1
      if status == "loaded" and entry is not None and ram_cache.enabled and selected_bytes + entry.nbytes <= cap:
        selected.append((path, entry))
        selected_bytes += entry.nbytes
    # Insert oldest-selected first so the most-recently-used entry ends up at the MRU end of RamPrefixCache.
    loaded = 0
    loaded_bytes = 0
    for path, entry in reversed(selected):
      if ram_cache.put(entry, count_save=False):
        loaded += 1
        loaded_bytes += entry.nbytes
        try: os.utime(path, None)
        except OSError: pass
    with self._lock: self.loaded = loaded
    self._refresh_disk_usage()
    return loaded, matching, loaded_bytes, pruned

  def _enforce_quota(self, needed_bytes:int, *, exclude_name:str="") -> bool:
    if needed_bytes > self.max_bytes: return False
    self.prune_expired()
    files = [f for f in self._iter_cache_files() if f[0] != exclude_name]
    total = sum(sz for _, _, sz, _ in files)
    if total + needed_bytes <= self.max_bytes: return True
    # Prefer evicting mismatched-fingerprint (or corrupt) files first, then oldest-mtime matching files.
    classified: list[tuple[int, float, str, int]] = []
    for _, path, sz, mtime in files:
      fp = self._peek_fingerprint(path, sz)
      priority = 0 if fp != self.fingerprint else 1
      classified.append((priority, mtime, path, sz))
    classified.sort(key=lambda x: (x[0], x[1]))
    evicted = 0
    for _, _, path, sz in classified:
      if total + needed_bytes <= self.max_bytes: break
      if self._unlink_safe(path):
        total -= sz
        evicted += 1
    if evicted > 0:
      with self._lock: self.evictions += evicted
      self._refresh_disk_usage()
    return total + needed_bytes <= self.max_bytes

  def _write_entry_sync(self, key:str, entry:RamPrefixEntry) -> bool:
    if not self.enabled: return False
    os.makedirs(self.cache_dir, exist_ok=True)
    kv_views: list[list[memoryview]] = [[memoryview(mv).cast("B") for mv in row] for row in entry.kv_blobs]
    rec_views: list[list[memoryview]] = [[memoryview(mv).cast("B") for mv in row] for row in entry.rec_blobs]
    mkv_views: list[list[memoryview]] = [[memoryview(mv).cast("B") for mv in row] for row in entry.mtp_kv_blobs]
    mrec_views: list[list[memoryview]] = [[memoryview(mv).cast("B") for mv in row] for row in entry.mtp_rec_blobs]
    kv_shapes = [[mv.nbytes for mv in row] for row in kv_views]
    rec_shapes = [[mv.nbytes for mv in row] for row in rec_views]
    mkv_shapes = [[mv.nbytes for mv in row] for row in mkv_views]
    mrec_shapes = [[mv.nbytes for mv in row] for row in mrec_views]
    h = hashlib.sha256()
    data_bytes = 0
    for group in (kv_views, rec_views, mkv_views, mrec_views):
      for row in group:
        for mv in row:
          if mv.nbytes: h.update(mv)
          data_bytes += mv.nbytes
    meta = {
      "version": DISK_CACHE_VERSION,
      "fingerprint": self.fingerprint,
      "tokens": list(entry.tokens),
      "n_pages": int(entry.n_pages),
      "pinned": bool(entry.pinned),
      "kv_shapes": kv_shapes,
      "rec_shapes": rec_shapes,
      **({"mtp_kv_shapes": mkv_shapes} if mkv_shapes else {}),
      **({"mtp_rec_shapes": mrec_shapes} if mrec_shapes else {}),
      **({"kv_codec": entry.kv_codec} if entry.kv_codec is not None else {}),
      "data_bytes": data_bytes,
      "data_sha256": h.hexdigest(),
      "last_used": time.time(),
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    est_size = _DISK_HEADER_STRUCT.size + len(meta_bytes) + data_bytes
    final_name = f"{key}{DISK_CACHE_EXT}"
    if not self._enforce_quota(est_size, exclude_name=final_name):
      return False
    final_path = os.path.join(self.cache_dir, final_name)
    tmp_path = os.path.join(self.cache_dir, f"{final_name}.tmp")
    try:
      with open(tmp_path, "wb") as f:
        f.write(_DISK_HEADER_STRUCT.pack(DISK_CACHE_MAGIC, DISK_CACHE_VERSION, len(meta_bytes)))
        f.write(meta_bytes)
        for group in (kv_views, rec_views, mkv_views, mrec_views):
          for row in group:
            for mv in row:
              if mv.nbytes: f.write(mv)
        f.flush()
        os.fsync(f.fileno())
      os.replace(tmp_path, final_path)
    except Exception as e:
      self._unlink_safe(tmp_path)
      entry.persisted = False
      self._warn(f"warning: failed writing disk prefix cache file {final_path} ({e})")
      return False
    with self._lock: self.saves += 1
    self._refresh_disk_usage()
    return True

  def _writer_loop(self) -> None:
    while True:
      item = self._write_q.get()
      if item is None:
        self._write_q.task_done()
        return
      key, entry = item
      try:
        self._write_entry_sync(key, entry)
      finally:
        with self._lock: self._pending_keys.discard(key)
        self._write_q.task_done()

  def _ensure_writer_locked(self) -> None:
    if self._writer_thread is None or not self._writer_thread.is_alive():
      self._writer_thread = threading.Thread(target=self._writer_loop, daemon=True, name="DiskPrefixStoreWriter")
      self._writer_thread.start()

  def enqueue_save(self, entry:RamPrefixEntry) -> bool:
    """Asynchronously enqueues `entry` for crash-safe atomic disk write (0 ms caller latency)."""
    if not self.enabled or entry.nbytes > self.max_bytes: return False
    key = self.entry_key(entry.tokens)
    with self._lock:
      if self._closed or key in self._pending_keys: return False
      self._pending_keys.add(key)
      self._ensure_writer_locked()
    entry.persisted = True
    self._write_q.put_nowait((key, entry))
    return True

  def flush(self, timeout:float|None=None) -> bool:
    """Blocks until all queued async disk writes have completed (returns False if timeout elapsed)."""
    if self._writer_thread is None: return True
    if timeout is None:
      self._write_q.join()
      return True
    deadline = time.monotonic() + timeout
    with self._write_q.all_tasks_done:
      while self._write_q.unfinished_tasks:
        rem = deadline - time.monotonic()
        if rem <= 0: return False
        self._write_q.all_tasks_done.wait(rem)
    return True

  def close(self, timeout:float|None=5.0) -> None:
    """Flushes pending writes and stops the background writer thread cleanly."""
    with self._lock:
      if self._closed: return
      self._closed = True
      th = self._writer_thread
    if th is not None and th.is_alive():
      self._write_q.put(None)
      th.join(timeout)

  def stats(self) -> dict[str, int]:
    with self._lock:
      return {
        "disk_cache_entries": self._disk_entries,
        "disk_cache_bytes": self._disk_bytes,
        "disk_cache_loaded": self.loaded,
        "disk_cache_saves": self.saves,
        "disk_cache_evictions": self.evictions,
        "disk_cache_expired": self.expired,
      }


class RamPrefixCache:
  """Bounded host-RAM LRU prefix cache for idle slots and shared system prompts (stdlib only)."""
  def __init__(self, max_bytes:int=0, *, disk_store:DiskPrefixStore|None=None):
    if max_bytes < 0: raise ValueError(f"max_bytes must be nonnegative, got {max_bytes}")
    self.max_bytes: int = int(max_bytes)
    self.disk_store: DiskPrefixStore|None = disk_store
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

  def _maybe_persist(self, entry:RamPrefixEntry) -> bool:
    if self.disk_store is None or not self.disk_store.is_eligible(entry): return False
    return self.disk_store.enqueue_save(entry)

  def _on_entry_reuse(self, entry:RamPrefixEntry) -> None:
    if self.disk_store is None or not self.disk_store.enabled: return
    if entry.persisted:
      self.disk_store.touch(entry.tokens)
    else:
      self._maybe_persist(entry)

  def record_hit(self, entry:RamPrefixEntry) -> None:
    self.hits += 1
    key = self._key(entry.tokens, entry.media_spans)
    cur = self._entries.get(key)
    target = cur if cur is not None else entry
    target.hits += 1
    if cur is not None: self._entries.move_to_end(key)
    self._on_entry_reuse(target)

  def mark_reused(self, tokens:Sequence[int], media_spans:tuple[Any, ...]=(), *, pin:bool=False) -> bool:
    """Marks an already-cached prefix as reused (e.g. VRAM hit matching system_prefix_len) for 2-hit disk admission."""
    if not self.enabled: return False
    key = self._key(tokens, media_spans)
    cur = self._entries.get(key)
    if cur is None: return False
    if pin and not cur.pinned: cur.pinned = True
    cur.hits += 1
    self._entries.move_to_end(key)
    self._on_entry_reuse(cur)
    return True

  def evict_for(self, needed_bytes:int, *, allow_pinned:bool=False) -> bool:
    """Evicts LRU entries (unpinned -> disk-persisted pinned -> other pinned) so `total_bytes + needed_bytes <= max_bytes`."""
    if not self.enabled or needed_bytes > self.max_bytes: return False
    if self._total_bytes + needed_bytes <= self.max_bytes: return True
    if not allow_pinned:
      # Only non-persisted pinned entries are hard-protected; disk-backed pinned prompts can be spilled (LRU first)
      # so a large idle live conversation isn't dropped on the floor when stale preloaded prompts fill RAM cache.
      hard_pinned_bytes = sum(e.nbytes for e in self._entries.values() if e.pinned and not e.persisted)
      if hard_pinned_bytes + needed_bytes > self.max_bytes: return False
    # Pass 1: evict unpinned entries in LRU order
    if self._total_bytes + needed_bytes > self.max_bytes:
      for k in list(self._entries.keys()):
        if self._total_bytes + needed_bytes <= self.max_bytes: break
        if not self._entries[k].pinned:
          ev = self._entries.pop(k)
          self._total_bytes -= ev.nbytes
          self.evictions += 1
    # Pass 2: evict disk-persisted pinned entries in LRU order (active MRU system prompts stay resident)
    if self._total_bytes + needed_bytes > self.max_bytes:
      for k in list(self._entries.keys()):
        if self._total_bytes + needed_bytes <= self.max_bytes: break
        if self._entries[k].pinned and self._entries[k].persisted:
          ev = self._entries.pop(k)
          self._total_bytes -= ev.nbytes
          self.evictions += 1
    # Pass 3: evict non-persisted pinned entries in LRU order only when explicitly allowed
    if allow_pinned and self._total_bytes + needed_bytes > self.max_bytes:
      while self._entries and self._total_bytes + needed_bytes > self.max_bytes:
        _, ev = self._entries.popitem(last=False)
        self._total_bytes -= ev.nbytes
        self.evictions += 1
    return self._total_bytes + needed_bytes <= self.max_bytes

  def put(self, entry:RamPrefixEntry, *, count_save:bool=True) -> bool:
    """Inserts or updates `entry` under strict byte budget with LRU eviction. Returns True if cached."""
    if not self.enabled: return False
    if entry.nbytes < 0: raise ValueError(f"entry.nbytes must be nonnegative, got {entry.nbytes}")
    if entry.nbytes > self.max_bytes:
      self.skipped_oversize += 1
      return False
    key = self._key(entry.tokens, entry.media_spans)
    old = self._entries.get(key)
    pinned = entry.pinned or (old.pinned if old is not None else False)
    hits = max(entry.hits if entry.hits > 0 else 1, old.hits if old is not None else 0)
    persisted = entry.persisted or (old.persisted if old is not None else False)
    if old is not None:
      del self._entries[key]
      self._total_bytes -= old.nbytes
    if not self.evict_for(entry.nbytes, allow_pinned=pinned):
      if old is not None:
        self._entries[key] = old
        self._total_bytes += old.nbytes
      return False
    if pinned != entry.pinned or hits != entry.hits or persisted != entry.persisted:
      entry = replace(entry, pinned=pinned, hits=hits, persisted=persisted)
    self._entries[key] = entry
    self._total_bytes += entry.nbytes
    if count_save: self.saves += 1
    self._maybe_persist(entry)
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
      # For recurrent GDN/PLE models, match either the exact entry tip OR any saved intermediate spaced GDN checkpoint.
      for key, entry in self._entries.items():
        e_toks = entry.tokens
        n = len(e_toks)
        if n == 0 or e_toks[0] != h0: continue
        if n >= best_n and n <= limit and all(a == b for a, b in zip(e_toks, history)) and _media_prefix(media_spans, n) == entry.media_spans:
          best_key, best_entry, best_n = key, entry, n
          continue
        if entry.rec_checkpoints:
          for cp_len, cp_media, _ in reversed(entry.rec_checkpoints):
            if cp_len <= best_n or cp_len > limit or cp_len >= n: continue
            if all(e_toks[i] == history[i] for i in range(cp_len)) and _media_prefix(media_spans, cp_len) == cp_media:
              best_key, best_entry, best_n = key, entry, cp_len
              break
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
    d = {
      "ram_cache_max_bytes": self.max_bytes,
      "ram_cache_bytes": self._total_bytes,
      "ram_cache_entries": len(self._entries),
      "ram_cache_hits": self.hits,
      "ram_cache_saves": self.saves,
      "ram_cache_evictions": self.evictions,
      "ram_cache_skipped_oversize": self.skipped_oversize,
    }
    if self.disk_store is not None:
      d.update(self.disk_store.stats())
    else:
      d.update({
        "disk_cache_entries": 0, "disk_cache_bytes": 0, "disk_cache_loaded": 0,
        "disk_cache_saves": 0, "disk_cache_evictions": 0, "disk_cache_expired": 0,
      })
    return d
