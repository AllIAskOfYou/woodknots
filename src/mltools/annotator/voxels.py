"""Sparse voxel annotations and the open-addressing hash table shared by CPU and GPU.

Voxel (i, j, k) of a point p is floor((p - origin) / voxel_size).

Hash table layout (one ivec4 per slot, std430): (x, y, z, ann)
  ann == 0  -> empty slot (ends a probe chain)
  ann == -1 -> tombstone (deleted, chain continues)
  ann  > 0  -> annotation id
The table stores (voxel, annotation) pairs, hashed by the voxel only, so all annotations of an
overlapping voxel sit on the same linear probe chain. Load factor (live + tombstones) is kept <= 0.5.
The CPU mirror and the GLSL code in shaders.py use the same hash.
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass, field

import numpy as np

EMPTY = 0
TOMBSTONE = -1

_OFF = 1 << 20
_MASK21 = (1 << 21) - 1


# --------------------------------------------------------------------------- keys


def pack_keys(ijk: np.ndarray) -> np.ndarray:
    """(N, 3) int voxel coordinates -> (N,) int64 keys (21 bits per axis, range +-2^20)."""
    a = ijk.astype(np.int64) + _OFF
    if a.size and (a.min() < 0 or a.max() > _MASK21):
        raise ValueError("voxel coordinates out of range (+-2^20): voxel size too small for this scene?")
    return (a[:, 0] << 42) | (a[:, 1] << 21) | a[:, 2]


def unpack_keys(keys: np.ndarray) -> np.ndarray:
    k = keys.astype(np.int64)
    return np.stack([(k >> 42) & _MASK21, (k >> 21) & _MASK21, k & _MASK21], 1) - _OFF


def world_to_voxel(points: np.ndarray, voxel_size: float, origin=(0.0, 0.0, 0.0)) -> np.ndarray:
    """World points (N, 3) -> integer voxel coordinates (N, 3). float32 math, like the shaders."""
    p = points.astype(np.float32)
    o = np.asarray(origin, np.float32)
    return np.floor((p - o) / np.float32(voxel_size)).astype(np.int32)


def voxel_centers(ijk: np.ndarray, voxel_size: float, origin=(0.0, 0.0, 0.0)) -> np.ndarray:
    return (ijk.astype(np.float64) + 0.5) * voxel_size + np.asarray(origin, np.float64)


def annotation_color(ann_id: int) -> tuple[float, float, float]:
    """Distinguishable colours: hues spaced by the golden ratio."""
    h = (0.11 + ann_id * 0.6180339887498949) % 1.0
    s = 0.85 if ann_id % 2 else 0.65
    v = 0.95
    return colorsys.hsv_to_rgb(h, s, v)


# --------------------------------------------------------------------------- hash


_M1, _M2, _M3 = np.uint32(0x8DA6B343), np.uint32(0xD8163841), np.uint32(0xCB1AB31F)
_F1, _F2 = np.uint32(0x85EBCA6B), np.uint32(0xC2B2AE35)


def hash_voxels(ijk: np.ndarray) -> np.ndarray:
    """uint32 hash of int32 voxel coordinates; identical to hash3() in the shaders."""
    v = ijk.astype(np.int32).view(np.uint32).reshape(-1, 3)
    with np.errstate(over="ignore"):
        h = (v[:, 0] * _M1) ^ (v[:, 1] * _M2) ^ (v[:, 2] * _M3)
        h ^= h >> np.uint32(16)
        h *= _F1
        h ^= h >> np.uint32(13)
        h *= _F2
        h ^= h >> np.uint32(16)
    return h


class VoxelHashTable:
    """CPU mirror of the GPU table with incremental GPU sync."""

    MIN_CAPACITY = 1 << 12

    def __init__(self, capacity: int = MIN_CAPACITY):
        cap = 1 << int(np.ceil(np.log2(max(capacity, self.MIN_CAPACITY))))
        self.entries = np.zeros((cap, 4), np.int32)
        self.live = 0
        self.tombstones = 0
        self.max_probe = 1
        self._dirty: list[np.ndarray] = []
        self._full_dirty = True
        self.buffer = None  # moderngl.Buffer

    @property
    def capacity(self) -> int:
        return self.entries.shape[0]

    @property
    def mask(self) -> int:
        return self.capacity - 1

    # ---- construction
    def rebuild(self, ijk: np.ndarray, ann: np.ndarray) -> None:
        n = len(ijk)
        cap = 1 << int(np.ceil(np.log2(max(4 * n, self.MIN_CAPACITY))))
        self.entries = np.zeros((cap, 4), np.int32)
        self.live = 0
        self.tombstones = 0
        self.max_probe = 1
        self._dirty = []
        self._full_dirty = True
        if n:
            self._insert(ijk, ann)

    def _ensure_room(self, extra: int, all_pairs_fn) -> bool:
        """Grow/clean the table if adding `extra` entries exceeds load 0.5. Returns True if rebuilt."""
        if (self.live + self.tombstones + extra) * 2 <= self.capacity:
            return False
        ijk, ann = all_pairs_fn()
        self.rebuild(ijk, ann)
        return True

    # ---- vectorised linear probing
    def _insert(self, ijk: np.ndarray, ann: np.ndarray) -> None:
        """Insert (voxel, ann) pairs known to be absent from the table."""
        if len(ijk) == 0:
            return
        ijk = ijk.astype(np.int32)
        ann = ann.astype(np.int32)
        h = hash_voxels(ijk).astype(np.int64)
        pending = np.arange(len(ijk))
        probe = np.zeros(len(ijk), np.int64)
        mask = self.mask
        written = []
        while pending.size:
            slots = (h[pending] + probe[pending]) & mask
            occ = self.entries[slots, 3]
            free = (occ == EMPTY) | (occ == TOMBSTONE)
            cand = pending[free]
            cslots = slots[free]
            if cand.size:
                uslots, first = np.unique(cslots, return_index=True)
                winners = cand[first]
                self.tombstones -= int(np.count_nonzero(self.entries[uslots, 3] == TOMBSTONE))
                self.entries[uslots, :3] = ijk[winners]
                self.entries[uslots, 3] = ann[winners]
                self.live += len(winners)
                self.max_probe = max(self.max_probe, int(probe[winners].max()) + 1)
                written.append(uslots)
                done = np.zeros(len(ijk), bool)
                done[winners] = True
                pending = pending[~done[pending]]
            probe[pending] += 1
        if not self._full_dirty:
            self._dirty.extend(written)

    def _find(self, ijk: np.ndarray, ann: np.ndarray) -> np.ndarray:
        """Slot of each (voxel, ann) pair, or -1 if absent."""
        n = len(ijk)
        out = np.full(n, -1, np.int64)
        if n == 0:
            return out
        ijk = ijk.astype(np.int32)
        ann = ann.astype(np.int32)
        h = hash_voxels(ijk).astype(np.int64)
        pending = np.arange(n)
        for p in range(self.max_probe):
            if not pending.size:
                break
            slots = (h[pending] + p) & self.mask
            e = self.entries[slots]
            match = (e[:, 3] == ann[pending]) & np.all(e[:, :3] == ijk[pending], axis=1)
            out[pending[match]] = slots[match]
            stop = match | (e[:, 3] == EMPTY)
            pending = pending[~stop]
        return out

    def _delete(self, ijk: np.ndarray, ann: np.ndarray) -> None:
        slots = self._find(ijk, ann)
        slots = slots[slots >= 0]
        if slots.size == 0:
            return
        self.entries[slots, 3] = TOMBSTONE
        self.live -= len(slots)
        self.tombstones += len(slots)
        if not self._full_dirty:
            self._dirty.append(slots)

    def lookup(self, ijk: np.ndarray, prefer: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Same logic as lookup() in the shaders: (id preferring `prefer`, number of annotations)."""
        n = len(ijk)
        found = np.zeros(n, np.int32)
        count = np.zeros(n, np.int32)
        if n == 0:
            return found, count
        ijk = ijk.astype(np.int32)
        h = hash_voxels(ijk).astype(np.int64)
        alive = np.ones(n, bool)
        for p in range(self.max_probe):
            idx = np.nonzero(alive)[0]
            if not idx.size:
                break
            e = self.entries[(h[idx] + p) & self.mask]
            empty = e[:, 3] == EMPTY
            alive[idx[empty]] = False
            hit = (~empty) & (e[:, 3] > 0) & np.all(e[:, :3] == ijk[idx], axis=1)
            hi = idx[hit]
            ids = e[hit, 3]
            count[hi] += 1
            take = (found[hi] != prefer) | (prefer == 0)
            take &= (found[hi] == 0) | (ids == prefer)
            found[hi[take]] = ids[take]
        return found, count

    # ---- GPU
    MAX_WRITES = 8  # more dirty runs than this -> one patch buffer + compute scatter

    def sync_gpu(self, ctx, compute_header: str | None = None) -> None:
        """Upload changes: everything after a rebuild, else only the dirty slots.

        Hashing scatters a stroke's voxels over the whole table, so dirty slots form thousands of short
        runs. A few runs are written directly; otherwise the dirty entries go into one small patch buffer
        that a compute shader scatters into the table (one upload, one dispatch). Many small
        buffer.write calls are slow on some drivers and crash Mesa's d3d12 driver (WSLg).
        """
        nbytes = self.entries.nbytes
        if self.buffer is None or self.buffer.size != nbytes:
            if self.buffer is not None:
                self.buffer.release()
            self.buffer = ctx.buffer(self.entries.tobytes())
            self._full_dirty = False
            self._dirty = []
            return
        if self._full_dirty:
            self.buffer.write(self.entries.tobytes())
        elif self._dirty:
            slots = np.unique(np.concatenate(self._dirty))
            runs = _runs(slots, gap=32)
            if len(runs) <= self.MAX_WRITES:
                for a, b in runs:
                    self.buffer.write(self.entries[a : b + 1].tobytes(), offset=int(a) * 16)
            elif compute_header is not None:
                _scatter(ctx, compute_header, self.buffer, slots, self.entries[slots])
            else:  # no compute shaders: one write spanning all dirty slots
                a, b = int(slots[0]), int(slots[-1])
                self.buffer.write(self.entries[a : b + 1].tobytes(), offset=a * 16)
        self._full_dirty = False
        self._dirty = []

    @property
    def gpu_dirty(self) -> bool:
        return self._full_dirty or bool(self._dirty) or self.buffer is None


SCATTER_CS = """
layout(local_size_x = 256) in;
layout(std430, binding = 0) buffer VoxelTable { ivec4 entries[]; };
layout(std430, binding = 2) readonly buffer PatchEntries { ivec4 patch_entries[]; };
layout(std430, binding = 3) readonly buffer PatchSlots { uint patch_slots[]; };
uniform uint u_count;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < u_count) entries[patch_slots[i]] = patch_entries[i];
}
"""
_scatter_progs: dict = {}


def _scatter(ctx, header: str, table_buffer, slots: np.ndarray, entries: np.ndarray) -> None:
    prog = _scatter_progs.get(id(ctx))
    if prog is None:
        prog = _scatter_progs[id(ctx)] = ctx.compute_shader(header + SCATTER_CS)
    pe = ctx.buffer(np.ascontiguousarray(entries, np.int32).tobytes())
    ps = ctx.buffer(slots.astype(np.uint32).tobytes())
    table_buffer.bind_to_storage_buffer(0)
    pe.bind_to_storage_buffer(2)
    ps.bind_to_storage_buffer(3)
    prog["u_count"].value = int(len(slots))
    prog.run(group_x=(len(slots) + 255) // 256)
    ctx.memory_barrier()
    pe.release()
    ps.release()


def _runs(sorted_slots: np.ndarray, gap: int) -> list[tuple[int, int]]:
    """Group sorted slot indices into [a, b] runs, merging runs separated by < gap slots."""
    if sorted_slots.size == 0:
        return []
    breaks = np.nonzero(np.diff(sorted_slots) > gap)[0]
    starts = np.concatenate([[sorted_slots[0]], sorted_slots[breaks + 1]])
    ends = np.concatenate([sorted_slots[breaks], [sorted_slots[-1]]])
    return list(zip(starts.tolist(), ends.tolist()))


# --------------------------------------------------------------------------- store


@dataclass
class Annotation:
    ann_id: int
    color: tuple[float, float, float]
    keys: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # sorted unique voxel keys

    @property
    def n_voxels(self) -> int:
        return int(self.keys.size)


class VoxelStore:
    """All annotations (sets of voxels) plus the hash table that mirrors them."""

    def __init__(self, voxel_size: float = 0.01, origin=(0.0, 0.0, 0.0)):
        self.voxel_size = float(voxel_size)
        self.origin = np.asarray(origin, np.float64)
        self.locked = False
        self.annotations: dict[int, Annotation] = {}
        self.next_id = 1
        self.table = VoxelHashTable()
        self.version = 0  # bumped on every change (for overlays / sprite buffers)
        self.colors_dirty = True

    # ---- annotations
    def new_annotation(self, ann_id: int | None = None, color=None) -> int:
        if ann_id is None:
            ann_id = self.next_id
        self.next_id = max(self.next_id, ann_id + 1)
        self.annotations[ann_id] = Annotation(ann_id, tuple(color) if color is not None else annotation_color(ann_id))
        self.colors_dirty = True
        self.version += 1
        return ann_id

    def delete_annotation(self, ann_id: int) -> None:
        ann = self.annotations.pop(ann_id, None)
        if ann is None:
            return
        if ann.keys.size:
            if not self.table._ensure_room(0, self.all_pairs):
                self.table._delete(unpack_keys(ann.keys), np.full(ann.keys.size, ann_id))
        self.colors_dirty = True
        self.version += 1

    def lock(self) -> None:
        self.locked = True

    def set_voxel_size(self, size: float) -> None:
        if self.locked:
            raise RuntimeError("voxel size is locked")
        self.voxel_size = float(size)

    # ---- voxel edits (return what actually changed, for undo)
    def add_voxels(self, ann_id: int, keys: np.ndarray) -> np.ndarray:
        ann = self.annotations[ann_id]
        keys = np.unique(keys.astype(np.int64))
        new = np.setdiff1d(keys, ann.keys, assume_unique=True)
        if new.size == 0:
            return new
        ann.keys = np.union1d(ann.keys, new)
        if not self.table._ensure_room(new.size, self.all_pairs):
            self.table._insert(unpack_keys(new), np.full(new.size, ann_id))
        self.version += 1
        return new

    def remove_voxels(self, ann_id: int, keys: np.ndarray) -> np.ndarray:
        ann = self.annotations[ann_id]
        keys = np.unique(keys.astype(np.int64))
        gone = np.intersect1d(keys, ann.keys, assume_unique=True)
        if gone.size == 0:
            return gone
        ann.keys = np.setdiff1d(ann.keys, gone, assume_unique=True)
        if not self.table._ensure_room(0, self.all_pairs):
            self.table._delete(unpack_keys(gone), np.full(gone.size, ann_id))
        self.version += 1
        return gone

    def all_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        ks, ids = [], []
        for a in self.annotations.values():
            ks.append(a.keys)
            ids.append(np.full(a.keys.size, a.ann_id, np.int32))
        if not ks:
            return np.zeros((0, 3), np.int32), np.zeros(0, np.int32)
        return unpack_keys(np.concatenate(ks)).astype(np.int32), np.concatenate(ids)

    def rebuild_table(self) -> None:
        self.table.rebuild(*self.all_pairs())
        self.version += 1

    def color_array(self) -> np.ndarray:
        """(max_id + 1, 4) float32: RGBA per annotation id (index 0 unused)."""
        n = max(self.annotations.keys(), default=0) + 1
        arr = np.zeros((max(n, 1), 4), np.float32)
        for a in self.annotations.values():
            arr[a.ann_id, :3] = a.color
            arr[a.ann_id, 3] = 1.0
        return arr

    def voxels_of(self, ann_id: int) -> np.ndarray:
        return unpack_keys(self.annotations[ann_id].keys)

    def clear(self) -> None:
        self.annotations.clear()
        self.next_id = 1
        self.locked = False
        self.rebuild_table()
        self.colors_dirty = True
