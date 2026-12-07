"""Save / load voxel annotations (NPZ).

Keys: format_version, voxel_size, origin (3,), ids (N,), colors (N, 3), offsets (N + 1,),
voxels (M, 3) int32 voxel indices; annotation i owns voxels[offsets[i]:offsets[i + 1]].
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mltools.annotator.voxels import VoxelStore, pack_keys, unpack_keys

FORMAT_VERSION = 1


def save_annotations(store: VoxelStore, path: str | Path) -> None:
    ids = sorted(store.annotations)
    colors = np.array([store.annotations[i].color for i in ids], np.float32).reshape(-1, 3)
    vox = [unpack_keys(store.annotations[i].keys).astype(np.int32) for i in ids]
    offsets = np.zeros(len(ids) + 1, np.int64)
    if vox:
        offsets[1:] = np.cumsum([len(v) for v in vox])
    voxels = np.concatenate(vox) if vox else np.zeros((0, 3), np.int32)
    path = Path(path)
    if path.suffix != ".npz":
        path = path.with_suffix(".npz")
    np.savez_compressed(
        path,
        format_version=FORMAT_VERSION,
        voxel_size=np.float64(store.voxel_size),
        origin=store.origin.astype(np.float64),
        ids=np.array(ids, np.int32),
        colors=colors,
        offsets=offsets,
        voxels=voxels,
    )


def load_annotations(path: str | Path, store: VoxelStore | None = None) -> VoxelStore:
    """Load into `store` (replacing its content) or a new store. The voxel size gets locked."""
    z = np.load(path, allow_pickle=False)
    store = store or VoxelStore()
    store.annotations.clear()
    store.next_id = 1
    store.locked = False
    store.voxel_size = float(z["voxel_size"])
    store.origin = np.asarray(z["origin"], np.float64)
    ids, colors, offsets, voxels = z["ids"], z["colors"], z["offsets"], z["voxels"]
    for k, ann_id in enumerate(ids.tolist()):
        store.new_annotation(int(ann_id), tuple(float(c) for c in colors[k]))
        store.annotations[int(ann_id)].keys = np.unique(pack_keys(voxels[offsets[k] : offsets[k + 1]]))
    store.rebuild_table()
    store.colors_dirty = True
    store.lock()
    return store
