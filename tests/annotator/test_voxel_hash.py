"""Voxel hash table: CPU mirror vs. a reference dict, and CPU vs. GPU lookups (same GLSL as rendering)."""

import moderngl
import numpy as np
import pytest

from mltools.annotator import shaders as S
from mltools.annotator.voxels import VoxelHashTable, VoxelStore, hash_voxels, pack_keys, unpack_keys


def _random_store(rng, n_ann=6, n_vox=3000, extent=40):
    store = VoxelStore(voxel_size=0.01)
    ref: dict[tuple, set] = {}
    for _ in range(n_ann):
        a = store.new_annotation()
        ijk = rng.integers(-extent, extent, size=(n_vox, 3))
        store.add_voxels(a, pack_keys(ijk))
        for v in map(tuple, ijk):
            ref.setdefault(v, set()).add(a)
    # remove some voxels again (tombstones), and delete one annotation
    for a in list(store.annotations)[:3]:
        gone = store.annotations[a].keys[::3]
        store.remove_voxels(a, gone)
        for v in map(tuple, unpack_keys(gone)):
            ref[v].discard(a)
    victim = list(store.annotations)[-1]
    for v in map(tuple, store.voxels_of(victim)):
        ref[v].discard(victim)
    store.delete_annotation(victim)
    return store, ref


def test_pack_roundtrip():
    rng = np.random.default_rng(0)
    ijk = rng.integers(-(1 << 20), (1 << 20) - 1, size=(1000, 3))
    assert np.array_equal(unpack_keys(pack_keys(ijk)), ijk)


def test_cpu_table_matches_reference():
    rng = np.random.default_rng(1)
    store, ref = _random_store(rng)
    queries = np.array(list(ref.keys()) + [tuple(v) for v in rng.integers(-60, 60, size=(2000, 3))])
    for prefer in [0, 2, 5]:
        found, count = store.table.lookup(queries, prefer)
        for q, f, c in zip(map(tuple, queries), found, count):
            anns = ref.get(q, set())
            assert c == len(anns)
            if not anns:
                assert f == 0
            elif prefer in anns:
                assert f == prefer
            else:
                assert f in anns
    assert store.table.live == sum(len(s) for s in ref.values())


def test_table_grows_and_keeps_entries():
    store = VoxelStore()
    a = store.new_annotation()
    cap0 = store.table.capacity
    ijk = np.stack(np.meshgrid(*[np.arange(-20, 20)] * 3, indexing="ij"), -1).reshape(-1, 3)
    store.add_voxels(a, pack_keys(ijk))
    assert store.table.capacity > cap0
    found, count = store.table.lookup(ijk)
    assert np.all(found == a) and np.all(count == 1)
    assert (store.table.live + store.table.tombstones) * 2 <= store.table.capacity


LOOKUP_VS = """
layout(location = 0) in ivec3 in_voxel;
out vec2 out_result;
void main() {
    int count;
    int id = lookup(in_voxel, u_prefer, count);
    out_result = vec2(float(id), float(count));
    gl_Position = vec4(0.0);
}
"""


def _gpu_lookup(ctx, info, store, queries, prefer):
    prog = ctx.program(vertex_shader=info.glsl_header + S.LOOKUP_GLSL + LOOKUP_VS, varyings=["out_result"])
    store.table.sync_gpu(ctx, info.compute_header)
    store.table.buffer.bind_to_storage_buffer(0)
    colors = ctx.buffer(store.color_array().tobytes())
    colors.bind_to_storage_buffer(1)
    prog["u_mask"].value = store.table.mask
    prog["u_max_probe"].value = store.table.max_probe
    prog["u_prefer"].value = prefer
    if prog.get("u_only", None) is not None:
        prog["u_only"].value = 0
    q = ctx.buffer(queries.astype(np.int32).tobytes())
    out = ctx.buffer(reserve=len(queries) * 8)
    vao = ctx.vertex_array(prog, [(q, "3i", "in_voxel")])
    vao.transform(out, moderngl.POINTS, vertices=len(queries))
    res = np.frombuffer(out.read(), np.float32).reshape(-1, 2).astype(np.int32)
    for o in (vao, out, q, colors, prog):
        o.release()
    return res[:, 0], res[:, 1]


def test_gpu_lookup_matches_cpu(gl):
    ctx, info = gl
    rng = np.random.default_rng(2)
    store, ref = _random_store(rng)
    queries = np.concatenate([np.array(list(ref.keys())), rng.integers(-60, 60, size=(5000, 3))])
    for prefer in [0, 1, 4]:
        cf, cc = store.table.lookup(queries, prefer)
        gf, gc = _gpu_lookup(ctx, info, store, queries, prefer)
        assert np.array_equal(cf, gf)
        assert np.array_equal(cc, gc)


def test_incremental_gpu_update(gl):
    """Strokes upload only dirty slots; the GPU table must equal the CPU mirror afterwards."""
    ctx, info = gl
    rng = np.random.default_rng(3)
    store = VoxelStore()
    store.table = VoxelHashTable(1 << 15)  # large enough that no rebuild happens below
    a = store.new_annotation()
    store.add_voxels(a, pack_keys(rng.integers(-30, 30, size=(500, 3))))
    store.table.sync_gpu(ctx, info.compute_header)
    buf = store.table.buffer
    for n in [3, 50, 50, 2000, 2000]:  # few runs (direct writes) and many runs (compute scatter)
        store.add_voxels(a, pack_keys(rng.integers(-30, 30, size=(n, 3))))
        store.remove_voxels(a, store.annotations[a].keys[:10])
        assert store.table.gpu_dirty
        store.table.sync_gpu(ctx, info.compute_header)
        assert store.table.buffer is buf  # no reallocation: incremental writes
        gpu = np.frombuffer(buf.read(), np.int32).reshape(-1, 4)
        assert np.array_equal(gpu, store.table.entries)


@pytest.mark.parametrize("ijk", [(0, 0, 0), (-1, 5, -7), (1 << 19, -(1 << 19), 3)])
def test_hash_is_deterministic(ijk):
    h1 = hash_voxels(np.array([ijk]))
    h2 = hash_voxels(np.array([ijk], np.int64))
    assert h1.dtype == np.uint32 and h1[0] == h2[0]
