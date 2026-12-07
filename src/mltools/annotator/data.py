"""Loading of the COLMAP + OpenMVS outputs: textured OBJ mesh, MTL, textures and COLMAP models."""

from __future__ import annotations

import hashlib
import os
import re
import struct
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from mltools.annotator.camera import Camera, Image, MODEL_NUM_PARAMS, MODEL_ID_TO_NAME

ProgressFn = Callable[[str], None]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


# --------------------------------------------------------------------------- mesh


@dataclass
class MaterialRange:
    name: str
    texture_path: Path | None
    first_face: int
    n_faces: int


@dataclass
class Mesh:
    positions: np.ndarray  # (N, 3) float32, unique (position, uv) corners
    uvs: np.ndarray  # (N, 2) float32
    indices: np.ndarray  # (F, 3) uint32, faces sorted by material
    materials: list[MaterialRange]
    path: Path | None = None

    @property
    def n_faces(self) -> int:
        return int(self.indices.shape[0])

    @cached_property
    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        """(min, max) corners. Cached: the app asks every frame and positions never change."""
        return self.positions.min(axis=0), self.positions.max(axis=0)

    @property
    def diagonal(self) -> float:
        lo, hi = self.bbox
        return float(np.linalg.norm(hi - lo))

    @property
    def center(self) -> np.ndarray:
        lo, hi = self.bbox
        return (lo + hi) / 2


def _parse_floats(lines: list[bytes], ncols_hint: int | None = None) -> np.ndarray:
    if not lines:
        return np.zeros((0, ncols_hint or 3), np.float64)
    ncols = len(lines[0].split())
    arr = np.fromstring(b" ".join(lines), sep=" ")  # noqa: NPY201 - text mode is fast and supported
    if arr.size != ncols * len(lines):
        # Ragged rows (e.g. optional w component): take the first 3 (or 2) numbers of every row.
        k = ncols_hint or 3
        arr = np.array([[float(t) for t in ln.split()[:k]] for ln in lines], np.float64)
        return arr
    return arr.reshape(len(lines), ncols)


def _parse_faces(lines: list[bytes]) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (v_idx (F,3), vt_idx (F,3) or None), 0-based, triangulating polygons as fans."""
    if not lines:
        return np.zeros((0, 3), np.int64), None
    first = lines[0].split()
    n_corner = len(first)
    corner = first[0]
    has_vt = b"/" in corner and corner.split(b"/")[1] != b""
    n_fields = corner.count(b"/") + 1  # 1: v, 2: v/vt, 3: v/vt/vn or v//vn
    if n_corner == 3:
        joined = b" ".join(lines).replace(b"//", b"/0/").replace(b"/", b" ")
        ints = np.fromstring(joined, dtype=np.int64, sep=" ")  # noqa: NPY201
        if ints.size == len(lines) * 3 * n_fields:
            ints = ints.reshape(len(lines), 3, n_fields)
            v = ints[:, :, 0]
            vt = ints[:, :, 1] if has_vt else None
            return v, vt
    # Slow path: polygons or mixed formats.
    v_list, vt_list = [], []
    for ln in lines:
        corners = [c.split(b"/") for c in ln.split()]
        vi = [int(c[0]) for c in corners]
        ti = [int(c[1]) if len(c) > 1 and c[1] else 0 for c in corners]
        for k in range(1, len(corners) - 1):
            v_list.append((vi[0], vi[k], vi[k + 1]))
            vt_list.append((ti[0], ti[k], ti[k + 1]))
    v = np.array(v_list, np.int64)
    vt = np.array(vt_list, np.int64) if has_vt else None
    return v, vt


_CLS_OTHER, _CLS_V, _CLS_VT, _CLS_F, _CLS_USEMTL, _CLS_MTLLIB = range(6)


def _run_lines(chunk: bytes) -> list[bytes]:
    """Lines of a run without their keyword (for the slow paths)."""
    return [ln.split(None, 1)[1] if len(ln.split(None, 1)) > 1 else b"" for ln in chunk.split(b"\n") if ln.strip()]


def _scan_obj(data: bytes, max_runs: int = 20000):
    """Fast OBJ scan: classify lines by their first bytes with numpy, then parse each contiguous run of
    v / vt / f lines with a single np.fromstring call. Returns None if the file has too many runs."""
    arr = np.frombuffer(data, np.uint8)
    nl = np.flatnonzero(arr == 10)
    starts = np.concatenate([[0], nl + 1])
    ends = np.concatenate([nl, [len(data)]])
    keep = starts < len(data)
    starts, ends = starts[keep], ends[keep]
    pad = np.concatenate([arr, np.zeros(3, np.uint8)])
    c0, c1, c2 = pad[starts], pad[starts + 1], pad[starts + 2]

    def ws(c):
        return (c == 32) | (c == 9)

    cls = np.full(len(starts), _CLS_OTHER, np.int8)
    cls[(c0 == ord("v")) & ws(c1)] = _CLS_V
    cls[(c0 == ord("v")) & (c1 == ord("t")) & ws(c2)] = _CLS_VT
    cls[(c0 == ord("f")) & ws(c1)] = _CLS_F
    cls[(c0 == ord("u")) & (c1 == ord("s"))] = _CLS_USEMTL
    cls[(c0 == ord("m")) & (c1 == ord("t"))] = _CLS_MTLLIB
    change = np.flatnonzero(np.diff(cls)) + 1
    if len(change) > max_runs:
        return None
    run_s = np.concatenate([[0], change])
    run_e = np.concatenate([change, [len(cls)]])

    vs, vts, face_chunks, chunk_mat = [], [], [], []
    material, mtllib = None, None
    for a, b in zip(run_s.tolist(), run_e.tolist()):
        kind = cls[a]
        if kind == _CLS_OTHER:
            continue
        chunk = data[starts[a] : ends[b - 1]]
        n_lines = b - a
        if kind in (_CLS_USEMTL, _CLS_MTLLIB):
            for ln in chunk.split(b"\n"):
                tok = ln.strip().split(None, 1)
                if len(tok) == 2 and tok[0] == b"usemtl":
                    material = tok[1].decode(errors="replace").strip()
                elif len(tok) == 2 and tok[0] == b"mtllib":
                    mtllib = tok[1].decode(errors="replace").strip()
            continue
        first = data[starts[a] : ends[a]].split()
        if kind in (_CLS_V, _CLS_VT):
            ncols = len(first) - 1
            vals = np.fromstring(chunk.translate(None, b"vt"), sep=" ")  # noqa: NPY201
            if vals.size == n_lines * ncols:
                vals = vals.reshape(n_lines, ncols)
            else:  # ragged rows
                vals = _parse_floats(_run_lines(chunk), 3 if kind == _CLS_V else 2)
            (vs if kind == _CLS_V else vts).append(vals[:, : (3 if kind == _CLS_V else 2)])
            continue
        # faces
        n_corner = len(first) - 1
        corner = first[1]
        has_vt = b"/" in corner and corner.split(b"/")[1] != b""
        n_fields = corner.count(b"/") + 1
        fv = fvt = None
        if n_corner == 3:
            body = chunk.replace(b"//", b"/0/") if b"//" in corner else chunk
            ints = np.fromstring(body.translate(bytes.maketrans(b"/", b" "), b"f"), dtype=np.int64, sep=" ")  # noqa: NPY201
            if ints.size == n_lines * 3 * n_fields:
                ints = ints.reshape(n_lines, 3, n_fields)
                fv = ints[:, :, 0]
                fvt = ints[:, :, 1] if has_vt else None
        if fv is None:
            fv, fvt = _parse_faces(_run_lines(chunk))
        face_chunks.append((fv, fvt))
        chunk_mat.append(material)

    def stack(parts, k):
        return np.concatenate(parts) if parts else np.zeros((0, k), np.float64)

    return stack(vs, 3), stack(vts, 2), face_chunks, chunk_mat, mtllib


def _parse_obj_regex(data: bytes):
    """Slower, order-independent parser for OBJ files with interleaved statements."""
    mtllib = re.search(rb"^mtllib\s+(.+?)\s*$", data, re.M)
    v = _parse_floats(re.findall(rb"^v\s+(.*?)\s*$", data, re.M), 3)
    vt = _parse_floats(re.findall(rb"^vt\s+(.*?)\s*$", data, re.M), 2)
    usemtl = [(m.start(), m.group(1).decode(errors="replace").strip()) for m in re.finditer(rb"^usemtl\s+(.*?)\s*$", data, re.M)]
    bounds = [0] + [p for p, _ in usemtl] + [len(data)]
    names = [None] + [n for _, n in usemtl]
    face_chunks, chunk_mat = [], []
    for i in range(len(bounds) - 1):
        lines = re.findall(rb"^f\s+(.*?)\s*$", data[bounds[i] : bounds[i + 1]], re.M)
        if lines:
            face_chunks.append(_parse_faces(lines))
            chunk_mat.append(names[i])
    return v, vt, face_chunks, chunk_mat, mtllib.group(1).decode(errors="replace") if mtllib else None


def _fix_obj_indices(idx: np.ndarray, n: int) -> np.ndarray:
    """OBJ indices are 1-based; negative indices count from the end."""
    return np.where(idx < 0, idx + n, idx - 1)


def parse_mtl(path: Path) -> dict[str, Path | None]:
    textures: dict[str, Path | None] = {}
    if not path.exists():
        return textures
    current = None
    for raw in path.read_text(errors="replace").splitlines():
        line = raw.strip()
        if line.startswith("newmtl"):
            current = line.split(maxsplit=1)[1].strip()
            textures[current] = None
        elif line.lower().startswith("map_kd") and current is not None:
            # map_Kd may carry options (-s, -o ...); the file name is the last token.
            tex = line.split()[-1]
            textures[current] = (path.parent / tex).resolve()
    return textures


def _cache_path(obj_path: Path) -> Path:
    st = obj_path.stat()
    key = f"{obj_path.resolve()}|{st.st_size}|{st.st_mtime_ns}|v2"
    h = hashlib.sha1(key.encode()).hexdigest()[:16]
    cache_dir = Path(os.environ.get("ANNOTATOR_CACHE", Path.home() / ".cache" / "mltools_annotator"))
    return cache_dir / f"mesh_{h}.npz"


def load_obj(path: str | Path, progress: ProgressFn | None = None, use_cache: bool = True) -> Mesh:
    """Load a (textured) OBJ fast. Faces are grouped by material; (v, vt) pairs are deduplicated."""
    path = Path(path)
    say = progress or (lambda s: None)
    cache = _cache_path(path) if use_cache else None
    mtl_textures: dict[str, Path | None] = {}

    if cache is not None and cache.exists():
        say("Loading cached mesh")
        z = np.load(cache, allow_pickle=False)
        mat_names = [str(s) for s in z["mat_names"]]
        mat_tex = [str(s) for s in z["mat_tex"]]
        ranges = z["mat_ranges"]
        materials = [
            MaterialRange(n, Path(t) if t else None, int(r[0]), int(r[1]))
            for n, t, r in zip(mat_names, mat_tex, ranges)
        ]
        return Mesh(z["positions"], z["uvs"], z["indices"], materials, path)

    say("Reading OBJ")
    data = path.read_bytes()
    say("Parsing OBJ")
    scanned = _scan_obj(data)
    if scanned is None:  # heavily interleaved statements: regex path
        scanned = _parse_obj_regex(data)
    v, vt, face_chunks, chunk_mat, mtllib = scanned
    del data
    if mtllib:
        mtl_textures = parse_mtl(path.parent / mtllib)
    v = v[:, :3].astype(np.float32)
    vt = vt[:, :2].astype(np.float32) if vt.size else np.zeros((0, 2), np.float32)
    if not face_chunks:
        raise ValueError(f"No faces in {path}")

    # Group chunks by material name (a material may appear in several chunks).
    mat_order: list[str | None] = []
    for n in chunk_mat:
        if n not in mat_order:
            mat_order.append(n)
    fv_all, fvt_all, materials = [], [], []
    first = 0
    for name in mat_order:
        parts = [fc for fc, n in zip(face_chunks, chunk_mat) if n == name]
        fv = np.concatenate([p[0] for p in parts])
        has_vt = all(p[1] is not None for p in parts) and len(vt) > 0
        fvt = np.concatenate([p[1] for p in parts]) if has_vt else np.zeros_like(fv)
        fv_all.append(fv)
        fvt_all.append(fvt if has_vt else np.zeros_like(fv))
        tex = mtl_textures.get(name) if (name is not None and has_vt) else None
        materials.append(MaterialRange(name or "default", tex, first, len(fv)))
        first += len(fv)
    fv = _fix_obj_indices(np.concatenate(fv_all), len(v))
    fvt_raw = np.concatenate(fvt_all)
    if len(vt):
        fvt = np.where(fvt_raw == 0, 0, _fix_obj_indices(fvt_raw, len(vt)))
        vt_ext = vt
    else:
        fvt = np.zeros_like(fv)
        vt_ext = np.zeros((1, 2), np.float32)

    say("Building vertex buffer")
    n_vt = max(len(vt_ext), 1)
    key = fv.astype(np.int64).ravel() * n_vt + fvt.astype(np.int64).ravel()
    uniq, inverse = np.unique(key, return_inverse=True)
    positions = v[uniq // n_vt]
    uvs = vt_ext[uniq % n_vt]
    indices = inverse.reshape(-1, 3).astype(np.uint32)
    mesh = Mesh(np.ascontiguousarray(positions), np.ascontiguousarray(uvs), indices, materials, path)

    if cache is not None:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp.npz")
            np.savez(
                tmp,
                positions=mesh.positions,
                uvs=mesh.uvs,
                indices=mesh.indices,
                mat_names=np.array([m.name for m in materials]),
                mat_tex=np.array([str(m.texture_path) if m.texture_path else "" for m in materials]),
                mat_ranges=np.array([[m.first_face, m.n_faces] for m in materials], np.int64),
            )
            tmp.replace(cache)
        except OSError as e:
            print(f"[annotator] could not write mesh cache: {e}")
    return mesh


def load_texture_rgb(path: Path, max_size: int) -> np.ndarray:
    """Read a texture as RGB uint8, downscaled if larger than max_size."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"cannot read texture {path}")
    h, w = img.shape[:2]
    if max(h, w) > max_size:
        s = max_size / max(h, w)
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def find_obj(path: str | Path) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    for cand in [p / "textured.obj", p / "mesh" / "textured.obj"]:
        if cand.exists():
            return cand
    objs = sorted(p.glob("*.obj")) + sorted(p.glob("mesh/*.obj"))
    if objs:
        return objs[0]
    raise FileNotFoundError(f"no .obj mesh in {p}")


# --------------------------------------------------------------------------- COLMAP


@dataclass
class ColmapModel:
    cameras: dict[int, Camera]
    images: dict[int, Image]  # registered images only
    path: Path | None = None

    def by_name(self) -> dict[str, Image]:
        return {im.name: im for im in self.images.values()}


def find_colmap_dir(path: str | Path) -> Path | None:
    """Return the directory holding cameras.bin/txt: path itself, sparse/, 0/, sparse/0/."""
    p = Path(path)
    for cand in [p, p / "sparse", p / "0", p / "sparse" / "0"]:
        if (cand / "cameras.bin").exists() or (cand / "cameras.txt").exists():
            return cand
    return None


def _read_cameras_bin(path: Path) -> dict[int, Camera]:
    cams = {}
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            cam_id, model_id, w, h = struct.unpack("<IiQQ", f.read(24))
            name = MODEL_ID_TO_NAME[model_id]
            k = MODEL_NUM_PARAMS[name]
            params = np.array(struct.unpack(f"<{k}d", f.read(8 * k)))
            cams[cam_id] = Camera(name, int(w), int(h), params, cam_id)
    return cams


def _read_images_bin(path: Path) -> dict[int, Image]:
    imgs = {}
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            image_id = struct.unpack("<I", f.read(4))[0]
            q = np.array(struct.unpack("<4d", f.read(32)))
            t = np.array(struct.unpack("<3d", f.read(24)))
            cam_id = struct.unpack("<I", f.read(4))[0]
            name = bytearray()
            while (c := f.read(1)) != b"\x00":
                name += c
            (n_pts,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * n_pts, 1)
            imgs[image_id] = Image(image_id, name.decode(), cam_id, Image.qvec_to_R(q), t)
    return imgs


def _read_cameras_txt(path: Path) -> dict[int, Camera]:
    cams = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        tok = line.split()
        cam_id, name, w, h = int(tok[0]), tok[1], int(tok[2]), int(tok[3])
        cams[cam_id] = Camera(name, w, h, np.array([float(x) for x in tok[4:]]), cam_id)
    return cams


def _read_images_txt(path: Path) -> dict[int, Image]:
    imgs = {}
    lines = [ln for ln in path.read_text().splitlines() if not ln.startswith("#")]
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        tok = lines[i].split()
        image_id = int(tok[0])
        q = np.array([float(x) for x in tok[1:5]])
        t = np.array([float(x) for x in tok[5:8]])
        cam_id = int(tok[8])
        name = " ".join(tok[9:])
        imgs[image_id] = Image(image_id, name, cam_id, Image.qvec_to_R(q), t)
        i += 2  # skip the points2D line
    return imgs


def _read_with_pycolmap(d: Path) -> ColmapModel:
    import pycolmap

    rec = pycolmap.Reconstruction(str(d))
    cams = {
        cid: Camera(c.model.name, int(c.width), int(c.height), np.asarray(c.params, np.float64), cid)
        for cid, c in rec.cameras.items()
    }
    imgs = {}
    for iid, im in rec.images.items():
        if hasattr(im, "has_pose") and not im.has_pose:
            continue
        pose = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        imgs[iid] = Image(iid, im.name, im.camera_id, np.asarray(pose.rotation.matrix()), np.asarray(pose.translation))
    return ColmapModel(cams, imgs, d)


def read_colmap_model(path: str | Path) -> ColmapModel:
    d = find_colmap_dir(path)
    if d is None:
        raise FileNotFoundError(f"no COLMAP model (cameras.bin/txt) in {path}")
    try:
        if (d / "cameras.bin").exists():
            cams = _read_cameras_bin(d / "cameras.bin")
            imgs = _read_images_bin(d / "images.bin")
        else:
            cams = _read_cameras_txt(d / "cameras.txt")
            imgs = _read_images_txt(d / "images.txt")
        return ColmapModel(cams, imgs, d)
    except (struct.error, KeyError, ValueError, FileNotFoundError, IndexError) as e:
        # Newer COLMAP formats (rigs/frames): let pycolmap handle them.
        try:
            return _read_with_pycolmap(d)
        except Exception:
            raise e from None


# --------------------------------------------------------------------------- project


@dataclass
class SfmData:
    """Original model (sparse/, distorted cameras of the processed images) and undistorted model (dense/)."""

    root: Path
    original: ColmapModel | None
    undistorted: ColmapModel
    undistorted_images_dir: Path | None
    images_dir: Path | None
    pairs: list[tuple[Image, Image]] = field(default_factory=list)  # (original, undistorted) by name

    @property
    def dense_views(self) -> list[tuple[Image, Camera]]:
        return [(im, self.undistorted.cameras[im.camera_id]) for im in sorted(self.undistorted.images.values(), key=lambda i: i.name)]


def load_sfm(root: str | Path, images_dir: str | Path | None = None) -> SfmData:
    """Load a COLMAP project folder: sparse/ (original model) and dense/ (undistorted model + images)."""
    root = Path(root)
    dense_root = root / "dense" if (root / "dense").exists() else None
    if dense_root is None and root.name == "dense":
        dense_root, root = root, root.parent
    undist = None
    if dense_root is not None:
        d = find_colmap_dir(dense_root)
        if d is not None:
            undist = read_colmap_model(d)
    orig_dir = find_colmap_dir(root / "sparse") if (root / "sparse").exists() else find_colmap_dir(root)
    original = read_colmap_model(orig_dir) if orig_dir is not None and orig_dir != (undist.path if undist else None) else None
    if undist is None:
        if original is None:
            raise FileNotFoundError(f"no COLMAP model under {root}")
        print("[annotator] no dense/ model found: using the sparse model as undistorted (pinhole assumed)")
        undist = original
    und_images = dense_root / "images" if dense_root is not None and (dense_root / "images").exists() else None
    if images_dir is None:
        images_dir = root / "images" if (root / "images").exists() else None
    else:
        images_dir = Path(images_dir)
    pairs = []
    if original is not None:
        und_by_name = undist.by_name()
        for im in sorted(original.images.values(), key=lambda i: i.name):
            if im.name in und_by_name:
                pairs.append((im, und_by_name[im.name]))
    return SfmData(root, original, undist, und_images, images_dir, pairs)


def find_image_file(directory: Path | None, name: str) -> Path | None:
    if directory is None:
        return None
    p = directory / name
    if p.exists():
        return p
    stem = Path(name).stem
    for ext in IMAGE_EXTS:
        q = directory / (stem + ext)
        if q.exists():
            return q
    return None


def image_size(path: Path) -> tuple[int, int]:
    """(width, height) without decoding the whole image."""
    from PIL import Image as PILImage

    with PILImage.open(path) as im:
        return im.size
