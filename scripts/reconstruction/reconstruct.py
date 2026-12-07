#!/usr/bin/env python3
"""3D reconstruction of a log from photos: COLMAP (SfM) + OpenMVS (dense, mesh, texture).

    python reconstruct.py --data_path photos/ --output out/ --resolution 2048

Requires COLMAP >= 4.0 (CUDA, ONNX) and OpenMVS (CUDA) on PATH; see INSTALL.md. Every flag is checked against the installed
tools' --help before it is used. Nothing in <output> is ever deleted.
"""
import argparse
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    sys.exit("Pillow is required: pip install Pillow")

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
JPEG_QUALITY = 95
PP_MAX_OFFSET = 0.05  # max principal-point offset from centre, fraction of width/height
OPENMVS_TOOLS = ["InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh", "RefineMesh", "TextureMesh"]
PRINT_INTERVAL = 3.0  # s between progress lines
# CPUs this process may use (SLURM/cgroup aware); tools default to all cores of the node
NUM_THREADS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()

# EXIF tags
ORIENTATION, MAKE, MODEL = 0x0112, 0x010F, 0x0110
IMAGE_WIDTH, IMAGE_LENGTH = 0x0100, 0x0101
EXIF_IFD, GPS_IFD = 0x8769, 0x8825
FOCAL_LENGTH, FOCAL_35MM = 0x920A, 0xA405
PIXEL_X, PIXEL_Y = 0xA002, 0xA003
FOCAL_PLANE_X, FOCAL_PLANE_Y = 0xA20E, 0xA20F  # pixels per unit on the sensor


class PipelineError(RuntimeError):
    pass


# ---------------------------------------------------------------- tool running

class Progress:
    """Turns tool output lines into short, throttled progress messages."""

    def __init__(self, patterns):
        self.patterns = patterns  # [(regex, line -> message)]
        self.last_msg, self.last_time, self.pending = None, 0.0, None

    def feed(self, line):
        for regex, fmt in self.patterns:
            m = regex.search(line)
            if m:
                msg, force = fmt(m)
                if msg == self.last_msg:
                    return
                now = time.monotonic()
                if force or now - self.last_time >= PRINT_INTERVAL:
                    self._print(msg, now)
                else:
                    self.pending = msg
                return

    def flush(self):
        if self.pending and self.pending != self.last_msg:
            self._print(self.pending, time.monotonic())

    def _print(self, msg, now):
        print(f"      {msg}", flush=True)
        self.last_msg, self.last_time, self.pending = msg, now, None


def count_progress(regex, label, total=None):
    """Progress for lines carrying 'done/total' (or just 'done' with a known total)."""
    def fmt(m):
        done = int(m.group(1))
        tot = int(m.group(2)) if total is None else total
        return f"{label}: {done}/{tot}", done >= tot
    return [(re.compile(regex), fmt)]


def block_progress():
    def fmt(m):
        i, n1, j, n2 = map(int, m.groups())
        done, tot = (i - 1) * n2 + j, n1 * n2
        return f"matching: block {done}/{tot}", done >= tot
    return [(re.compile(r"block \[(\d+)/(\d+),\s*(\d+)/(\d+)\]"), fmt)]


def stage_progress(regex):
    return [(re.compile(regex, re.I), lambda m: (f"stage: {m.group(1).lower()}", True))]


# OpenMVS prints e.g. "Estimated depth-maps 120 (55.81%, 1m2s, ETA 49s)..."
OPENMVS_PROGRESS = [(
    re.compile(r"^\s*(?:\d\d:\d\d:\d\d \[\w+\s*\] )?([A-Za-z][\w\- ]*?) \d+(?:/\d+)? \((\d+(?:\.\d+)?)%"),
    lambda m: (f"{m.group(1)}: {float(m.group(2)):.0f}%", m.group(2).startswith("100")),
)]


class Runner:
    def __init__(self, log_path: Path):
        self.log_path, self.log = log_path, None  # opened on first write
        self._help = {}

    def write_log(self, text):
        if self.log is None:
            self.log = open(self.log_path, "a", encoding="utf-8", errors="replace")
        self.log.write(text)
        self.log.flush()

    # --- flag checking

    def help_text(self, cmd):
        """--help of the tool (or COLMAP subcommand) that `cmd` runs."""
        key = tuple(cmd[:2]) if cmd[0] == "colmap" else (cmd[0],)
        if key not in self._help:
            args = [*key, "-h"] if cmd[0] == "colmap" else [cmd[0], "--help"]
            with tempfile.TemporaryDirectory() as tmp:  # OpenMVS writes a log file into the cwd
                res = subprocess.run(args, cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, errors="replace")
            self._help[key] = res.stdout  # OpenMVS exits non-zero on --help
        return self._help[key]

    def has_flag(self, tool_cmd, flag):
        return re.search(rf"(?<![\w-]){re.escape(flag)}(?![\w-])", self.help_text(tool_cmd)) is not None

    def pick_flag(self, tool_cmd, *flags):
        """First of `flags` the installed tool knows, or None."""
        return next((f for f in flags if self.has_flag(tool_cmd, f)), None)

    def check_flags(self, cmd):
        unknown = [a for a in cmd[1:] if a.startswith("--") and not self.has_flag(cmd, a.split("=")[0])]
        if unknown:
            raise PipelineError(f"{' '.join(cmd[:2])} does not accept {', '.join(unknown)} (see its --help)")

    # --- running

    def run(self, cmd, cwd=None, progress=None):
        cmd = [str(c) for c in cmd]
        self.check_flags(cmd)
        self.write_log(f"\n$ {' '.join(cmd)}\n")
        progress = Progress(progress or [])
        tail, buf = [], ""
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        while True:
            chunk = os.read(proc.stdout.fileno(), 65536)
            if not chunk:
                break
            text = chunk.decode("utf-8", errors="replace")
            self.write_log(text)
            buf += text
            *lines, buf = re.split(r"[\r\n]", buf)
            for line in lines:
                if line.strip():
                    progress.feed(line)
                    tail = (tail + [line])[-40:]
        if buf.strip():
            progress.feed(buf)
            tail.append(buf)
        code = proc.wait()
        progress.flush()
        if code != 0:
            print("      --- last output ---\n      " + "\n      ".join(tail[-25:]))
            name = f"{Path(cmd[0]).name} {cmd[1] if cmd[0] == 'colmap' else ''}".strip()
            if code < 0:
                hint = " (SIGKILL: usually out of memory)" if code == -9 else ""
                raise PipelineError(f"{name} was killed by signal {-code}{hint}")
            raise PipelineError(f"{name} exited with code {code}")


# ---------------------------------------------------------------- preprocessing

def updated_exif(exif, size, scale, rotated):
    """Source EXIF for the written image: upright, new pixel size, sensor resolution scaled."""
    exif[ORIENTATION] = 1
    for tag, value in zip((IMAGE_WIDTH, IMAGE_LENGTH), size):
        if tag in exif:
            exif[tag] = value
    sub = exif.get_ifd(EXIF_IFD)
    if sub:
        sub[PIXEL_X], sub[PIXEL_Y] = size
        fpx, fpy = sub.get(FOCAL_PLANE_X), sub.get(FOCAL_PLANE_Y)
        if rotated:
            fpx, fpy = fpy, fpx
        for tag, value in ((FOCAL_PLANE_X, fpx), (FOCAL_PLANE_Y, fpy)):
            if value is not None:
                sub[tag] = float(value) * scale
    exif.get_ifd(GPS_IFD)  # loaded so tobytes() keeps it
    # empty text tags (e.g. Artist, Copyright) crash OpenImageIO 2.4's IPTC writer in image_undistorter
    for ifd in (exif, sub):
        for tag in [t for t, v in ifd.items() if isinstance(v, str) and not v.strip("\x00 ")]:
            del ifd[tag]
    return exif.tobytes()


def exif_summary(exif):
    sub = exif.get_ifd(EXIF_IFD)
    def val(tag):
        v = sub.get(tag, exif.get(tag))
        return None if v is None else (float(v) if not isinstance(v, str) else v.strip("\x00 "))
    return {"Make": val(MAKE), "Model": val(MODEL), "FocalLength": val(FOCAL_LENGTH),
            "FocalLengthIn35mmFilm": val(FOCAL_35MM)}


def process_image(path: Path, dst: Path, resolution: int):
    """Rotate to landscape, resize, save as JPEG; returns (size, rotated, EXIF summary)."""
    with Image.open(path) as im:
        exif = im.getexif()
        icc = im.info.get("icc_profile")
        image = im.convert("RGB")  # stored pixel layout, orientation tag not applied
    is_portrait = image.height > image.width
    if is_portrait:
        image = image.transpose(Image.Transpose.ROTATE_270)  # 90° clockwise
    w, h = image.size
    short = min(w, h)
    if resolution > short:
        raise PipelineError(f"{path.name}: --resolution {resolution} exceeds its short side {short} (no upscaling)")
    scale = resolution / short
    size = (resolution, round(h * scale)) if w == short else (round(w * scale), resolution)
    if size != image.size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    summary = exif_summary(exif)
    image.save(dst / f"{path.stem}.jpg", "JPEG", quality=JPEG_QUALITY, subsampling=0,
               exif=updated_exif(exif, size, scale, is_portrait), icc_profile=icc)
    return size, is_portrait, summary


def preprocess(src: Path, dst: Path, resolution: int):
    paths = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise PipelineError(f"no images in {src}")
    stems = [p.stem for p in paths]
    dupes = sorted({s for s in stems if stems.count(s) > 1})
    if dupes:
        raise PipelineError(f"images share a name and would overwrite each other: {', '.join(dupes)}")
    dst.mkdir(parents=True)

    results, last = {}, 0.0
    with ProcessPoolExecutor(max_workers=min(NUM_THREADS, len(paths))) as pool:
        futures = {pool.submit(process_image, p, dst, resolution): p for p in paths}
        try:
            for i, fut in enumerate(as_completed(futures), 1):
                results[futures[fut]] = fut.result()
                now = time.monotonic()
                if now - last >= PRINT_INTERVAL or i == len(paths):
                    print(f"      images: {i}/{len(paths)}", flush=True)
                    last = now
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise

    sizes = {r[0] for r in results.values()}
    rotated = sum(r[1] for r in results.values())
    exif_info = results[paths[0]][2]
    if len(sizes) > 1:
        raise PipelineError(f"processed images differ in size {sorted(sizes)}; one shared camera needs equal sizes")
    return {"count": len(paths), "rotated": rotated, "size": sizes.pop(), "exif": exif_info,
            "names": [f"{s}.jpg" for s in stems]}


# ---------------------------------------------------------------- COLMAP models

@dataclass
class ModelStats:
    path: Path
    registered: list
    num_points: int
    mean_error: float
    camera: dict  # model, width, height, params


def num_registered(model: Path) -> int:
    with open(model / "images.bin", "rb") as f:
        return struct.unpack("<Q", f.read(8))[0]


def find_models(root: Path):
    if (root / "cameras.bin").exists():
        return [root]
    return sorted(d for d in root.iterdir() if d.is_dir() and (d / "cameras.bin").exists())


def data_lines(path: Path):
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("#"):
                yield line.rstrip("\n")


def read_model_txt(model: Path) -> ModelStats:
    cams = []
    for line in data_lines(model / "cameras.txt"):
        if line.strip():
            p = line.split()
            cams.append({"model": p[1], "width": int(p[2]), "height": int(p[3]), "params": [float(x) for x in p[4:]]})
    if len(cams) != 1:
        raise PipelineError(f"{model}: expected one shared camera, found {len(cams)}")
    lines = list(data_lines(model / "images.txt"))
    names = [lines[i].split(maxsplit=9)[9] for i in range(0, len(lines) - 1, 2) if lines[i].strip()]
    n_points, n_obs, err_sum = 0, 0, 0.0
    for line in data_lines(model / "points3D.txt"):
        p = line.split()
        if len(p) < 8:
            continue
        track = (len(p) - 8) // 2
        n_points += 1
        n_obs += track
        err_sum += float(p[7]) * track  # per-point mean error → per-observation mean
    return ModelStats(model, names, n_points, err_sum / max(n_obs, 1), cams[0])


CAMERA_SOURCES = {0: "unknown", 1: "user", 2: "default guess, no usable EXIF", 3: "from EXIF",
                  4: "single-view calibration", 5: "view-graph calibration"}  # COLMAP CameraSource


def database_prior(db: Path):
    """Initial focal length COLMAP set before mapping, and where it came from."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(cameras)")}
        if "source" in cols:  # COLMAP >= 4.3: one row per camera and source
            row = con.execute("SELECT params, source FROM cameras ORDER BY source = 3 DESC LIMIT 1").fetchone()
            origin = row and CAMERA_SOURCES.get(row[1], f"source {row[1]}")
        else:  # COLMAP 4.0-4.2
            row = con.execute("SELECT params, prior_focal_length FROM cameras LIMIT 1").fetchone()
            origin = row and ("from EXIF" if row[1] else "default guess, no usable EXIF")
    finally:
        con.close()
    if row is None:
        return None, None
    return struct.unpack(f"<{len(row[0]) // 8}d", row[0])[0], origin


def pp_offset(cam):
    fx, fy, cx, cy = cam["params"][:4]
    return abs(cx - cam["width"] / 2) / cam["width"], abs(cy - cam["height"] / 2) / cam["height"]


def ply_count(path: Path, element: str):
    with open(path, "rb") as f:
        for raw in f:
            line = raw.decode("ascii", errors="replace").strip()
            if line.startswith(f"element {element} "):
                return int(line.split()[2])
            if line == "end_header":
                break
    return None


# ---------------------------------------------------------------- pipeline

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_path", type=Path, required=True, help="folder with the photos")
    ap.add_argument("--output", type=Path, required=True, help="output folder (must be empty or new)")
    ap.add_argument("--resolution", type=int, required=True, help="short side of the processed images in pixels")
    ap.add_argument("--features", choices=["sift", "aliked"], default="sift")
    ap.add_argument("--matcher", choices=["bruteforce", "lightglue"], default="bruteforce")
    ap.add_argument("--mapper", choices=["incremental", "global"], default="incremental")
    ap.add_argument("--dense_level", type=int, default=0, help="OpenMVS --resolution-level for densification")
    ap.add_argument("--views_fuse", type=int, default=3, help="min views confirming a depth point")
    ap.add_argument("--no_refine", action="store_true", help="skip RefineMesh")
    ap.add_argument("--min_point_distance", type=float, default=None,
                    help="ReconstructMesh --min-point-distance: merge points projecting closer than this many "
                         "pixels (thins only over-dense areas; default: OpenMVS's)")
    ap.add_argument("--smooth", type=int, default=2, help="ReconstructMesh smoothing iterations")
    ap.add_argument("--texture_size", type=int, default=8192, help="max texture atlas size")
    ap.add_argument("--no_global_seam_leveling", action="store_true")
    ap.add_argument("--smoothness_ratio", type=float, default=None, help="TextureMesh --cost-smoothness-ratio")
    ap.add_argument("--texture_sharpness", type=float, default=None,
                    help="sharpening applied to the texture atlas (TextureMesh --sharpness-weight; 0 = off, "
                         "default: OpenMVS's, 0.5 in v2.4)")
    return ap.parse_args()


def has_gpu():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
        return out.returncode == 0 and "GPU" in out.stdout
    except (OSError, subprocess.TimeoutExpired):
        return False


def preflight(runner: Runner):
    """Check tools and versions; return detected capabilities."""
    missing = [t for t in ["colmap", *OPENMVS_TOOLS] if shutil.which(t) is None]
    if missing:
        raise PipelineError(f"not on PATH: {', '.join(missing)} (see INSTALL.md)")

    out = subprocess.run(["colmap", "version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout
    m = re.search(r"COLMAP (\d+)\.(\d+)\S*[^\n]*", out)
    if not m:
        raise PipelineError("could not read the COLMAP version")
    colmap_version = m.group(0).strip()
    if int(m.group(1)) < 4:
        raise PipelineError(f"COLMAP >= 4.0 required, found: {colmap_version}")
    if "with CUDA" not in colmap_version:
        raise PipelineError(f"COLMAP must be built with CUDA, found: {colmap_version}")

    help_dense = runner.help_text(["DensifyPointCloud"])
    vm = re.search(r"OpenMVS[^\n]*?v?(\d+\.\d+(?:\.\d+)?)[^\n]*", help_dense)
    openmvs_version = vm.group(0).strip() if vm else "unknown"
    gpu_flags = {t: runner.pick_flag([t], "--gpu-device", "--cuda-device")
                 for t in ["DensifyPointCloud", "RefineMesh", "TextureMesh"]}
    if gpu_flags["DensifyPointCloud"] is None:
        print("  warning: OpenMVS was built without CUDA; dense reconstruction runs on the CPU")

    gpu = has_gpu()
    if not gpu:
        print("  warning: no NVIDIA GPU visible; COLMAP matching/ALIKED run on the CPU")
    return {"colmap": colmap_version, "openmvs": openmvs_version, "gpu": gpu, "gpu_flags": gpu_flags}


class Steps:
    def __init__(self, total):
        self.total, self.index, self.times = total, 0, []

    @contextmanager
    def __call__(self, name):
        self.index += 1
        start = time.monotonic()
        print(f"\n[{self.index}/{self.total}] {name}", flush=True)
        yield
        elapsed = time.monotonic() - start
        self.times.append((name, elapsed))
        print(f"      done in {fmt_time(elapsed)}", flush=True)


def fmt_time(s):
    s = int(round(s))
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def main():
    args = parse_args()
    out = args.output.resolve()
    data = args.data_path.resolve()
    if not data.is_dir():
        sys.exit(f"--data_path {data} is not a folder")
    if out.exists() and any(out.iterdir()):
        sys.exit(f"--output {out} is not empty; this script never overwrites or deletes files")

    images, sparse, dense, mesh = out / "images", out / "sparse", out / "dense", out / "mesh"
    db = out / "database.db"
    runner = Runner(out / "log.txt")
    steps = Steps(10 - args.no_refine)
    t0 = time.monotonic()

    try:
        print("Checking tools")
        caps = preflight(runner)  # before anything is written to <output>
        print(f"  {caps['colmap']}\n  {caps['openmvs']}\n  GPU: {'yes' if caps['gpu'] else 'no'}")
        use_gpu = int(caps["gpu"])
        out.mkdir(parents=True, exist_ok=True)
        runner.write_log(f"# {datetime.now():%Y-%m-%d %H:%M:%S}  {' '.join(sys.argv)}\n")

        with steps("Preprocessing images"):
            prep = preprocess(data, images, args.resolution)
            n = prep["count"]
            print(f"      {n} images, {prep['size'][0]}x{prep['size'][1]}, {prep['rotated']} rotated to landscape")

        with steps("Feature extraction"):
            cmd = ["colmap", "feature_extractor", "--database_path", db, "--image_path", images,
                   "--ImageReader.single_camera", 1, "--ImageReader.camera_model", "OPENCV",
                   "--FeatureExtraction.num_threads", NUM_THREADS]
            if args.features == "sift":
                # DSP-SIFT and affine shapes are CPU-only
                cmd += ["--FeatureExtraction.type", "SIFT", "--FeatureExtraction.use_gpu", 0,
                        "--SiftExtraction.domain_size_pooling", 1, "--SiftExtraction.estimate_affine_shape", 1,
                        "--SiftExtraction.max_num_features", 16384]
            else:
                cmd += ["--FeatureExtraction.type", "ALIKED_N16ROT", "--FeatureExtraction.use_gpu", use_gpu]
            runner.run(cmd, progress=count_progress(r"Processed file \[(\d+)/(\d+)\]", "features"))

        with steps("Feature matching"):
            match_type = f"{args.features}_{args.matcher}".upper()
            runner.run(["colmap", "exhaustive_matcher", "--database_path", db,
                        "--FeatureMatching.type", match_type, "--FeatureMatching.guided_matching", 1,
                        "--FeatureMatching.use_gpu", use_gpu, "--FeatureMatching.num_threads", NUM_THREADS],
                       progress=block_progress())

        with steps("Sparse reconstruction"):
            mapper_out = sparse / "mapper"
            mapper_out.mkdir(parents=True)
            if args.mapper == "incremental":
                runner.run(["colmap", "mapper", "--database_path", db, "--image_path", images,
                            "--output_path", mapper_out, "--Mapper.ba_refine_principal_point", 0,
                            "--Mapper.num_threads", NUM_THREADS],
                           progress=count_progress(r"Registering image #\d+ \(\D*?(\d+)\)", "registered", total=n))
            else:
                runner.run(["colmap", "global_mapper", "--database_path", db, "--image_path", images,
                            "--output_path", mapper_out, "--GlobalMapper.ba_refine_principal_point", 0,
                            "--GlobalMapper.num_threads", NUM_THREADS],
                           progress=stage_progress(r"(rotation averaging|track establishment|global positioning"
                                                   r"|bundle adjustment|retriangulation)"))
            models = find_models(mapper_out)
            if not models:
                raise PipelineError("the mapper produced no model")
            counts = {m: num_registered(m) for m in models}
            best = max(models, key=counts.get)
            if len(models) > 1:
                print("      models: " + ", ".join(f"{m.name}={c}" for m, c in counts.items())
                      + f" images; keeping {best.name}")
            runner.run(["colmap", "model_converter", "--input_path", best, "--output_path", best, "--output_type", "TXT"])
            base = read_model_txt(best)
            print(f"      {len(base.registered)}/{n} images registered, {base.num_points} points, "
                  f"mean reprojection error {base.mean_error:.3f} px")

        with steps("Principal-point refinement"):
            pp_dir = sparse / "pp_refined"
            pp_dir.mkdir()
            runner.run(["colmap", "bundle_adjuster", "--input_path", best, "--output_path", pp_dir,
                        "--BundleAdjustment.refine_principal_point", 1])
            runner.run(["colmap", "model_converter", "--input_path", pp_dir, "--output_path", pp_dir, "--output_type", "TXT"])
            refined = read_model_txt(pp_dir)
            off = pp_offset(refined.camera)
            centred = max(off) <= PP_MAX_OFFSET
            better = refined.mean_error < base.mean_error
            pp_kept = centred and better
            pp_reason = (f"offset from centre {off[0]:.2%} x / {off[1]:.2%} y (limit {PP_MAX_OFFSET:.0%}), "
                         f"error {base.mean_error:.4f} -> {refined.mean_error:.4f} px")
            final = refined if pp_kept else base
            print(f"      {'kept' if pp_kept else 'discarded'}: {pp_reason}")
            for f in sorted(final.path.iterdir()):
                if f.is_file():
                    shutil.copy2(f, sparse / f.name)
            final = read_model_txt(sparse)

        with steps("Undistortion"):
            runner.run(["colmap", "image_undistorter", "--image_path", images, "--input_path", sparse,
                        "--output_path", dense, "--output_type", "COLMAP", "--num_threads", NUM_THREADS],
                       progress=count_progress(r"Undistorting image \[(\d+)/(\d+)\]", "undistorted"))
            runner.run(["colmap", "model_converter", "--input_path", dense / "sparse",
                        "--output_path", dense / "sparse", "--output_type", "TXT"])
            runner.run(["InterfaceCOLMAP", "--max-threads", NUM_THREADS, "--working-folder", dense, "--input-file", f"{dense}/",
                        "--output-file", dense / "scene.mvs"], cwd=dense)

        with steps("Dense reconstruction"):
            cmd = ["DensifyPointCloud", "--max-threads", NUM_THREADS, "--working-folder", dense, "--input-file", dense / "scene.mvs",
                   "--output-file", dense / "scene_dense.mvs",
                   "--resolution-level", args.dense_level, "--max-resolution", max(prep["size"]),
                   "--number-views-fuse", args.views_fuse,
                   # whole scene: no ROI cropping, no synthetic tower points
                   "--estimate-roi", 0, "--crop-to-roi", 0, "--tower-mode", 0]
            if caps["gpu_flags"]["DensifyPointCloud"]:
                cmd.append(f"{caps['gpu_flags']['DensifyPointCloud']}=-1")  # '=': boost rejects '-1' as a token
            runner.run(cmd, cwd=dense, progress=OPENMVS_PROGRESS)
            dense_points = ply_count(dense / "scene_dense.ply", "vertex")
            print(f"      {dense_points} dense points")

        mesh.mkdir()
        # OpenMVS stores/resolves image paths relative to --working-folder, so every step uses dense/
        with steps("Mesh reconstruction"):
            runner.run(["ReconstructMesh", "--max-threads", NUM_THREADS, "--working-folder", dense, "--input-file", dense / "scene_dense.mvs",
                        "--output-file", mesh / "mesh_reconstructed.mvs", "--smooth", args.smooth,
                        "--decimate", 1, "--crop-to-roi", 0]
                        + (["--min-point-distance", args.min_point_distance] if args.min_point_distance is not None else []),
                        cwd=mesh, progress=OPENMVS_PROGRESS)
            untextured = mesh / "mesh_reconstructed.ply"
            print(f"      {ply_count(untextured, 'face')} faces")

        if not args.no_refine:
            with steps("Mesh refinement"):
                cmd = ["RefineMesh", "--max-threads", NUM_THREADS, "--working-folder", dense, "--input-file", dense / "scene_dense.mvs",
                       "--mesh-file", untextured, "--output-file", mesh / "mesh_refined.mvs", "--decimate", 1]
                if runner.has_flag(["RefineMesh"], "--simplify-tolerance"):
                    cmd += ["--simplify-tolerance", 0]  # no post-refinement decimation
                if caps["gpu_flags"]["RefineMesh"]:
                    cmd.append(f"{caps['gpu_flags']['RefineMesh']}=-1")
                runner.run(cmd, cwd=mesh, progress=OPENMVS_PROGRESS)
                untextured = mesh / "mesh_refined.ply"
                print(f"      {ply_count(untextured, 'face')} faces")
        shutil.copy2(untextured, mesh / "mesh.ply")

        with steps("Texturing"):
            cmd = ["TextureMesh", "--max-threads", NUM_THREADS, "--working-folder", dense, "--input-file", dense / "scene_dense.mvs",
                   "--mesh-file", mesh / "mesh.ply", "--output-file", mesh / "textured.mvs",
                   "--export-type", "obj", "--decimate", 1,
                   "--resolution-level", 0, "--max-texture-size", args.texture_size,
                   "--local-seam-leveling", 1, "--global-seam-leveling", int(not args.no_global_seam_leveling)]
            if runner.has_flag(["TextureMesh"], "--export-texture-lossless"):
                cmd += ["--export-texture-lossless", 0]  # JPEG q95, as in releases without the flag
            if args.smoothness_ratio is not None:
                cmd += ["--cost-smoothness-ratio", args.smoothness_ratio]
            if args.texture_sharpness is not None:
                cmd += ["--sharpness-weight", args.texture_sharpness]
            if caps["gpu_flags"]["TextureMesh"]:
                cmd.append(f"{caps['gpu_flags']['TextureMesh']}=-1")
            runner.run(cmd, cwd=mesh, progress=OPENMVS_PROGRESS)
            textures = sorted(p.name for p in mesh.glob("textured*_map_Kd.*"))
            print(f"      {len(textures)} texture(s)")

    except PipelineError as e:
        print(f"\nERROR: {e}" + (f"\nFull output: {out / 'log.txt'}" if runner.log else ""), file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print(f"\nInterrupted. Full output: {out / 'log.txt'}", file=sys.stderr)
        sys.exit(130)

    total = time.monotonic() - t0
    prior, prior_origin = database_prior(db)
    report = build_report(args, caps, prep, final, base, refined, pp_kept, pp_reason, prior, prior_origin,
                          dense_points, ply_count(mesh / "mesh.ply", "face"), textures, steps.times, total)
    (out / "report.txt").write_text(report)
    print("\n" + report)
    print(f"Outputs in {out}  (report.txt, log.txt, mesh/textured.obj)")


def build_report(args, caps, prep, final, base, refined, pp_kept, pp_reason, prior, prior_origin,
                 dense_points, mesh_faces, textures, times, total):
    n = prep["count"]
    missing = sorted(set(prep["names"]) - set(final.registered))
    cam = final.camera
    p = cam["params"]
    w, h = cam["width"], cam["height"]
    exif = prep["exif"] or {}
    f35 = exif.get("FocalLengthIn35mmFilm")
    lines = [
        "3D reconstruction report",
        "=" * 24,
        f"date: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"tools: {caps['colmap']} | {caps['openmvs']} | GPU: {'yes' if caps['gpu'] else 'no'}",
        "",
        "Sparse model",
        f"  registered images: {len(final.registered)}/{n}",
        f"  not registered: {', '.join(missing) if missing else 'none'}",
        f"  mean reprojection error: {final.mean_error:.4f} px",
        f"  3D points: {final.num_points}",
        "",
        f"Intrinsics ({cam['model']}, {w}x{h})",
        f"  fx, fy: {p[0]:.2f}, {p[1]:.2f} px",
        f"  cx, cy: {p[2]:.2f}, {p[3]:.2f} px (centre {w / 2:.1f}, {h / 2:.1f})",
        f"  k1, k2, p1, p2: {', '.join(f'{x:.6g}' for x in p[4:8])}",
        f"  EXIF: {exif.get('Make')} {exif.get('Model')}, FocalLength {exif.get('FocalLength')} mm, "
        f"FocalLengthIn35mmFilm {f35}",
    ]
    if f35:
        lines.append(f"  EXIF 35mm-equivalent focal: ~{f35 / 36 * max(w, h):.2f} px (f35 / 36 mm x long side)")
    if prior is not None:
        lines.append(f"  COLMAP initial focal: {prior:.2f} px ({prior_origin}); final/initial = {p[0] / prior:.4f}")
    lines += [
        "",
        "Principal-point refinement",
        f"  {'kept' if pp_kept else 'not kept'}: {pp_reason}",
        f"  without: cx, cy = {base.camera['params'][2]:.2f}, {base.camera['params'][3]:.2f}; "
        f"with: {refined.camera['params'][2]:.2f}, {refined.camera['params'][3]:.2f}",
        "",
        "Dense and mesh",
        f"  dense points: {dense_points}",
        f"  mesh faces (mesh.ply): {mesh_faces}",
        f"  textures: {', '.join(textures)}",
        "",
        "Time per step",
        *[f"  {name:<28} {fmt_time(t)}" for name, t in times],
        f"  {'total':<28} {fmt_time(total)}",
        "",
        "Settings",
        *[f"  {k}: {v}" for k, v in vars(args).items()],
        f"  images: {prep['size'][0]}x{prep['size'][1]}, JPEG q{JPEG_QUALITY}, {prep['rotated']} rotated to landscape",
        f"  principal-point limit: {PP_MAX_OFFSET:.0%} of width/height",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
