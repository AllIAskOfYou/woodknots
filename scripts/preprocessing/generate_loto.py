"""Generate leave-one-tree-out folds with inner validation trees (see mltools.common.loto).

    python scripts/preprocessing/generate_loto.py --data-dir data/dataset/c04377f6/raw
    python scripts/preprocessing/generate_loto.py --data-dir data/dataset/c04377f6/raw --validate-only
"""
import argparse
import hashlib
import subprocess
from pathlib import Path

import ortools

from mltools.common import loto
from mltools.common.data import count_knots, load_groups, load_log_metadata, log_names, write_folds

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = PROJECT_ROOT / "common" / "data_splits"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="raw dataset dir with groups.json, annotations.json and images/")
    ap.add_argument("--output", default=None, help="default: common/data_splits/split_loto_g<trees>.json")
    ap.add_argument("--metadata", default=None, help="species/bark per tree (default: <data-dir>/logs.json)")
    ap.add_argument("--val-min-trees", type=int, default=2)
    ap.add_argument("--val-max-trees", type=int, default=4)
    ap.add_argument("--val-target", type=float, default=0.20, help="validation share of the training pool's images")
    ap.add_argument("--val-tol", type=float, default=0.05)
    ap.add_argument("--val-min-knot-share", type=float, default=0.10)
    ap.add_argument("--val-stratify", action="store_true", help="no validation set of a single species")
    ap.add_argument("--time-limit", type=float, default=300.0, help="seconds per solve")
    ap.add_argument("--seed", type=int, default=42, help="CP-SAT random_seed")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    ap.add_argument("--validate-only", action="store_true", help="skip solving, validate and report the written file")
    return ap.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state() -> dict:
    """Commit and whether tracked or new files differ from it; None where git is unavailable."""
    def git(*cmd):
        try:
            return subprocess.run(
                ["git", "-c", f"safe.directory={PROJECT_ROOT}", *cmd],
                cwd=PROJECT_ROOT, capture_output=True, text=True, check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def main():
    args = parse_args()
    data_dir = Path(args.data_dir)
    groups = load_groups(args.data_dir)
    images = sorted(path.stem for path in (data_dir / "images").iterdir())
    if sorted(case for cases in groups for case in cases) != images:
        raise SystemExit(f"groups.json does not cover the {len(images)} images exactly once")
    sizes = [len(cases) for cases in groups]
    knots = count_knots(args.data_dir, groups)
    names = log_names(len(groups))

    metadata_path = Path(args.metadata or data_dir / "logs.json")
    trees = load_log_metadata(str(metadata_path), groups) if metadata_path.exists() else None
    species = [t["species"] for t in trees] if trees else None
    if args.val_stratify and not (species and all(species)):
        raise SystemExit(f"--val-stratify needs a species for every tree in {metadata_path}")

    print(f"{len(groups)} trees, {sum(sizes)} images, {sum(knots)} knots")
    for t, name in enumerate(names):
        info = f"{trees[t]['species']}, {trees[t]['bark']}" if trees else "?"
        print(f"  {name}  {sizes[t]:>3} images  {knots[t]:>3} knots  {info}")

    out = Path(args.output) if args.output else SPLITS_DIR / f"split_loto_g{len(groups)}.json"
    params = {name: getattr(args, name) for name in loto.PARAMS}
    if not args.validate_only:
        if out.exists() and not args.overwrite:
            raise SystemExit(f"{out} already exists (use --overwrite)")
        try:
            chosen, solver = loto.choose_validation(
                sizes, knots, species, params, time_limit=args.time_limit, seed=args.seed
            )
        except RuntimeError as error:
            raise SystemExit(str(error))
        metadata = {
            "params": params,
            "solver": {
                "ortools": ortools.__version__, "num_workers": 1, "random_seed": args.seed,
                "time_limit_per_solve_s": args.time_limit, **solver,
            },
            "git": git_state(),
            "sha256": {
                "generate_loto.py": sha256(Path(__file__)),
                "loto.py": sha256(Path(loto.__file__)),
                "groups.json": sha256(data_dir / "groups.json"),
                "annotations.json": sha256(data_dir / "annotations.json"),
            },
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        write_folds(str(out), loto.build_scheme(groups, knots, chosen, metadata))
        print(f"\nWrote {out}")

    # Everything below reads only the written file
    scheme = loto.validate(str(out), groups, knots, species, None if args.validate_only else params)
    print("Validation passed.\n")
    print(loto.format_report(scheme, species))
    print("\nSolver:")
    for stage in scheme["metadata"]["solver"]["stages"]:
        print(f"  {stage}")
    if any(s["status"] != "OPTIMAL" for s in scheme["metadata"]["solver"]["stages"]):
        print("WARNING: not every stage is OPTIMAL; raise --time-limit.")


if __name__ == "__main__":
    main()
