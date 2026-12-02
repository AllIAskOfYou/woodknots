"""Generate several log-grouped k-fold partitions that differ in which logs share a fold.

See mltools.common.partitions for the model. CP-SAT with several workers is not
deterministic, so the written files (and the solver info in the summary) are the
frozen artifact, not the run.

    python scripts/preprocessing/generate_partitions.py --data-dir data/dataset/c04377f6/raw
    python scripts/preprocessing/generate_partitions.py --data-dir data/dataset/c04377f6/raw --validate-only
"""
import argparse
import json
from pathlib import Path

import ortools

from mltools.common.data import folds_from_partition, load_groups, write_folds
from mltools.common.partitions import (
    cooccurrence,
    fold_sizes,
    format_report,
    load_log_metadata,
    log_names,
    repeated_pairs,
    solve_partitions,
    stratify_strata,
    validate,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = PROJECT_ROOT / "common" / "data_splits"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="raw dataset dir with groups.json and images/")
    ap.add_argument("--out-dir", default=str(SPLITS_DIR))
    ap.add_argument("--prefix", default="split_k5_g14_p", help="partition p is written to <out-dir>/<prefix><p>.json")
    ap.add_argument("--summary", default="split_k5_g14_partitions.json", help="summary file name in --out-dir")
    ap.add_argument("--partitions", type=int, default=5)
    ap.add_argument("--k", type=int, default=5, help="folds per partition")
    ap.add_argument("--metadata", default=None, help="species/bark per log (default: <data-dir>/logs.json)")
    ap.add_argument("--stratify", action="store_true", help="spread every species and bark status evenly over the folds")
    ap.add_argument("--max-range", type=int, default=None, help="hard cap on r[p]")
    ap.add_argument("--time-limit", type=float, default=300.0, help="seconds per solver stage")
    ap.add_argument("--seed", type=int, default=42, help="CP-SAT random_seed")
    ap.add_argument("--workers", type=int, default=8, help="CP-SAT num_workers")
    ap.add_argument("--log-search", action="store_true", help="print CP-SAT search progress")
    ap.add_argument("--overwrite", action="store_true", help="replace existing partition/summary files")
    ap.add_argument("--validate-only", action="store_true", help="skip solving, validate and report the written files")
    return ap.parse_args()


def main():
    args = parse_args()
    groups = load_groups(args.data_dir)
    sizes = [len(cases) for cases in groups]
    images = sorted(path.stem for path in (Path(args.data_dir) / "images").iterdir())
    if sorted(case for cases in groups for case in cases) != images:
        raise SystemExit(f"groups.json does not cover the {len(images)} images exactly once")
    print(f"{len(groups)} groups, {sum(sizes)} images")

    out_dir = Path(args.out_dir).resolve()
    files = [out_dir / f"{args.prefix}{p}.json" for p in range(args.partitions)]
    summary_path = out_dir / args.summary
    metadata_path = Path(args.metadata or Path(args.data_dir) / "logs.json")
    metadata = load_log_metadata(str(metadata_path), groups) if metadata_path.exists() else None

    if not args.validate_only:
        existing = [str(path) for path in files + [summary_path] if path.exists()]
        if existing and not args.overwrite:
            raise SystemExit(f"Already exist (use --overwrite): {existing}")
        strata = None
        if args.stratify:
            if metadata is None:
                raise SystemExit(f"--stratify needs {metadata_path}")
            strata = stratify_strata(metadata)

        partitions, info = solve_partitions(
            sizes, args.k, args.partitions, strata=strata, max_range=args.max_range,
            time_limit=args.time_limit, seed=args.seed, workers=args.workers, log_search=args.log_search,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        for path, partition in zip(files, partitions):
            write_folds(str(path), folds_from_partition(groups, partition))

        ranges = [max(s) - min(s) for s in (fold_sizes(partition, sizes) for partition in partitions)]
        co = cooccurrence(partitions, len(groups))
        names = log_names(len(groups))
        summary = {
            "logs": [{"log": names[l], "first_image": cases[0], "n_images": len(cases)} for l, cases in enumerate(groups)],
            "options": {"k": args.k, "stratify": args.stratify, "max_range": args.max_range},
            "solver": {
                "ortools": ortools.__version__,
                "time_limit_per_stage_s": args.time_limit,
                "random_seed": args.seed,
                "num_workers": args.workers,
            },
            "pair_constraint": info["pair_constraint"],
            "fallback_reason": info["fallback_reason"],
            "stages": info["stages"],
            "max_range": max(ranges),
            "sum_range": sum(ranges),
            "partitions": [
                {
                    "file": path.name,
                    "folds": [[names[l] for l in logs] for logs in partition],
                    "fold_sizes": fold_sizes(partition, sizes),
                    "range": r,
                }
                for path, partition, r in zip(files, partitions, ranges)
            ],
            "repeated_pairs": [[names[i], names[j], c] for i, j, c in repeated_pairs(co)],
            "cooccurrence": co,
        }
        summary_path.write_text(json.dumps(summary, indent=4))
        print(f"Wrote {[path.name for path in files]} and {summary_path.name} to {out_dir}")

    # Everything below reads only the written files
    summary = json.loads(summary_path.read_text())
    partitions, co = validate([str(path) for path in files], groups, args.k)
    names = log_names(len(groups))
    for p, entry in enumerate(summary["partitions"]):
        if [[names[l] for l in logs] for logs in partitions[p]] != entry["folds"]:
            raise SystemExit(f"{summary_path.name}: partition {p} does not match {entry['file']}")
    pairs = repeated_pairs(co)
    if summary["pair_constraint"] == "hard" and pairs:
        raise SystemExit(f"Pairs share a fold more than once: {[(names[i], names[j], c) for i, j, c in pairs]}")
    print("Validation passed.\n")

    print(format_report(partitions, sizes, co, metadata))
    print(f"\nPair constraint: {summary['pair_constraint']} (fallback: {summary['fallback_reason']})")
    for stage in summary["stages"]:
        print(f"  {stage}")


if __name__ == "__main__":
    main()
