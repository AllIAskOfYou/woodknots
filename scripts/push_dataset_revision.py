"""Upload a file to the WoodKnots dataset repo on the Hub and tag the commit.

The dataset config pins hf_revision, and that pin is hashed into every derived
directory name, so a tagged revision is how a dataset change propagates: bump
the tag in common/conf/dataset/woodknots.yaml and setup rebuilds everything
under a new hash instead of silently mixing versions.

Guards before uploading: the file must be valid COCO JSON, must not contain the
annotation ids named with --absent, and its annotation count must match
--expect-annotations. A groups.json is instead checked to hold --expect-groups
groups that cover every image of the annotations.json next to it exactly once;
a --logs file must match those groups.
Nothing is sent if any of those fail, or if the tag already exists.

    uv run scripts/push_dataset_revision.py --dry-run
    uv run scripts/push_dataset_revision.py \\
        --file data/dataset/c04377f6/raw/annotations.json \\
        --tag v1.1 --message "Remove 5 knot annotations lying off the primary log"
    uv run scripts/push_dataset_revision.py --dry-run \\
        --file data/dataset/c04377f6/raw/groups.json --expect-groups 14 \\
        --logs data/dataset/c04377f6/raw/logs.json \\
        --tag v1.2 --message "Merge groups 0 and 1 (same tree)"
"""
import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import CommitOperationAdd, HfApi

DEFAULT_FILE = "data/dataset/c04377f6/raw/annotations.json"
DEFAULT_REPO = "Elercast/WoodKnots-600"


def check_annotations(path: Path, absent: list[int], expect: int) -> bool:
    data = json.loads(path.read_text())
    count = len(data["annotations"])
    present = sorted({a["id"] for a in data["annotations"]} & set(absent))
    print(f"{path}: {count} annotations, {len(data['images'])} images")
    if present:
        print(f"REFUSING: ids that should be absent are still present: {present}")
        return False
    if count != expect:
        print(f"REFUSING: expected {expect} annotations, found {count}")
        return False
    print(f"checks passed (none of {absent} present)")
    return True


def check_groups(path: Path, expect: int, logs_path: Path = None) -> bool:
    groups = json.loads(path.read_text())
    images = json.loads((path.parent / "annotations.json").read_text())["images"]
    cases = [case for group in groups for case in group]
    print(f"{path}: {len(groups)} groups, {len(cases)} images")
    if len(groups) != expect:
        print(f"REFUSING: expected {expect} groups, found {len(groups)}")
        return False
    if sorted(cases) != sorted(Path(image["file_name"]).stem for image in images):
        print("REFUSING: the groups do not cover every annotated image exactly once")
        return False
    if logs_path is not None:
        logs = json.loads(logs_path.read_text())["logs"]
        if [(log["first_image"], log["n_images"]) for log in logs] != [(group[0], len(group)) for group in groups]:
            print(f"REFUSING: {logs_path} does not match the groups")
            return False
    print("checks passed (every image in exactly one group)")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=DEFAULT_FILE)
    ap.add_argument("--path-in-repo", default=None, help="default: the file's name")
    ap.add_argument("--repo-id", default=DEFAULT_REPO)
    ap.add_argument("--tag", default="v1.1")
    ap.add_argument("--message", default="Remove 5 knot annotations lying off the primary log")
    ap.add_argument("--absent", type=int, nargs="*", default=[37, 623, 825, 1126, 1127],
                    help="annotation ids that must NOT be in the file")
    ap.add_argument("--expect-annotations", type=int, default=1771)
    ap.add_argument("--expect-groups", type=int, default=14, help="used when --file is a groups.json")
    ap.add_argument("--logs", default=None, help="species/bark per group, uploaded as logs.json with a groups.json")
    ap.add_argument("--readme", default=None, help="dataset card to upload as README.md in the same commit")
    ap.add_argument("--dry-run", action="store_true", help="run the checks, send nothing")
    args = ap.parse_args()

    path = Path(args.file)
    if args.logs and path.name != "groups.json":
        ap.error("--logs goes with a groups.json --file")
    if path.name == "groups.json":
        ok = check_groups(path, args.expect_groups, Path(args.logs) if args.logs else None)
    else:
        ok = check_annotations(path, args.absent, args.expect_annotations)
    if not ok:
        return 1

    load_dotenv()
    token = os.getenv("HF_TOKEN")
    if not token:
        print("REFUSING: HF_TOKEN is not set")
        return 1

    api = HfApi(token=token)
    tags = {ref.name for ref in api.list_repo_refs(args.repo_id, repo_type="dataset").tags}
    if args.tag in tags:
        print(f"REFUSING: tag {args.tag} already exists")
        return 1

    uploads = {args.path_in_repo or path.name: path}
    if args.logs:
        uploads["logs.json"] = Path(args.logs)
    if args.readme:
        uploads["README.md"] = Path(args.readme)
    if args.dry_run:
        for path_in_repo, source in uploads.items():
            print(f"dry run: would upload {source} -> {args.repo_id}:{path_in_repo}")
        print(f"dry run: would then tag {args.tag}")
        return 0

    info = api.create_commit(
        repo_id=args.repo_id,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(path_in_repo=path_in_repo, path_or_fileobj=str(source))
            for path_in_repo, source in uploads.items()
        ],
        commit_message=args.message,
    )
    print(f"uploaded: {info.commit_url}")

    api.create_tag(args.repo_id, tag=args.tag, revision=info.oid, repo_type="dataset", tag_message=args.message)
    print(f"tagged {args.tag}")
    print(f"\nNow set hf_revision: \"{args.tag}\" in common/conf/dataset/woodknots.yaml and re-run setup.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
