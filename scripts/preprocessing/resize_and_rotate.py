"""Scale images as setup does (shorter side = resolution) and rotate them to landscape.

Images are read in the sensor's layout (EXIF orientation ignored); any that are
still portrait, i.e. had their pixels rotated without a tag, are turned 90 degrees
clockwise. Writes <output-dir>/<stem>.jpg with the source's EXIF, updated to match.

    uv run scripts/preprocessing/resize_and_rotate.py data_sc/matching/raw 1024 data/reconstruction/resized/short_side_1024
"""
import argparse
from pathlib import Path

import cv2
from PIL import Image

from mltools.common.coco_dataset import short_side_size

EXTENSIONS = {".jpg", ".jpeg", ".png"}
JPEG_QUALITY = 95
ORIENTATION, EXIF_IFD = 0x0112, 0x8769
PIXEL_X, PIXEL_Y = 0xA002, 0xA003
FOCAL_PLANE_RESOLUTION = (0xA20E, 0xA20F)  # pixels per unit on the sensor


def updated_exif(path: Path, size: tuple[int, int], scale: float) -> bytes:
    """The source's EXIF (camera, lens, focal length, ...) for the written image:
    no rotation, its new pixel size, focal-plane resolution scaled with it."""
    with Image.open(path) as source:
        exif = source.getexif()
    exif[ORIENTATION] = 1
    sub = exif.get_ifd(EXIF_IFD)
    if sub:
        sub[PIXEL_X], sub[PIXEL_Y] = size
        for tag in FOCAL_PLANE_RESOLUTION:
            if tag in sub:
                sub[tag] = float(sub[tag]) * scale
    return exif.tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_dir", type=Path)
    ap.add_argument("resolution", type=int, help="shorter side of every output image")
    ap.add_argument("output_dir", type=Path)
    args = ap.parse_args()

    paths = sorted(p for p in args.input_dir.iterdir() if p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise SystemExit(f"no images in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rotated = 0
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None:
            raise SystemExit(f"could not read {path}")
        if image.shape[0] > image.shape[1]:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            rotated += 1
        height, width = image.shape[:2]
        if args.resolution > height:
            raise SystemExit(f"{path}: resolution {args.resolution} is larger than its shorter side {height}")
        size = short_side_size(width, height, args.resolution)
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        out = args.output_dir / f"{path.stem}.jpg"
        Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(
            out, quality=JPEG_QUALITY, exif=updated_exif(path, size, size[0] / width)
        )

    print(f"Wrote {len(paths)} images to {args.output_dir} ({rotated} portrait without EXIF tag, rotated clockwise)")


if __name__ == "__main__":
    main()
