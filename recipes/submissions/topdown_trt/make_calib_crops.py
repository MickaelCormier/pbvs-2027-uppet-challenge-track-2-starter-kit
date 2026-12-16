"""INT8 calibration crops for the TensorRT baseline: persons from UPPET *training* annotations only (Terms 3.1).

    python make_calib_crops.py --uppet-root /path/to/uppet/data --ann annotations/specialization/train_uppet_all.json \
        --n 512 --out calib_crops.npy
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import crop, read_image  # noqa: E402


def sample_persons(ann: dict, n: int, seed: int) -> list[tuple[dict, list[float]]]:
    """n persons with keypoints, seeded; returns (image record, box)."""
    images = {im["id"]: im for im in ann["images"]}
    persons = [a for a in ann["annotations"] if a.get("num_keypoints", 0) > 0 and a["bbox"][2] > 1 and a["bbox"][3] > 1]
    random.Random(seed).shuffle(persons)
    return [(images[a["image_id"]], a["bbox"]) for a in persons[:n]]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--uppet-root", type=Path, required=True)
    p.add_argument("--ann", default="annotations/specialization/train_uppet_all.json")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if "train" not in Path(a.ann).name:
        raise SystemExit("calibration data must come from a training split")
    ann = json.loads((a.uppet_root / a.ann).read_text())
    crops = [
        crop(read_image(str(a.uppet_root / im["file_name"])), box)[0] for im, box in sample_persons(ann, a.n, a.seed)
    ]
    np.save(a.out, np.stack(crops))
    print(f"{len(crops)} crops -> {a.out}")


if __name__ == "__main__":
    main()
