"""Example submission for Tracks 1 and 2: the mean UPPET pose stretched into each box.

No model, no image reading: it only shows the interface and the output format.
Replace the body of load_model / predict_image with your model.

Track 1 calls load_model(train_set) once per fold ('llvip', 'otp', 'camel', 'tpe');
the model used for a fold may only be trained on that dataset.
Track 2 calls load_model() once (train_set is None).
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PRIOR = json.load(open(os.path.join(HERE, "prior.json")))
_mean: list = PRIOR["all"]


def _print_environment():
    print("[run.py] python", sys.version.split()[0], flush=True)
    for mod in ("torch", "torchvision", "tensorrt", "onnxruntime", "cv2", "numpy"):
        try:
            m = __import__(mod)
            print(f"[run.py] {mod} {getattr(m, '__version__', '?')}", flush=True)
        except Exception as exc:
            print(f"[run.py] {mod} not available ({type(exc).__name__})", flush=True)
    try:
        import torch

        if torch.cuda.is_available():
            print(
                "[run.py] cuda",
                torch.version.cuda,
                torch.cuda.get_device_name(0),
                torch.cuda.get_device_capability(0),
                flush=True,
            )
    except Exception:
        pass
    try:
        print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, flush=True)
    except Exception:
        pass


def load_model(train_set=None):
    global _mean
    if train_set is None:
        _print_environment()
    _mean = PRIOR[train_set or "all"]


def predict_image(sample):
    # sample: image_id, file_name, image_path, width, height, boxes [[x, y, w, h], ...] (+ train_set)
    poses = []
    for x, y, w, h in sample["boxes"]:
        poses.append([[x + u * w, y + v * h, 1.0] for u, v in _mean])
    # one pose per box, same order; a per-pose score is optional:
    return {"keypoints": poses, "scores": [1.0] * len(poses)}


def predict_batch(samples):
    """Optional and preferred: called with up to 32 samples at once, so that you can batch the
    crops of several images on the GPU. Return one result per sample, in order."""
    return [predict_image(s) for s in samples]
