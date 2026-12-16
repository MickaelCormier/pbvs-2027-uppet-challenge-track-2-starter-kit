"""UPPET 2027 top-down baseline submission: ViTPose (ONNX) -> TensorRT engine built in load_model.

Zip layout (root):
    run.py
    config.json         {"onnx": "model_fp32.onnx", "precision": "fp16" | "int8", "batch": 64,
                         "calib": "calib_crops.npy", "threads": 8}
    model_fp32.onnx     e.g. from ../../mmpose_vitpose/export_onnx.py: input (N, 3, 256, 192) RGB 0-255 float,
                        output heatmaps (N, 17, 64, 48), UDP codec (flip test optionally inside the graph)
    calib_crops.npy     (int8 only) uint8 (M, 3, 256, 192) crops of UPPET *training* images

Track 1 calls load_model(train_set) once per fold; config.json may then map each fold to its own ONNX file:
    {"onnx": {"llvip": "llvip.onnx", ...}}. Tracks 2/3 call load_model() once.

The environment variable UPPET_PRECISION overrides config.json (organizer time-budget calibration only).
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
INPUT_W, INPUT_H = 192, 256
HEATMAP_W, HEATMAP_H = 48, 64
PADDING = 1.25
NUM_KEYPOINTS = 17

_state: dict[str, Any] = {}


# --- geometry (numpy only, unit-tested) -----------------------------------------------------------------------
def box_center_scale(box: list[float], padding: float = PADDING) -> tuple[np.ndarray, np.ndarray]:
    """COCO xywh box -> center and (w, h) scale with the model's aspect ratio and padding (mmpose convention)."""
    x, y, w, h = (float(v) for v in box)
    center = np.array([x + w * 0.5, y + h * 0.5], np.float32)
    aspect = INPUT_W / INPUT_H
    if w > aspect * h:
        h = w / aspect
    else:
        w = h * aspect
    return center, np.array([w * padding, h * padding], np.float32)


def udp_warp_matrix(center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Affine image -> crop matrix of the UDP codec (no rotation): box edges map to pixel 0 and size - 1."""
    sx = (INPUT_W - 1) / scale[0]
    sy = (INPUT_H - 1) / scale[1]
    return np.array(
        [[sx, 0.0, sx * (0.5 * scale[0] - center[0])], [0.0, sy, sy * (0.5 * scale[1] - center[1])]], np.float32
    )


def decode_heatmaps(hm: np.ndarray, centers: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """(N, K, H, W) heatmaps -> (N, K, 3) image coordinates + max value: argmax, quarter-pixel shift, UDP mapping."""
    n, k, h, w = hm.shape
    flat = hm.reshape(n, k, -1)
    idx = flat.argmax(-1)
    conf = np.take_along_axis(flat, idx[..., None], -1)[..., 0]
    px, py = (idx % w).astype(np.float32), (idx // w).astype(np.float32)
    ix, iy = (idx % w), (idx // w)
    ni, ki = np.meshgrid(np.arange(n), np.arange(k), indexing="ij")
    right = hm[ni, ki, iy, np.minimum(ix + 1, w - 1)]
    left = hm[ni, ki, iy, np.maximum(ix - 1, 0)]
    down = hm[ni, ki, np.minimum(iy + 1, h - 1), ix]
    up = hm[ni, ki, np.maximum(iy - 1, 0), ix]
    px += 0.25 * np.sign(right - left) * ((ix > 0) & (ix < w - 1))
    py += 0.25 * np.sign(down - up) * ((iy > 0) & (iy < h - 1))
    x = px / (w - 1) * scales[:, None, 0] + centers[:, None, 0] - 0.5 * scales[:, None, 0]
    y = py / (h - 1) * scales[:, None, 1] + centers[:, None, 1] - 0.5 * scales[:, None, 1]
    return np.stack([x, y, conf], -1).astype(np.float32)


def read_image(path: str) -> np.ndarray:
    import cv2

    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot read image {path}")
    return image


def crop(image: np.ndarray, box: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """BGR image + box -> (3, H, W) uint8 RGB crop, center, scale."""
    import cv2

    center, scale = box_center_scale(box)
    patch = cv2.warpAffine(image, udp_warp_matrix(center, scale), (INPUT_W, INPUT_H), flags=cv2.INTER_LINEAR)
    return np.ascontiguousarray(patch[:, :, ::-1].transpose(2, 0, 1)), center, scale


# --- TensorRT ----------------------------------------------------------------------------------------------------
def _config() -> dict:
    cfg = json.loads((HERE / "config.json").read_text())
    cfg["precision"] = os.environ.get("UPPET_PRECISION", cfg.get("precision", "fp16"))
    return cfg


def _calibrator(crops: np.ndarray, batch: int):
    import tensorrt as trt
    import torch

    class Calibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self) -> None:
            super().__init__()
            self.i = 0
            self.buf = torch.empty((batch, 3, INPUT_H, INPUT_W), dtype=torch.float32, device="cuda")

        def get_batch_size(self) -> int:
            return batch

        def get_batch(self, names):  # noqa: ANN001
            if self.i + batch > len(crops):
                return None
            self.buf.copy_(torch.from_numpy(crops[self.i : self.i + batch]).float())
            self.i += batch
            return [int(self.buf.data_ptr())]

        def read_calibration_cache(self):
            return None

        def write_calibration_cache(self, cache) -> None:  # noqa: ANN001
            pass

    return Calibrator()


def build_engine(onnx_path: Path, precision: str, batch: int, calib: Path | None):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError(
            "ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    profile = builder.create_optimization_profile()
    shape = (3, INPUT_H, INPUT_W)
    profile.set_shape("input", (1, *shape), (batch, *shape), (batch, *shape))
    config.add_optimization_profile(profile)
    config.set_flag(trt.BuilderFlag.FP16)
    if precision == "int8":
        if calib is None or not calib.is_file():
            raise FileNotFoundError("INT8 needs calibration crops of UPPET training images (config.json 'calib')")
        config.set_flag(trt.BuilderFlag.INT8)
        # TensorRT calibrates with the profile's optimum shape: the calibrator must deliver exactly that batch
        config.int8_calibrator = _calibrator(np.load(calib), batch)
        config.set_calibration_profile(profile)
    t = time.time()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")
    t_build = time.time() - t
    t = time.time()  # what loading an engine built offline costs: deserialisation only
    engine = trt.Runtime(logger).deserialize_cuda_engine(serialized)
    mib = serialized.nbytes / 2**20
    print(f"[run.py] engine build {t_build:.0f}s, deserialise {time.time() - t:.1f}s, {mib:.0f} MiB", flush=True)
    return engine, engine.create_execution_context()


def load_model(train_set: str | None = None) -> None:
    import torch

    cfg = _config()
    onnx = cfg["onnx"][train_set] if isinstance(cfg["onnx"], dict) else cfg["onnx"]
    t = time.time()
    engine, ctx = build_engine(HERE / onnx, cfg["precision"], int(cfg["batch"]), HERE / cfg.get("calib", "-"))
    _state.update(engine=engine, ctx=ctx, batch=int(cfg["batch"]), pool=ThreadPoolExecutor(int(cfg.get("threads", 8))))
    print(f"[run.py] {cfg['precision']} engine from {onnx}: {time.time() - t:.0f}s", flush=True)
    _infer(torch.zeros((_state["batch"], 3, INPUT_H, INPUT_W), dtype=torch.uint8))  # warm-up, synthetic input


def _infer(crops):  # noqa: ANN001
    """uint8 (N, 3, H, W) torch tensor (CPU) -> float32 heatmaps (N, K, h, w) numpy."""
    import torch

    ctx, b = _state["ctx"], _state["batch"]
    out = []
    stream = torch.cuda.current_stream()
    for i in range(0, len(crops), b):
        x = crops[i : i + b].cuda(non_blocking=True).float().contiguous()
        y = torch.empty((len(x), NUM_KEYPOINTS, HEATMAP_H, HEATMAP_W), dtype=torch.float32, device="cuda")
        ctx.set_input_shape("input", tuple(x.shape))
        ctx.set_tensor_address("input", x.data_ptr())
        ctx.set_tensor_address("heatmaps", y.data_ptr())
        ctx.execute_async_v3(stream.cuda_stream)
        out.append(y)
    torch.cuda.synchronize()
    return torch.cat(out).cpu().numpy() if out else np.zeros((0, NUM_KEYPOINTS, HEATMAP_H, HEATMAP_W), np.float32)


def _crops_of(sample: dict) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    image = read_image(sample["image_path"])
    return [crop(image, box) for box in sample["boxes"]]


def predict_batch(samples: list[dict]) -> list[dict]:
    import torch

    per_image = list(_state["pool"].map(_crops_of, samples))
    flat = [c for crops in per_image for c in crops]
    if not flat:
        return [{"keypoints": np.zeros((0, NUM_KEYPOINTS, 3), np.float32)} for _ in samples]
    patches = torch.from_numpy(np.stack([c[0] for c in flat])).pin_memory()
    kps = decode_heatmaps(_infer(patches), np.stack([c[1] for c in flat]), np.stack([c[2] for c in flat]))
    results, i = [], 0
    for crops in per_image:
        k = kps[i : i + len(crops)]
        results.append({"keypoints": k, "scores": k[..., 2].mean(-1) if len(k) else np.zeros(0, np.float32)})
        i += len(crops)
    return results


def predict_image(sample: dict) -> dict:
    return predict_batch([sample])[0]
