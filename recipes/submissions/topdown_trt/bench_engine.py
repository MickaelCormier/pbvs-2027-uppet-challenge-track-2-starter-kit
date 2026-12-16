"""GPU-only timing of top-down pose engines (organizer time-budget calibration), inside the challenge image.

    python bench_engine.py MODEL.onnx [MODEL.onnx ...] [--precision fp16] [--iters 30]

Per model: build the TensorRT engine like run.py, then time the engine alone with CUDA events on random crops:
throughput at batch 64 (ms per person) and latency at batch 4 (one frame with ~3-4 persons, the UPPET mean).
Prints one JSON line per model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run  # noqa: E402


def time_engine(ctx, batch: int, iters: int) -> float:  # noqa: ANN001
    """Mean GPU milliseconds per call of the engine at a batch size (after warm-up)."""
    import torch

    x = torch.randint(0, 256, (batch, 3, run.INPUT_H, run.INPUT_W), device="cuda").float()
    y = torch.empty((batch, run.NUM_KEYPOINTS, run.HEATMAP_H, run.HEATMAP_W), device="cuda")
    ctx.set_input_shape("input", tuple(x.shape))
    ctx.set_tensor_address("input", x.data_ptr())
    ctx.set_tensor_address("heatmaps", y.data_ptr())
    stream = torch.cuda.current_stream()
    for _ in range(5):
        ctx.execute_async_v3(stream.cuda_stream)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        ctx.execute_async_v3(stream.cuda_stream)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument("--precision", default="fp16")
    p.add_argument("--iters", type=int, default=30)
    a = p.parse_args()
    for model in a.models:
        t = time.time()
        engine, ctx = run.build_engine(model, a.precision, 64, None)
        build = time.time() - t
        ms64 = time_engine(ctx, 64, a.iters)
        ms4 = time_engine(ctx, 4, a.iters)
        res = {
            "model": str(model),
            "precision": a.precision,
            "build_s": round(build, 1),
            "ms_per_person_b64": round(ms64 / 64, 3),
            "ms_per_frame_b4": round(ms4, 2),
        }
        print(json.dumps(res), flush=True)
        del ctx, engine


if __name__ == "__main__":
    main()
