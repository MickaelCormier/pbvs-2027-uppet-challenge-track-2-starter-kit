"""mmpose top-down checkpoint -> ONNX for the TensorRT submission template (../submissions/topdown_trt/run.py).

    python export_onnx.py CONFIG CHECKPOINT --out model_fp32.onnx [--no-flip] [--verify 8]

Graph: input "input" (N, 3, 256, 192) RGB float 0-255 -> output "heatmaps" (N, 17, 64, 48), UDP codec. Mean/std
normalisation and, by default, the flip test are inside the graph, exactly as mmpose evaluates the model
(flip_mode="heatmap", shift_heatmap=False). The export is checked against PyTorch with onnxruntime on the CPU, and the
PyTorch wrapper against mmpose's own test-time path.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


class ExportWrapper(nn.Module):
    """RGB pixels 0-255 -> heatmaps, normalisation and optional flip test inside the graph."""

    mean: torch.Tensor
    std: torch.Tensor
    flip_index: torch.Tensor

    def __init__(self, model: Any, mean: list[float], std: list[float], flip_indices: list[int], flip: bool) -> None:
        super().__init__()
        self.model = model
        self.flip = flip
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("flip_index", torch.tensor(flip_indices, dtype=torch.long))

    def heatmaps(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.head.forward(self.model.extract_feat(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        hm = self.heatmaps(x)
        if self.flip:
            hm_f = self.heatmaps(torch.flip(x, dims=[3]))
            hm = (hm + torch.flip(hm_f, dims=[3]).index_select(1, self.flip_index)) * 0.5
        return hm


# ONNX operators TensorRT rejects or that must not be in an inference graph
NOT_FOR_TENSORRT = ("Dropout",)


def attention_for_export(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
    scale: float | None = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Inference-only attention, softmax(q k^T / sqrt(d)) v, for the ONNX export.

    torch 2.0 cannot export the fused scaled_dot_product_attention, and mmpretrain's Python fallback always emits a
    training-mode Dropout node (torch.dropout(..., train=True)), which TensorRT refuses ("TensorRT does not support
    the Dropout op"). The ViTPose backbone in eval mode calls this without a mask, scale or dropout; anything else is
    refused rather than exported wrongly.
    """
    if attn_mask is not None or is_causal or dropout_p or scale is not None:
        raise ValueError("attention_for_export: only plain attention without mask, scale or dropout (eval mode)")
    weights = query @ key.transpose(-2, -1) / query.size(-1) ** 0.5
    return torch.softmax(weights, dim=-1) @ value


def use_exportable_attention(model: Any) -> int:
    """Swap torch's fused scaled_dot_product_attention for attention_for_export in every attention module.
    Returns the number of modules."""
    n = 0
    for m in model.modules():
        if getattr(m, "scaled_dot_product_attention", None) is torch.nn.functional.scaled_dot_product_attention:
            m.scaled_dot_product_attention = attention_for_export
            n += 1
    return n


def check_graph_for_tensorrt(path: Path) -> None:
    """Raise SystemExit if the exported graph holds an operator TensorRT refuses (e.g. Dropout)."""
    import onnx

    ops = sorted({node.op_type for node in onnx.load(str(path), load_external_data=False).graph.node})
    bad = [op for op in ops if op in NOT_FOR_TENSORRT]
    if bad:
        raise SystemExit(f"{path}: operators {bad} in the graph; TensorRT will not build an engine from it")


def build_wrapper(model: Any, flip: bool) -> ExportWrapper:
    pre = model.data_preprocessor
    mean = [float(v) for v in pre.mean.flatten()]
    std = [float(v) for v in pre.std.flatten()]
    return ExportWrapper(model, mean, std, list(model.dataset_meta["flip_indices"]), flip).eval()


@torch.no_grad()
def mmpose_reference(model: Any, x: torch.Tensor, flip: bool) -> torch.Tensor:
    """Heatmaps of mmpose's own test path (TopdownPoseEstimator.predict -> HeatmapHead.predict)."""
    from mmpose.structures import PoseDataSample

    pre = model.data_preprocessor
    inputs = (x - pre.mean.view(1, 3, 1, 1)) / pre.std.view(1, 3, 1, 1)
    feats = model.extract_feat(inputs)
    if flip:
        feats = [feats, model.extract_feat(inputs.flip(-1))]
    w, h = x.shape[3], x.shape[2]
    meta = dict(
        flip_indices=model.dataset_meta["flip_indices"],
        input_size=(w, h),
        input_center=np.array([w / 2, h / 2], np.float32),
        input_scale=np.array([w, h], np.float32),
    )
    samples = [PoseDataSample(metainfo=meta) for _ in range(len(x))]
    test_cfg = dict(flip_test=flip, flip_mode="heatmap", shift_heatmap=False, output_heatmaps=True)
    _, fields = model.head.predict(feats, samples, test_cfg=test_cfg)
    return torch.stack([torch.as_tensor(f.heatmaps) for f in fields])


def main() -> None:
    import onnxruntime as ort
    from mmpose.apis import init_model

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("checkpoint")
    p.add_argument("--out", type=Path, default=Path("model_fp32.onnx"))
    p.add_argument("--no-flip", action="store_true", help="no flip test in the graph (half the compute)")
    p.add_argument("--verify", type=int, default=8, help="random crops for the checks (0 = skip)")
    a = p.parse_args()

    model = init_model(a.config, a.checkpoint, device="cpu")
    flip = not a.no_flip
    torch.manual_seed(0)
    x_check = torch.randint(0, 256, (max(a.verify, 1), 3, 256, 192)).float()
    ref_mmpose = mmpose_reference(model, x_check, flip) if a.verify else None  # original attention kernels
    print(f"attention modules switched to the exportable implementation: {use_exportable_attention(model)}")
    wrapper = build_wrapper(model, flip=flip)
    x = torch.randint(0, 256, (2, 3, 256, 192)).float()
    torch.onnx.export(
        wrapper,
        (x,),
        str(a.out),
        input_names=["input"],
        output_names=["heatmaps"],
        dynamic_axes={"input": {0: "batch"}, "heatmaps": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    check_graph_for_tensorrt(a.out)
    print(f"exported {a.out} (flip test in graph: {flip}; no operators TensorRT refuses)")
    if ref_mmpose is not None:
        with torch.no_grad():
            ref = wrapper(x_check)
        sess = ort.InferenceSession(str(a.out), providers=["CPUExecutionProvider"])
        onnx_out = sess.run(None, {"input": x_check.numpy()})
        d_onnx = float(np.abs(onnx_out[0] - ref.numpy()).max())
        d_mmpose = float((ref_mmpose - ref).abs().max())
        print(f"max |ONNX - PyTorch| = {d_onnx:.2e}, max |wrapper - mmpose test path| = {d_mmpose:.2e}")
        if d_onnx > 1e-3 or d_mmpose > 1e-4:
            raise SystemExit("verification failed")


if __name__ == "__main__":
    main()
