"""Download the ONLY pretrained weights this recipe uses and convert them for mmpose.

    python get_weights.py [--out weights/mae_vit-base_in1k_official_mmpretrain.pth]

Source: the official MAE ViT-B/16 self-supervised ImageNet-1k checkpoint released by FAIR (allow-list item
"MAE self-supervised weights, ImageNet-1k, official release"). The SHA-256 of the download is checked; the keys are
renamed to the mmpretrain VisionTransformer layout that the mmpose ViTPose configs use. No other weights are
downloaded, and the configs load nothing else (no load_from, no COCO / AIC / MPII / pose / detection checkpoints).
"""

from __future__ import annotations

import argparse
import hashlib
import re
import urllib.request
from pathlib import Path
from typing import Any

URL = "https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth"
SHA256 = "aec5f0b68e5f3193a00b07bc65a37440db549c15b36b8bea242606cc40c4bc5d"
DEFAULT_OUT = Path("weights/mae_vit-base_in1k_official_mmpretrain.pth")

# FAIR / timm block names -> mmpretrain VisionTransformer names
_BLOCK_RENAMES = (
    ("norm1.", "ln1."),
    ("norm2.", "ln2."),
    ("mlp.fc1.", "ffn.layers.0.0."),
    ("mlp.fc2.", "ffn.layers.1."),
)
_TOP_RENAMES = {
    "patch_embed.proj.weight": "patch_embed.projection.weight",
    "patch_embed.proj.bias": "patch_embed.projection.bias",
    "norm.weight": "ln1.weight",
    "norm.bias": "ln1.bias",
}


def convert_key(key: str) -> str:
    """One FAIR MAE key -> its mmpretrain name."""
    if key in _TOP_RENAMES:
        return _TOP_RENAMES[key]
    m = re.fullmatch(r"blocks\.(\d+)\.(.+)", key)
    if not m:
        return key  # cls_token, pos_embed
    rest = m.group(2)
    for old, new in _BLOCK_RENAMES:
        if rest.startswith(old):
            rest = new + rest[len(old) :]
            break
    return f"layers.{m.group(1)}.{rest}"


def convert_state_dict(state: dict[str, Any]) -> dict[str, Any]:
    """FAIR MAE encoder state dict -> mmpretrain VisionTransformer state dict.

    The FAIR pos_embed holds a class-token position first (1, 1 + 14 * 14, C); the mmpretrain layout used by
    ViTPose (with_cls_token=False) keeps only the patch positions (1, 14 * 14, C).
    """
    out = {}
    for key, value in state.items():
        if key == "pos_embed":
            value = value[:, 1:]
        out[convert_key(key)] = value
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    import torch

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = p.parse_args()
    raw = a.out.parent / Path(URL).name
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if not raw.is_file():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, raw)
    digest = sha256(raw)
    if digest != SHA256:
        raise SystemExit(f"SHA-256 mismatch for {raw}: {digest} (expected {SHA256}); delete it and retry")
    state = torch.load(raw, map_location="cpu")
    converted = convert_state_dict(state.get("model", state))
    meta = {"source": URL, "sha256": SHA256, "allow_list": "MAE self-supervised, ImageNet-1k, official release"}
    torch.save({"state_dict": converted, "meta": meta}, a.out)
    print(f"{len(converted)} tensors -> {a.out}")


if __name__ == "__main__":
    main()
