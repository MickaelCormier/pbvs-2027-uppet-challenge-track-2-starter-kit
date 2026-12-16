"""Train a recipe config with mmengine (like mmpose tools/train.py), with an allow-list guard.

    python train.py configs/vitpose-b_uppet_track2.py [--amp] [--work-dir DIR] [--cfg-options key=value ...]

Refuses to start if the config would load any other weights than the converted official MAE file
(no load_from / resume of foreign checkpoints, Terms Sec. 2).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

ALLOWED_BACKBONE = "weights/mae_vit-base_in1k_official_mmpretrain.pth"


def check_allowed(cfg: Any) -> None:
    """Raise SystemExit if the config initialises from anything but the official MAE ViT-B file."""
    if cfg.get("load_from"):
        raise SystemExit(f"load_from={cfg.load_from!r}: only the allow-listed backbone weights may be loaded")
    if cfg.get("resume"):
        raise SystemExit("resume: restart from your own work_dir with --cfg-options load_from=None resume=True only")
    init = cfg.model.backbone.get("init_cfg") or {}
    if init.get("checkpoint") != ALLOWED_BACKBONE:
        raise SystemExit(f"backbone init_cfg must be {ALLOWED_BACKBONE!r}, got {init.get('checkpoint')!r}")
    if not Path(ALLOWED_BACKBONE).is_file():
        raise SystemExit(f"{ALLOWED_BACKBONE} missing: run  python get_weights.py")
    if cfg.model.get("head", {}).get("init_cfg"):
        raise SystemExit("the head must start from scratch (no head init_cfg)")


def main() -> None:
    from mmengine.config import Config, DictAction
    from mmengine.runner import Runner

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--work-dir")
    p.add_argument("--amp", action="store_true", help="automatic mixed precision")
    p.add_argument("--cfg-options", nargs="+", action=DictAction)
    a = p.parse_args()
    cfg = Config.fromfile(a.config)
    if a.cfg_options:
        cfg.merge_from_dict(a.cfg_options)
    if a.work_dir:
        cfg.work_dir = a.work_dir
    if a.amp:
        cfg.optim_wrapper.type = "AmpOptimWrapper"
        cfg.optim_wrapper.loss_scale = "dynamic"
    check_allowed(cfg)
    Runner.from_cfg(cfg).train()


if __name__ == "__main__":
    main()
