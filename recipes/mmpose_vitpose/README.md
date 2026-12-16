# Recipe: ViTPose-B with mmpose (Tracks 1 and 2)

A complete, rule-compliant path from the UPPET training data to a submission: train a top-down ViTPose-B with
mmpose, export it to ONNX, and submit it with the TensorRT template of this starting kit (`../submissions/topdown_trt/`).

**Only allow-listed weights are used:** the backbone starts from the official MAE ViT-B ImageNet-1k checkpoint
released by FAIR; the heatmap head is trained from scratch on UPPET. Nothing else is downloaded or loaded.

## 1. Install

Tested with Python 3.8, CUDA 11.7:

```bash
conda create -n uppet-mmpose python=3.8 -y && conda activate uppet-mmpose
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117
pip install -U openmim && mim install mmengine==0.10.4 "mmcv==2.1.0" mmpose==1.3.1 mmpretrain==1.2.0
pip install albumentations==1.3.1 scikit-image==0.21.0 opencv-python-headless==4.10.0.84 onnx==1.15.0 onnxruntime==1.19.2
```

Get UPPET v1.1 (https://huggingface.co/datasets/MCormier-KA/uppet_dataset) and link its `data` folder here:

```bash
ln -s /path/to/uppet_dataset/data data
```

## 2. Weights (allow-list only)

```bash
python get_weights.py
```

Downloads `https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth` (MAE, ImageNet-1k, official
release), checks its SHA-256 and converts the keys for mmpose (`weights/mae_vit-base_in1k_official_mmpretrain.pth`).
The conversion is exact: it equals OpenMMLab's `mae_pretrain_vit_base_20230913.pth` bit for bit.

## 3. Train

```bash
# Track 2: one model on the four training splits
python train.py configs/vitpose-b_uppet_track2.py --amp
# Track 1: one model per fold, each learns ONLY from its own dataset
for ds in llvip otp camel tpe; do python train.py configs/vitpose-b_uppet_track1_$ds.py --amp; done
```

50 epochs, batch 32, AdamW 5e-4 with layer-wise decay, UDP heatmaps 256x192, flip, half-body, box jitter,
photometric distortion, blur and coarse dropout. `train.py` refuses to start if the config would load any other
weights (`load_from`, another `init_cfg`). The best checkpoint is selected on the public UPPET test split (Track 2) or
on the test split of the three other datasets (Track 1); selection on any UPPET split is allowed (Terms 1.4). The
mmpose COCO metric used for selection is only a guide: the challenge score (maxDets 100, AP per dataset) comes from
the scoring program of this starting kit.

## 4. Export and submit

```bash
python export_onnx.py configs/vitpose-b_uppet_track2.py work_dirs/vitpose-b_uppet_track2/best_coco_AP_epoch_*.pth \
    --out model_fp32.onnx            # add --no-flip to halve the compute
```

The ONNX graph takes RGB crops (N, 3, 256, 192) with values 0-255 and returns heatmaps (N, 17, 64, 48); it is checked
against PyTorch and against mmpose's own test path. Copy it next to `../submissions/topdown_trt/run.py`, write `config.json`
(see the header of `run.py`; Track 1: one ONNX file per fold, `"onnx": {"llvip": "llvip.onnx", ...}`), zip and test
locally with the full pipeline (starting kit README) before uploading.

**Reference:** on the A10 used for the evaluation, the organizers' ViT-B baseline (other training code, DINOv2
initialisation) scored 0.872 on the development set with flip test in FP16, with about 19 s of prediction for the
2,476 development images. Check the time budget of your track on the Evaluation page: speed matters.

## Never use (forbidden by the Terms, Sec. 2)

- ViTPose / ViTPose+ checkpoints of any kind (COCO, AIC, MPII, CrowdPose, ...), including the Hugging Face
  `usyd-community/vitpose-*` models and any `load_from=...coco...` of mmpose configs.
- RTMPose / CSPNeXt initialisations such as `cspnext-*_udp-aic-coco*` (pose-trained) and all detection checkpoints.
- `mae_pretrain_vit_small_*.pth` from OpenMMLab: there is no official MAE ViT-S release, so it is not on the
  allow-list.
- CLIP / LAION, Instagram, JFT or EVA weights, even when fine-tuned on ImageNet afterwards.
