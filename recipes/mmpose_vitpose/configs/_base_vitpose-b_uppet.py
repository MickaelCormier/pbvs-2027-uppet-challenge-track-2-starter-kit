# ViTPose-B (top-down heatmap, UDP, 256x192) on UPPET v1.1 -- shared settings of the Track 1 / Track 2 configs.
#
# Allow-list only: the backbone starts from the OFFICIAL MAE ViT-B ImageNet-1k weights (FAIR release), converted
# to the mmpretrain key layout by get_weights.py. No load_from, no COCO / AIC / MPII / pose / detection weights.
# Run from this directory, with the UPPET "data" folder linked here:  ln -s /path/to/uppet_dataset/data data

_base_ = ["mmpose::_base_/default_runtime.py"]

# runtime
train_cfg = dict(max_epochs=50, val_interval=5)
randomness = dict(seed=0)

# optimizer: layer-wise lr decay as in the mmpose ViTPose-B recipe
custom_imports = dict(
    imports=["mmpose.engine.optim_wrappers.layer_decay_optim_wrapper"],
    allow_failed_imports=False,
)
optim_wrapper = dict(
    optimizer=dict(type="AdamW", lr=5e-4, betas=(0.9, 0.999), weight_decay=0.1),
    paramwise_cfg=dict(
        num_layers=12,
        layer_decay_rate=0.75,
        custom_keys={
            "bias": dict(decay_multi=0.0),
            "pos_embed": dict(decay_mult=0.0),
            "relative_position_bias_table": dict(decay_mult=0.0),
            "norm": dict(decay_mult=0.0),
        },
    ),
    constructor="LayerDecayOptimWrapperConstructor",
    clip_grad=dict(max_norm=1.0, norm_type=2),
)

# learning policy
param_scheduler = [
    dict(type="LinearLR", begin=0, end=500, start_factor=0.001, by_epoch=False),  # warm-up
    dict(type="MultiStepLR", begin=0, end=50, milestones=[40, 45], gamma=0.1, by_epoch=True),
]

# hooks: keep the best checkpoint on the validation split (selection may use any UPPET split, Terms 1.4)
default_hooks = dict(checkpoint=dict(save_best="coco/AP", rule="greater", interval=5, max_keep_ckpts=2))

# codec: must match the TensorRT submission (input 192x256, heatmaps 48x64, UDP)
codec = dict(type="UDPHeatmap", input_size=(192, 256), heatmap_size=(48, 64), sigma=2)

# the converted official MAE ViT-B weights (python get_weights.py)
backbone_weights = "weights/mae_vit-base_in1k_official_mmpretrain.pth"

model = dict(
    type="TopdownPoseEstimator",
    data_preprocessor=dict(
        type="PoseDataPreprocessor",
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
    ),
    backbone=dict(
        type="mmpretrain.VisionTransformer",
        arch="base",
        img_size=(256, 192),
        patch_size=16,
        qkv_bias=True,
        drop_path_rate=0.3,
        with_cls_token=False,
        out_type="featmap",
        patch_cfg=dict(padding=2),
        init_cfg=dict(type="Pretrained", checkpoint=backbone_weights),
    ),
    head=dict(
        type="HeatmapHead",
        in_channels=768,
        out_channels=17,
        deconv_out_channels=(256, 256),
        deconv_kernel_sizes=(4, 4),
        loss=dict(type="KeypointMSELoss", use_target_weight=True),
        decoder=codec,
    ),
    test_cfg=dict(flip_test=True, flip_mode="heatmap", shift_heatmap=False),
)

# data: UPPET v1.1 (COCO format, PoseTrack18 keypoints). Persons without keypoints are skipped by mmpose.
dataset_type = "CocoDataset"
data_mode = "topdown"
data_root = "data/"
metainfo = dict(from_file="{{fileDirname}}/uppet_metainfo.py")

train_pipeline = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale"),
    dict(type="RandomFlip", direction="horizontal"),
    dict(type="RandomHalfBody"),
    dict(type="RandomBBoxTransform"),
    dict(type="TopdownAffine", input_size=codec["input_size"], use_udp=True),
    dict(type="PhotometricDistortion"),
    dict(
        type="Albumentation",
        transforms=[
            dict(type="Blur", p=0.1),
            dict(type="MedianBlur", p=0.1),
            dict(
                type="CoarseDropout",
                max_holes=1,
                max_height=0.4,
                max_width=0.4,
                min_holes=1,
                min_height=0.2,
                min_width=0.2,
                p=0.5,
            ),
        ],
    ),
    dict(type="GenerateTarget", encoder=codec),
    dict(type="PackPoseInputs"),
]
val_pipeline = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale"),
    dict(type="TopdownAffine", input_size=codec["input_size"], use_udp=True),
    dict(type="PackPoseInputs"),
]

train_dataloader = dict(
    batch_size=32,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_mode=data_mode,
        metainfo=metainfo,
        ann_file="annotations/specialization/train_uppet_all.json",
        data_prefix=dict(img=""),
        pipeline=train_pipeline,
    ),
)
val_dataloader = dict(
    batch_size=64,
    num_workers=8,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type="DefaultSampler", shuffle=False, round_up=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_mode=data_mode,
        metainfo=metainfo,
        ann_file="annotations/specialization/test_uppet_all.json",
        data_prefix=dict(img=""),
        test_mode=True,
        pipeline=val_pipeline,
    ),
)
test_dataloader = val_dataloader

# mmpose's COCO metric (maxDets 20, OKS-NMS) is only a guide for checkpoint selection; the challenge score
# (maxDets 100, AP per dataset) comes from the starting kit's scoring program.
val_evaluator = dict(type="CocoMetric", ann_file=data_root + "annotations/specialization/test_uppet_all.json")
test_evaluator = val_evaluator
