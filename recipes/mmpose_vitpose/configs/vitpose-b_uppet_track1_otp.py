# Track 1, fold "otp": learns ONLY from the otp training split (Terms 1.2).
# Validation (checkpoint selection) on the test split of the other three datasets.
_base_ = ["./_base_vitpose-b_uppet.py"]
work_dir = "work_dirs/vitpose-b_uppet_track1_otp"
train_dataloader = dict(dataset=dict(ann_file="annotations/specialization/train_otp.json"))
val_dataloader = dict(dataset=dict(ann_file="annotations/CV/split1/test_split1.json"))
test_dataloader = val_dataloader
val_evaluator = dict(ann_file="data/annotations/CV/split1/test_split1.json")
test_evaluator = val_evaluator
