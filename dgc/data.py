import os
from glob import glob

import torch
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    RandFlipd,
    Resized,
    ScaleIntensityd,
    ToTensord,
)

from . import config as C


def get_files(image_dir, mask_dir):
    """Pair images and masks (identical file names in both folders)."""
    images = sorted(glob(os.path.join(image_dir, "*.nii.gz")))
    masks = sorted(glob(os.path.join(mask_dir, "*.nii.gz")))
    assert len(images) == len(masks), f"{len(images)} images vs {len(masks)} masks"
    for i, m in zip(images, masks):
        assert os.path.basename(i) == os.path.basename(m), (i, m)
    return [{"img": i, "seg": m} for i, m in zip(images, masks)]


def case_name(path):
    return os.path.basename(path).replace(".nii.gz", "")


def deterministic_transforms():
    """Transforms whose output can be cached on disk (no randomness)."""
    return [
        LoadImaged(keys=["img", "seg"]),
        EnsureChannelFirstd(keys=["img", "seg"]),
        ScaleIntensityd(keys="img"),
        Resized(keys=["img", "seg"], spatial_size=C.SPATIAL_SIZE, mode="trilinear"),
    ]


def train_transforms(cached=False):
    head = [] if cached else deterministic_transforms()
    return Compose(head + [
        RandFlipd(keys=["img", "seg"]),
        ToTensord(keys=["img", "seg"], dtype=torch.float),
    ])


def val_transforms(cached=False):
    head = [] if cached else deterministic_transforms()
    return Compose(head + [ToTensord(keys=["img", "seg"], dtype=torch.float)])
