"""Deep Graph Cut (DGC): refine UNet segmentations with a probability-driven 3D graph cut.

Reads the UNet outputs written by scripts/eval.py (results/unet_outputs/) and
writes the DGC segmentations to results/dgc_outputs/dgc_output_i.nii.gz.

Usage:
    python scripts/graphcut.py [--in-dir results/unet_outputs] [--out-dir results/dgc_outputs]
"""
import argparse
import os
import re
import sys
import warnings
from glob import glob
from time import time

import numpy as np
import SimpleITK as sitk
import torch
from monai.metrics import DiceMetric
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dgc import config as C  # noqa: E402
import dgc.imcut.pycut as pycut  # noqa: E402

warnings.filterwarnings("ignore")


def sorted_by_index(pattern):
    """Sort files like pred_10.nii.gz numerically so all lists are paired by index."""
    return sorted(glob(pattern), key=lambda p: int(re.findall(r"_(\d+)\.nii\.gz$", p)[0]))


def min_max_scale(img_path):
    img = sitk.GetArrayFromImage(sitk.ReadImage(img_path))
    min_val = img.min()
    max_val = img.max()
    img = (img - min_val) / (max_val - min_val)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-dir", default=C.UNET_OUTPUT_DIR)
    ap.add_argument("--out-dir", default=C.DGC_OUTPUT_DIR)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    original_images = sorted_by_index(os.path.join(args.in_dir, "img_*.nii.gz"))
    gt_images = sorted_by_index(os.path.join(args.in_dir, "gt_*.nii.gz"))
    pred_images = sorted_by_index(os.path.join(args.in_dir, "pred_*.nii.gz"))
    probability_maps = sorted_by_index(os.path.join(args.in_dir, "probability_map_*.nii.gz"))

    assert len(original_images) == len(gt_images) == len(pred_images) == len(probability_maps), \
        "Inconsistent number of images found"
    print(f"Found {len(gt_images)} ground truths, original images, probability maps "
          f"and Unet predicted segmentation maps")

    dice_metric = DiceMetric(include_background=True, reduction="mean", get_not_nans=False)
    start_time = time()
    for i in tqdm(range(len(original_images))):
        img = min_max_scale(original_images[i])
        seed = sitk.GetArrayFromImage(sitk.ReadImage(pred_images[i]))
        prob_map = sitk.GetArrayFromImage(sitk.ReadImage(probability_maps[i]))
        prob_map = np.where(prob_map > 0.9, 0.9, 0.1)
        gt = sitk.GetArrayFromImage(sitk.ReadImage(gt_images[i]))
        gt = (gt > 0.5).astype(np.float32)  # GT was resized with trilinear interpolation -> binarise
        seed = np.where(seed == 0, 2, seed)
        gc = pycut.ImageGraphCut(img, prob_map)
        gc.set_seeds(seed)
        gc.run()
        segmentation = np.where(gc.segmentation == 0, 1, 0)
        sitk.WriteImage(sitk.GetImageFromArray(segmentation.astype(np.uint8)),
                        os.path.join(args.out_dir, f"dgc_output_{i}.nii.gz"))
        dgc_pred = torch.from_numpy(segmentation).unsqueeze(dim=0).unsqueeze(dim=0)
        ground_truth = torch.from_numpy(gt).unsqueeze(dim=0).unsqueeze(dim=0)
        dice_metric(y_pred=dgc_pred, y=ground_truth)
    end_time = time()
    test_dice = dice_metric.aggregate().item()
    print("Average Dice Score:", test_dice)
    print("Total time taken: {} minutes".format((end_time - start_time) / 60))


if __name__ == "__main__":
    main()
