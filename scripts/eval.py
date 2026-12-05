"""Evaluate the trained 3D UNet on the test split and export UNet outputs.

Writes, for every test case i (in sorted case order), to results/unet_outputs/:
    img_i.nii.gz, gt_i.nii.gz, pred_i.nii.gz, probability_map_i.nii.gz
plus index.csv mapping i -> case name / tumour grade. These files are the input
of scripts/graphcut.py.

Usage:
    python scripts/eval.py [--model checkpoints/best_model.pth]
"""
import argparse
import csv
import logging
import os
import sys
from time import time

import SimpleITK as sitk
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import monai
from monai.data import list_data_collate
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete, Compose

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dgc import config as C  # noqa: E402
from dgc.data import case_name, get_files, val_transforms  # noqa: E402
from dgc.model import build_unet  # noqa: E402


def load_grades():
    grades = {}
    path = os.path.join(C.SPLIT_DIR, "test.txt")
    if os.path.exists(path):
        with open(path) as f:
            for row in csv.DictReader(f):
                grades[row["case"]] = row["grade"]
    return grades


def save_predictions_as_imgs(loader, files, model, folder, device):
    """Export image / GT / binary prediction / probability map for every test volume."""
    os.makedirs(folder, exist_ok=True)
    grades = load_grades()
    model.eval()
    counter = 0
    rows = []
    for data in tqdm(loader, total=len(loader)):
        x = data["img"].to(device=device)
        y = data["seg"]
        with torch.no_grad():
            prob_map = torch.sigmoid(model(x))
            preds = (prob_map > 0.5).float()
        predictions = preds.cpu().numpy()
        images = x.cpu().numpy()
        probability_maps = prob_map.cpu().numpy()
        for i in range(x.shape[0]):
            sitk.WriteImage(sitk.GetImageFromArray(predictions[i].squeeze()), f"{folder}/pred_{counter}.nii.gz")
            sitk.WriteImage(sitk.GetImageFromArray(y[i].numpy().squeeze()), f"{folder}/gt_{counter}.nii.gz")
            sitk.WriteImage(sitk.GetImageFromArray(images[i].squeeze()), f"{folder}/img_{counter}.nii.gz")
            sitk.WriteImage(sitk.GetImageFromArray(probability_maps[i].squeeze()),
                            f"{folder}/probability_map_{counter}.nii.gz")
            case = case_name(files[counter]["img"])
            rows.append({"index": counter, "case": case, "grade": grades.get(case, "")})
            counter += 1
    with open(os.path.join(folder, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["index", "case", "grade"])
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=C.BEST_MODEL_PATH)
    ap.add_argument("--out-dir", default=C.UNET_OUTPUT_DIR)
    ap.add_argument("--batch-size", type=int, default=C.BATCH_SIZE)
    args = ap.parse_args()
    logging.basicConfig(stream=sys.stdout, level=logging.INFO)

    val_files = get_files(C.TEST_IMAGE_DIR, C.TEST_MASK_DIR)
    print(f"Found {len(val_files)} test images and labels")
    val_ds = monai.data.Dataset(data=val_files, transform=val_transforms())
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=C.NUM_WORKERS,
                            collate_fn=list_data_collate)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_unet()
    model.load_state_dict(torch.load(args.model, map_location=device))
    model.to(device)
    loss_function = monai.losses.DiceLoss(sigmoid=True)
    dice_metric = DiceMetric(include_background=True, reduction="mean", get_not_nans=False)
    post_trans = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])

    start_time = time()
    epoch_val_loss, step = 0.0, 0
    model.eval()
    with torch.no_grad():
        for val_data in tqdm(val_loader):
            step += 1
            val_images = val_data["img"].to(device)
            val_labels = val_data["seg"].to(device)
            val_outputs = model(val_images)
            val_preds = post_trans(val_outputs)
            epoch_val_loss += loss_function(val_outputs, val_labels).item()
            dice_metric(y_pred=val_preds, y=(val_labels > 0.5).float())
    val_dice = dice_metric.aggregate().item()
    dice_metric.reset()
    epoch_val_loss /= step
    print("Test Loss: {:.4f}\tDice Score: {:.4f}".format(epoch_val_loss, val_dice))
    print("Writing output images to", args.out_dir)
    save_predictions_as_imgs(val_loader, val_files, model, args.out_dir, device)
    print(f"Evaluation completed in {(time() - start_time) / 60:.1f} minutes, Dice Score: {val_dice:.4f}")


if __name__ == "__main__":
    main()
