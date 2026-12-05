"""Compute per-case and summary metrics for the UNet and DGC segmentations.

Inputs : results/unet_outputs/{gt,pred}_i.nii.gz + index.csv, results/dgc_outputs/dgc_output_i.nii.gz
Outputs: results/metrics_per_case.csv, results/summary.json, results/results.md

Usage:
    python scripts/compute_metrics.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dgc import config as C  # noqa: E402
from dgc.metrics import binary_metrics  # noqa: E402

METRICS = ["dice", "sensitivity", "specificity", "precision", "hd95"]


def read(path):
    return sitk.GetArrayFromImage(sitk.ReadImage(path))


def summarise(df):
    out = {}
    for method in ("unet", "dgc"):
        for group, sub in [("all", df)]:  # all scans are treated as tumour scans (no HGG/LGG breakdown)
            d = out.setdefault(group, {}).setdefault(method, {"n": int(len(sub))})
            for m in METRICS:
                col = sub[f"{method}_{m}"].replace([np.inf, -np.inf], np.nan).dropna()
                d[m] = {"mean": float(col.mean()), "std": float(col.std(ddof=0)), "median": float(col.median())}
    return out


def to_markdown(summary):
    lines = ["| Subset | Method | N | Dice | Sensitivity | Specificity | Precision | HD95 (vox) |",
             "|---|---|---|---|---|---|---|---|"]
    for group, methods in summary.items():
        for method, d in methods.items():
            cells = [f"{d[m]['mean']:.4f} ± {d[m]['std']:.4f}" if m != "hd95"
                     else f"{d[m]['mean']:.2f} ± {d[m]['std']:.2f}" for m in METRICS]
            lines.append(f"| {group.upper()} | {'3D UNet' if method == 'unet' else 'DGC'} | {d['n']} | "
                         + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    index = pd.read_csv(os.path.join(C.UNET_OUTPUT_DIR, "index.csv")).fillna("")
    rows = []
    for _, r in tqdm(index.iterrows(), total=len(index)):
        i = int(r["index"])
        gt = read(os.path.join(C.UNET_OUTPUT_DIR, f"gt_{i}.nii.gz")) > 0.5
        unet = read(os.path.join(C.UNET_OUTPUT_DIR, f"pred_{i}.nii.gz")) > 0.5
        row = {"index": i, "case": r["case"], "grade": r["grade"], "gt_voxels": int(gt.sum())}
        row.update({f"unet_{k}": v for k, v in binary_metrics(unet, gt).items()})
        dgc_path = os.path.join(C.DGC_OUTPUT_DIR, f"dgc_output_{i}.nii.gz")
        if os.path.exists(dgc_path):
            dgc = read(dgc_path) > 0.5
            row.update({f"dgc_{k}": v for k, v in binary_metrics(dgc, gt).items()})
            row["dgc_changed_voxels"] = int((dgc != unet).sum())
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.RESULTS_DIR, "metrics_per_case.csv"), index=False, float_format="%.6f")

    summary = summarise(df)
    with open(os.path.join(C.RESULTS_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    md = to_markdown(summary)
    with open(os.path.join(C.RESULTS_DIR, "results.md"), "w", encoding="utf-8") as f:
        f.write("# Test-set results (whole tumour, 192x192x144)\n\n" + md)
    print(md)
    if "dgc_changed_voxels" in df:
        print(f"DGC changed {df.dgc_changed_voxels.mean():.0f} voxels per case on average; "
              f"DGC Dice > UNet Dice in {(df.dgc_dice > df.unet_dice).sum()}/{len(df)} cases")


if __name__ == "__main__":
    main()
