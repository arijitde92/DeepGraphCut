"""Binary segmentation metrics for whole-tumour evaluation."""
import numpy as np
import torch
from monai.metrics import compute_hausdorff_distance


def binary_metrics(pred, gt):
    """Dice, sensitivity, specificity, precision, HD95 (voxels) for binary 3D arrays."""
    pred = np.asarray(pred).astype(bool)
    gt = np.asarray(gt).astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    tn = np.logical_and(~pred, ~gt).sum()
    eps = 1e-8
    out = {
        "dice": 2 * tp / (2 * tp + fp + fn + eps),
        "sensitivity": tp / (tp + fn + eps),
        "specificity": tn / (tn + fp + eps),
        "precision": tp / (tp + fp + eps),
    }
    if pred.any() and gt.any():
        p = torch.from_numpy(pred[None, None].astype(np.float32))
        g = torch.from_numpy(gt[None, None].astype(np.float32))
        out["hd95"] = float(compute_hausdorff_distance(p, g, include_background=True, percentile=95).item())
    else:
        out["hd95"] = float("nan")
    return {k: float(v) for k, v in out.items()}
