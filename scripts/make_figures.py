"""Generate README / website figures from the evaluation outputs.

Outputs (assets/):
    pipeline.png           - method overview built from a real test case
    training_curves.png    - loss / Dice vs epoch (train and test)
    qualitative_grid.png   - best test cases: T1CE | GT | UNet | DGC
    qualitative_<case>.png - one row per selected case
    multiview_<case>.png   - axial / coronal / sagittal views of the best case

Usage:
    python scripts/make_figures.py [--n-cases 4]
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import SimpleITK as sitk  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dgc import config as C  # noqa: E402

# Reference palette (dataviz skill): first three categorical slots, dark-mode steps for dark MRI backgrounds
COL_GT, COL_UNET, COL_DGC = "#00a888", "#338ced", "#e76624"
COL_TRAIN, COL_VAL = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold", "savefig.dpi": 160,
})


def read(path):
    return sitk.GetArrayFromImage(sitk.ReadImage(path))


def load_case(i):
    d = C.UNET_OUTPUT_DIR
    return {
        "img": read(f"{d}/img_{i}.nii.gz"),
        "gt": read(f"{d}/gt_{i}.nii.gz") > 0.5,
        "unet": read(f"{d}/pred_{i}.nii.gz") > 0.5,
        "prob": read(f"{d}/probability_map_{i}.nii.gz"),
        "dgc": read(f"{C.DGC_OUTPUT_DIR}/dgc_output_{i}.nii.gz") > 0.5,
    }


def view(vol, axis, k):
    """Return a display-oriented 2D slice. Arrays are (x, y, z) in RAS-like BraTS orientation."""
    s = np.take(vol, k, axis=axis)
    return np.rot90(s)


def overlay(ax, img2d, mask2d, color, title=None, fill=0.35):
    ax.imshow(img2d, cmap="gray", interpolation="bilinear")
    if mask2d is not None and mask2d.any():
        rgba = np.zeros(mask2d.shape + (4,))
        rgba[mask2d] = matplotlib.colors.to_rgba(color, fill)
        ax.imshow(rgba, interpolation="nearest")
        ax.contour(mask2d.astype(float), levels=[0.5], colors=[color], linewidths=1.2)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=10, color=INK)


def best_slice(mask, axis):
    other = tuple(a for a in range(3) if a != axis)
    return int(np.argmax(mask.sum(axis=other)))


def crop_box(*masks2d, pad=25, shape=None):
    m = np.any(np.stack(masks2d), axis=0)
    if not m.any():
        return slice(None), slice(None)
    r, c = np.where(m)
    h, w = shape
    return slice(max(r.min() - pad, 0), min(r.max() + pad, h)), slice(max(c.min() - pad, 0), min(c.max() + pad, w))


def qualitative_row(axes, case, row, show_titles):
    k = best_slice(case["gt"], axis=2)
    img = view(case["img"], 2, k)
    masks = {key: view(case[key], 2, k) for key in ("gt", "unet", "dgc")}
    rs, cs = crop_box(masks["gt"], masks["unet"], masks["dgc"], shape=img.shape)
    img = img[rs, cs]
    masks = {key: m[rs, cs] for key, m in masks.items()}
    t = show_titles
    overlay(axes[0], img, None, None, "T1CE input" if t else None)
    overlay(axes[1], img, masks["gt"], COL_GT, "Ground truth" if t else None)
    overlay(axes[2], img, masks["unet"], COL_UNET, f"3D UNet  (Dice {row.unet_dice:.3f})")
    overlay(axes[3], img, masks["dgc"], COL_DGC, f"DGC  (Dice {row.dgc_dice:.3f})")
    axes[0].text(-0.06, 0.5, row.case, transform=axes[0].transAxes, rotation=90,
                 ha="right", va="center", fontsize=8.5, color=INK2)


def select_cases(df, n):
    """The n test cases with the highest DGC Dice."""
    return df.sort_values("dgc_dice", ascending=False).head(n)


def fig_qualitative(df, n):
    sel = select_cases(df, n)
    fig, axes = plt.subplots(len(sel), 4, figsize=(11, 2.9 * len(sel)))
    axes = np.atleast_2d(axes)
    for r, (_, row) in enumerate(sel.iterrows()):
        case = load_case(int(row["index"]))
        qualitative_row(axes[r], case, row, show_titles=(r == 0))
        f1, a1 = plt.subplots(1, 4, figsize=(11, 3.0))
        qualitative_row(a1, case, row, show_titles=True)
        f1.tight_layout()
        f1.savefig(os.path.join(C.ASSETS_DIR, f"qualitative_{row.case}.png"), bbox_inches="tight", facecolor="white")
        plt.close(f1)
    fig.legend(handles=[Patch(facecolor=c, label=l) for c, l in
                        ((COL_GT, "Ground truth"), (COL_UNET, "3D UNet"), (COL_DGC, "Deep Graph Cut"))],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(os.path.join(C.ASSETS_DIR, "qualitative_grid.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return sel


def fig_multiview(row):
    case = load_case(int(row["index"]))
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.6))
    for r, (axis, name) in enumerate(((2, "Axial"), (1, "Coronal"), (0, "Sagittal"))):
        k = best_slice(case["gt"], axis)
        img = view(case["img"], axis, k)
        overlay(axes[r, 0], img, None, None, "T1CE" if r == 0 else None)
        overlay(axes[r, 1], img, view(case["gt"], axis, k), COL_GT, "Ground truth" if r == 0 else None)
        overlay(axes[r, 2], img, view(case["unet"], axis, k), COL_UNET, "3D UNet" if r == 0 else None)
        overlay(axes[r, 3], img, view(case["dgc"], axis, k), COL_DGC, "DGC" if r == 0 else None)
        axes[r, 0].text(-0.06, 0.5, name, transform=axes[r, 0].transAxes, rotation=90, ha="right", va="center",
                        fontsize=10, color=INK)
    fig.suptitle(f"{row.case} - UNet Dice {row.unet_dice:.3f}, DGC Dice {row.dgc_dice:.3f}",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(C.ASSETS_DIR, f"multiview_{row.case}.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_training_curves():
    if not os.path.exists(C.TRAIN_HISTORY_CSV):
        return
    h = pd.read_csv(C.TRAIN_HISTORY_CSV)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, title in ((axes[0], "loss", "Dice loss"), (axes[1], "dice", "Dice score")):
        ax.plot(h.epoch, h[f"train_{key}"], color=COL_TRAIN, lw=2, label="Train")
        ax.plot(h.epoch, h[f"val_{key}"], color=COL_VAL, lw=2, label="Test")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Epoch")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="best")
    best = h.loc[h.val_dice.idxmax()]
    axes[1].plot([best.epoch], [best.val_dice], "o", ms=8, color=COL_VAL, mec="white", mew=2, zorder=5)
    axes[1].annotate(f"best {best.val_dice:.3f} @ {int(best.epoch)}", (best.epoch, best.val_dice),
                     textcoords="offset points", xytext=(-8, -30), ha="right", va="top", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(C.ASSETS_DIR, "training_curves.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_pipeline(row):
    case = load_case(int(row["index"]))
    k = best_slice(case["gt"], 2)
    img = view(case["img"], 2, k)
    prob = view(case["prob"], 2, k)
    unet = view(case["unet"], 2, k)
    dgc = view(case["dgc"], 2, k)

    fig = plt.figure(figsize=(13, 3.6))
    xs = [0.01, 0.215, 0.42, 0.625, 0.83]
    w, y0, hgt = 0.16, 0.16, 0.66

    def panel(x, draw, title, sub):
        ax = fig.add_axes([x, y0, w, hgt])
        draw(ax)
        ax.set_axis_off()
        fig.text(x + w / 2, 0.9, title, ha="center", fontsize=11, weight="bold", color=INK)
        fig.text(x + w / 2, 0.07, sub, ha="center", fontsize=8.5, color=INK2)

    panel(xs[0], lambda ax: ax.imshow(img, cmap="gray"), "T1CE MRI", "192×192×144 volume")

    def unet_box(ax):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        widths = [0.9, 0.7, 0.5, 0.3, 0.18]
        for d, ww in enumerate(widths):
            for side, xx in ((0, 0.04 + d * 0.085), (1, 0.96 - d * 0.085 - 0.06)):
                if d == 4 and side == 1:
                    continue
                ax.add_patch(FancyBboxPatch((xx, 0.5 - ww / 2), 0.06, ww, boxstyle="round,pad=0,rounding_size=0.01",
                                            fc=COL_UNET if side == 0 else "#9cc6f5", ec="none"))
    panel(xs[1], unet_box, "3D UNet", "residual encoder-decoder, Dice loss")

    def prob_panel(ax):
        ax.imshow(img, cmap="gray")
        ax.imshow(np.ma.masked_less(prob, 0.05), cmap="magma", alpha=0.8, vmin=0, vmax=1)
    panel(xs[2], prob_panel, "Probability map P", "Pr(x = tumour) from UNet")

    def energy(ax):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        lines = [r"$R_{DGC}(x)=-\ln P(x)$", r"$B_{DGC}=K\,e^{-\frac{(I_x-I_y)^2}{2\sigma^2}}\frac{1}{d\,\delta}$",
                 r"$\lambda_{DGC}(x)=P\,|P_{obj}-P_{bkg}|$", r"$\min\ \sum B_{DGC}+\lambda_{DGC}\sum R_{DGC}$"]
        ax.add_patch(FancyBboxPatch((0.02, 0.05), 0.96, 0.9, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc="#f6f6f6", ec="#d0d0d0"))
        for j, t in enumerate(lines):
            ax.text(0.5, 0.8 - j * 0.2, t, ha="center", va="center", fontsize=9.5, color=INK)
    panel(xs[3], energy, "Deep Graph Cut", "probability-driven energy + max-flow")

    def out_panel(ax):
        overlay(ax, img, dgc, COL_DGC)
    panel(xs[4], out_panel, "Segmentation", f"DGC Dice {row.dgc_dice:.3f}")

    for a, b in zip(xs[:-1], xs[1:]):
        fig.add_artist(FancyArrowPatch((a + w + 0.006, y0 + hgt / 2), (b - 0.006, y0 + hgt / 2),
                                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=16,
                                       color="#888888", lw=1.5))
    fig.savefig(os.path.join(C.ASSETS_DIR, "pipeline.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    del unet


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-cases", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(C.ASSETS_DIR, exist_ok=True)
    fig_training_curves()
    df = pd.read_csv(os.path.join(C.RESULTS_DIR, "metrics_per_case.csv")).fillna({"grade": ""})
    sel = fig_qualitative(df, args.n_cases)
    best = sel.iloc[0]
    fig_multiview(best)
    fig_pipeline(best)
    print("Selected cases:\n", sel[["case", "unet_dice", "dgc_dice"]].to_string(index=False))


if __name__ == "__main__":
    main()
