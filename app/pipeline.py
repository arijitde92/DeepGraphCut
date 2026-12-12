"""Deep Graph Cut inference for a single NIfTI scan, without PyTorch or MONAI.

Reproduces scripts/eval.py + scripts/graphcut.py: the UNet runs in ONNX Runtime and
the graph cut is the one in dgc/imcut. Used by the desktop app (app/main.py).
"""
import logging
import os
import sys
from dataclasses import dataclass

import nibabel as nib
import numpy as np
import onnxruntime as ort
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
from scipy.ndimage import zoom
from scipy.special import expit

APP_DIR = os.path.dirname(os.path.abspath(__file__))
FROZEN = getattr(sys, "frozen", False)
if not FROZEN:
    sys.path.insert(0, os.path.dirname(APP_DIR))
from dgc.config import SPATIAL_SIZE  # noqa: E402
from dgc.imcut.pycut import ImageGraphCut  # noqa: E402

MODEL_PATH = os.path.join(sys._MEIPASS if FROZEN else os.path.join(APP_DIR, "build"), "unet.onnx")
LPS = axcodes2ornt(("L", "P", "S"))  # voxel order of the BraTS scans the UNet was trained on

log = logging.getLogger(__name__)


class ScanError(Exception):
    """A problem with the user's file, worded so it can be shown to the user."""


@dataclass
class Scan:
    path: str
    image: nib.Nifti1Image    # as read from disk; defines the grid of the saved mask
    data: np.ndarray          # float32, reoriented to LPS
    spacing: np.ndarray       # voxel size in mm along the LPS axes

    @property
    def name(self):
        return os.path.basename(self.path)

    def volume_cm3(self, mask):
        return float(mask.sum() * np.prod(self.spacing) / 1000)


def load_scan(path):
    if not path.lower().endswith((".nii", ".nii.gz")):
        raise ScanError("Please choose a .nii or .nii.gz file.")
    try:
        image = nib.load(path)
        data = np.asarray(image.dataobj, dtype=np.float32)
    except MemoryError:
        raise
    except Exception as e:  # nibabel, gzip and zlib each raise their own types for damaged files
        log.exception("cannot read %s", path)
        raise ScanError("This file could not be read. It may be damaged or not a NIfTI scan.") from e

    while data.ndim > 3 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3 or min(data.shape) < 2:
        size = " × ".join(map(str, data.shape))
        raise ScanError(f"A single 3D scan is needed, but this file has size {size}.")
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    if data.min() == data.max():
        raise ScanError("This scan is empty: every voxel has the same value.")

    ornt = io_orientation(image.affine)
    if np.isnan(ornt).any():
        raise ScanError("This file has no valid orientation information.")
    to_lps = ornt_transform(ornt, LPS)
    data = np.ascontiguousarray(apply_orientation(data, to_lps))
    spacing = np.empty(3)
    spacing[to_lps[:, 0].astype(int)] = nib.affines.voxel_sizes(image.affine)
    return Scan(path, image, data, spacing)


def _min_max(a):
    lo, hi = a.min(), a.max()
    return (a - lo) / (hi - lo)


def _resize(a, shape):
    """Trilinear resize, equal to MONAI's Resize(mode="trilinear") used in training."""
    return zoom(a, np.divide(shape, a.shape), order=1, mode="nearest", grid_mode=True)


def preprocess(scan):
    return _resize(_min_max(scan.data), SPATIAL_SIZE).astype(np.float32)


def tumour_probability(x, model_path=MODEL_PATH):
    # Read the file here: passing bytes avoids trouble with non-ASCII install paths.
    with open(model_path, "rb") as f:
        session = ort.InferenceSession(f.read(), providers=["CPUExecutionProvider"])
    logits = session.run(None, {session.get_inputs()[0].name: x[None, None]})[0][0, 0]
    return expit(logits)


def graph_cut(x, prob):
    """DGC refinement, with the settings of scripts/graphcut.py. Returns a boolean mask."""
    tumour = prob > 0.5
    if not tumour.any():
        return tumour
    gc = ImageGraphCut(_min_max(x), np.where(prob > 0.9, 0.9, 0.1))
    gc.set_seeds(np.where(tumour, 1, 2))
    # The intensity model is not used by the DGC energy, so skipping its fit changes nothing.
    # Neighbours with equal probability divide by zero on purpose (no boundary between them).
    with np.errstate(divide="ignore", invalid="ignore"):
        gc.run(run_fit_model=False)
    return gc.segmentation == 0


def segment(scan, progress=lambda percent, text: None):
    """Segment the tumour. Returns a boolean mask on the grid of ``scan.data``."""
    progress(15, "Preparing the scan…")
    x = preprocess(scan)
    progress(30, "Running the 3D UNet…")
    prob = tumour_probability(x)
    progress(50, "Refining with the graph cut…")
    mask = graph_cut(x, prob)
    progress(90, "Finishing…")
    return _resize(mask.astype(np.float32), scan.data.shape) > 0.5


def save_mask(scan, mask, path):
    """Write the mask on the voxel grid of the original file."""
    from_lps = ornt_transform(LPS, io_orientation(scan.image.affine))
    data = apply_orientation(mask.astype(np.uint8), from_lps)
    header = scan.image.header.copy()
    header.set_data_dtype(np.uint8)
    header["cal_min"] = header["cal_max"] = 0  # display range of the scan, wrong for a mask
    nib.save(type(scan.image)(data, scan.image.affine, header), path)
