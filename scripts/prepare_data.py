"""Prepare BraTS 2018 training data for DGC.

Randomly splits the 285 BraTS 2018 *training* cases into train / test sets,
stratified by tumour grade (HGG / LGG) so that both grades appear in both sets.
For every case the T1CE volume is written as ``<split>/image/<case>.nii.gz``
and the whole-tumour mask (labels 1, 2, 4 -> 1) as ``<split>/mask/<case>.nii.gz``.

Usage:
    python scripts/prepare_data.py [--raw-dir ...] [--out-dir data] [--test-fraction 0.2] [--seed 42]
"""
import argparse
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dgc import config as C  # noqa: E402


def find_file(case_dir, case, suffix):
    for ext in (".nii.gz", ".nii"):
        p = os.path.join(case_dir, f"{case}_{suffix}{ext}")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{case}_{suffix} not found in {case_dir}")


def convert_case(args):
    case_dir, case, split, out_dir, modality = args
    img = sitk.ReadImage(find_file(case_dir, case, modality))
    seg = sitk.ReadImage(find_file(case_dir, case, "seg"))
    seg_arr = sitk.GetArrayFromImage(seg)
    wt = (seg_arr > 0).astype(np.uint8)  # labels 1 (NCR/NET), 2 (ED), 4 (ET) -> whole tumour
    wt_img = sitk.GetImageFromArray(wt)
    wt_img.CopyInformation(seg)
    sitk.WriteImage(img, os.path.join(out_dir, split, "image", f"{case}.nii.gz"), useCompression=True)
    sitk.WriteImage(wt_img, os.path.join(out_dir, split, "mask", f"{case}.nii.gz"), useCompression=True)
    return case, img.GetSize(), int(wt.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=C.RAW_DIR)
    ap.add_argument("--out-dir", default=C.DATA_DIR)
    ap.add_argument("--test-fraction", type=float, default=C.TEST_FRACTION)
    ap.add_argument("--seed", type=int, default=C.SPLIT_SEED)
    ap.add_argument("--modality", default=C.MODALITY)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    split_of = {}
    for grade in ("HGG", "LGG"):
        cases = sorted(d for d in os.listdir(os.path.join(args.raw_dir, grade))
                       if os.path.isdir(os.path.join(args.raw_dir, grade, d)))
        rng.shuffle(cases)
        n_test = round(len(cases) * args.test_fraction)
        for i, c in enumerate(cases):
            split_of[c] = ("test" if i < n_test else "train", grade)

    for split in ("train", "test"):
        for sub in ("image", "mask"):
            os.makedirs(os.path.join(args.out_dir, split, sub), exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "splits"), exist_ok=True)

    for split in ("train", "test"):
        rows = sorted((c, g) for c, (s, g) in split_of.items() if s == split)
        with open(os.path.join(args.out_dir, "splits", f"{split}.txt"), "w") as f:
            f.write("case,grade\n")
            f.writelines(f"{c},{g}\n" for c, g in rows)
        n_h = sum(g == "HGG" for _, g in rows)
        print(f"{split}: {len(rows)} cases ({n_h} HGG, {len(rows) - n_h} LGG)")

    jobs = [(os.path.join(args.raw_dir, g, c), c, s, args.out_dir, args.modality)
            for c, (s, g) in sorted(split_of.items())]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, (case, size, vox) in enumerate(ex.map(convert_case, jobs), 1):
            if vox == 0:
                print(f"WARNING: {case} has an empty tumour mask")
            if k % 25 == 0 or k == len(jobs):
                print(f"  converted {k}/{len(jobs)}  (last: {case}, size {size})")


if __name__ == "__main__":
    main()
