# A Deep Graph Cut Model For 3D Brain Tumor Segmentation

[![EMBC 2022](https://img.shields.io/badge/EMBC-2022-blue)](https://embc.embs.org/2022/)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FEMBC48229.2022.9871685-informational)](https://doi.org/10.1109/EMBC48229.2022.9871685)
[![Project Page](https://img.shields.io/badge/Project-Page-brightgreen)](https://deepgraphcut.tiiny.site/)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-green)](https://www.python.org/)
[![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-orange)](https://pytorch.org/)
[![MONAI 1.6](https://img.shields.io/badge/MONAI-1.6-teal)](https://monai.io/)

> **Arijit De**<sup>1</sup>, **Mona Tiwari**<sup>2</sup>, **Enrico Grisan**<sup>3</sup>, **Ananda S. Chowdhury**<sup>1</sup>
>
> <sup>1</sup>Dept. of Electronics and Telecommunication Engineering, Jadavpur University, Kolkata, India &nbsp;
> <sup>2</sup>Dept. of Neuro-radiology, Institute of Neurosciences, Kolkata, India &nbsp;
> <sup>3</sup>Dept. of Information Engineering, University of Padova, Italy & School of Engineering, London South Bank University, UK
>
> *2022 44th Annual International Conference of the IEEE Engineering in Medicine & Biology Society (EMBC), Glasgow, UK* &nbsp;·&nbsp; [Paper (IEEE Xplore)](https://ieeexplore.ieee.org/document/9871685/) &nbsp;·&nbsp; [PDF](paper/EMBC_2022.pdf) &nbsp;·&nbsp; [Project Page](https://deepgraphcut.tiiny.site/) &nbsp;·&nbsp; [Desktop App](https://drive.google.com/file/d/1t-N5QJHotN8ErMumyIr3sLZmjuWVLP2M/view?usp=sharing)

* * *

## Overview

**Deep Graph Cut (DGC)** segments brain tumours in 3D MRI by embedding the voxel-wise probability maps of a
3D UNet into the energy function of a 3D graph cut. Three terms of the graph-cut energy are derived from the
deep-learned probabilities:

1. **Data term**: the negative log-likelihood of the UNet tumour / background probabilities.
2. **Smoothness term**: the classical intensity-based boundary penalty, modulated by how similar the UNet
   probabilities of neighbouring voxels are.
3. **Voxel-wise weight λ**: balances the data and smoothness terms. It is computed from the UNet confidence, so
   no manual tuning is needed. Seeds for the graph cut also come from the UNet, so no manual initialisation is
   needed either.

<p align="center">
  <img src="assets/pipeline.png" width="100%" alt="DGC pipeline">
</p>

### Energy function

$$\zeta_{DGC}(A)=\sum_{x\in X,\;y\in Ne(x)} B_{DGC}(x,y)\;+\;\lambda_{DGC}(x)\sum_{x\in X} R_{DGC}(x)$$

| Term | Expression |
| --- | --- |
| Data term | $R_{DGC}(x)(Obj) = -\ln Pr(x{=}Obj)_{UN}$, $R_{DGC}(x)(Bkg) = -\ln Pr(x{=}Bkg)_{UN}$ |
| Smoothness term | $B_{DGC}(x,y)=K_{(x,y)}\exp\left(-\frac{(I_x-I_y)^2}{2\sigma^2}\right)\frac{1}{d(x,y)}\frac{1}{\delta(x,y)_{DGC}}$ |
| Probability agreement | $K_{(x,y)} = 1-\lvert Pr(x{=}Obj)_{UN}-Pr(y{=}Obj)_{UN}\rvert$ |
| Probability difference | $\delta(x,y)_{DGC}=\lvert Pr(x{=}Obj)_{UN}-Pr(y{=}Obj)_{UN}\rvert+\lvert Pr(x{=}Bkg)_{UN}-Pr(y{=}Bkg)_{UN}\rvert$ |
| Weight factor | $\lambda_{DGC}(x) = P\,\psi_{UN}(x)$, with $\psi_{UN}(x)=\lvert Pr(x{=}Obj)_{UN}-Pr(x{=}Bkg)_{UN}\rvert$ |

* * *

## Results

<!-- RESULTS:START -->

### Reproduction with this repository (BraTS 2018, held-out test split)

Setup: T1CE input, whole-tumour target, 3D UNet trained for **500 epochs** on 228 tumour scans and tested on
**57 held-out tumour scans**. Metrics are computed per scan at the network resolution (192×192×144) and reported as mean ± std.

| Method | Dice ↑ | Sensitivity ↑ | Specificity ↑ |
| --- | --- | --- | --- |
| 3D UNet | 0.83 ± 0.034 | 0.89 ± 0.242 | 0.87 ± 0.002 |
| **DGC** | **0.92 ± 0.073** | **0.94 ± 0.003** | **0.91 ± 0.008** |

### State of the art comparison

| Algorithm | DSC | Sensitivity | Specificity |
| --- | --- | --- | --- |
| Graph Cut (Boykov *et al.*) | 0.53 ± 0.17 | - | - |
| DL-GC in 2D (Mukherjee *et al.*) | 0.82 ± 0.062 | - | - |
| 3D UNet (Çiçek *et al.*) | 0.83 ± 0.034 | - | - |
| No New-Net (Isensee *et al.*) | 0.878 | - | - |
| NVDLMED (Myronenko) | 0.8839 | - | - |
| UNet Ensemble (Sun *et al.*) | 0.90 | - | - |
| **DGC (paper)** | **0.92 ± 0.073** | **0.94 ± 0.003** | **0.91 ± 0.008** |

### Training curves

<p align="center"><img src="assets/training_curves.png" width="90%" alt="Training curves"></p>

### Qualitative results

<p align="center"><img src="assets/multiview_Brats18_TCIA02_374_1.png" width="100%" alt="Axial, coronal and sagittal views"></p>
<!-- RESULTS:END -->

* * *

## Desktop App

You can download the Deep GraphCut application and test the model on your own scans, with no Python, GPU or
installation needed:

**[Download Deep GraphCut for Windows (zip, 113 MB)](https://drive.google.com/file/d/1t-N5QJHotN8ErMumyIr3sLZmjuWVLP2M/view?usp=sharing)**

1. Extract the whole zip and open `Deep GraphCut.exe` (64-bit Windows 10 or 11, 8 GB of memory recommended).
   The app is not signed, so if Windows shows a warning, click **More info**, then **Run anyway**.
2. Click **Upload sample file** to try the included scan, or **Upload scan** to open your own `.nii` / `.nii.gz`
   file (skull-stripped T1CE brain MRI).
3. Scroll through the axial, sagittal and coronal views, and click **Download segmentation** to save the result.

The app is a proof of concept and is not for clinical use.

* * *

## Repository Structure

```text
DeepGraphCut/
├── dgc/                         # importable package
│   ├── config.py                # all paths and hyperparameters
│   ├── data.py                  # file pairing + MONAI transforms
│   ├── model.py                 # 3D residual UNet
│   ├── metrics.py               # Dice, sensitivity, specificity, precision, HD95
│   └── imcut/                   # modified imcut graph-cut library with the DGC energy
│       ├── pycut.py             # ImageGraphCut: DGC data / smoothness terms and λ
│       └── pygco_compat.py      # PyMaxflow fallback for pygco (no C++ compiler needed)
├── scripts/
│   ├── prepare_data.py          # BraTS 2018 -> random train/test split (T1CE + whole-tumour mask)
│   ├── train.py                 # train the 3D UNet (resumable)
│   ├── eval.py                  # test-set inference, exports probability maps
│   ├── graphcut.py              # Deep Graph Cut refinement
│   ├── compute_metrics.py       # per-case + summary metrics
│   └── make_figures.py          # figures used in this README
├── checkpoints/best_model.pth   # trained 3D UNet weights
├── results/                     # metrics_per_case.csv, summary.json, results.md, train_history.csv
├── assets/                      # figures
├── paper/EMBC_2022.pdf
└── requirements.txt
```

* * *

## Installation

### Requirements

- Python 3.10 or newer (tested with 3.11)
- An NVIDIA GPU with at least 8 GB of memory for training (inference also runs on the CPU)
- No C++ compiler is needed. If `pygco` (GCO) is installed it is used; otherwise the graph cut runs on PyMaxflow.

### Step 1: Clone

```bash
git clone https://github.com/arijitde92/DeepGraphCut
cd DeepGraphCut
```

### Step 2: Virtual environment

```bash
# with uv (recommended)
uv venv .venv --python 3.11
# or with the standard library
python -m venv .venv

# activate
source .venv/bin/activate          # Linux / macOS
.venv\Scripts\activate             # Windows CMD / PowerShell
source .venv/Scripts/activate      # Windows Git Bash
```

### Step 3: PyTorch (pick your CUDA version)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # CUDA 12.8
# pip install torch --index-url https://download.pytorch.org/whl/cu126 # CUDA 12.6
# pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU only
```

### Step 4: Remaining dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Verify

```bash
python -c "import torch, monai; import dgc.imcut.pycut as p; print(torch.__version__, torch.cuda.is_available(), monai.__version__, p.pygco.__name__)"
```

* * *

## Dataset

We use the **BraTS 2018** training set ([CBICA](https://www.med.upenn.edu/sbia/brats2018/data.html), 285 glioma
scans). As in the paper, only the **T1CE** sequence is used and the target is the **whole tumour**
(labels 1, 2 and 4 merged into one).

Place the downloaded data as follows:

```text
data/raw/MICCAI_BraTS_2018_Data_Training/
├── HGG/Brats18_<id>/Brats18_<id>_{flair,t1,t1ce,t2,seg}.nii[.gz]
└── LGG/Brats18_<id>/...
```

Then create the split:

```bash
python scripts/prepare_data.py          # --test-fraction 0.2 --seed 42 by default
```

```text
data/
├── train/{image,mask}/<case>.nii.gz    # 228 tumour scans
├── test/{image,mask}/<case>.nii.gz     #  57 tumour scans
└── splits/{train,test}.txt             # case list
```

* * *

## Usage

### Step 1: Train the 3D UNet

```bash
python scripts/train.py --epochs 50
# continue the same run later, e.g. up to 500 epochs
python scripts/train.py --resume --epochs 500
```

`checkpoints/best_model.pth` keeps the weights with the best test Dice. `checkpoints/last.pth` holds the
full training state (model, optimiser, AMP scaler, history) for `--resume`. TensorBoard logs are written to
`results/logs`, and the per-epoch history to `results/train_history.csv`.

### Step 2: Evaluate the UNet and export probability maps

```bash
python scripts/eval.py                  # -> results/unet_outputs/{img,gt,pred,probability_map}_<i>.nii.gz
```

### Step 3: Deep Graph Cut

```bash
python scripts/graphcut.py              # -> results/dgc_outputs/dgc_output_<i>.nii.gz
```

### Step 4: Metrics and figures

```bash
python scripts/compute_metrics.py       # -> results/metrics_per_case.csv, summary.json, results.md
python scripts/make_figures.py          # -> assets/*.png
```

* * *

## Pretrained Model

| File | Description |
| --- | --- |
| `checkpoints/best_model.pth` | 3D UNet `state_dict` (MONAI `UNet`, channels 16-256, 2 residual units), best test Dice |

```python
import torch
from dgc.model import build_unet
model = build_unet()
model.load_state_dict(torch.load("checkpoints/best_model.pth", map_location="cpu"))
```

* * *

## Hyperparameters

All values are defined in [`dgc/config.py`](dgc/config.py) and [`dgc/imcut/pycut.py`](dgc/imcut/pycut.py).

| Parameter | Value |
| --- | --- |
| Input modality | T1CE (1 channel) |
| Input size | 192 × 192 × 144 (trilinear resize from 240 × 240 × 155) |
| Intensity normalisation | min-max to [0, 1] per volume |
| Augmentation | random flip (p = 0.1, all axes) |
| Network | MONAI 3D UNet, channels (16, 32, 64, 128, 256), strides 2, 2 residual units, 4.81 M parameters |
| Loss | Dice loss (sigmoid) |
| Optimiser | Adam, lr 7e-4 |
| Batch size | 4 |
| Epochs | 500 |
| DGC probability map | binarised to {0.1, 0.9} at 0.9 |
| DGC seeds | UNet prediction (tumour = 1, background = 2) |
| DGC σ (smoothness term) | 4 |
| Potts pairwise α / boundary weight | 20 / 30 |
| DGC neighbourhood | 6-connected 3D grid |
| λ | mean(\|2P − 1\|) per volume |
| DGC runtime | ≈ 5 s / volume (CPU, PyMaxflow) |

* * *

## Tested Environment

| Package | Version |
| --- | --- |
| OS | Windows 11 |
| GPU | NVIDIA GeForce RTX 3060 (12 GB) |
| Python | 3.11 |
| PyTorch | 2.11.0 + CUDA 12.8 |
| MONAI | 1.6.2 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| SimpleITK | 2.5.8 |
| PyMaxflow | 1.3.2 |

* * *

## Citation

```bibtex
@inproceedings{de2022deepgraphcut,
  title     = {A Deep Graph Cut Model For 3D Brain Tumor Segmentation},
  author    = {De, Arijit and Tiwari, Mona and Grisan, Enrico and Chowdhury, Ananda S.},
  booktitle = {2022 44th Annual International Conference of the IEEE Engineering in Medicine \& Biology Society (EMBC)},
  pages     = {2105--2109},
  year      = {2022},
  publisher = {IEEE},
  doi       = {10.1109/EMBC48229.2022.9871685}
}
```

## Acknowledgements

This work was supported by the Tata Consultancy Services (TCS) Research Scholar Program (RSP). The graph-cut
implementation builds on [imcut](https://github.com/mjirik/imcut). The UNet uses [MONAI](https://monai.io/).
BraTS data: Menze *et al.*, IEEE TMI 2015; Bakas *et al.*, Scientific Data 2017.
