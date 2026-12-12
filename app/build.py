"""Build the Deep GraphCut desktop app: dist/DeepGraphCut-Windows-x64.zip

Set up app/.venv first (see app/requirements.txt), then:
    app/.venv/Scripts/python app/build.py [--weights checkpoints/best_model.pth] [--sample scan.nii.gz]

To try the GUI without packaging, run with --prepare-only and then app/main.py.
"""
import argparse
import os
import shutil
import sys

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(APP_DIR)
BUILD_DIR = os.path.join(APP_DIR, "build")
DIST_DIR = os.path.join(ROOT_DIR, "dist")
APP_NAME = "Deep GraphCut"
sys.path.insert(0, ROOT_DIR)

# ONNX Runtime needs the Visual C++ runtime, which a clean PC may not have.
VC_RUNTIME = ["msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "vcruntime140.dll", "vcruntime140_1.dll"]
EXCLUDES = [
    "torch", "monai", "onnx", "onnxscript", "onnx_ir", "ml_dtypes", "sympy", "matplotlib", "pandas", "skimage", "PIL",
    "PyQt5", "IPython", "tkinter", "pytest", "setuptools", "Cython.Compiler", "Cython.Build",
    "PySide6.QtNetwork", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtPdf", "PySide6.QtSvg", "PySide6.QtOpenGL",
]
# Qt files pulled in by PyInstaller's hooks that this app never uses.
UNUSED_QT = ["PySide6/opengl32sw.dll", "PySide6/translations", "PySide6/Qt6Pdf.dll", "PySide6/Qt6Svg.dll",
             "PySide6/Qt6Network.dll", "PySide6/Qt6Qml.dll", "PySide6/Qt6Quick.dll", "PySide6/Qt6OpenGL.dll",
             "PySide6/Qt6VirtualKeyboard.dll", "PySide6/plugins/platforminputcontexts", "PySide6/plugins/tls",
             "PySide6/plugins/networkinformation", "PySide6/plugins/generic", "PySide6/plugins/iconengines",
             "PySide6/plugins/imageformats/qpdf.dll", "PySide6/plugins/imageformats/qsvg.dll"]

README = """Deep GraphCut
=============
Finds the tumour in a 3D brain MRI scan and shows it on the axial, sagittal and
coronal views. Proof of concept only. Not for clinical use.

Start
  1. Extract the whole zip to a folder. Do not run the app from inside the zip.
  2. Open "Deep GraphCut.exe". Keep it next to the "_internal" and "sample" folders.
  If Windows shows "Windows protected your PC", click "More info", then "Run anyway".
  The message appears because the app is not digitally signed.

Use
  Upload scan            open your own .nii or .nii.gz file; segmentation starts at once
  Upload sample file     open the included scan and segment it
  Download segmentation  save the result (1 = tumour, 0 = background) as .nii.gz or .nii
  Scroll with the mouse wheel over an image, or drag the slider below it.

Scans
  Use a contrast-enhanced T1 (T1CE) brain scan with the skull removed, as in the
  BraTS dataset. Results on other kinds of scan are not meaningful.

Needs
  64-bit Windows 10 or 11 and 8 GB of memory. No installation, internet or graphics
  card needed. Scans stay on this computer.

If something fails, details are in %LOCALAPPDATA%\\Deep GraphCut\\app.log
"""


def export_onnx(weights, sample, onnx_path):
    """Convert the UNet to ONNX and check it against PyTorch on the sample scan."""
    import numpy as np
    import torch

    import pipeline
    from dgc.model import build_unet

    class AccurateInstanceNorm(torch.nn.Module):
        """InstanceNorm3d averaged one axis at a time.

        ONNX Runtime's own InstanceNormalization adds up all voxels in float32, and on
        volumes this large the rounding error changes probabilities by up to 0.6.
        """
        def __init__(self, eps):
            super().__init__()
            self.eps = eps

        @staticmethod
        def mean(x):
            for axis in (4, 3, 2):
                x = x.mean(axis, keepdim=True)
            return x

        def forward(self, x):
            x = x - self.mean(x)
            return x / torch.sqrt(self.mean(x * x) + self.eps)

    model = build_unet()
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    x = pipeline.preprocess(pipeline.load_scan(sample))
    batch = torch.from_numpy(x)[None, None]
    with torch.no_grad():
        expected = torch.sigmoid(model(batch))[0, 0].numpy()
    for module in list(model.modules()):
        for name, child in module.named_children():
            if isinstance(child, torch.nn.InstanceNorm3d):
                assert not child.affine and not child.track_running_stats
                setattr(module, name, AccurateInstanceNorm(child.eps))
    torch.onnx.export(model, (batch,), onnx_path, input_names=["image"], output_names=["logits"],
                      dynamo=True, external_data=False)
    error = np.abs(pipeline.tumour_probability(x, onnx_path) - expected).max()
    print(f"ONNX vs PyTorch: largest probability difference {error:.1e}")
    if error > 1e-3:
        sys.exit("The ONNX model does not match the PyTorch model.")


def package(sample_dir, onnx_path):
    import PyInstaller.__main__

    system32 = os.path.join(os.environ["WINDIR"], "System32")
    args = [os.path.join(APP_DIR, "main.py"), "--name", APP_NAME, "--onedir", "--windowed", "--noconfirm", "--clean",
            "--icon", os.path.join(APP_DIR, "icon.ico"), "--paths", ROOT_DIR, "--paths", APP_DIR,
            "--distpath", DIST_DIR, "--workpath", os.path.join(BUILD_DIR, "pyinstaller"), "--specpath", BUILD_DIR,
            "--add-data", f"{onnx_path}{os.pathsep}.", "--add-data", f"{os.path.join(APP_DIR, 'icon.ico')}{os.pathsep}."]
    for dll in VC_RUNTIME:
        args += ["--add-binary", f"{os.path.join(system32, dll)}{os.pathsep}."]
    for module in EXCLUDES:
        args += ["--exclude-module", module]
    PyInstaller.__main__.run(args)

    folder = os.path.join(DIST_DIR, APP_NAME)
    for name in UNUSED_QT:
        path = os.path.join(folder, "_internal", name)
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.remove(path)
    shutil.copytree(sample_dir, os.path.join(folder, "sample"))
    with open(os.path.join(folder, "README.txt"), "w", encoding="utf-8", newline="\r\n") as f:
        f.write(README)
    archive = shutil.make_archive(os.path.join(DIST_DIR, "DeepGraphCut-Windows-x64"), "zip", DIST_DIR, APP_NAME)
    print(f"{archive}  ({os.path.getsize(archive) / 1e6:.0f} MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=os.path.join(ROOT_DIR, "checkpoints", "best_model.pth"))
    ap.add_argument("--sample", default=os.path.join(ROOT_DIR, "data", "test", "image", "Brats18_TCIA02_374_1.nii.gz"))
    ap.add_argument("--prepare-only", action="store_true", help="export the model and copy the sample, then stop")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # the ONNX exporter prints emoji

    sample_dir = os.path.join(BUILD_DIR, "sample")
    shutil.rmtree(sample_dir, ignore_errors=True)
    os.makedirs(sample_dir)
    shutil.copy(args.sample, sample_dir)
    onnx_path = os.path.join(BUILD_DIR, "unet.onnx")
    export_onnx(args.weights, args.sample, onnx_path)
    if not args.prepare_only:
        package(sample_dir, onnx_path)


if __name__ == "__main__":
    main()
