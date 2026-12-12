"""Deep GraphCut desktop app: load a NIfTI scan, segment the tumour, browse and save the result."""
import logging
import os
import sys

# Imported before PySide6, which ships its own, older Visual C++ runtime: this way ONNX
# Runtime uses the system's newer one when the app is run from source.
import pipeline
import numpy as np
from PySide6.QtCore import QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter
from PySide6.QtWidgets import (QApplication, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QProgressBar, QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget)

APP_NAME = "Deep GraphCut"
SAMPLE_DIR = os.path.join(os.path.dirname(sys.executable) if pipeline.FROZEN else
                          os.path.join(pipeline.APP_DIR, "build"), "sample")
ICON_PATH = os.path.join(sys._MEIPASS if pipeline.FROZEN else pipeline.APP_DIR, "icon.ico")
LOG_PATH = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), APP_NAME, "app.log")
OVERLAY_COLOUR = np.array([255, 60, 60], np.float32)
OVERLAY_OPACITY = 0.45

# Volumes are in LPS order: index grows towards Left, Posterior, Superior.
# name -> (slice axis, horizontal axis, vertical axis, flip vertical, labels left/right/top/bottom)
PLANES = {
    "Axial": (2, 0, 1, False, "RLAP"),
    "Sagittal": (0, 1, 2, True, "APSI"),
    "Coronal": (1, 0, 2, True, "RLSI"),
}

STYLE = """
QWidget { background: #16181d; color: #e6e8ec; font-size: 10pt; }
QPushButton { background: #2b303b; border: 1px solid #3d4452; border-radius: 5px; padding: 8px 16px; }
QPushButton:hover { background: #363d4b; }
QPushButton:focus { border-color: #7aa2f7; }
QPushButton:disabled { color: #6b7280; background: #1d2027; }
QProgressBar { border: none; background: #2b303b; border-radius: 3px; max-height: 6px; }
QProgressBar::chunk { background: #7aa2f7; border-radius: 3px; }
QLabel#title { font-weight: 600; }
QLabel#muted { color: #9aa3b2; }
"""


def sample_path():
    names = sorted(os.listdir(SAMPLE_DIR)) if os.path.isdir(SAMPLE_DIR) else []
    for name in names:
        if name.lower().endswith((".nii", ".nii.gz")):
            return os.path.join(SAMPLE_DIR, name)
    raise pipeline.ScanError("The sample file is missing. Please extract the whole zip again.")


def to_grey(data):
    """8-bit copy for display, with the brightest and darkest 0.5 % of the foreground clipped."""
    foreground = data[data > data.min()]
    lo, hi = np.percentile(foreground, (0.5, 99.5))
    if hi <= lo:
        lo, hi = data.min(), data.max()
    return (np.clip((data - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def take_slice(volume, plane, index):
    axis, _, _, flip, _ = PLANES[plane]
    image = np.take(volume, index, axis=axis).T  # rows = vertical axis
    return image[::-1] if flip else image


class Worker(QThread):
    loaded = Signal(object)
    progress = Signal(int, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, path, parent):
        super().__init__(parent)
        self.path = path

    def run(self):
        try:
            self.progress.emit(5, "Reading the file…")
            scan = pipeline.load_scan(self.path)
            self.loaded.emit((scan, to_grey(scan.data)))
            self.done.emit(pipeline.segment(scan, self.progress.emit))
        except pipeline.ScanError as e:
            self.failed.emit(str(e))
        except MemoryError:
            logging.exception("out of memory")
            self.failed.emit("There is not enough free memory. Close other programs and try again.")
        except Exception:
            logging.exception("segmentation failed")
            self.failed.emit(f"Something went wrong while processing this scan.\n\nDetails: {LOG_PATH}")


class SliceView(QWidget):
    """Draws one slice, scaled to fit with the true voxel proportions."""
    scrolled = Signal(int)

    def __init__(self, plane, name):
        super().__init__()
        self.labels = PLANES[plane][4]
        self.image = None
        self.aspect = 1.0
        self._wheel = 0
        self.setMinimumSize(200, 180)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAccessibleName(name)

    def show_slice(self, rgb, aspect):
        if rgb is None:
            self.image = None
        else:
            rgb = np.ascontiguousarray(rgb)
            h, w = rgb.shape[:2]
            self.image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()  # copy: own the pixels
            self.aspect = aspect
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), Qt.black)
        if self.image is None:
            return
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        width = min(self.width(), self.height() * self.aspect)
        height = width / self.aspect
        p.drawImage(QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height), self.image)
        p.setPen(QColor("#c9d1e0"))
        area = self.rect().adjusted(6, 4, -6, -4)
        for text, where in zip(self.labels, (Qt.AlignLeft | Qt.AlignVCenter, Qt.AlignRight | Qt.AlignVCenter,
                                             Qt.AlignTop | Qt.AlignHCenter, Qt.AlignBottom | Qt.AlignHCenter)):
            p.drawText(area, where, text)

    def wheelEvent(self, event):
        self._wheel += event.angleDelta().y()  # touchpads send many small steps
        steps = int(self._wheel / 120)
        if steps:
            self._wheel -= steps * 120
            self.scrolled.emit(steps)
        event.accept()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1200, 820)
        self.scan = self.grey = self.mask = self.worker = None

        self.upload_button = QPushButton("Upload scan")
        self.sample_button = QPushButton("Upload sample file")
        self.save_button = QPushButton("Download segmentation")
        self.upload_button.clicked.connect(self.choose_scan)
        self.sample_button.clicked.connect(self.open_sample)
        self.save_button.clicked.connect(self.save)
        self.save_button.setEnabled(False)
        self.file_label = QLabel("No scan loaded")
        bar = QHBoxLayout()
        for w in (self.upload_button, self.sample_button, self.save_button):
            bar.addWidget(w)
        bar.addSpacing(12)
        bar.addWidget(self.file_label, 1)

        grid = QGridLayout()
        grid.setSpacing(8)
        self.headers, self.views, self.sliders = {}, {}, {}
        for col, plane in enumerate(PLANES):
            header = QLabel(plane, objectName="title", alignment=Qt.AlignCenter)
            views = SliceView(plane, f"{plane} original"), SliceView(plane, f"{plane} with segmentation")
            slider = QSlider(Qt.Horizontal, enabled=False)
            slider.setAccessibleName(f"{plane} slice")
            slider.valueChanged.connect(lambda _, p=plane: self.draw(p))
            for v in views:
                v.scrolled.connect(lambda steps, s=slider: s.setValue(s.value() + steps))
            grid.addWidget(header, 0, col)
            grid.addWidget(views[0], 2, col)
            grid.addWidget(views[1], 4, col)
            grid.addWidget(slider, 5, col)
            grid.setColumnStretch(col, 1)
            self.headers[plane], self.views[plane], self.sliders[plane] = header, views, slider
        grid.addWidget(QLabel("Original", objectName="muted"), 1, 0, 1, 3)
        grid.addWidget(QLabel("Original with segmented region", objectName="muted"), 3, 0, 1, 3)
        grid.setRowStretch(2, 1)
        grid.setRowStretch(4, 1)

        self.progress = QProgressBar(textVisible=False)
        self.status = QLabel("Upload a scan, or try the sample file.")
        note = QLabel("Expects a skull-stripped, contrast-enhanced T1 (T1CE) brain MRI. "
                      "Proof of concept, not for clinical use.", objectName="muted")
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 14, 14, 10)
        layout.addLayout(bar)
        layout.addLayout(grid, 1)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        layout.addWidget(note)
        self.setCentralWidget(page)

    # ------------------------------------------------------------ actions
    def choose_scan(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a scan", "", "NIfTI scans (*.nii *.nii.gz)")
        if path:
            self.start(path)

    def open_sample(self):
        try:
            self.start(sample_path())
        except pipeline.ScanError as e:
            self.show_error(str(e))

    def start(self, path):
        self.set_busy(True)
        self.worker = Worker(path, self)
        self.worker.progress.connect(self.on_progress)
        self.worker.loaded.connect(self.on_loaded)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.start()

    def set_busy(self, busy):
        self.upload_button.setEnabled(not busy)
        self.sample_button.setEnabled(not busy)
        self.save_button.setEnabled(not busy and self.mask is not None)
        if not busy:
            self.worker = None
            self.progress.setValue(0)

    def on_progress(self, percent, text):
        self.progress.setValue(percent)
        self.status.setText(text)

    def on_loaded(self, result):
        self.scan, self.grey = result
        self.mask = None
        self.file_label.setText(self.scan.name)
        for plane, slider in self.sliders.items():
            count = self.grey.shape[PLANES[plane][0]]
            slider.blockSignals(True)
            slider.setRange(0, count - 1)
            slider.setValue(count // 2)
            slider.blockSignals(False)
            slider.setEnabled(True)
            self.draw(plane)

    def on_done(self, mask):
        self.mask = mask
        self.set_busy(False)
        if mask.any():
            self.status.setText(f"Segmentation ready. Tumour volume: {self.scan.volume_cm3(mask):.1f} cm³")
            for plane, slider in self.sliders.items():  # go to the slice with the most tumour
                axis = PLANES[plane][0]
                slider.setValue(int(mask.sum(axis=tuple(a for a in range(3) if a != axis)).argmax()))
        else:
            self.status.setText("No tumour found in this scan.")
        for plane in PLANES:
            self.draw(plane)

    def on_failed(self, message):
        self.set_busy(False)
        self.status.setText("The scan could not be segmented.")
        self.show_error(message)

    def save(self):
        stem = self.scan.name[:self.scan.name.lower().rindex(".nii")]
        folder = os.path.dirname(self.scan.path)
        if os.path.normcase(folder) == os.path.normcase(SAMPLE_DIR):
            folder = os.path.expanduser("~")  # keep the sample folder clean
        path, _ = QFileDialog.getSaveFileName(self, "Save segmentation",
                                              os.path.join(folder, f"{stem}_segmentation.nii.gz"),
                                              "NIfTI (*.nii.gz *.nii)")
        if not path:
            return
        if not path.lower().endswith((".nii", ".nii.gz")):
            path += ".nii.gz"
            if os.path.exists(path) and QMessageBox.question(
                    self, APP_NAME, f"{os.path.basename(path)} already exists. Replace it?") != QMessageBox.Yes:
                return
        if os.path.exists(path) and os.path.samefile(path, self.scan.path):
            self.show_error("That would overwrite the original scan. Please choose another name.")
            return
        try:
            pipeline.save_mask(self.scan, self.mask, path)
        except OSError as e:
            logging.exception("cannot save")
            self.show_error(f"The segmentation could not be saved.\n\n{e.strerror or e}")
            return
        self.status.setText(f"Saved to {os.path.normpath(path)}")

    # ------------------------------------------------------------ display
    def draw(self, plane):
        axis, horizontal, vertical, _, _ = PLANES[plane]
        index = self.sliders[plane].value()
        self.headers[plane].setText(f"{plane}  {index + 1} / {self.grey.shape[axis]}")
        grey = take_slice(self.grey, plane, index)
        rgb = np.repeat(grey[..., None], 3, axis=2)
        size = np.multiply(self.grey.shape, self.scan.spacing)
        aspect = size[horizontal] / size[vertical]
        original, overlay = self.views[plane]
        original.show_slice(rgb, aspect)
        if self.mask is None:
            overlay.show_slice(None, aspect)
            return
        region = take_slice(self.mask, plane, index)
        rgb = rgb.copy()
        rgb[region] = (1 - OVERLAY_OPACITY) * rgb[region] + OVERLAY_OPACITY * OVERLAY_COLOUR
        overlay.show_slice(rgb, aspect)

    def show_error(self, message):
        QMessageBox.warning(self, APP_NAME, message)

    def closeEvent(self, event):
        self.hide()
        for worker in self.findChildren(Worker):  # a running thread must not outlive the window
            worker.blockSignals(True)
            worker.wait()
        event.accept()


def main():
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    logging.basicConfig(filename=LOG_PATH, filemode="w", encoding="utf-8", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if len(sys.argv) == 3 and sys.argv[1] == "--selftest":  # segment the sample without a window
        try:
            scan = pipeline.load_scan(sample_path())
            pipeline.save_mask(scan, pipeline.segment(scan), sys.argv[2])
        except Exception:
            logging.exception("self-test failed")
            return 1
        return 0
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    app.setWindowIcon(QIcon(ICON_PATH))
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
