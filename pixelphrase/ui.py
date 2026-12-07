"""The PixelPhrase window."""
import os
import subprocess
import sys

from PySide6.QtCore import QSettings, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QIcon, QImage, QImageReader, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDockWidget, QFileDialog, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QProgressBar,
                               QPushButton, QSlider, QSplitter, QStackedWidget, QVBoxLayout, QWidget)

from . import __version__, download, paths, theme
from .library import IMAGE_EXTS, Library, load_image
from .model import load_backend

ORG = "PixelPhrase"


def human_size(n):
    for u in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.0f} {u}" if u == "bytes" else f"{n:.1f} {u}"
        n /= 1024


# ---------------------------------------------------------------- background jobs
class ModelLoader(QThread):
    ready = Signal(object, str)
    failed = Signal(str)

    def __init__(self, model_dir):
        super().__init__()
        self.model_dir = model_dir

    def run(self):
        try:
            b = load_backend(self.model_dir)
            warn = ""
            if hasattr(b, "self_check") and b.model_id.startswith("clip"):
                ok, msg = b.self_check()
                if not ok:
                    warn = msg
            self.ready.emit(b, warn)
        except Exception as e:  # shown to the user, not hidden
            self.failed.emit(f"{type(e).__name__}: {e}")


class Downloader(QThread):
    progress = Signal(int, int, str)
    finished_ok = Signal()
    failed = Signal(str)

    def __init__(self, model_dir):
        super().__init__()
        self.model_dir = model_dir
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            download.download_all(self.model_dir, lambda d, t, n: self.progress.emit(d, t, n), lambda: self._cancel)
            self.finished_ok.emit()
        except download.Cancelled:
            self.failed.emit("Cancelled. Press Download again to resume where it stopped.")
        except Exception as e:
            self.failed.emit(f"{e}\n\nCheck your internet connection and try again. The download resumes where it stopped.")


class IndexWorker(QThread):
    progress = Signal(int, int)
    scanned = Signal(int, int)
    finished_all = Signal(int, int, int)

    def __init__(self, lib, backend):
        super().__init__()
        self.lib, self.backend = lib, backend
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        todo, gone = self.lib.plan(self.backend.model_id)
        self.scanned.emit(len(todo), gone)
        done, failed = self.lib.index(todo, self.backend, lambda d, t: self.progress.emit(d, t), lambda: self._cancel,
                                      workers=max(1, min(6, (os.cpu_count() or 2) - 1)))
        self.finished_all.emit(done, failed, gone)


# ---------------------------------------------------------------- model setup dialog
class ModelDialog(QDialog):
    def __init__(self, parent, model_dir):
        super().__init__(parent)
        self.setWindowTitle("Set up the picture-understanding model")
        self.setMinimumWidth(520)
        self.model_dir = model_dir
        self.dl = None
        self.chosen_dir = None
        v = QVBoxLayout(self)
        t = QLabel("PixelPhrase needs a small AI model (CLIP) to understand your pictures and your words.\n\n"
                   "It is about 600 MB and is downloaded <b>once</b>. After that everything works without the internet, "
                   "and your pictures never leave this computer.")
        t.setWordWrap(True)
        t.setTextFormat(Qt.RichText)
        v.addWidget(t)
        self.bar = QProgressBar()
        self.bar.setVisible(False)
        v.addWidget(self.bar)
        self.msg = QLabel("")
        self.msg.setWordWrap(True)
        v.addWidget(self.msg)
        row = QHBoxLayout()
        self.btn = QPushButton("Download model")
        self.btn.clicked.connect(self.start)
        self.have = QPushButton("I already have the files…")
        self.have.clicked.connect(self.pick)
        self.close_btn = QPushButton("Not now")
        self.close_btn.clicked.connect(self.reject)
        row.addWidget(self.btn)
        row.addWidget(self.have)
        row.addStretch()
        row.addWidget(self.close_btn)
        v.addLayout(row)

    def start(self):
        self.btn.setEnabled(False)
        self.have.setEnabled(False)
        self.bar.setVisible(True)
        self.close_btn.setText("Cancel")
        self.close_btn.clicked.disconnect()
        self.close_btn.clicked.connect(self.cancel)
        self.dl = Downloader(self.model_dir)
        self.dl.progress.connect(self.on_progress)
        self.dl.finished_ok.connect(self.accept)
        self.dl.failed.connect(self.on_fail)
        self.dl.start()

    def cancel(self):
        if self.dl:
            self.dl.cancel()

    def on_progress(self, done, total, name):
        self.bar.setRange(0, 1000)
        self.bar.setValue(int(1000 * done / total) if total else 0)
        self.msg.setText(f"Downloading… {human_size(done)} of {human_size(total)}")

    def on_fail(self, text):
        self.msg.setText(text)
        self.btn.setEnabled(True)
        self.have.setEnabled(True)
        self.btn.setText("Try again")
        self.close_btn.setText("Not now")
        self.close_btn.clicked.disconnect()
        self.close_btn.clicked.connect(self.reject)

    def pick(self):
        d = QFileDialog.getExistingDirectory(self, "Choose the folder that contains 'visual' and 'textual'")
        if not d:
            return
        if download.model_ready(d):
            self.chosen_dir = d
            self.accept()
        else:
            self.msg.setText("That folder does not contain visual/model.onnx and textual/model.onnx.")

    def reject(self):
        if self.dl and self.dl.isRunning():
            self.dl.cancel()
            self.dl.wait(3000)
        super().reject()


# ---------------------------------------------------------------- main window
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"PixelPhrase {__version__}")
        self.resize(1200, 780)
        self.setAcceptDrops(True)
        self.settings = QSettings(ORG, ORG)
        self.lib = Library(paths.db_path())
        self.backend = None
        self.indexer = None
        self.loader = None
        self.last_query = None  # ("text", str) or ("image", path)

        # search bar
        self.q = QLineEdit()
        self.q.setPlaceholderText("Describe what you are looking for, for example: dog running on a beach at sunset")
        self.q.setClearButtonEnabled(True)
        self.q.returnPressed.connect(self.search_text)
        self.go = QPushButton("Search")
        self.go.clicked.connect(self.search_text)
        self.debounce = QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.setInterval(600)
        self.debounce.timeout.connect(self.search_text)
        self.q.textEdited.connect(lambda _: self.debounce.start())
        top = QHBoxLayout()
        top.addWidget(self.q, 1)
        top.addWidget(self.go)
        # options row
        self.count = QComboBox()
        for n in (50, 100, 200, 500):
            self.count.addItem(f"Show {n}", n)
        self.count.setCurrentIndex(self.count.findData(int(self.settings.value("top_k", 100))))
        self.count.currentIndexChanged.connect(self.rerun)
        self.where = QComboBox()
        self.where.currentIndexChanged.connect(self.rerun)
        self.weak = QCheckBox("Hide weak matches")
        self.weak.setToolTip("Hides pictures that barely match. Matches for this model are usually between about 0.2 and 0.35.")
        self.weak.setChecked(self.settings.value("hide_weak", "false") == "true")
        self.weak.toggled.connect(self.rerun)
        self.size = QSlider(Qt.Horizontal)
        self.size.setRange(96, 256)
        self.size.setValue(int(self.settings.value("thumb", 160)))
        self.size.setFixedWidth(120)
        self.size.valueChanged.connect(self.resize_thumbs)
        opt = QHBoxLayout()
        opt.addWidget(self.count)
        opt.addWidget(self.where)
        opt.addWidget(self.weak)
        opt.addStretch()
        opt.addWidget(QLabel("Picture size"))
        opt.addWidget(self.size)

        # results
        self.list = QListWidget()
        self.list.setViewMode(QListWidget.IconMode)
        self.list.setResizeMode(QListWidget.Adjust)
        self.list.setMovement(QListWidget.Static)
        self.list.setWordWrap(True)
        self.list.setSelectionMode(QListWidget.SingleSelection)
        self.list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self.menu)
        self.list.itemDoubleClicked.connect(lambda it: self.open_path(it.data(Qt.UserRole)))
        self.list.currentItemChanged.connect(self.show_preview)
        self.empty = QLabel()
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setWordWrap(True)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.list)

        # preview
        self.preview = QLabel("Select a picture to see it larger.")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(280, 280)
        self.details = QLabel("")
        self.details.setWordWrap(True)
        self.details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        b_open, b_show, b_more = QPushButton("Open"), QPushButton("Show in folder"), QPushButton("More like this")
        b_open.clicked.connect(lambda: self.open_path(self.current_path()))
        b_show.clicked.connect(lambda: self.show_in_folder(self.current_path()))
        b_more.clicked.connect(lambda: self.more_like(self.current_path()))
        brow = QHBoxLayout()
        for b in (b_open, b_show, b_more):
            brow.addWidget(b)
        pv = QVBoxLayout()
        pv.addWidget(self.preview, 1)
        pv.addWidget(self.details)
        pv.addLayout(brow)
        pw = QWidget()
        pw.setLayout(pv)

        split = QSplitter()
        split.addWidget(self.stack)
        split.addWidget(pw)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        central = QWidget()
        cl = QVBoxLayout(central)
        cl.addLayout(top)
        cl.addLayout(opt)
        cl.addWidget(split, 1)
        self.setCentralWidget(central)

        # folders dock
        self.flist = QListWidget()
        add = QPushButton("Add folder…")
        add.clicked.connect(self.add_folder_dialog)
        rem = QPushButton("Remove")
        rem.clicked.connect(self.remove_folder)
        resc = QPushButton("Scan for new pictures")
        resc.clicked.connect(self.start_index)
        self.autoscan = QCheckBox("Scan when PixelPhrase starts")
        self.autoscan.setChecked(self.settings.value("autoscan", "true") == "true")
        self.autoscan.toggled.connect(lambda v: self.settings.setValue("autoscan", "true" if v else "false"))
        dv = QVBoxLayout()
        dv.addWidget(QLabel("Folders to search (includes sub-folders)"))
        dv.addWidget(self.flist, 1)
        r = QHBoxLayout()
        r.addWidget(add)
        r.addWidget(rem)
        dv.addLayout(r)
        dv.addWidget(resc)
        dv.addWidget(self.autoscan)
        dw = QWidget()
        dw.setLayout(dv)
        dock = QDockWidget("Library", self)
        dock.setWidget(dw)
        dock.setFeatures(QDockWidget.NoDockWidgetFeatures)
        self.addDockWidget(Qt.LeftDockWidgetArea, dock)

        # status bar
        self.status = QLabel("")
        self.bar = QProgressBar()
        self.bar.setMaximumWidth(220)
        self.bar.setVisible(False)
        self.stop = QPushButton("Stop")
        self.stop.setVisible(False)
        self.stop.clicked.connect(self.stop_index)
        sb = self.statusBar()
        sb.addWidget(self.status, 1)
        sb.addPermanentWidget(self.bar)
        sb.addPermanentWidget(self.stop)

        theme.add_menu(self, self.settings)
        m = self.menuBar().addMenu("&Help")
        a = QAction("Set up model…", self)
        a.triggered.connect(lambda: self.ensure_model(force=True))
        m.addAction(a)
        a = QAction("About", self)
        a.triggered.connect(lambda: QMessageBox.about(self, "About PixelPhrase", f"PixelPhrase {__version__}\nFind pictures by describing them.\n"
                                                      "Runs entirely on your computer.\nCLIP model by OpenAI (MIT licence)."))
        m.addAction(a)

        self.refresh_folders()
        self.update_empty()
        self.set_search_enabled(False)
        QTimer.singleShot(0, self.ensure_model)

    # ---- model
    def model_dir(self):
        return self.settings.value("model_dir", str(paths.model_dir()))

    def ensure_model(self, force=False):
        if os.environ.get("PIXELPHRASE_STANDIN") == "1" or (download.model_ready(self.model_dir()) and not force):
            return self.load_model()
        dlg = ModelDialog(self, self.model_dir())
        if dlg.exec() == QDialog.Accepted:
            if dlg.chosen_dir:
                self.settings.setValue("model_dir", dlg.chosen_dir)
            self.load_model()
        else:
            self.status.setText("The model is not set up yet. Use Help > Set up model… when you are ready.")
            self.update_empty()

    def load_model(self):
        self.status.setText("Loading the model…")
        self.loader = ModelLoader(self.model_dir())
        self.loader.ready.connect(self.on_model)
        self.loader.failed.connect(self.on_model_fail)
        self.loader.start()

    def on_model(self, backend, warn=""):
        self.backend = backend
        if warn:
            QMessageBox.warning(self, "Model check failed", warn + "\n\nSearching may give poor results. Try Help > Set up model… to download the model again.")
        self.set_search_enabled(True)
        self.status.setText("Ready.")
        self.update_empty()
        if self.lib.folders() and (self.autoscan.isChecked() or self.lib.stats(backend.model_id)["searchable"] == 0):
            self.start_index()

    def on_model_fail(self, text):
        self.status.setText("The model could not be loaded.")
        QMessageBox.warning(self, "Model problem", f"{text}\n\nTry Help > Set up model… to download it again.")

    def set_search_enabled(self, on):
        for w in (self.q, self.go):
            w.setEnabled(on)

    # ---- folders / indexing
    def refresh_folders(self):
        self.flist.clear()
        self.flist.addItems(self.lib.folders())
        cur = self.where.currentData()
        self.where.blockSignals(True)
        self.where.clear()
        self.where.addItem("All folders", None)
        for f in self.lib.folders():
            self.where.addItem(os.path.basename(f.rstrip("/\\")) or f, f)
        i = self.where.findData(cur)
        self.where.setCurrentIndex(max(0, i))
        self.where.blockSignals(False)

    def add_folder_dialog(self):
        d = QFileDialog.getExistingDirectory(self, "Choose a folder of pictures")
        if d:
            self.add_folder(d)

    def add_folder(self, d):
        self.lib.add_folder(d)
        self.refresh_folders()
        self.update_empty()
        if self.backend:
            self.start_index()

    def remove_folder(self):
        it = self.flist.currentItem()
        if it:
            self.lib.remove_folder(it.text())
            self.refresh_folders()
            self.update_empty()
            self.rerun()

    def start_index(self):
        if not self.backend or (self.indexer and self.indexer.isRunning()):
            return
        self.indexer = IndexWorker(self.lib, self.backend)
        self.indexer.scanned.connect(lambda n, g: self.status.setText(f"Found {n} new or changed pictures to read…" if n else "Library is up to date."))
        self.indexer.progress.connect(self.on_index_progress)
        self.indexer.finished_all.connect(self.on_index_done)
        self.bar.setVisible(True)
        self.bar.setRange(0, 0)
        self.stop.setVisible(True)
        self.status.setText("Looking for pictures…")
        self.indexer.start()

    def stop_index(self):
        if self.indexer:
            self.indexer.cancel()

    def on_index_progress(self, done, total):
        self.bar.setRange(0, max(1, total))
        self.bar.setValue(done)
        self.status.setText(f"Reading pictures… {done} of {total}. You can search while this runs.")

    def on_index_done(self, done, failed, gone):
        self.bar.setVisible(False)
        self.stop.setVisible(False)
        s = self.lib.stats(self.backend.model_id)
        extra = f" ({failed} could not be read)" if failed else ""
        self.status.setText(f"{s['searchable']} pictures ready to search{extra}.")
        if getattr(self.lib, "model_failed", False) or (failed and s["searchable"] == 0 and self.lib.last_error):
            QMessageBox.warning(self, "The model could not read your pictures",
                                f"The AI model failed while reading pictures, so nothing can be searched yet.\n\nDetails: {self.lib.last_error}\n\n"
                                "Try Help > Set up model… to download the model again, and tell me this message if it keeps happening.")
        self.update_empty()
        self.rerun()

    def closeEvent(self, e):
        self.settings.setValue("top_k", self.count.currentData())
        self.settings.setValue("hide_weak", "true" if self.weak.isChecked() else "false")
        self.settings.setValue("thumb", self.size.value())
        for t in (self.indexer, self.loader):
            if t and t.isRunning():
                if hasattr(t, "cancel"):
                    t.cancel()
                t.wait(5000)
        super().closeEvent(e)

    # ---- searching
    def update_empty(self):
        if not self.backend:
            msg = "Set up the model to begin (Help > Set up model…)."
        elif not self.lib.folders():
            msg = "Add a folder of pictures on the left, then describe what you are looking for."
        elif self.lib.stats(self.backend.model_id)["searchable"] == 0:
            msg = "Reading your pictures for the first time. This can take a while for big folders."
        else:
            msg = "Type a description above, for example “red car in the snow”, or drop a picture here to find similar ones."
        self.empty.setText(msg)
        if self.list.count() == 0:
            self.stack.setCurrentIndex(0)

    def search_text(self):
        self.debounce.stop()
        text = self.q.text().strip()
        if not text or not self.backend:
            return
        self.last_query = ("text", text)
        self.run_query(self.backend.embed_text(text), words=text.lower().replace(",", " ").split())

    def more_like(self, path):
        if not path:
            return
        v = self.lib.embedding(path, self.backend.model_id)
        if v is None:
            return
        self.last_query = ("image", path)
        self.q.setText("")
        self.run_query(v, label=f"Similar to {os.path.basename(path)}")

    def search_image_file(self, path):
        try:
            v = self.backend.embed_images([load_image(path)])[0]
        except Exception as e:
            QMessageBox.warning(self, "Cannot read picture", str(e))
            return
        self.last_query = ("file", path)
        self.run_query(v, label=f"Similar to {os.path.basename(path)}")

    def rerun(self, *_):
        if not (self.backend and self.last_query):
            return
        kind, val = self.last_query
        if kind == "text":
            self.run_query(self.backend.embed_text(val), words=val.lower().replace(",", " ").split())
        elif kind == "image":
            v = self.lib.embedding(val, self.backend.model_id)
            if v is not None:
                self.run_query(v, label=f"Similar to {os.path.basename(val)}")
        else:
            self.search_image_file(val)

    def run_query(self, vec, label=None, words=None):
        thr = 0.17 if (self.weak.isChecked() and self.backend.model_id.startswith("clip")) else None
        res = self.lib.search(vec, self.backend.model_id, top_k=self.count.currentData(), folder=self.where.currentData(), min_score=thr, words=words)
        self.list.clear()
        sz = self.size.value()
        self.list.setIconSize(QSize(sz, sz))
        self.list.setGridSize(QSize(sz + 24, sz + 46))
        for path, score in res:
            it = QListWidgetItem(os.path.basename(path))
            pm = QPixmap()
            blob = self.lib.thumb(path)
            if blob:
                pm.loadFromData(blob)
            it.setIcon(QIcon(pm))
            it.setData(Qt.UserRole, path)
            it.setData(Qt.UserRole + 1, score)
            it.setToolTip(f"{path}\nSimilarity {score:.2f} (higher is closer)")
            self.list.addItem(it)
        if res:
            self.stack.setCurrentIndex(1)
            self.list.setCurrentRow(0)
            self.status.setText((label + ". " if label else "") + f"Showing {len(res)} best matches.")
        else:
            self.empty.setText("Nothing matched. Try different words, or turn off “Hide weak matches”.")
            self.stack.setCurrentIndex(0)

    def resize_thumbs(self, sz):
        self.list.setIconSize(QSize(sz, sz))
        self.list.setGridSize(QSize(sz + 24, sz + 46))

    # ---- preview and actions
    def current_path(self):
        it = self.list.currentItem()
        return it.data(Qt.UserRole) if it else None

    def show_preview(self, item, _prev=None):
        if not item:
            self.preview.setText("Select a picture to see it larger.")
            self.details.setText("")
            return
        path = item.data(Qt.UserRole)
        rd = QImageReader(path)
        rd.setAutoTransform(True)
        img = rd.read()
        if img.isNull():
            self.preview.setText("Could not show this picture.")
        else:
            box = self.preview.size()
            self.preview.setPixmap(QPixmap.fromImage(img).scaled(box, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        info = self.lib.info(path) or {}
        dims = f"{info.get('w')} × {info.get('h')} pixels, " if info.get("w") else ""
        self.details.setText(f"<b>{os.path.basename(path)}</b><br>{os.path.dirname(path)}<br>{dims}{human_size(info.get('size', 0))}"
                             f"<br>Similarity {item.data(Qt.UserRole + 1):.2f}")

    def open_path(self, path):
        if path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def show_in_folder(self, path):
        if not path:
            return
        if sys.platform.startswith("win"):
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", path])
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(path)))

    def menu(self, pos):
        it = self.list.itemAt(pos)
        if not it:
            return
        path = it.data(Qt.UserRole)
        m = QMenu(self)
        m.addAction("Open", lambda: self.open_path(path))
        m.addAction("Show in folder", lambda: self.show_in_folder(path))
        m.addAction("More like this", lambda: self.more_like(path))
        m.addSeparator()
        m.addAction("Copy picture", lambda: QApplication.clipboard().setImage(QImage(path)))
        m.addAction("Copy file path", lambda: QApplication.clipboard().setText(os.path.normpath(path)))
        m.exec(self.list.viewport().mapToGlobal(pos))

    # ---- drag and drop: drop a folder to add it, or a picture to find similar ones
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            p = u.toLocalFile()
            if os.path.isdir(p):
                self.add_folder(p)
            elif os.path.splitext(p)[1].lower() in IMAGE_EXTS and self.backend:
                self.search_image_file(p)
                break


def run():
    app = QApplication(sys.argv)
    app.setApplicationName("PixelPhrase")
    theme.init(QSettings(ORG, ORG))
    w = MainWindow()
    w.show()
    return app.exec()
