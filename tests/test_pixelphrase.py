"""Run with:  python -m pytest tests -q     (uses a stand-in model, so no download is needed)"""
import http.server
import os
import sys
import threading

import numpy as np
import pytest
from PIL import Image

os.environ["PIXELPHRASE_HOME"] = os.environ.get("PIXELPHRASE_HOME", "/tmp/pixelphrase-test-home")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pixelphrase import download  # noqa: E402
from pixelphrase.library import Library, find_images  # noqa: E402
from pixelphrase.model import OnnxClip, StandIn, preprocess  # noqa: E402
from pixelphrase.tokenizer import SimpleTokenizer  # noqa: E402


def make_images(d):
    cols = {"red": (220, 30, 30), "green": (30, 190, 50), "blue": (30, 60, 220)}
    os.makedirs(d / "sub", exist_ok=True)
    for n, c in cols.items():
        Image.new("RGB", (320, 240), c).save(d / f"{n}.jpg")
        Image.new("RGB", (200, 300), c).save(d / "sub" / f"{n}2.png")
    (d / "notes.txt").write_text("hi")
    (d / "broken.jpg").write_bytes(b"junk")
    (d / ".hidden").mkdir()
    Image.new("RGB", (50, 50)).save(d / ".hidden" / "x.png")


def test_tokenizer_matches_known_clip_ids():
    t = SimpleTokenizer()
    ids = t("a photo of a cat")
    assert ids[:7] == [49406, 320, 1125, 539, 320, 2368, 49407] and len(ids) == 77 and set(ids[7:]) == {0}
    long = t("word " * 200)
    assert len(long) == 77 and long[-1] == 49407
    assert t("A  Dog,\n on THE beach")[:3] == t("a dog, on the beach")[:3]


def test_preprocess_shape_and_range():
    a = preprocess(Image.new("RGB", (1000, 300), (255, 255, 255)))
    assert a.shape == (3, 224, 224) and a.dtype == np.float32
    assert abs(a[0, 0, 0] - (1 - 0.48145466) / 0.26862954) < 1e-4


def test_find_images_skips_hidden_and_non_images(tmp_path):
    make_images(tmp_path)
    names = sorted(os.path.basename(p) for p in find_images(str(tmp_path)))
    assert names == ["blue.jpg", "blue2.png", "broken.jpg", "green.jpg", "green2.png", "red.jpg", "red2.png"]


def test_index_search_and_incremental(tmp_path):
    make_images(tmp_path / "pics")
    lib, be = Library(tmp_path / "db.sqlite"), StandIn()
    lib.add_folder(str(tmp_path / "pics"))
    todo, gone = lib.plan(be.model_id)
    assert len(todo) == 7 and gone == 0
    done, failed = lib.index(todo, be)
    assert (done, failed) == (6, 1)
    top = lib.search(be.embed_text("red"), be.model_id, top_k=2)
    assert all(os.path.basename(p).startswith("red") for p, _ in top)
    todo2, gone2 = lib.plan(be.model_id)  # nothing changed, except the unreadable file, which is tried again
    assert [os.path.basename(p) for p, _ in todo2] == ["broken.jpg"] and gone2 == 0
    # change one file, delete another, add another
    Image.new("RGB", (320, 240), (10, 10, 230)).save(tmp_path / "pics" / "red.jpg")
    os.utime(tmp_path / "pics" / "red.jpg", (1, 1_900_000_000))
    os.remove(tmp_path / "pics" / "green.jpg")
    Image.new("RGB", (30, 30), (255, 0, 0)).save(tmp_path / "pics" / "new.png")
    todo, gone = lib.plan(be.model_id)
    assert sorted(os.path.basename(p) for p, _ in todo) == ["broken.jpg", "new.png", "red.jpg"] and gone == 1
    lib.index(todo, be)
    best = lib.search(be.embed_text("blue"), be.model_id, top_k=3)
    assert "red.jpg" in [os.path.basename(p) for p, _ in best]  # the edited file is now blue
    assert lib.stats(be.model_id) == {"total": 7, "searchable": 6}
    # a different model means everything is re-read
    todo, _ = lib.plan("other-model")
    assert len(todo) == 7
    lib.remove_folder(str(tmp_path / "pics"))
    assert lib.stats()["total"] == 0


def test_folder_filter_and_min_score(tmp_path):
    make_images(tmp_path / "pics")
    lib, be = Library(tmp_path / "db.sqlite"), StandIn()
    f = lib.add_folder(str(tmp_path / "pics"))
    lib.index(lib.plan(be.model_id)[0], be)
    assert len(lib.search(be.embed_text("red"), be.model_id, folder=f)) == 6
    assert lib.search(be.embed_text("red"), be.model_id, folder="/nowhere") == []
    hi = lib.search(be.embed_text("red"), be.model_id, min_score=0.9)
    assert len(hi) == 2


def test_cancel_stops_indexing(tmp_path):
    make_images(tmp_path / "pics")
    lib, be = Library(tmp_path / "db.sqlite"), StandIn()
    lib.add_folder(str(tmp_path / "pics"))
    todo, _ = lib.plan(be.model_id)
    lib.index(todo, be, cancelled=lambda: True)
    assert lib.stats(be.model_id)["total"] == 0


def _tiny_onnx(path, kind):
    """Build a very small ONNX model with the same input/output shape as the real CLIP files."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(1)
    if kind == "visual":
        w = numpy_helper.from_array(rng.normal(size=(3, 512)).astype(np.float32), "w")
        nodes = [helper.make_node("ReduceMean", ["image"], ["m"], axes=[2, 3], keepdims=0) if False else
                 helper.make_node("GlobalAveragePool", ["image"], ["g"]),
                 helper.make_node("Flatten", ["g"], ["f"], axis=1),
                 helper.make_node("MatMul", ["f", "w"], ["embedding"])]
        g = helper.make_graph(nodes, "v", [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["b", 3, 224, 224])],
                              [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["b", 512])], [w])
    else:
        w = numpy_helper.from_array(rng.normal(size=(49408, 512)).astype(np.float32) * 0.01, "w")
        nodes = [helper.make_node("Gather", ["w", "text"], ["e"], axis=0),
                 helper.make_node("ReduceMean", ["e"], ["embedding"], axes=[1], keepdims=0)]
        g = helper.make_graph(nodes, "t", [helper.make_tensor_value_info("text", TensorProto.INT32, ["b", 77])],
                              [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["b", 512])], [w])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(path))


def test_onnx_backend_plumbing(tmp_path):
    pytest.importorskip("onnx")
    _tiny_onnx(tmp_path / "visual" / "model.onnx", "visual")
    _tiny_onnx(tmp_path / "textual" / "model.onnx", "textual")
    be = OnnxClip(tmp_path)
    assert be.dim == 512 and be.txt_dtype == np.int32
    v = be.embed_images([Image.new("RGB", (400, 300), (200, 10, 10)), Image.new("RGB", (50, 80), (10, 10, 200))])
    assert v.shape == (2, 512) and np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    t = be.embed_text("a red car")
    assert t.shape == (512,) and abs(np.linalg.norm(t) - 1) < 1e-5
    with pytest.raises(FileNotFoundError):
        OnnxClip(tmp_path / "missing")


class _RangeHandler(http.server.BaseHTTPRequestHandler):
    data = {}

    def log_message(self, *a):
        pass

    def _send(self, body_only):
        data = self.data[self.path]
        rng = self.headers.get("Range")
        start = int(rng.split("=")[1].split("-")[0]) if rng else 0
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        if body_only:
            self.wfile.write(data[start:])

    def do_HEAD(self):
        self._send(False)

    def do_GET(self):
        self._send(True)


def test_download_resume_and_cancel(tmp_path):
    _RangeHandler.data = {"/a.bin": os.urandom(3_000_000), "/b.bin": os.urandom(1_500_000)}
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    files = [("visual/a.bin", base + "/a.bin", 1000), ("textual/b.bin", base + "/b.bin", 1000)]
    calls = {"n": 0}

    def cancel_after_two():
        calls["n"] += 1
        return calls["n"] > 2

    with pytest.raises(download.Cancelled):
        download.download_all(tmp_path, cancelled=cancel_after_two, files=files)
    part = tmp_path / "visual" / "a.bin.part"
    assert part.exists() and 0 < part.stat().st_size < 3_000_000
    seen = []
    download.download_all(tmp_path, progress=lambda d, t, n: seen.append((d, t)), files=files)
    assert (tmp_path / "visual" / "a.bin").read_bytes() == _RangeHandler.data["/a.bin"]
    assert (tmp_path / "textual" / "b.bin").read_bytes() == _RangeHandler.data["/b.bin"]
    assert seen[-1] == (4_500_000, 4_500_000) and not part.exists()
    assert download.model_ready(tmp_path, files)
    srv.shutdown()


class OneAtATime(StandIn):
    """Pretends to be a model file that can only do one picture per call."""
    model_id = "one-at-a-time"

    def embed_images(self, images):
        if len(images) != 1:
            raise RuntimeError("batch size must be 1")
        return super().embed_images(images)


class Broken(StandIn):
    model_id = "broken"

    def embed_images(self, images):
        raise RuntimeError("model exploded")


def test_model_that_refuses_batches_still_works(tmp_path):
    make_images(tmp_path / "pics")
    lib, be = Library(tmp_path / "db.sqlite"), OneAtATime()
    lib.add_folder(str(tmp_path / "pics"))
    todo, _ = lib.plan(be.model_id)
    done, failed = lib.index(todo, be)
    assert done == 6 and failed == 1


def test_model_failure_is_reported_and_not_remembered(tmp_path):
    make_images(tmp_path / "pics")
    lib = Library(tmp_path / "db.sqlite")
    lib.add_folder(str(tmp_path / "pics"))
    todo, _ = lib.plan("broken")
    lib.index(todo, Broken())
    assert lib.model_failed and "exploded" in lib.last_error
    todo2, _ = lib.plan("broken")
    assert len(todo2) == 7          # nothing was marked as done, so the next scan tries again


def test_file_name_words_boost(tmp_path):
    make_images(tmp_path / "pics")
    lib, be = Library(tmp_path / "db.sqlite"), StandIn()
    lib.add_folder(str(tmp_path / "pics"))
    lib.index(lib.plan(be.model_id)[0], be)
    plain = dict(lib.search(be.embed_text("red"), be.model_id, top_k=10))
    boosted = dict(lib.search(be.embed_text("red"), be.model_id, top_k=10, words=["red"]))
    k = next(p for p in plain if os.path.basename(p).startswith("red"))
    assert boosted[k] > plain[k]


def test_theme_switches_between_light_and_dark(tmp_path):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QPalette
    from pixelphrase import theme
    app = QApplication.instance() or QApplication([])
    seen = []
    theme.bus.changed.connect(seen.append)
    theme.apply("light")
    light_bg = app.palette().color(QPalette.Window).lightness()
    theme.apply("dark")
    assert theme.is_dark() and app.palette().color(QPalette.Window).lightness() < 80 < light_bg
    theme.apply("light")
    assert not theme.is_dark() and True in seen and False in seen
    theme.apply("nonsense")           # unknown values fall back to 'system', never crash
