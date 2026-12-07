"""The AI part: turns pictures and sentences into lists of numbers that can be compared.

A picture and a sentence that describe the same thing end up with similar numbers (CLIP model).
"""
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .tokenizer import SimpleTokenizer

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
SIZE = 224


def _normalize(m):
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


def preprocess(img):
    """PIL image -> float array shaped (3, 224, 224), the way CLIP expects it."""
    img = img.convert("RGB")
    w, h = img.size
    scale = SIZE / min(w, h)
    nw, nh = max(SIZE, round(w * scale)), max(SIZE, round(h * scale))
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - SIZE) // 2, (nh - SIZE) // 2
    img = img.crop((left, top, left + SIZE, top + SIZE))
    a = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return a.transpose(2, 0, 1)


class Backend:
    """Base class. model_id is saved with each picture so a different model re-indexes."""
    model_id = "base"
    dim = 0

    def embed_images(self, images):
        raise NotImplementedError

    def embed_text(self, text):
        raise NotImplementedError


class OnnxClip(Backend):
    """CLIP ViT-B/32 running with ONNX Runtime (CPU, or GPU if a GPU build of onnxruntime is installed)."""
    model_id = "clip-vit-b32-openai-onnx"

    def __init__(self, model_dir, threads=0):
        import onnxruntime as ort
        d = Path(model_dir)
        vis, txt = d / "visual" / "model.onnx", d / "textual" / "model.onnx"
        for p in (vis, txt):
            if not p.is_file():
                raise FileNotFoundError(f"Model file missing: {p}")
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = int(threads)
        prefer = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
        avail = ort.get_available_providers()
        providers = [p for p in prefer if p in avail] or avail
        self.providers = providers
        self.vis = ort.InferenceSession(str(vis), opts, providers=providers)
        self.txt = ort.InferenceSession(str(txt), opts, providers=providers)
        v_in = self.vis.get_inputs()[0]
        self.vis_in = v_in.name
        self.vis_dtype = np.float16 if "float16" in v_in.type else np.float32
        b0 = v_in.shape[0] if v_in.shape else None
        # Some model files can only do one picture per call (batch size fixed at 1). Then we feed pictures one by one.
        self.vis_batch = b0 if isinstance(b0, int) and b0 > 0 else 0
        t_in = self.txt.get_inputs()[0]
        self.txt_in = t_in.name
        self.txt_dtype = np.int64 if "int64" in t_in.type else np.int32
        self.tok = SimpleTokenizer()
        self.dim = int(np.asarray(self.embed_text("test")).shape[-1])

    def _run_images(self, arrs):
        batch = np.stack(arrs).astype(self.vis_dtype)
        out = self.vis.run(None, {self.vis_in: batch})[0]
        return np.asarray(out, dtype=np.float32).reshape(len(arrs), -1)

    def embed_images(self, images):
        arrs = [preprocess(im) for im in images]
        step = self.vis_batch or len(arrs)
        try:
            out = np.concatenate([self._run_images(arrs[i:i + step]) for i in range(0, len(arrs), step)])
        except Exception:
            if len(arrs) == 1:
                raise
            # the model refused a batch: try the pictures one at a time
            self.vis_batch = 1
            out = np.concatenate([self._run_images(arrs[i:i + 1]) for i in range(len(arrs))])
        return _normalize(out)

    def _embed_ids(self, text):
        ids = np.array([self.tok(text)], dtype=self.txt_dtype)
        out = self.txt.run(None, {self.txt_in: ids})[0]
        return _normalize(np.asarray(out, dtype=np.float32).reshape(1, -1))[0]

    # Sentences like "a photo of a dog" match pictures better than a bare word like "dog", because that is how the
    # model was trained. Using both and averaging is steadier than either alone.
    TEMPLATES = ("{}", "a photo of {}", "a picture showing {}")

    def embed_text(self, text, templates=None):
        text = " ".join(text.split())
        vecs = [self._embed_ids(t.format(text)) for t in (templates or self.TEMPLATES)]
        return _normalize(np.mean(vecs, axis=0, keepdims=True))[0]

    def self_check(self):
        """Quick sanity test with plain colour squares. Returns (ok, message). Catches a broken or wrong model file."""
        cols = {"red": (230, 20, 20), "green": (20, 200, 40), "blue": (20, 40, 230)}
        ims = [Image.new("RGB", (256, 256), c) for c in cols.values()]
        v = self.embed_images(ims)
        t = np.stack([self.embed_text(f"a {n} square") for n in cols])
        if not (np.isfinite(v).all() and np.isfinite(t).all()):
            return False, "The model produced invalid numbers."
        right = int(sum(np.argmax(t @ v[i]) == i for i in range(3)))
        if right < 2:
            return False, "The model did not tell red, green and blue squares apart. The model files may be damaged or the wrong ones."
        return True, "ok"


class StandIn(Backend):
    """A tiny pretend model that only understands colour words. Used for tests and the demo, never for real searching."""
    model_id = "standin-colour"
    dim = 6
    WORDS = {"red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1), "yellow": (1, 1, 0), "white": (1, 1, 1),
             "black": (0, 0, 0), "cyan": (0, 1, 1), "magenta": (1, 0, 1)}

    @staticmethod
    def _vec(rgb):
        r, g, b = rgb
        return np.array([r, g, b, 1 - r, 1 - g, 1 - b], dtype=np.float32)

    def embed_images(self, images):
        out = []
        for im in images:
            a = np.asarray(im.convert("RGB").resize((16, 16)), dtype=np.float32) / 255.0
            out.append(self._vec(a.reshape(-1, 3).mean(axis=0)))
        return _normalize(np.stack(out))

    def embed_text(self, text):
        found = [self.WORDS[w] for w in text.lower().replace(",", " ").split() if w in self.WORDS]
        if not found:
            return np.zeros(self.dim, dtype=np.float32)
        return _normalize(self._vec(np.mean(found, axis=0)))


def load_backend(model_dir, threads=0):
    """Real model, unless PIXELPHRASE_STANDIN=1 is set (tests only)."""
    if os.environ.get("PIXELPHRASE_STANDIN") == "1":
        return StandIn()
    return OnnxClip(model_dir, threads)
