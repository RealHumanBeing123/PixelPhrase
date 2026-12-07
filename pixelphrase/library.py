"""The picture library: remembers which folders you added and the numbers computed for each picture."""
import io
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".jpe", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
try:  # optional: iPhone photos
    import pillow_heif
    pillow_heif.register_heif_opener()
    IMAGE_EXTS |= {".heic", ".heif"}
except Exception:
    pass
SKIP_DIRS = {"$recycle.bin", "system volume information", "node_modules", "__pycache__"}
THUMB = 256
Image.MAX_IMAGE_PIXELS = None  # big scans are fine


def load_image(path, draft=(448, 448)):
    """Open a picture the way a person sees it (rotation applied). Returns an RGB image."""
    im = Image.open(path)
    if im.format == "JPEG":
        im.draft("RGB", draft)  # decode JPEGs at reduced size: much faster
    im = ImageOps.exif_transpose(im)
    if getattr(im, "is_animated", False):
        im.seek(0)
    return im.convert("RGB")


def find_images(folder):
    """All picture files under a folder (skips hidden and system folders)."""
    stack = [folder]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            n = e.name.lower()
                            if not n.startswith(".") and n not in SKIP_DIRS:
                                stack.append(e.path)
                        elif os.path.splitext(e.name)[1].lower() in IMAGE_EXTS:
                            yield e.path
                    except OSError:
                        continue
        except OSError:
            continue


class Library:
    def __init__(self, db_file):
        self.db_file = str(db_file)
        self._lock = threading.Lock()
        self._cache = None  # (version, model_id, paths, matrix)
        self._version = 0
        self.last_error = None   # last problem the AI model had while reading pictures (shown to the user)
        with self._conn() as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS folders(path TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS images(
                    path TEXT PRIMARY KEY, folder TEXT, mtime REAL, size INTEGER, w INTEGER, h INTEGER,
                    model TEXT, emb BLOB, thumb BLOB);
                CREATE INDEX IF NOT EXISTS images_folder ON images(folder);
            """)

    def _conn(self):
        c = sqlite3.connect(self.db_file, timeout=30)
        c.execute("PRAGMA journal_mode=WAL")
        return c

    # ---- folders
    def folders(self):
        with self._conn() as c:
            return [r[0] for r in c.execute("SELECT path FROM folders ORDER BY path")]

    def add_folder(self, path):
        path = os.path.abspath(path)
        with self._conn() as c:
            c.execute("INSERT OR IGNORE INTO folders VALUES(?)", (path,))
        return path

    def remove_folder(self, path):
        with self._conn() as c:
            c.execute("DELETE FROM folders WHERE path=?", (path,))
            c.execute("DELETE FROM images WHERE folder=?", (path,))
        self._version += 1

    def stats(self, model_id=None):
        with self._conn() as c:
            total = c.execute("SELECT COUNT(*) FROM images").fetchone()[0]
            ok = c.execute("SELECT COUNT(*) FROM images WHERE emb IS NOT NULL" + (" AND model=?" if model_id else ""),
                           (model_id,) if model_id else ()).fetchone()[0]
        return {"total": total, "searchable": ok}

    # ---- scanning
    def plan(self, model_id):
        """Compare disk with the library. Returns (to_index [(path, folder)], removed_count)."""
        folders = self.folders()
        with self._conn() as c:
            # pictures with no numbers (unreadable, or the model failed earlier) are tried again, so an old failure never sticks
            known = {r[0]: (r[1], r[2], r[3]) for r in c.execute("SELECT path, mtime, size, model FROM images WHERE emb IS NOT NULL")}
        seen, todo = set(), []
        for folder in folders:
            for p in find_images(folder):
                if p in seen:
                    continue
                seen.add(p)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                k = known.get(p)
                if k is None or abs(k[0] - st.st_mtime) > 1e-6 or k[1] != st.st_size or k[2] != model_id:
                    todo.append((p, folder))
        gone = [p for p in known if p not in seen]
        if gone:
            with self._conn() as c:
                c.executemany("DELETE FROM images WHERE path=?", [(p,) for p in gone])
            self._version += 1
        return todo, len(gone)

    def index(self, todo, backend, progress=None, cancelled=lambda: False, batch=16, workers=4):
        """Compute and save numbers + thumbnails. Returns (done, failed)."""
        done = failed = 0
        self.last_error = None
        self.model_failed = False

        def prep(item):
            p, folder = item
            try:
                st = os.stat(p)
                im = load_image(p)
                w, h = im.size
                t = im.copy()
                t.thumbnail((THUMB, THUMB))
                buf = io.BytesIO()
                t.save(buf, "JPEG", quality=82)
                return (p, folder, st.st_mtime, st.st_size, w, h, im, buf.getvalue())
            except Exception:
                try:
                    st = os.stat(p)
                    return (p, folder, st.st_mtime, st.st_size, 0, 0, None, None)
                except OSError:
                    return None

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i in range(0, len(todo), batch):
                if cancelled():
                    break
                items = [r for r in pool.map(prep, todo[i:i + batch]) if r]
                good = [r for r in items if r[6] is not None]
                bad = [r for r in items if r[6] is None]
                rows = []
                if good:
                    embs = self._embed_safely(backend, good)
                    if embs is None:                       # the model itself failed on every picture: stop, do not mark them bad
                        self.model_failed = True
                        break
                    for r, e in zip(good, embs):
                        if e is None:
                            bad.append(r)
                        else:
                            rows.append((r[0], r[1], r[2], r[3], r[4], r[5], backend.model_id, e.astype(np.float16).tobytes(), r[7]))
                for r in bad:  # unreadable pictures are listed (without numbers) and tried again next scan
                    rows.append((r[0], r[1], r[2], r[3], 0, 0, backend.model_id, None, None))
                with self._conn() as c:
                    c.executemany("INSERT OR REPLACE INTO images VALUES(?,?,?,?,?,?,?,?,?)", rows)
                self._version += 1
                done += sum(1 for r in rows if r[7] is not None)
                failed += len(bad)
                if progress:
                    progress(min(i + batch, len(todo)), len(todo))
        return done, failed

    def _embed_safely(self, backend, good):
        """Embeddings for a batch. If the batch fails, try each picture alone. Returns a list (None for a picture that
        failed) or None if the model failed on every picture."""
        try:
            return list(backend.embed_images([r[6] for r in good]))
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
        out, ok = [], 0
        for r in good:
            try:
                out.append(backend.embed_images([r[6]])[0])
                ok += 1
            except Exception as e:
                self.last_error = f"{type(e).__name__}: {e}"
                out.append(None)
        if ok == 0:
            return None
        self.last_error = None
        return out

    # ---- searching
    def _matrix(self, model_id):
        with self._lock:
            if self._cache and self._cache[0] == self._version and self._cache[1] == model_id:
                return self._cache[2], self._cache[3], self._cache[4]
            with self._conn() as c:
                rows = c.execute("SELECT path, folder, emb FROM images WHERE emb IS NOT NULL AND model=?", (model_id,)).fetchall()
            if rows:
                mat = np.stack([np.frombuffer(r[2], dtype=np.float16) for r in rows]).astype(np.float32)
            else:
                mat = np.zeros((0, 1), dtype=np.float32)
            paths = [r[0] for r in rows]
            folders = [r[1] for r in rows]
            self._cache = (self._version, model_id, paths, folders, mat)
            return paths, folders, mat

    STOP = {"the", "and", "with", "for", "from", "that", "this", "photo", "picture", "image", "pic", "img"}
    NAME_BONUS = 0.04   # added to the score when the file or folder name contains a word you typed

    def search(self, vec, model_id, top_k=200, folder=None, min_score=None, words=None):
        """Best matches for a query vector. Returns [(path, score)], best first.
        words: the words you typed. A picture whose file or folder name contains one gets a small boost."""
        paths, folders, mat = self._matrix(model_id)
        if not paths:
            return []
        scores = mat @ np.asarray(vec, dtype=np.float32)
        ws = [w for w in (words or []) if len(w) >= 3 and w not in self.STOP]
        if ws:
            low = [p.lower() for p in paths]
            hit = np.array([sum(1 for w in ws if w in p) / len(ws) for p in low], dtype=np.float32)
            scores = scores + self.NAME_BONUS * hit
        idx = np.arange(len(paths))
        if folder:
            keep = np.array([f == folder for f in folders])
            idx = idx[keep]
            scores = scores[keep]
        if min_score is not None:
            keep = scores >= min_score
            idx, scores = idx[keep], scores[keep]
        order = np.argsort(-scores)[:top_k]
        return [(paths[idx[o]], float(scores[o])) for o in order]

    def embedding(self, path, model_id):
        with self._conn() as c:
            r = c.execute("SELECT emb FROM images WHERE path=? AND model=? AND emb IS NOT NULL", (path, model_id)).fetchone()
        return np.frombuffer(r[0], dtype=np.float16).astype(np.float32) if r else None

    def thumb(self, path):
        with self._conn() as c:
            r = c.execute("SELECT thumb FROM images WHERE path=?", (path,)).fetchone()
        return r[0] if r else None

    def info(self, path):
        with self._conn() as c:
            r = c.execute("SELECT w, h, size, mtime FROM images WHERE path=?", (path,)).fetchone()
        return {"w": r[0], "h": r[1], "size": r[2], "mtime": r[3]} if r else None
