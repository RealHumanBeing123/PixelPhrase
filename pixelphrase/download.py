"""Downloads the CLIP model files once. After that PixelPhrase never needs the internet."""
import os
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/immich-app/ViT-B-32__openai/resolve/main/"
# (path inside the model folder, download address, smallest believable size in bytes)
FILES = [
    ("visual/model.onnx", BASE + "visual/model.onnx", 100_000_000),
    ("textual/model.onnx", BASE + "textual/model.onnx", 100_000_000),
]


class Cancelled(Exception):
    pass


def model_ready(model_dir, files=FILES):
    return all((Path(model_dir) / rel).is_file() and (Path(model_dir) / rel).stat().st_size >= lo for rel, _, lo in files)


def download_all(model_dir, progress=None, cancelled=lambda: False, files=FILES):
    """Download every missing file. Can resume a half-finished download.
    progress(done_bytes, total_bytes, file_name) is called as bytes arrive."""
    model_dir = Path(model_dir)
    sizes = {}
    for rel, url, _ in files:  # ask for sizes first so the progress bar is honest
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            sizes[rel] = int(r.headers.get("Content-Length", 0))
    total = sum(sizes.values())
    done = 0
    for rel, url, lo in files:
        dest = model_dir / rel
        if dest.is_file() and dest.stat().st_size == sizes[rel]:
            done += sizes[rel]
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        with urllib.request.urlopen(req, timeout=60) as r:
            if have and r.status != 206:  # server ignored the resume request: start over
                have = 0
            with open(part, "ab" if have else "wb") as f:
                got = have
                while True:
                    if cancelled():
                        raise Cancelled()
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    if progress:
                        progress(done + got, total, rel)
        if sizes[rel] and part.stat().st_size != sizes[rel]:
            raise IOError(f"{rel}: download incomplete ({part.stat().st_size} of {sizes[rel]} bytes). Run it again to resume.")
        os.replace(part, dest)
        done += sizes[rel]
    if progress:
        progress(total, total, "")
