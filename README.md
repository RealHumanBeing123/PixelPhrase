# PixelPhrase

Find pictures on your own computer by describing them. Type "dog running on a beach at sunset" and PixelPhrase shows
the matching photos from the folders you chose. You can also drop a picture on the window to find similar ones.

It works by using a small AI model (CLIP) that understands both pictures and words. The model runs on your computer.
Your pictures are never uploaded anywhere. After the one-time model download it works with no internet connection.

## What it does

- Search by describing a picture in plain words.
- "More like this" (button, right-click menu, or drop any picture on the window) finds similar pictures.
- Add as many folders as you like. Sub-folders are included.
- Shows large previews, opens the picture, shows it in its folder, copies the picture or its path.
- Remembers what it has already read. Later scans only read new or changed pictures and forget deleted ones.
- You can search while it is still reading a big folder.
- Reads JPG, PNG, GIF, BMP, WebP and TIFF. iPhone .heic photos work if you also install `pillow-heif`.

## Dark mode

Open **View > Theme** and choose *Same as Windows* (default), *Light* or *Dark*. PixelPhrase remembers your choice and, with *Same as Windows*, switches by itself when Windows changes between light and dark.

## How to run it (Windows)

1. You do not need to install the right Python yourself. If your computer has Python 3.11 to 3.14, it is used. If you only
   have a newer one (such as 3.15, which some libraries do not support yet), `install_and_run.bat` downloads a
   private copy of Python 3.12 (about 30 MB, no admin rights, your own Python is untouched). It needs internet once.
2. Double-click `install_and_run.bat` the first time. It installs what is needed and starts PixelPhrase.
3. Next time, double-click `run_pixelphrase.bat`.

To make a normal program (`PixelPhrase.exe`), double-click `build_exe.bat`. The finished program appears in
`dist\PixelPhrase`. You can copy that whole folder anywhere.

On the first start PixelPhrase asks to download the model (about 600 MB, once). If you already have the model files,
choose "I already have the files" and pick the folder that contains `visual\model.onnx` and `textual\model.onnx`.

## Using it

1. Click "Add folder…" and pick a folder of pictures. PixelPhrase starts reading them. The first time can take a while:
   big folders take longer (it is much faster on a computer with more CPU cores).
2. Type a description and press Enter. Results appear best-first.
3. Click a result to see it larger. Double-click opens it.

Search results get a small boost when the file or folder name contains a word you typed, so a folder called "Beach trip"
helps for "beach".

If something goes wrong while reading pictures, PixelPhrase now shows a message with the reason instead of staying silent,
and pictures that failed are tried again at the next scan. At start-up it also does a quick self-check of the model
and warns you if the model files look wrong or damaged (then use Help > Set up model… to download them again).

Tips: describe what is in the picture ("two kids building a sandcastle"). Short phrases work well. You can say things
like colours, places, objects, and moods. It does not read text inside pictures very well.

## Where it keeps its files

Index and downloaded model: `%APPDATA%\PixelPhrase` (set the `PIXELPHRASE_HOME` environment variable to move it).
Nothing is written into your picture folders. To start over, close PixelPhrase and delete that folder.

## Command line (optional)

    python -m pixelphrase index "C:\Pictures"
    python -m pixelphrase search "red car in the snow" -n 10
    python -m pixelphrase status

## How well does it work?
Tested with a real CLIP model (the same kind as the one PixelPhrase downloads, not byte-for-byte the same file) on about 340
labelled clothing photos: searching "shoes" put 26 shoes in the top 30 (there were 26 in total), "dress" 28 of 30,
"shorts" 23 of 30, "skirt" 12 of 30 (12 in total). I could not test the exact model file PixelPhrase downloads, because
that site is blocked where I work. Not tested on a real Windows PC.

Screenshots

<img width="1920" height="1051" alt="pp5" src="https://github.com/user-attachments/assets/c83bd33a-72c3-4cf4-8af8-78afdcb28a72" />

<img width="1153" height="367" alt="pp6" src="https://github.com/user-attachments/assets/ff1f8ffb-6cb6-4a8b-8a52-f3db47711eff" />

## Tests

    pip install -r requirements-dev.txt
    python -m pytest tests -q

The tests use a tiny stand-in model, so they run without the download. The real model is not part of the tests.

## Notes

- Speed: reading pictures is the slow part. A GPU is not required. If you install `onnxruntime-directml` instead of
  `onnxruntime` (Windows), or `onnxruntime-gpu` (NVIDIA), PixelPhrase uses it automatically.
- The model comes from the Immich project's ONNX export of OpenAI CLIP ViT-B/32. If that download address ever changes,
  edit `BASE` in `pixelphrase/download.py`.
- Like any AI search, results are suggestions and can be wrong. Unusual or very specific requests may return near misses.

Licences: see `LICENSE` (MIT). The tokenizer and vocabulary come from OpenAI CLIP / OpenCLIP (MIT).
