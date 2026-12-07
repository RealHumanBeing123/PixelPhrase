"""Command-line use (also handy for testing):
    python -m pixelphrase index FOLDER [FOLDER ...]
    python -m pixelphrase search "a dog on a beach" [-n 10]
    python -m pixelphrase status
"""
import argparse
import sys

from . import paths
from .library import Library
from .model import load_backend


def main(argv):
    ap = argparse.ArgumentParser(prog="pixelphrase")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("index", help="add folders and index their pictures")
    a.add_argument("folders", nargs="+")
    s = sub.add_parser("search", help="find pictures by describing them")
    s.add_argument("query")
    s.add_argument("-n", type=int, default=10)
    sub.add_parser("status", help="show what is in the library")
    args = ap.parse_args(argv)
    lib = Library(paths.db_path())
    if args.cmd == "status":
        print("Folders:", *lib.folders(), sep="\n  ")
        print(lib.stats())
        return 0
    backend = load_backend(paths.model_dir())
    if args.cmd == "index":
        for f in args.folders:
            lib.add_folder(f)
        todo, gone = lib.plan(backend.model_id)
        print(f"{len(todo)} new or changed pictures, {gone} removed")
        done, failed = lib.index(todo, backend, lambda d, t: print(f"\r{d}/{t}", end="", flush=True))
        print(f"\nIndexed {done}, could not read {failed}")
    else:
        for path, score in lib.search(backend.embed_text(args.query), backend.model_id, top_k=args.n):
            print(f"{score:.3f}  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
