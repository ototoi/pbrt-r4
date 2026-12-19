#!/usr/bin/env python3
"""Download Open Image Denoise weights (Apache-2.0) from RenderKit/oidn-weights."""

import argparse
import os
import sys
import urllib.request
from pathlib import Path

URL = "https://github.com/RenderKit/oidn-weights/raw/refs/heads/master/{}.tza"
DEFAULT_WEIGHTS = ["rt_hdr_alb_nrm", "rt_hdr_calb_cnrm"]
MAGIC = b"\xd7\x41"


def default_directory():
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "pbrt-r4" / "oidn-weights"


def fetch(name, directory):
    target = directory / f"{name}.tza"
    request = urllib.request.Request(URL.format(name), headers={"User-Agent": "pbrt-r4"})
    with urllib.request.urlopen(request) as response:
        data = response.read()
    if not data.startswith(MAGIC):
        raise RuntimeError(f"{name}.tza is not a tza file")
    partial = target.with_suffix(".tza.partial")
    partial.write_bytes(data)
    partial.replace(target)
    print(f"{target} ({len(data)} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=DEFAULT_WEIGHTS, help="weight names without .tza")
    parser.add_argument("--dir", type=Path, default=default_directory(), help="output directory")
    args = parser.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        try:
            fetch(name, args.dir)
        except (OSError, RuntimeError) as error:
            sys.exit(f"{name}: {error}")


if __name__ == "__main__":
    main()
