#!/usr/bin/env python3
"""Download Open Image Denoise weights (Apache-2.0) from RenderKit/oidn-weights."""

import argparse
import http.client
import os
import sys
import tempfile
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


def download(name):
    request = urllib.request.Request(URL.format(name), headers={"User-Agent": "pbrt-r4"})
    with urllib.request.urlopen(request) as response:
        if response.status != 200:
            raise RuntimeError(f"unexpected HTTP status {response.status}")
        length = response.headers.get("Content-Length")
        if length is None:
            raise RuntimeError("no Content-Length in the response")
        data = response.read()
    if len(data) != int(length):
        raise RuntimeError(f"incomplete download ({len(data)} of {length} bytes)")
    if not data.startswith(MAGIC):
        raise RuntimeError("not a tza file")
    return data


def fetch(name, directory):
    data = download(name)
    target = directory / f"{name}.tza"
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".partial", delete=False) as file:
        partial = Path(file.name)
    try:
        partial.write_bytes(data)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    print(f"{target} ({len(data)} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=DEFAULT_WEIGHTS, help="weight names without .tza")
    parser.add_argument("--dir", type=Path, default=default_directory(), help="output directory")
    args = parser.parse_args()
    try:
        args.dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        sys.exit(f"{args.dir}: {error}")
    for name in args.names:
        try:
            fetch(name, args.dir)
        except (OSError, RuntimeError, http.client.HTTPException) as error:
            sys.exit(f"{name}: {error}")


if __name__ == "__main__":
    main()
