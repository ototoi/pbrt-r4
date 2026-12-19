#!/usr/bin/env python3
"""Download Open Image Denoise weights (Apache-2.0) from RenderKit/oidn-weights."""

import argparse
import hashlib
import http.client
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

# The oidn-weights revision OIDN v2.3.3 uses, which src/util/denoise/oidn.rs follows.
REVISION = "28883d1769d5930e13cf7f1676dd852bd81ed9e7"
URL = "https://github.com/RenderKit/oidn-weights/raw/" + REVISION + "/{}.tza"
SHA256 = {
    "rt_hdr_alb_nrm": "e586ef2ff48d7fbb7611986405220ed8fc5c13ca79bfc40be4dc742fbf959e1a",
    "rt_hdr_calb_cnrm": "d0057057bd76c64e3e67b449728ef8f4fd2f11ccfb74c1e59b9d50dafd50ee0e",
}
DEFAULT_WEIGHTS = list(SHA256)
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
    expected = SHA256.get(name)
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError("SHA-256 does not match the pinned weights")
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
