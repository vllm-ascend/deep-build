#!/usr/bin/env python3
"""Build pure-Python tile_kernels wheel with upstream commit hash version."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from common import load_manifest, package_version, run


def build(src_dir: Path, out_dir: Path, patch_rev: str = "") -> Path:
    manifest = load_manifest()
    spec = manifest["packages"]["tile-kernels"]
    commit = subprocess.check_output(["git", "-C", str(src_dir), "rev-parse", "HEAD"], text=True).strip()
    version = package_version(manifest, spec["base_version"], commit, patch_rev)

    out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["SETUPTOOLS_SCM_PRETEND_VERSION_FOR_TILE_KERNELS"] = version
    with tempfile.TemporaryDirectory(prefix="build-tilekernels-") as tmp:
        checkout = Path(tmp) / "src"
        shutil.copytree(src_dir, checkout, ignore=shutil.ignore_patterns(".git", "build", "*.egg-info"))
        run(
            [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "--wheel-dir", str(out_dir), "."],
            cwd=checkout,
            env=env,
        )
    built = sorted(out_dir.glob("tile_kernels-*.whl"), key=lambda p: p.stat().st_mtime)
    print(f"Built wheel: {built[-1]}", flush=True)
    return built[-1]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--patch-rev", default="")
    args = p.parse_args()
    build(args.src.resolve(), args.out.resolve(), args.patch_rev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
