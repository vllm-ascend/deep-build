#!/usr/bin/env python3
"""Fetch pinned upstream repositories and required submodules from manifest.json."""

import argparse
import subprocess
from pathlib import Path

from common import MANIFEST_PATH, load_manifest, run


def _git_out(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-c", "safe.directory=*", "-C", str(repo), *args], text=True).strip()


def verify_repo(commit: str, dst: Path, submodules: list[str]) -> None:
    if not (dst / ".git").exists():
        raise FileNotFoundError(f"Missing pre-populated git repo: {dst}")
    head = _git_out(dst, "rev-parse", "HEAD")
    if head != commit:
        raise RuntimeError(f"{dst.name}: HEAD={head}, expected pinned commit {commit}")
    dirty = _git_out(dst, "status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise RuntimeError(f"{dst.name}: dirty tracked files in pre-populated repo:\n{dirty}")
    for sub in submodules:
        sub_dir = dst / sub
        if not sub_dir.exists() or not (sub_dir / ".git").exists():
            raise FileNotFoundError(f"{dst.name}: missing git submodule checkout at {sub_dir}")
        tree_line = _git_out(dst, "ls-tree", "HEAD", sub)
        parts = tree_line.split()
        if len(parts) < 3 or parts[1] != "commit":
            raise RuntimeError(f"{dst.name}: unable to resolve gitlink SHA for submodule {sub}: {tree_line!r}")
        expected_sub_sha = parts[2]
        actual_sub_sha = _git_out(sub_dir, "rev-parse", "HEAD")
        if actual_sub_sha != expected_sub_sha:
            raise RuntimeError(
                f"{dst.name}/{sub}: HEAD={actual_sub_sha}, expected gitlink commit {expected_sub_sha}"
            )
        sub_dirty = _git_out(sub_dir, "status", "--porcelain", "--untracked-files=no")
        if sub_dirty:
            raise RuntimeError(f"{dst.name}/{sub}: dirty tracked files:\n{sub_dirty}")


def fetch_repo(repo_url: str, commit: str, dst: Path, submodules: list[str]) -> None:
    if dst.exists() and (dst / ".git").exists():
        run(["git", "-C", str(dst), "fetch", "--depth", "1", "origin", commit])
        run(["git", "-C", str(dst), "checkout", "--force", commit])
    else:
        dst.mkdir(parents=True, exist_ok=True)
        run(["git", "-C", str(dst), "init", "-q"])
        run(["git", "-C", str(dst), "remote", "add", "origin", repo_url])
        run(["git", "-C", str(dst), "fetch", "--depth", "1", "origin", commit])
        run(["git", "-C", str(dst), "checkout", "--force", commit])

    if submodules:
        run(["git", "-C", str(dst), "submodule", "update", "--init", "--depth", "1", "--", *submodules])


PKG_SOURCES = {
    "deep-gemm-ascend": ("DeepGEMM-Ascend",),
    "deep-ep-ascend": ("DeepEP-Ascend",),
    "deep-select-ascend": ("DeepSelect",),
    "flash-mla-ascend": ("FlashMLA", "DeepInfer"),
    "tile-kernels": ("TileKernels",),
    "deep-jit-cache-a5": (
        "DeepGEMM-Ascend",
        "DeepEP-Ascend",
        "DeepSelect",
        "FlashMLA",
        "TileKernels",
        "DeepInfer",
    ),
}


def selected_folders(packages: str) -> set[str]:
    """Map a comma-separated package list to the source folders that must be fetched."""
    if not packages.strip():
        return set().union(*PKG_SOURCES.values())
    wanted = {p.strip() for p in packages.split(",") if p.strip()}
    unknown = wanted - PKG_SOURCES.keys()
    if unknown:
        raise SystemExit(f"Unknown package(s): {sorted(unknown)}; valid: {sorted(PKG_SOURCES)}")
    folders: set[str] = set()
    for pkg in wanted:
        folders.update(PKG_SOURCES[pkg])
    return folders


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    p.add_argument("--src-dir", type=Path, required=True)
    p.add_argument("--packages", default="", help="Comma-separated packages to fetch (empty = all six)")
    p.add_argument("--verify-only", action="store_true", help="Offline mode: verify existing SRC_DIR matches pinned commits")
    args = p.parse_args()

    manifest = load_manifest(args.manifest.resolve())
    src_dir = args.src_dir.resolve()
    if not args.verify_only:
        src_dir.mkdir(parents=True, exist_ok=True)

    folders = selected_folders(args.packages)
    pkgs = manifest["packages"]
    mapping = {
        "DeepGEMM-Ascend": pkgs["deep-gemm-ascend"],
        "DeepEP-Ascend": pkgs["deep-ep-ascend"],
        "DeepSelect": pkgs["deep-select-ascend"],
        "FlashMLA": pkgs["flash-mla-ascend"],
        "TileKernels": pkgs["tile-kernels"],
    }
    fetched = 0
    for folder, spec in mapping.items():
        if folder not in folders:
            continue
        if args.verify_only:
            verify_repo(spec["commit"], src_dir / folder, spec.get("submodules", []))
        else:
            fetch_repo(spec["repo"], spec["commit"], src_dir / folder, spec.get("submodules", []))
        fetched += 1

    if "DeepInfer" in folders:
        fmla = pkgs["flash-mla-ascend"]
        if args.verify_only:
            verify_repo(fmla["deepinfer_commit"], src_dir / "DeepInfer", [])
        else:
            fetch_repo(fmla["deepinfer_repo"], fmla["deepinfer_commit"], src_dir / "DeepInfer", [])
        fetched += 1

    verb = "Verified" if args.verify_only else "Fetched"
    print(f"{verb} {fetched} pinned upstream source(s) in {src_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
