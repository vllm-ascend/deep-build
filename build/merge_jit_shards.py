#!/usr/bin/env python3
"""Merge per-core-config JIT cache shards into a unified dist/work directory.

Each shard is a directory or ``.tar`` archive containing ``dg_jit/``,
``tilelang/``, and ``ep_jit/`` subdirectories produced by a single-config run of
``BUILD_STAGE=precompile-jit scripts/build_all.sh``.

Identical kernel hashes deduplicate cleanly across shards, and the three
per-subsystem ``manifest.json`` files are recomputed from the merged files on
disk plus the ordered union of shard metadata so ``pack_cache.py`` and
``tests/test_cache_integrity.py`` see the exact same structure as a serial run.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import tempfile
from collections import Counter
from pathlib import Path


def _copy_tree_merge(src: Path, dst: Path) -> None:
    if not src.is_dir():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if ".staging" in rel.parts:
            continue
        target = dst / rel
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(path, target)


def _merge_core_configs(manifests: list[dict]) -> list[list[int]]:
    seen: set[tuple[int, int]] = set()
    merged: list[list[int]] = []
    for m in manifests:
        for pair in m.get("core_configs", []):
            key = (int(pair[0]), int(pair[1]))
            if key not in seen:
                seen.add(key)
                merged.append([key[0], key[1]])
    return merged


def _merge_dg_manifest(manifests: list[dict], dg_dir: Path) -> dict:
    base = dict(manifests[0])
    committed = sorted((dg_dir / "cache").glob("*/.committed"))
    by_family = Counter(p.parent.name.split(".", 1)[0] for p in committed)
    ep_sizes = sorted({int(ep) for m in manifests for ep in m.get("covered_ep_sizes", [])})
    base["core_configs"] = _merge_core_configs(manifests)
    base["kernel_count"] = len(committed)
    base["kernel_counts_by_family"] = dict(sorted(by_family.items()))
    if "kernels" in base:
        base["kernels"] = sorted(p.parent.name for p in committed)
    if ep_sizes:
        base["covered_ep_sizes"] = ep_sizes
    return base


def _merge_ep_manifest(manifests: list[dict], ep_dir: Path) -> dict:
    base = dict(manifests[0])
    committed = sorted((ep_dir / "cache").glob("*/.committed"))
    dp_sizes = sorted({int(dp) for m in manifests for dp in m.get("covered_dp_sizes", [])})
    base["core_configs"] = _merge_core_configs(manifests)
    base["kernel_count"] = len(committed)
    if "kernels" in base:
        base["kernels"] = sorted(p.parent.name for p in committed)
    if dp_sizes:
        base["covered_dp_sizes"] = dp_sizes
    return base


def _merge_tl_manifest(manifests: list[dict], tl_dir: Path) -> dict:
    base = dict(manifests[0])
    aibins = sorted(tl_dir.glob("*/ascend-binaries/*/*.aibin"))
    kernel_dirs = {ab.parents[2] for ab in aibins}
    compiled_groups: dict[str, int] = {}
    for m in manifests:
        for grp, cnt in (m.get("compiled_groups") or {}).items():
            compiled_groups[grp] = compiled_groups.get(grp, 0) + int(cnt)
    base["core_configs"] = _merge_core_configs(manifests)
    base["aibin_count"] = len(aibins)
    base["kernel_dir_count"] = len(kernel_dirs)
    if compiled_groups:
        base["compiled_groups"] = compiled_groups
    return base


def merge_shards(shards: list[Path], out_dir: Path) -> dict[str, int]:
    if not shards:
        raise ValueError("At least one shard is required")

    dg_out = out_dir / "dg_jit"
    ep_out = out_dir / "ep_jit"
    tl_out = out_dir / "tilelang"
    for d in (dg_out, ep_out, tl_out):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    dg_manifests: list[dict] = []
    ep_manifests: list[dict] = []
    tl_manifests: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="merge-jit-shards-") as tmp:
        tmp_root = Path(tmp)
        for idx, shard in enumerate(shards):
            if shard.is_dir():
                root = shard
            elif shard.is_file():
                root = tmp_root / f"shard_{idx}"
                root.mkdir(parents=True, exist_ok=True)
                with tarfile.open(shard, "r:*") as tf:
                    tf.extractall(root, filter="data")
            else:
                raise FileNotFoundError(f"Shard not found: {shard}")

            for sub, target_dir, bucket in (
                ("dg_jit", dg_out, dg_manifests),
                ("ep_jit", ep_out, ep_manifests),
                ("tilelang", tl_out, tl_manifests),
            ):
                src_sub = root / sub
                manifest_file = src_sub / "manifest.json"
                if not manifest_file.is_file():
                    raise FileNotFoundError(f"Missing {sub}/manifest.json in shard {shard}")
                bucket.append(json.loads(manifest_file.read_text(encoding="utf-8")))
                _copy_tree_merge(src_sub, target_dir)

    merged_dg = _merge_dg_manifest(dg_manifests, dg_out)
    merged_ep = _merge_ep_manifest(ep_manifests, ep_out)
    merged_tl = _merge_tl_manifest(tl_manifests, tl_out)

    (dg_out / "manifest.json").write_text(json.dumps(merged_dg, indent=2) + "\n", encoding="utf-8")
    (ep_out / "manifest.json").write_text(json.dumps(merged_ep, indent=2) + "\n", encoding="utf-8")
    (tl_out / "manifest.json").write_text(json.dumps(merged_tl, indent=2) + "\n", encoding="utf-8")

    counts = {
        "dg_jit": merged_dg["kernel_count"],
        "tilelang": merged_tl["aibin_count"],
        "ep_jit": merged_ep["kernel_count"],
    }
    print(
        f"[merge] merged {len(shards)} shards into {out_dir}: "
        f"dg_jit={counts['dg_jit']}, tilelang={counts['tilelang']}, ep_jit={counts['ep_jit']}, "
        f"core_configs={merged_dg['core_configs']}",
        flush=True,
    )
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, action="append", required=True, help="Shard directory or tarball")
    parser.add_argument("--out", type=Path, required=True, help="Merged work directory (dist/work)")
    args = parser.parse_args(argv)
    merge_shards(args.shard, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
