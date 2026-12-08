#!/usr/bin/env python3
"""Pack dg_jit, tilelang, and ep_jit precompiled caches into one versioned archive."""

import argparse
import json
import subprocess
import tarfile
from pathlib import Path

from common import MANIFEST_PATH, load_manifest


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dg-dir", type=Path, required=True)
    p.add_argument("--tl-dir", type=Path, required=True)
    p.add_argument("--ep-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Output directory or .tar.gz path")
    p.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = p.parse_args()

    repo_manifest = load_manifest(args.manifest.resolve())
    release_tag = repo_manifest["release_tag"]

    dg_dir = args.dg_dir.resolve()
    tl_dir = args.tl_dir.resolve()
    ep_dir = args.ep_dir.resolve()

    dg_manifest = json.loads((dg_dir / "manifest.json").read_text(encoding="utf-8"))
    tl_manifest = json.loads((tl_dir / "manifest.json").read_text(encoding="utf-8"))
    ep_manifest = json.loads((ep_dir / "manifest.json").read_text(encoding="utf-8"))

    bisheng_ver = subprocess.check_output(["bisheng", "--version"], text=True).strip().splitlines()[0]
    bundle_manifest = {
        "release_tag": release_tag,
        "target": repo_manifest["target"],
        "model_profile": repo_manifest["model_profile"],
        "bisheng_version": bisheng_ver,
        "upstream_commits": {
            pkg: spec["commit"] for pkg, spec in repo_manifest["packages"].items()
        },
        "deepinfer_commit": repo_manifest["packages"]["flash-mla-ascend"]["deepinfer_commit"],
        "counts": {
            "dg_jit": dg_manifest["kernel_count"],
            "tilelang": tl_manifest["aibin_count"],
            "ep_jit": ep_manifest["kernel_count"],
            "total": dg_manifest["kernel_count"] + tl_manifest["aibin_count"] + ep_manifest["kernel_count"],
        },
        "dg_jit_families": dg_manifest.get("kernel_counts_by_family", {}),
        "tilelang_groups": tl_manifest.get("compiled_groups", {}),
        "ep_jit_dp_sizes": ep_manifest.get("covered_dp_sizes", []),
    }

    import os
    import tempfile

    out = args.out.resolve()
    tarball = out if out.suffix == ".gz" else out / f"dsv41_jit_cache-{release_tag}.tar.gz"
    tarball.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".pack-cache-", dir=tarball.parent) as tmp:
        tmp_dir = Path(tmp)
        meta_tmp = tmp_dir / "manifest.json"
        meta_tmp.write_text(json.dumps(bundle_manifest, indent=2) + "\n", encoding="utf-8")
        stage_tar = tmp_dir / tarball.name
        with tarfile.open(stage_tar, "w:gz") as tf:
            tf.add(meta_tmp, arcname="manifest.json")
            tf.add(dg_dir / "manifest.json", arcname="dg_jit/manifest.json")
            tf.add(dg_dir / "cache", arcname="dg_jit/cache")
            tf.add(ep_dir / "manifest.json", arcname="ep_jit/manifest.json")
            tf.add(ep_dir / "cache", arcname="ep_jit/cache")
            for item in sorted(tl_dir.iterdir()):
                if item.name == ".staging":
                    continue
                tf.add(item, arcname=f"tilelang/{item.name}")
        os.replace(stage_tar, tarball)

    size_mb = tarball.stat().st_size / (1024 * 1024)
    print(
        f"Packed unified JIT cache {tarball.name} ({size_mb:.2f} MiB): "
        f"dg_jit={bundle_manifest['counts']['dg_jit']}, "
        f"tilelang={bundle_manifest['counts']['tilelang']}, "
        f"ep_jit={bundle_manifest['counts']['ep_jit']} "
        f"(total={bundle_manifest['counts']['total']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
