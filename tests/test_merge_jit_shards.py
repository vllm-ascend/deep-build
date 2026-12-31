"""Unit tests for build/merge_jit_shards.py."""

from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "build"))

import merge_jit_shards as mjs  # noqa: E402


def _make_shard(root: Path, aic: int, vec: int, shared_hash: str, unique_hash: str) -> None:
    # dg_jit
    dg = root / "dg_jit"
    for h in (shared_hash, unique_hash):
        kdir = dg / "cache" / f"mega_moe.{h}"
        kdir.mkdir(parents=True, exist_ok=True)
        (kdir / "kernel.o").write_bytes(b"obj-" + h.encode())
        (kdir / ".committed").write_text("", encoding="utf-8")
    (dg / "manifest.json").write_text(
        json.dumps(
            {
                "core_configs": [[aic, vec]],
                "kernel_count": 2,
                "kernel_counts_by_family": {"mega_moe": 2},
                "kernels": sorted([f"mega_moe.{shared_hash}", f"mega_moe.{unique_hash}"]),
                "covered_ep_sizes": [8, 16, 32, 64, 128],
                "w8a8_moe_profiles": [{"name": "glm"}],
            }
        ),
        encoding="utf-8",
    )

    # ep_jit
    ep = root / "ep_jit"
    for h in (shared_hash, unique_hash):
        kdir = ep / "cache" / f"engram.{h}"
        kdir.mkdir(parents=True, exist_ok=True)
        (kdir / "kernel.o").write_bytes(b"ep-" + h.encode())
        (kdir / ".committed").write_text("", encoding="utf-8")
    (ep / "manifest.json").write_text(
        json.dumps({"core_configs": [[aic, vec]], "kernel_count": 2, "covered_dp_sizes": [8, 16]}),
        encoding="utf-8",
    )

    # tilelang
    tl = root / "tilelang"
    for h in (shared_hash, unique_hash):
        ab = tl / f"k_{h}" / "ascend-binaries" / "dav-c310" / f"{h}.aibin"
        ab.parent.mkdir(parents=True, exist_ok=True)
        ab.write_bytes(b"aibin-" + h.encode())
    (tl / "manifest.json").write_text(
        json.dumps(
            {
                "core_configs": [[aic, vec]],
                "aibin_count": 2,
                "kernel_dir_count": 2,
                "compiled_groups": {"tf32_hc_prenorm_gemm": 10},
            }
        ),
        encoding="utf-8",
    )


def test_merge_shards_dedups_and_recomputes_manifests(tmp_path: Path):
    s1 = tmp_path / "shard_32"
    s2 = tmp_path / "shard_28"
    _make_shard(s1, 32, 64, shared_hash="shared1", unique_hash="only32")
    _make_shard(s2, 28, 56, shared_hash="shared1", unique_hash="only28")

    t2 = tmp_path / "shard_28.tar"
    with tarfile.open(t2, "w") as tf:
        for sub in ("dg_jit", "ep_jit", "tilelang"):
            tf.add(s2 / sub, arcname=sub)

    out = tmp_path / "merged"
    counts = mjs.merge_shards([s1, t2], out)
    assert counts == {"dg_jit": 3, "tilelang": 3, "ep_jit": 3}

    dg_m = json.loads((out / "dg_jit" / "manifest.json").read_text(encoding="utf-8"))
    ep_m = json.loads((out / "ep_jit" / "manifest.json").read_text(encoding="utf-8"))
    tl_m = json.loads((out / "tilelang" / "manifest.json").read_text(encoding="utf-8"))

    assert dg_m["core_configs"] == [[32, 64], [28, 56]]
    assert dg_m["kernel_count"] == 3
    assert dg_m["kernel_counts_by_family"] == {"mega_moe": 3}
    assert dg_m["kernels"] == ["mega_moe.only28", "mega_moe.only32", "mega_moe.shared1"]
    assert dg_m["w8a8_moe_profiles"] == [{"name": "glm"}]

    assert ep_m["core_configs"] == [[32, 64], [28, 56]]
    assert ep_m["kernel_count"] == 3

    assert tl_m["core_configs"] == [[32, 64], [28, 56]]
    assert tl_m["aibin_count"] == 3
    assert tl_m["kernel_dir_count"] == 3
    assert tl_m["compiled_groups"] == {"tf32_hc_prenorm_gemm": 20}
