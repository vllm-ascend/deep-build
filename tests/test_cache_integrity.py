#!/usr/bin/env python3
"""L3 verification gate for unified DSV4.1 A5 JIT cache tarball."""

import argparse
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from zipfile import ZipFile

REQUIRED_DG_FAMILIES = {
    "bf16_gemm",
    "fp8_gemm",
    "transform_sf",
    "v41f_wv_o_proj",
    "mega_mhc",
    "mega_gate",
    "mega_moe",
    "paged_mqa_logits",
    "paged_mqa_logits_metadata",
    "paged_sparse_mqa_logits",
    "paged_sparse_mqa_prepare",
}


def verify_bundle(artifact: Path, *, run_dg_scan: bool) -> None:
    if not artifact.is_file():
        raise FileNotFoundError(f"Cache artifact not found: {artifact}")

    with tempfile.TemporaryDirectory(prefix="verify-cache-") as tmp:
        extract_root = Path(tmp)
        if artifact.suffix == ".whl":
            with ZipFile(artifact) as zf:
                zf.extractall(extract_root)
            root = extract_root / "deep_jit_cache_a5" / "cache"
            assert (extract_root / "deep_jit_cache_a5" / "__init__.py").is_file()
        else:
            with tarfile.open(artifact, "r:gz") as tf:
                tf.extractall(extract_root, filter="data")
            root = extract_root

        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        counts = manifest["counts"]
        print(f"Bundle tag: {manifest['release_tag']}, counts: {counts}", flush=True)

        # 1. DeepGEMM cache check (all 10 families + EP8/16/32/64/128 coverage)
        dg_manifest = json.loads((root / "dg_jit/manifest.json").read_text(encoding="utf-8"))
        dg_committed = sorted((root / "dg_jit/cache").glob("*/.committed"))
        assert len(dg_committed) == counts["dg_jit"] and len(dg_committed) > 0
        families = {p.parent.name.split(".", 1)[0] for p in dg_committed}
        missing_fam = REQUIRED_DG_FAMILIES - families
        assert not missing_fam, f"Missing DeepGEMM families: {missing_fam}"
        assert set(dg_manifest.get("covered_ep_sizes", [])) >= {8, 16, 32, 64, 128}
        expected_profiles = json.loads(
            (Path(__file__).resolve().parents[1] / "manifest.json").read_text(encoding="utf-8")
        )["w8a8_moe_profiles"]
        assert dg_manifest.get("w8a8_moe_profiles") == expected_profiles
        for p in dg_committed:
            ko = p.parent / "kernel.o"
            assert ko.is_file() and ko.stat().st_size > 0, f"Invalid {ko}"

        # 2. TileLang cache check
        aibins = sorted((root / "tilelang").glob("*/ascend-binaries/*/*.aibin"))
        assert len(aibins) == counts["tilelang"] and len(aibins) > 0
        for ab in aibins:
            assert ab.stat().st_size > 0, f"Empty {ab}"

        # 3. DeepEP cache check
        ep_committed = sorted((root / "ep_jit/cache").glob("*/.committed"))
        assert len(ep_committed) == counts["ep_jit"] and len(ep_committed) > 0
        for p in ep_committed:
            ko = p.parent / "kernel.o"
            assert ko.is_file() and ko.stat().st_size > 0, f"Invalid {ko}"

        # 4. Cache-only scan for projections, LMHead and both MegaMoE weight formats.
        if run_dg_scan:
            precompile = Path(__file__).resolve().parent.parent / "build" / "precompile_deepgemm.py"
            env = os.environ.copy()
            env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
            # Verify cache keys stay invariant when ASCEND_HOME_PATH points through a symlink
            # (e.g. /usr/local/Ascend/cann -> /usr/local/Ascend/cann-9.3.0.P253), which changes
            # `bisheng --version`'s `InstalledDir:` line.
            cann_home = (
                env.get("ASCEND_HOME_PATH")
                or env.get("ASCEND_TOOLKIT_HOME")
                or "/usr/local/Ascend/ascend-toolkit/latest"
            )
            if Path(cann_home).is_dir():
                cann_symlink = Path(tmp) / "ascend_cann_symlink"
                cann_symlink.symlink_to(Path(cann_home).resolve())
                env["ASCEND_HOME_PATH"] = str(cann_symlink)
                env["ASCEND_TOOLKIT_HOME"] = str(cann_symlink)
            core_configs = dg_manifest.get("core_configs", [[32, 64]])
            for aic, vec in core_configs:
                subprocess.run(
                    [
                        sys.executable,
                        str(precompile),
                        "--cache-dir",
                        str(root / "dg_jit"),
                        "--num-aicore",
                        str(aic),
                        "--num-vec",
                        str(vec),
                        "--verify-only",
                    ],
                    env=env,
                    check=True,
                )

    print(f"[PASS] Unified JIT cache {artifact.name} verified cleanly!", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifact", type=Path, help="Path to deep_jit_cache_a5-*.whl or dsv41_jit_cache-*.tar.gz")
    p.add_argument("--no-dg-scan", action="store_true")
    args = p.parse_args()
    verify_bundle(args.artifact.resolve(), run_dg_scan=not args.no_dg_scan)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
