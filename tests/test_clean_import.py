#!/usr/bin/env python3
"""Verify clean installation of external deep-series wheels in a CPU-only container."""

import argparse
import inspect
import os
import sys
import tempfile
from pathlib import Path

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

ALL_OPERATOR_PACKAGES = (
    "deep-gemm-ascend",
    "deep-ep-ascend",
    "deep-select-ascend",
    "flash-mla-ascend",
    "tile-kernels",
)


def _check_deep_gemm_nonexistent_cache_dir(torch, deep_gemm) -> None:
    """Regression guard for split-libstdc++ error_category panic in DiskCache::from_env.

    With a non-existent writable cache root, std::filesystem::status returns
    ENOENT; DiskCache must recognize error == std::errc::no_such_file_or_directory
    and proceed cleanly to ProjectionCacheMiss instead of panicking.
    """
    with tempfile.TemporaryDirectory(prefix="dg-cache-probe-") as tmp:
        missing_rw = Path(tmp) / "does_not_exist_yet"
        ro_dir = Path(tmp) / "ro_cache"
        ro_dir.mkdir()
        prev_cache_dir = os.environ.get("DG_JIT_CACHE_DIR")
        os.environ["DG_JIT_CACHE_DIR"] = f"{missing_rw}:{ro_dir}"
        try:
            deep_gemm._C.set_offline_device(
                soc_name="Ascend950DT_9582",
                npu_arch=3510,
                num_aicore_cores=32,
                num_vec_cores=64,
            )
            deep_gemm._C.set_dry_run(True)
            deep_gemm._C.set_projection_cache_only(True)
            try:
                with torch.device("meta"):
                    src = torch.empty((16, 5120), dtype=torch.bfloat16)
                    weight = torch.empty((1024, 5120), dtype=torch.bfloat16)
                    out = torch.empty((16, 1024), dtype=torch.float32)
                    deep_gemm.bf16_gemm_nt(src, weight, out)
            except deep_gemm._C.ProjectionCacheMiss:
                print(
                    "[OK] deep_gemm DiskCache handles non-existent writable root cleanly "
                    "(ENOENT recognized, raised ProjectionCacheMiss)"
                )
            else:
                raise AssertionError("Expected ProjectionCacheMiss on empty cache lookup")
        finally:
            deep_gemm._C.set_projection_cache_only(False)
            deep_gemm._C.set_dry_run(False)
            deep_gemm._C.clear_offline_device()
            if prev_cache_dir is None:
                os.environ.pop("DG_JIT_CACHE_DIR", None)
            else:
                os.environ["DG_JIT_CACHE_DIR"] = prev_cache_dir


def _check_megamoe_w8a8_contract(deep_gemm) -> None:
    """Verify native W8A8 MegaMoE bindings and pure-CPU cache-miss handling."""
    assert "mma_type" in inspect.signature(deep_gemm.SymmBuffer).parameters
    assert "cann_compatible" not in inspect.signature(deep_gemm.fp8_fp4_mega_moe).parameters
    assert "routed_fp8" in (deep_gemm._C.compile_mega_moe_offline.__doc__ or "")
    with tempfile.TemporaryDirectory(prefix="dg-megamoe-probe-") as tmp:
        prev_cache_dir = os.environ.get("DG_JIT_CACHE_DIR")
        os.environ["DG_JIT_CACHE_DIR"] = str(Path(tmp) / "empty_cache")
        try:
            deep_gemm._C.set_offline_device(
                soc_name="Ascend950DT_9582",
                npu_arch=3510,
                num_aicore_cores=32,
                num_vec_cores=64,
            )
            deep_gemm._C.set_dry_run(True)
            deep_gemm._C.set_projection_cache_only(True)
            for routed_fp8 in (False, True):
                try:
                    deep_gemm._C.compile_mega_moe_offline(
                        num_ranks=8,
                        num_experts=256,
                        num_max_tokens_per_rank=16,
                        num_topk=8,
                        hidden=6144,
                        intermediate_hidden=2048,
                        routed_fp8=routed_fp8,
                    )
                except deep_gemm._C.ProjectionCacheMiss:
                    pass
                else:
                    raise AssertionError(f"Expected ProjectionCacheMiss for routed_fp8={routed_fp8}")
        finally:
            deep_gemm._C.set_projection_cache_only(False)
            deep_gemm._C.set_dry_run(False)
            deep_gemm._C.clear_offline_device()
            if prev_cache_dir is None:
                os.environ.pop("DG_JIT_CACHE_DIR", None)
            else:
                os.environ["DG_JIT_CACHE_DIR"] = prev_cache_dir
    print("[OK] Native W8A8 MegaMoE contract and W4A8/W8A8 cache-miss handling verified")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--packages",
        default=",".join(ALL_OPERATOR_PACKAGES),
        help="Comma-separated operator packages to verify (ignores deep-jit-cache-a5)",
    )
    args = parser.parse_args()
    selected = {
        pkg.strip()
        for pkg in args.packages.split(",")
        if pkg.strip() and pkg.strip() != "deep-jit-cache-a5"
    }
    if not selected:
        selected = set(ALL_OPERATOR_PACKAGES)

    print(f"Python: {sys.version.split()[0]}")
    assert not list(Path("/dev").glob("davinci*")), "Expected pure-CPU container with no /dev/davinci* devices!"
    print("[OK] Confirmed pure-CPU container (no /dev/davinci*)")

    import torch
    import torch_npu

    print(f"[OK] torch={torch.__version__} (cxx11_abi={torch.compiled_with_cxx11_abi()}), torch_npu={torch_npu.__version__}")

    if "deep-gemm-ascend" in selected:
        import deep_gemm
        from deep_gemm.mega import SymmBuffer, fp8_fp4_mega_moe

        assert hasattr(deep_gemm._C, "compile_mega_moe_offline")
        assert hasattr(deep_gemm._C, "get_mega_moe_balance_metrics")
        assert hasattr(SymmBuffer, "balance_metrics")
        assert inspect.signature(SymmBuffer).parameters["load_balance"].default is False
        params = inspect.signature(fp8_fp4_mega_moe).parameters
        assert params["low_latency"].default is None
        assert params["timer"].default is None
        assert hasattr(deep_gemm._C, "set_projection_cache_only")
        assert hasattr(deep_gemm._C, "ProjectionCacheMiss")
        assert hasattr(deep_gemm._C, "set_offline_device")
        print(f"[OK] deep_gemm={deep_gemm.__version__} ({deep_gemm.__file__})")
        _check_deep_gemm_nonexistent_cache_dir(torch, deep_gemm)
        _check_megamoe_w8a8_contract(deep_gemm)

    if "deep-select-ascend" in selected:
        import deep_select
        assert hasattr(deep_select, "topk") and hasattr(deep_select, "get_stride_requirement")
        print(f"[OK] deep_select={deep_select.__version__} ({deep_select.__file__})")

    if "deep-ep-ascend" in selected:
        import deep_ep
        assert hasattr(deep_ep, "EngramBuffer")
        print(f"[OK] deep_ep={deep_ep.__version__} ({deep_ep.__file__})")

    if "flash-mla-ascend" in selected:
        import flash_mla_ascend
        so_path = flash_mla_ascend.load()
        for op_name in flash_mla_ascend.OPERATOR_NAMES:
            assert hasattr(torch.ops.flash_mla, op_name), f"Missing torch.ops.flash_mla.{op_name}"
        kv_dir = flash_mla_ascend.get_kv_kernels_dir()
        for rel in ("common.py", "cache_common.py", "asc/kv_quant.py", "asc/store_kv_cache.py",
                    "asc/load_paged_kv_cache.py", "asc/rstd_1ulp.py", "asc/fused_transform.py"):
            assert (kv_dir / rel).is_file(), f"Missing {kv_dir / rel}"
        print(f"[OK] flash_mla_ascend loaded {so_path} with all {len(flash_mla_ascend.OPERATOR_NAMES)} torch.ops.flash_mla ops + 5 DeepInfer KV files")

    if "tile-kernels" in selected:
        import tile_kernels
        print(f"[OK] tile_kernels ({tile_kernels.__file__})")

    print(f"\nALL {len(selected)} SELECTED EXTERNAL WHEEL(S) IMPORTED AND VERIFIED CLEANLY ON PURE CPU!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
