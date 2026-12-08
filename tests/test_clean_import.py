#!/usr/bin/env python3
"""Verify clean installation of all 5 external deep-series wheels in a CPU-only container."""

import os
import sys
from pathlib import Path

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    assert not list(Path("/dev").glob("davinci*")), "Expected pure-CPU container with no /dev/davinci* devices!"
    print("[OK] Confirmed pure-CPU container (no /dev/davinci*)")

    import torch
    import torch_npu

    print(f"[OK] torch={torch.__version__} (cxx11_abi={torch.compiled_with_cxx11_abi()}), torch_npu={torch_npu.__version__}")

    import deep_gemm
    assert hasattr(deep_gemm._C, "set_projection_cache_only")
    assert hasattr(deep_gemm._C, "ProjectionCacheMiss")
    assert hasattr(deep_gemm._C, "set_offline_device")
    print(f"[OK] deep_gemm={deep_gemm.__version__} ({deep_gemm.__file__})")

    import deep_select
    assert hasattr(deep_select, "topk") and hasattr(deep_select, "get_stride_requirement")
    print(f"[OK] deep_select={deep_select.__version__} ({deep_select.__file__})")

    import deep_ep
    assert hasattr(deep_ep, "EngramBuffer")
    print(f"[OK] deep_ep={deep_ep.__version__} ({deep_ep.__file__})")

    import flash_mla_ascend
    so_path = flash_mla_ascend.load()
    for op_name in flash_mla_ascend.OPERATOR_NAMES:
        assert hasattr(torch.ops.flash_mla, op_name), f"Missing torch.ops.flash_mla.{op_name}"
    kv_dir = flash_mla_ascend.get_kv_kernels_dir()
    for rel in ("common.py", "cache_common.py", "asc/kv_quant.py", "asc/store_kv_cache.py",
                "asc/load_paged_kv_cache.py", "asc/rstd_1ulp.py", "asc/fused_transform.py"):
        assert (kv_dir / rel).is_file(), f"Missing {kv_dir / rel}"
    print(f"[OK] flash_mla_ascend loaded {so_path} with all {len(flash_mla_ascend.OPERATOR_NAMES)} torch.ops.flash_mla ops + 5 DeepInfer KV files")

    import tile_kernels
    print(f"[OK] tile_kernels ({tile_kernels.__file__})")

    print("\nALL 5 EXTERNAL WHEELS IMPORTED AND VERIFIED CLEANLY ON PURE CPU!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
