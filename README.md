# vllm-ascend / deep-build

Pure-CPU build scripts, ABI verification gates, and multi-core offline JIT cache precompilers for DeepSeek-V4.1-Flash deep-series operators on **Ascend 950DT (A5, `dav-3510`) + CANN 9.3.0**.

This repository keeps `vllm-project/vllm-ascend` free of third-party deep-series source trees, submodules, and build logic by publishing prebuilt `manylinux_2_34_aarch64` wheels and a unified precompiled JIT cache bundle.

## Target Matrix

- **Hardware**: Ascend 950DT (`Ascend950DT_9582`, `dav-3510`, 32 AICore / 64 VecCore)
- **Toolchain**: CANN `9.3.0`, Python `3.12`, PyTorch `2.13.0` (`cxx11_abi=True`), `torch-npu 2.13.0`, `tilelang 0.1.15`
- **Model Profile**: DeepSeek-V4.1-Flash
  - **Prefill**: `EP8` (up to `max_num_batched_tokens=8192`, single-card ops up to `16384`)
  - **Decode**: `EP8 / EP16 / EP32 / EP64 / EP128` (up to `max_num_batched_tokens=2048`, including DSpark `shared_base=True` and EDP row-sharded Engram)

## Versioning & Release Artifacts

Release tags follow upstream's `public-release-YY-MM` convention: `public-release-26-12-a5-cann9.3.0`.
Wheel versions follow `<upstream_semver>+<7-char-commit-sha>` (aligned with upstream `DeepGEMM-Ascend` / `DeepEP-Ascend` / `DeepSelect`):

| Artifact | Version / Filename | Size | Upstream Repo & Commit |
| :--- | :--- | :--- | :--- |
| `deep-gemm-ascend` | `0.1.6+fd5d22d` (`cp312-manylinux_2_34_aarch64`) | 3.0 MiB | `deepseek-ai/DeepGEMM-Ascend@fd5d22d` |
| `deep-ep-ascend` | `1.1.0+a161447` (`cp312-manylinux_2_34_aarch64`) | 3.1 MiB | `deepseek-ai/DeepEP-Ascend@a161447` |
| `deep-select-ascend` | `1.0.0+bfa4507` (`cp312-manylinux_2_34_aarch64`) | 2.5 MiB | `deepseek-ai/DeepSelect@bfa4507` |
| `flash-mla-ascend` | `0.1.0+bfba1fd` (`py3-none-manylinux_2_34_aarch64`) | 1.1 MiB | `deepseek-ai/FlashMLA@bfba1fd` + `DeepInfer@d585e65` |
| `tile-kernels` | `2.2.0+370fc7f` (`py3-none-any`) | 266 KiB | `deepseek-ai/TileKernels@370fc7f` |
| Unified JIT Cache | `dsv41_jit_cache-public-release-26-12-a5-cann9.3.0.tar.gz` | 11.93 MiB | **884 kernels**: `dg_jit` (549) + `tilelang` (195) + `ep_jit` (140) |

## Quick Install (Runtime)

```bash
TAG=public-release-26-12-a5-cann9.3.0

# 1. Install all 5 prebuilt wheels
pip install --no-deps \
  deep_gemm_ascend-0.1.6+fd5d22d-cp312-cp312-manylinux_2_34_aarch64.whl \
  deep_ep_ascend-1.1.0+a161447-cp312-cp312-manylinux_2_34_aarch64.whl \
  deep_select_ascend-1.0.0+bfa4507-cp312-cp312-manylinux_2_34_aarch64.whl \
  flash_mla_ascend-0.1.0+bfba1fd-py3-none-manylinux_2_34_aarch64.whl \
  tile_kernels-2.2.0+370fc7f-py3-none-any.whl

# 2. Unpack unified JIT cache (per-rank writable overlay recommended for DG_JIT / EP_JIT)
mkdir -p /opt/deep-cache
tar -xzf dsv41_jit_cache-${TAG}.tar.gz -C /opt/deep-cache
export DG_JIT_CACHE_DIR=/tmp/dg_rw:/opt/deep-cache/dg_jit
export EP_JIT_CACHE_DIR=/tmp/ep_rw:/opt/deep-cache/ep_jit
export TILELANG_CACHE_DIR=/opt/deep-cache/tilelang
```

## Pure-CPU Build & Verification

No `/dev/davinci*` hardware is required for building wheels or precompiling JIT caches (~16.5 min end-to-end on 16 CPU cores):

```bash
# Inside a CANN 9.3.0 + Python 3.12 + PyTorch 2.13 CPU container:
bash scripts/build_all.sh

# Air-gapped / pre-populated source tree mode (verifies all 6 pinned commits):
SKIP_FETCH=1 SRC_DIR=/path/to/src OUT_DIR=/path/to/out WORKERS=16 bash scripts/build_all.sh
```

### Verification Tiers & Real A5 Results

- **L1 (`tests/test_manifest_and_patches.py`)**: Manifest schema, pinned 40-char SHAs, patch presence, Python syntax (`pytest`).
- **L2 (`tests/test_wheel_abi.py`, `tests/test_clean_import.py`)**: Strict ELF checks (`AArch64`, `GLIBC <= 2.34`, `GLIBCXX <= 3.4.29`, no absolute `RUNPATH`, private static `libstdc++`, no vendored CANN/Torch runtime libs) + pure-CPU clean import.
- **L3 (`tests/test_cache_integrity.py`)**: Verifies all 3 cache subdirectories (`dg_jit/`, `tilelang/`, `ep_jit/`), non-empty binaries, and pure-CPU `set_projection_cache_only(True)` scan.
- **L4 (`tests/test_a5_npu_smoke.py` + Real A5 E2E)**: Verified on real `Ascend950DT_9582` (`dav-3510`, CANN `9.3.0`) with `DeepSeek-V4.1-Flash`:

| Real A5 Scenario | Topology & Workload | `DG_JIT` Misses | `TILELANG` Misses | `EP_JIT` Misses |
| :--- | :--- | :---: | :---: | :---: |
| Single-card NPU smoke (`test_a5_npu_smoke.py`) | All 5 wheels + all DeepGEMM/TileLang op families | **0** | **0** | **0** |
| **EP8 Prefill** (1 node, 8 cards) | DP8/EP8, `max_num_batched_tokens=8192`, DSpark, Engram CPU-offload, 8–11k prompts + 12 concurrent | **0** | **0** | **0** |
| **EP16 Decode** (2 nodes, 16 cards) | DP16/EP16, `FULL_DECODE_ONLY` ACLGraph `[4..256]`, DSpark, EDP Engram, 64 concurrent across 16 ranks | **0** | **0** | **0** |
