# vllm-ascend / deep-build

Pure-CPU build scripts, ABI verification gates, and multi-core offline JIT cache precompilers for DeepSeek-V4.1-Flash deep-series operators on Ascend 950 (A5).

This repository keeps `vllm-project/vllm-ascend` free of third-party deep-series sources, submodules, and build logic by publishing prebuilt wheels (`deep-gemm-ascend`, `deep-ep-ascend`, `deep-select-ascend`, `flash-mla-ascend`, `tile-kernels`, and `deep-jit-cache-a5`) to the Huawei Cloud Ascend PyPI repo.

All target hardware/toolchain constraints, EP profiles, and pinned upstream commits are maintained in [`manifest.json`](manifest.json).

## Versioning Convention

- **Release tag**: `public-release-YY-MM-a5-cann<version>`
- **Operator wheels**: `<upstream_semver>+g<7-char-sha>` (PEP 440 local version with `g` prefix)
- **JIT cache wheel (`deep-jit-cache-a5`)**: `<YY.MM.patch>+cann<version>` (`dg_jit/`, `tilelang/`, `ep_jit/`)

## Runtime Usage

Install the pinned versions from `manifest.json` (or see `Dockerfile.a5` in `vllm-ascend`):

```bash
PIP_EXTRA_INDEX_URL="https://repo.huaweicloud.com/ascend/repos/pypi" \
python3 -m pip install --no-deps --only-binary=:all: \
  "deep-gemm-ascend===<version>" \
  "deep-ep-ascend===<version>" \
  "deep-select-ascend===<version>" \
  "flash-mla-ascend===<version>" \
  "tile-kernels===<version>" \
  "deep-jit-cache-a5===<version>"

CACHE_DIR=$(python3 -c "import deep_jit_cache_a5; print(deep_jit_cache_a5.CACHE_DIR)")
export DG_JIT_CACHE_DIR="/tmp/deep_gemm_jit:${CACHE_DIR}/dg_jit"
export EP_JIT_CACHE_DIR="/tmp/deep_ep_jit:${CACHE_DIR}/ep_jit"
export TILELANG_CACHE_DIR="${CACHE_DIR}/tilelang"
```

## Pure-CPU Build & Verification

No `/dev/davinci*` hardware is required to build wheels or precompile JIT caches:

```bash
# Inside a CANN + Python + PyTorch + TileLang CPU container matching manifest.json:
bash scripts/build_all.sh

# Air-gapped / pre-populated source tree mode (verifies pinned commits & submodules):
SKIP_FETCH=1 SRC_DIR=/path/to/src OUT_DIR=/path/to/out WORKERS=16 bash scripts/build_all.sh
```

Verification tiers:
- **L1 (`tests/test_manifest_and_patches.py`)**: Manifest schema, pinned 40-char SHAs, patch presence, Python syntax (`pytest`).
- **L2 (`tests/test_wheel_abi.py`, `tests/test_clean_import.py`)**: ELF ABI gate (`AArch64`, `GLIBC <= 2.34`, `GLIBCXX <= 3.4.29`, no absolute `RUNPATH`, no vendored CANN/Torch runtime libs) and pure-CPU import check.
- **L3 (`tests/test_cache_integrity.py`)**: Verifies `dg_jit/`, `tilelang/`, `ep_jit/` binaries and pure-CPU DeepGEMM cache-only scan.
- **L4 (`tests/test_a5_npu_smoke.py`)**: Optional real Ascend 950 single-card 0-miss smoke test.
