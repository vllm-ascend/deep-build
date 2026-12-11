# Deep Build

Pure-CPU build pipeline for DeepSeek deep-series operator wheels and precompiled JIT caches on Ascend 950 (A5), keeping [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) free of third-party operator sources and build logic.

## Packages

Pinned upstream commits and toolchain baselines live in [`manifest.json`](manifest.json).

- `deep-gemm-ascend` — DeepGEMM operators for Ascend
- `deep-ep-ascend` — DeepEP communication & Engram fetch operators
- `deep-select-ascend` — DeepSelect top-k operators
- `flash-mla-ascend` — FlashMLA operators and KV cache kernels
- `tile-kernels` — TileLang operator definitions
- `deep-jit-cache-a5` — Precompiled `DG_JIT`, `EP_JIT`, and `TILELANG` kernel caches

## Usage

Install the prebuilt wheels from the Ascend PyPI index (pin exact versions matching your CANN base image):

```bash
PIP_EXTRA_INDEX_URL="https://repo.huaweicloud.com/ascend/repos/pypi" \
python3 -m pip install --no-deps \
  deep-gemm-ascend deep-ep-ascend deep-select-ascend \
  flash-mla-ascend tile-kernels deep-jit-cache-a5
```

Configure the runtime JIT cache directories to use the bundled cache:

```bash
CACHE_DIR=$(python3 -c "import deep_jit_cache_a5; print(deep_jit_cache_a5.CACHE_DIR)")
export DG_JIT_CACHE_DIR="/tmp/deep_gemm_jit:${CACHE_DIR}/dg_jit"
export EP_JIT_CACHE_DIR="/tmp/deep_ep_jit:${CACHE_DIR}/ep_jit"
export TILELANG_CACHE_DIR="${CACHE_DIR}/tilelang"
```

## Build Locally

No NPU device is required. Inside an AArch64 CANN base container:

```bash
bash scripts/install_system_deps.sh
python3 build/install_deps.py
bash scripts/build_all.sh
```

Set `PACKAGES` (comma-separated, e.g. `PACKAGES=deep-gemm-ascend`) to build a subset of packages, or `SKIP_FETCH=1 SRC_DIR=/path/to/src` for offline builds.

## W8A8 MegaMoE release

The proposed `deep-gemm-ascend 0.1.6.post1` and `deep-jit-cache-a5 26.12.0.post1`
builds add routed FP8 MegaMoE alongside the existing routed FP4 implementation.
These versions must be published before downstream image pins are merged.

`SymmBuffer(mma_type="fp8xfp8")` selects FP8 routed weights. Passing
`cann_compatible=True` to `fp8_fp4_mega_moe` rounds SwiGLU to BF16, uses
CANN `scale_alg=0` quantization, and applies routing weights after GMM2.
The existing `fp8xfp4` and `cann_compatible=False` defaults are preserved.
Shared experts continue to use FP8 in either mode.

1. Build the wheel and cache together with `bash scripts/build_all.sh`.
   The W8A8 profile in `manifest.json` covers hidden/intermediate dimensions
   6144/2048, 256 experts, top-8 routing, EP8/EP16, shared experts on/off,
   and the listed capacity buckets. Other shapes can still compile on demand.
2. Run `python tests/test_cache_integrity.py /path/to/deep_jit_cache_a5-*.whl`.
   Cache-only verification covers both W4A8 and W8A8 MegaMoE and must fail on
   a missing kernel; it does not silently fill missing entries.
3. Run distributed W8A8 comparisons against CANN and the upstream W4A8
   MegaMoE correctness test on A5 before publishing. Offline compilation
   alone does not validate numerical results.
4. Publish both artifacts through the existing release workflow, then update
   the two A5 Dockerfile pins in vLLM Ascend. Users install wheels; vLLM Ascend
   does not compile these third-party operators from its `setup.py`.

The packaging patch is applied after the existing offline, 36-core and compiler
hash compatibility patches. Its source extension can be upstreamed separately
to DeepGEMM-Ascend; once the pinned upstream commit contains it, remove the
equivalent packaging hunks instead of applying the extension twice.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
