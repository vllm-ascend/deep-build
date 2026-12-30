<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <img alt="deep-build" src="assets/logo-light.png" width="420">
  </picture>
</p>

<p align="center">
  Pure-CPU build pipeline for DeepSeek deep-series operator wheels and precompiled JIT caches on Ascend 950 (A5), keeping <a href="https://github.com/vllm-project/vllm-ascend">vllm-project/vllm-ascend</a> free of third-party operator sources and build logic.
</p>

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

### DeepEP CLOS endpoint selection

Within one scale-up domain, DeepEP uses each rank's first layer-1 CLOS EID
directly, even when ranks report different numbers of addresses. The existing
topology check requires all selected addresses to belong to the same plane.
This avoids IP lookups for unrelated Ethernet endpoints during buffer
initialization without changing the plane selection or requiring a new setting.

Groups spanning multiple domains retain HCOMM endpoint enumeration.
Mismatched planes within a domain, a stale device mapping or an invalid
direct EID fail initialization. Use the same patched wheel on every rank.

### Engram on layer-0 mesh

On a host without layer 1, Engram can resolve a UB_MEM link to each local
peer from the HCCL rank graph. This adapts the mesh path from
[DeepEP-Ascend #36](https://github.com/deepseek-ai/DeepEP-Ascend/pull/36)
by zyz111222. Use an HCCL process group and leave `HCCL_OP_EXPANSION_MODE`
unset for the mesh smoke test.

All ranks must agree on the topology. A malformed layer 1 still fails the
CLOS checks. A missing local peer link fails mesh setup. Mesh supplies no
scale-up Jetty channels or connectivity between hosts. The existing
scale-out and host storage domain requirements still apply.

To check both CPU and HBM storage with the patched wheel on one eight-device
host, run `torchrun --standalone --nproc-per-node=8 tests/engram_dual_storage.py`.
To check discovery with synthetic reports and a real process group, run
`torchrun --standalone --nproc-per-node=8 tests/engram_mesh_topology.py`.

## Build Locally

No NPU device is required. Inside an AArch64 or x86_64 CANN base container:

```bash
bash scripts/install_system_deps.sh
python3 build/install_deps.py
bash scripts/build_all.sh
```

Set `PACKAGES` (comma-separated, e.g. `PACKAGES=deep-gemm-ascend`) to build a subset of packages, or `SKIP_FETCH=1 SRC_DIR=/path/to/src` for offline builds.

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
