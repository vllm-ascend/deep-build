# vllm-ascend / deep-build

Pure-CPU build scripts, ABI verification gates, and multi-core offline JIT cache precompilers for DeepSeek-V4.1-Flash deep-series operators on **Ascend 950DT (A5, `dav-3510`) + CANN 9.3.0**.

This repository keeps `vllm-project/vllm-ascend` free of third-party deep-series source trees, submodules, and build logic by publishing prebuilt `manylinux_2_35_aarch64` wheels and a unified precompiled JIT cache bundle.

## Target Matrix

- **Hardware**: Ascend 950DT (`Ascend950DT_9582`, `dav-3510`, 32 AICore / 64 VecCore)
- **Toolchain**: CANN `9.3.0`, Python `3.12`, PyTorch `2.13.0` (`cxx11_abi=True`), `torch-npu 2.13.0`, `tilelang 0.1.15`, GCC `13` (C++20 `<format>`)
- **Runtime ABI**: `manylinux_2_35_aarch64` (`glibc >= 2.35`, `GLIBCXX <= 3.4.30`). Ubuntu 22.04 and openEuler 24.03 images are supported; glibc 2.34 images are no longer supported.
- **Model Profile**: DeepSeek-V4.1-Flash
  - **Prefill**: `EP8` (up to `max_num_batched_tokens=8192`, single-card ops up to `16384`)
  - **Decode**: `EP8 / EP16 / EP32 / EP64 / EP128` (up to `max_num_batched_tokens=2048`, including DSpark `shared_base=True` and EDP row-sharded Engram)

## Versioning & Release Artifacts

Release tags follow upstream's `public-release-YY-MM` convention: `public-release-26-12-a5-cann9.3.0`.
Operator wheel versions follow PEP 440 `<upstream_semver>+g<7-char-commit-sha>.cann<CANN-version>[.<CANN-build>]`. CI derives the CANN part from the image tag (`9.3.0_20261203200000` → `cann9.3.0.20261203200000`; a formal tag such as `9.3.0-beta.2` has no timestamp and yields `cann9.3.0.beta.2`); `manifest.json` is only the local-build fallback. PEP 440 normalizes the tag's underscore/hyphen separators to dots, and an unparseable image reference fails the job instead of silently reusing a stale baseline. This keeps wheels from different CANN baselines distinguishable, aligned with `setuptools-scm` and `cannbotdsl` on the Ascend PyPI index. The JIT cache additionally appends `.tl<tilelang-version>` (`0.1.15` → `tl0115`) so a tilelang bump produces a distinct cache wheel:

| Artifact | Version / Wheel Tag | Size | Upstream Repo & Commit |
| :--- | :--- | :--- | :--- |
| `deep-gemm-ascend` | `0.1.6+gfd5d22d.cann9.3.0.20261203200000` (`cp312-manylinux_2_35_aarch64`) | 3.0 MiB | `deepseek-ai/DeepGEMM-Ascend@fd5d22d` |
| `deep-ep-ascend` | `1.1.0+ga161447.cann9.3.0.20261203200000` (`cp312-manylinux_2_35_aarch64`) | 3.1 MiB | `deepseek-ai/DeepEP-Ascend@a161447` |
| `deep-select-ascend` | `1.0.0+gbfa4507.cann9.3.0.20261203200000` (`cp312-manylinux_2_35_aarch64`) | 2.5 MiB | `deepseek-ai/DeepSelect@bfa4507` |
| `flash-mla-ascend` | `0.1.0+gbfba1fd.cann9.3.0.20261203200000` (`py3-none-manylinux_2_35_aarch64`) | 1.1 MiB | `deepseek-ai/FlashMLA@bfba1fd` + `DeepInfer@d585e65` |
| `tile-kernels` | `2.2.0+g370fc7f.cann9.3.0.20261203200000` (`py3-none-any`) | 266 KiB | `deepseek-ai/TileKernels@370fc7f` |
| `deep-jit-cache-a5` | `26.12.0+cann9.3.0.20261203200000.tl0115` (`py3-none-manylinux_2_35_aarch64`) | 14.4 MiB | **885 kernels**: `dg_jit` (550) + `tilelang` (195) + `ep_jit` (140) |

## Quick Install (Runtime — Huawei Cloud Ascend PyPI)

```bash
# 1. Install all 6 prebuilt wheels (5 operators + unified precompiled JIT cache)
PIP_EXTRA_INDEX_URL="https://repo.huaweicloud.com/ascend/repos/pypi" \
python3 -m pip install --no-deps \
  "deep-gemm-ascend===0.1.6+gfd5d22d.cann9.3.0.20261203200000" \
  "deep-ep-ascend===1.1.0+ga161447.cann9.3.0.20261203200000" \
  "deep-select-ascend===1.0.0+gbfa4507.cann9.3.0.20261203200000" \
  "flash-mla-ascend===0.1.0+gbfba1fd.cann9.3.0.20261203200000" \
  "tile-kernels===2.2.0+g370fc7f.cann9.3.0.20261203200000" \
  "deep-jit-cache-a5===26.12.0+cann9.3.0.20261203200000.tl0115"

# 2. Point runtime JIT cache dirs to the installed precompiled cache (writable overlay for DG_JIT / EP_JIT)
CACHE_DIR=$(python3 -c "import deep_jit_cache_a5; print(deep_jit_cache_a5.CACHE_DIR)")
export DG_JIT_CACHE_DIR="/tmp/deep_gemm_jit:${CACHE_DIR}/dg_jit"
export EP_JIT_CACHE_DIR="/tmp/deep_ep_jit:${CACHE_DIR}/ep_jit"
export TILELANG_CACHE_DIR="${CACHE_DIR}/tilelang"
```

## Publishing to Huawei OBS

Wheels are published to the Huawei OBS bucket that backs
`https://repo.huaweicloud.com/ascend/repos/pypi`. Each wheel goes to a root-level
PEP 503 project directory:

```
pypi/packages/ascend/repos/pypi/<project>/<wheel-file>
```

For example:

```
pypi/packages/ascend/repos/pypi/deep-gemm-ascend/deep_gemm_ascend-0.1.6+gfd5d22d.cann9.3.0.20261203200000-cp312-cp312-manylinux_2_35_aarch64.whl
```

Local dry-run and upload:

```bash
export OBS_ACCESS_KEY_ID=...
export OBS_SECRET_ACCESS_KEY=...

python3 build/publish_obs.py --dist dist/release --dry-run
python3 build/publish_obs.py --dist dist/release
```

Defaults: bucket `ascend-artifcat-packages`, endpoint
`https://obs.cn-north-4.myhuaweicloud.com`, prefix
`pypi/packages/ascend/repos/pypi`. Override them with `--bucket`, `--endpoint`,
`--prefix`, or the `OBS_BUCKET`, `OBS_ENDPOINT`, `OBS_PYPI_PREFIX` environment
variables (an empty value falls back to the default).

Upload semantics:

- Only `*.whl` files are uploaded. The JIT cache ships as the `deep_jit_cache_a5`
  wheel; no separate `.tar.gz` archive is produced.
- Each wheel is hashed and checked against `SHA256SUMS` before uploading.
- The sha256 is stored in the object's `x-obs-meta-sha256` metadata. On re-runs the
  remote metadata is compared: identical → `skip`, different or missing → the
  upload fails so a stale wheel is never silently kept. Re-run with `--overwrite`
  (or tick `overwrite` on a manual dispatch) to replace it.
- Version strings embed the pinned commit (`+g<sha>`), so a new commit produces a
  new filename and the previous wheel stays in the bucket. Nothing is ever deleted;
  consumers should pin with `===`.

CI publishes only on `public-release-*` tags (or a manual dispatch with
`publish_obs` enabled). It uses the `ascend-pypi-release` environment and the
`OBS_ACCESS_KEY_ID` / `OBS_SECRET_ACCESS_KEY` secrets.

The L2/L3 build job runs on the free GitHub-hosted `ubuntu-24.04-arm` runner. It
first frees ~30 GB of disk (`jlumbroso/free-disk-space`), then pulls the CANN
9.3.0 Ubuntu 22.04 image and installs the pinned `torch` / `torch-npu` /
`tilelang` via `build/install_deps.py` (versions come from `manifest.json`, not
the workflow). `scripts/install_system_deps.sh` installs the native toolchain,
the RDMA/NUMA/hiredis headers and `libdw-dev` / `libelf-dev` on that image:
DeepGEMM-Ascend compiles DeepJIT, whose `exception.hpp` includes
`<elfutils/libdwfl.h>`. `libdw` is `dlopen`ed at runtime, so nothing is linked
into the wheels. The script installs `g++-12` because jammy's default `g++` 11
is too old, and `g++-13` from `ppa:ubuntu-toolchain-r/test` because DeepGEMM's
vendored DeepJIT and DeepEP's `csrc` use the C++20 `<format>` header, which
libstdc++ only ships from GCC 13. `build/common.py` probes that header and picks
`g++-13` for those builds; FlashMLA keeps `g++-12` because it does not use
`<format>` and its host objects are linked by `bisheng`. The wheels still
statically link libstdc++, so the `GLIBCXX 3.4.30` runtime cap is unchanged.

The default image is
`swr.ap-southeast-1.myhuaweicloud.com/base_image/ascend-ci/atlas_inference/cann:9.3.0_20261203200000-950-ubuntu22.04-py3.12`.
Override it with the `build_image` dispatch input. A trailing `@sha256:...`
digest is optional and pins the pull to the exact manifest, but the tag must
stay parseable.

Before the build, `scripts/parse_cann_image.py` derives the wheel version suffix
from the image tag:

| Image tag | Suffix |
| :--- | :--- |
| `9.3.0_20261203200000-950-ubuntu22.04-py3.12` | `cann9.3.0.20261203200000` |
| `9.3.0-beta.2-950-ubuntu22.04-py3.11` | `cann9.3.0.beta.2` |
| `9.3.0-beta.2_20261203200000-950-ubuntu22.04-py3.11` | `cann9.3.0.beta.2.20261203200000` |

The resolved `DEEP_CANN_VERSION` / `DEEP_CANN_BUILD` / `DEEP_CANN_IMAGE` are
passed into the container and take precedence over `manifest.json` (which stays
as the local-build fallback). Changing the image tag therefore updates the
version suffix automatically; an unparseable reference (`latest`, tagless or
digest-only) fails the job, because both the version and the optional build
timestamp must come from the tag. The same values are embedded in each wheel's
`_build_info.py` and in the JIT cache manifest for provenance.

### Building a subset of the packages

`scripts/build_all.sh` builds all six artifacts by default. Locally, pass a
comma-separated `PACKAGES` list:

```bash
# Locally
PACKAGES=deep-gemm-ascend bash scripts/build_all.sh
PACKAGES=tile-kernels,deep-select-ascend bash scripts/build_all.sh
```

When running the workflow manually, tick the six checkboxes instead
(`deep_gemm`, `deep_ep`, `deep_select`, `flash_mla`, `tile_kernels`,
`jit_cache`). All are ticked by default; a tag push ignores the checkboxes and
builds everything. Ticking `jit_cache` automatically includes the five operator
wheels, because the cache cannot be packed without them. A manual dispatch with
every box unticked fails instead of silently building all six.

Valid names: `deep-gemm-ascend`, `deep-ep-ascend`, `deep-select-ascend`,
`flash-mla-ascend`, `tile-kernels`, `deep-jit-cache-a5`. Behaviour when a subset
is selected:

- Only the pinned sources needed by the selected packages are fetched.
- The strict ABI gate still runs on whatever wheels were produced.
- The `test_clean_import` gate is skipped, because it imports all five operator
  wheels at once.
- `deep-jit-cache-a5` still requires all five operator wheels in `dist/wheels`;
  if they were not built in the same run, the script fails with a clear error
  rather than packing a cache that is missing kernels.

The `tile-kernels` wheel is pure Python (`py3-none-any`), so it can be built
without the CANN image by calling the builder directly:
`python3 build/build_tile_kernels.py --src src/TileKernels --out dist/wheels`.
`build_all.sh` itself always starts with the full toolchain preflight, so within
that script the CANN image is still required. The preflight compares only the
`X.Y.Z` core of the CANN version, so an image tag such as `9.3.0` is accepted
when the installed toolkit reports `9.3.0.P253`; a different core (`9.3.1`)
still fails.

> **Note:** the `push` trigger in `ci.yml` is currently commented out until a
> tagged build passes end to end. Until it is re-enabled, run the pipeline with
> **Actions → CI → Run workflow** on any branch (to validate the build) or on the
> release tag (to build, publish a GitHub Release, and optionally push to OBS
> with `publish_obs` ticked). Builds for the same tag are serialized by a
> `concurrency` group so two runs never race on OBS; tick `overwrite` only when
> re-uploading a rebuilt wheel that keeps the same filename.

After the mirror sync, verify with (the platform flags are required when running
on a non-AArch64 host, otherwise pip reports `No matching distribution`):

```bash
python3 -m pip index versions deep-gemm-ascend \
  --index-url https://repo.huaweicloud.com/ascend/repos/pypi \
  --platform manylinux_2_35_aarch64 \
  --python-version 3.12 \
  --implementation cp \
  --abi cp312
```

## Pure-CPU Build & Verification

No `/dev/davinci*` hardware is required for building wheels or precompiling JIT caches (~16.5 min end-to-end on 16 CPU cores):

```bash
# Dependencies, pinned by manifest.json (aarch64 CPU, no NPU driver needed):
python3 build/install_deps.py
python3 build/install_deps.py --dry-run   # print the pip command without running it

# Inside a CANN 9.3.0 + Python 3.12 + PyTorch 2.13 CPU container:
bash scripts/build_all.sh                                  # all six artifacts
PACKAGES=deep-gemm-ascend bash scripts/build_all.sh        # just one wheel

# Air-gapped / pre-populated source tree mode (verifies all 6 pinned commits):
SKIP_FETCH=1 SRC_DIR=/path/to/src OUT_DIR=/path/to/out WORKERS=16 bash scripts/build_all.sh
```

### Verification Tiers & Real A5 Results

- **L1 (`tests/test_manifest_and_patches.py`, `tests/test_publish_obs.py`, `tests/test_install_deps.py`, `tests/test_package_selection.py`)**: Manifest schema, pinned 40-char SHAs, patch presence, Python syntax, OBS key/metadata logic, dependency pins, and package-selection consistency (`pytest`).
- **L2 (`tests/test_wheel_abi.py`, `tests/test_clean_import.py`)**: Strict ELF checks (`AArch64`, `GLIBC <= 2.35`, `GLIBCXX <= 3.4.30`, no absolute `RUNPATH`, private static `libstdc++`, no vendored CANN/Torch runtime libs) + pure-CPU clean import.
- **L3 (`tests/test_cache_integrity.py`)**: Verifies all 3 cache subdirectories (`dg_jit/`, `tilelang/`, `ep_jit/`), non-empty binaries, and pure-CPU `set_projection_cache_only(True)` scan.
- **L4 (`tests/test_a5_npu_smoke.py` + Real A5 E2E)**: Verified on real `Ascend950DT_9582` (`dav-3510`, CANN `9.3.0`) with `DeepSeek-V4.1-Flash`:

| Real A5 Scenario | Topology & Workload | `DG_JIT` Misses | `TILELANG` Misses | `EP_JIT` Misses |
| :--- | :--- | :---: | :---: | :---: |
| Single-card NPU smoke (`test_a5_npu_smoke.py`) | All 5 wheels + all DeepGEMM/TileLang op families | **0** | **0** | **0** |
| **EP8 Prefill** (1 node, 8 cards) | DP8/EP8, `max_num_batched_tokens=8192`, DSpark, Engram CPU-offload, 8–11k prompts + 12 concurrent | **0** | **0** | **0** |
| **EP16 Decode** (2 nodes, 16 cards) | DP16/EP16, `FULL_DECODE_ONLY` ACLGraph `[4..256]`, DSpark, EDP Engram, 64 concurrent across 16 ranks | **0** | **0** | **0** |
