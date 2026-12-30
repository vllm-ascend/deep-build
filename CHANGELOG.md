# Release Notes

All notable changes to `deep-build` wheels and precompiled JIT caches are documented in this file.

## Versioning

- **Operator wheels**: `<base>+g<sha>[.<patch_rev>].cann<ver>.<build>`
- **JIT cache wheel (`deep-jit-cache-a5`)**: `<base>+[<patch_rev>.]cann<ver>.<build>.tl<tilelang>`

Pinned upstream commits, patches, and toolchain baselines are defined in [`manifest.json`](manifest.json). Unless noted otherwise, each `p<rev>` release bumps all 6 packages together; hotfix revisions may bump an individual package via a per-package `patch_rev` override.

---

## `p6` — 2026-12-30

> **Scope**: Unified `p6` across all 6 packages (removing the `p5` per-package override on `deep-ep-ascend`). Full 28-core Ascend 950DT (`Ascend950DT_9572`, 28 AIC / 56 AIV) support alongside 32-core (`9582`) and 36-core (`9592`), published for both `aarch64` and `x86_64` on `cann9.3.0.20261222201300`.

### Operators & 28-Core Ascend 950DT Support
- **DeepGEMM 28-core generalization (`patches/deepgemm_28core_compat.patch`)**:
  - Add dedicated 28-core fused `v41f_wv_o_proj` kernel (`v41f_wv_o_proj_28core.hpp`) preserving ascending K accumulation and `vf_quantize_mid<true>` scaling.
  - Generalize `MegaMHC` (`CoreGeometry`, non-strided HC DMA for odd splits, 36→32 core cap) and `MegaMoE` (parameterized `kNumCores` across both W4A8 `fp8xfp4` and W8A8 `fp8xfp8`, default full 28 AI cores on 28-core hardware with optional `num_ai_cores` / `DG_MEGA_MOE_NUM_AI_CORES` override).
  - Add dynamic HCCL `UB_MEM` topology layer fallback (`layers[1] -> layers[0]`) for L0 full-mesh hosts and guard read-only JIT cache `mtime` writes.
  - Export `_wv_o_supported_ai_cores`, `_mega_mhc_supported_ai_cores`, and `_mega_moe_supported_ai_cores` (`(28, 32, 36)`) for runtime capability probing.
- **DeepEP L0 full-mesh & Engram stability (`patches/deepep_l0_mesh.patch`)**:
  - Support L0 full-mesh hosts (no layer-1 CLOS switch) for `EngramBuffer` (HBM and CPU RDMA offload) via L0 EID fallback, `use_scaleup_jetties=false` (UBMEM-only Engram transport), and HCCL rank-graph `UBMEM` registration fallback.
  - Export `EngramBuffer.SUPPORTS_L0_MESH = True`, guard read-only JIT cache `mtime` writes, and pin HCCL-registered symmetric memory cleanly across repeated buffer lifecycles.
- **FlashMLA `topk_length=0` safety fix (`patches/flashmla_topk_zero_fix.patch`)**:
  - Clamp zero `topk_length` indices and skip 0-byte MTE2 bursts in sparse prefill attention.

### JIT Cache & Testing
- Expand `core_configs` to `[[32, 64], [36, 72], [28, 56]]` (`CORE_CONFIGS="32:64,36:72,28:56"`), bundling deduplicated 28/32/36-core DeepGEMM, DeepEP, and TileLang kernels in `deep-jit-cache-a5`.
- Add 28-core MegaMHC template coverage, `use_scaleup_jetties=false` & `wait_completion=True` DeepEP precompilation, per-core-config subprocess isolation for TileLang precompile and clean-import probes, and 28/32/36-core NPU smoke coverage (`tests/test_a5_npu_smoke.py`).

---

## `p5` — 2026-12-30 (`deep-ep-ascend` only)

> **Scope**: Per-package revision for `deep-ep-ascend` (`1.1.0+ga161447.p5`); the other 5 packages remain at `p4`. Published for both `aarch64` and `x86_64` on `cann9.3.0.20261222201300`.

### Operators & Performance
- **DeepEP Engram CPU storage hugepage support**:
  - Add 1 GiB / 2 MiB HugeTLB allocation with automatic fallback to 2 MiB THP for Engram host-offloaded CPU storage (`patches/deepep_cpu_offload.patch`).
  - Apply `MADV_DONTFORK` and `MADV_DONTDUMP`, parallelize memory population, run pre-pin `MADV_COLLAPSE`, and add `/proc/self/smaps` verification.

---

## `p4` — 2026-12-28 ~ 2026-12-29

> **Scope**: Unified `p4` across all 6 packages. Added full `x86_64` support alongside `aarch64` (published on `cann9.3.0.20261222201300`).

### Architecture & Build
- **Full `x86_64` support**:
  - Enable pure-CPU `x86_64` wheel builds, `manylinux_2_35_x86_64` ABI verification, `x86_64` JIT cache precompilation, GitHub Actions dual-architecture (`aarch64` + `x86_64`) CI matrix, and `vllm-ascend` PR watcher checks.

### Operators & Performance
- **W8A8 (`fp8xfp8`) MegaMoE support** (#1):
  - Support W8A8 MXFP8 routed experts alongside existing W4A8 MXFP4 routed and W8A8 MXFP8 shared experts in `deep-gemm-ascend` without changing `fp8_fp4_mega_moe` public signatures (`patches/deepgemm_w8a8_megamoe.patch`).
  - Accept `mma_type="fp8xfp8"` in `SymmBuffer` and `get_symm_buffer_size_for_mega_moe`, inferring `routed_fp8` from routed L1 weight dtype (`float8_e4m3fn` vs packed FP4 `int8`) to load FP8 weights directly onto AIC L1B and bypass the AIV0 FP4-to-FP8 decompression pipeline.

### JIT Cache & CI
- Add `w8a8_moe_profiles` to `manifest.json` (`glm-6144-2048`: 256 experts / top-8, EP8/16/32, Decode & Prefill capacities up to 32768, shared experts 0/1, `low_latency` True/False) and precompile/verify across both 32-core and 36-core targets in `deep-jit-cache-a5`.
- Run MegaMoE profile validation tests in CI (`tests/test_megamoe_profiles.py`).

---

## `p3` — 2026-12-22

> **Scope**: Unified `p3` across all 6 packages (`aarch64`).

### Operators & Performance
- **FlashMLA 32/36-core dynamic scheduling**:
  - Replace the fixed 32-core launch requirement with dynamic `params.num_sm` scheduling (`q_tokens_per_job_step = params.num_sm / NUM_HEAD_SPLITS`, `num_ctas = min(total_q * NUM_HEAD_SPLITS, params.num_sm)`) in `patches/flashmla_36core_compat.patch`, utilizing all 32 or 36 AI cores in a single binary without duplicating `.asc` instantiations.
  - Apply manifest patches cleanly during `build/build_flash_mla.py`.

### JIT Cache & Testing
- **TileLang KV cache expansion**: Precompile `FP4_INDEX_KV_FORMAT` (`page_rows=32/64/128`, `index_batch_size=1/4`) in `build/precompile_tilelang.py` for contiguous C2 prefill `gather_index()`.
- **DeepGEMM MegaMoE EPLB expansion**: Precompile EP8 Prefill EPLB 400-expert (`384+16`) Target and DSpark shared-base MegaMoE shapes.
- Expand NPU smoke tests (`tests/test_a5_npu_smoke.py`) to run `sparse_prefill_fwd` and `fused_norm_rope_attn_rope_cast_fwd` (`s_q=4096`) on 32/36-core hardware.

### CI
- Stagger `watch-vllm-ascend` cron schedule to off-peak minutes (`13,43`).

---

## `p2` — 2026-12-19

> **Scope**: Unified `p2` across all 6 packages (`aarch64`).

### Operators & Performance
- **DeepGEMM paged MQA logits L2 cache optimization** (#6):
  - Use `NORMAL_LAST_VICTIM` L2 cache hint in paged MQA logits (`patches/deepgemm_mqa_l2_cache_hint.patch`).
- **DeepEP automatic single-domain CLOS endpoint selection** (#5):
  - Automatically select each rank's validated layer-1 CLOS EID within a single scale-up domain across single- and multi-plane fabrics (`patches/deepep_direct_clos_eid.patch`), avoiding unrelated Ethernet IP lookups while preserving HCOMM enumeration for multi-domain scale-out groups.

---

## `p1` — 2026-12-18

> **Scope**: Unified `p1` across all 6 packages (`aarch64`). First revision after initial `public-release-26-12-a5-cann9.3.0` baseline.

### Operators & Compatibility
- **DeepEP unified CPU + HBM Engram storage** (#3):
  - Support both host-offloaded CPU storage and HBM Engram storage in a single `deep-ep-ascend` wheel (`patches/deepep_cpu_offload.patch`).
- **Dual 32/36-core Ascend 950DT support**:
  - Add 36-core (`Ascend950DT_9592`) compatibility for DeepGEMM (`patches/deepgemm_36core_compat.patch`) and bundle deduplicated `32:64` + `36:72` kernel caches in a single `deep-jit-cache-a5` wheel.
- **ABI & toolchain fixes**:
  - Link static `libstdc++.a` ahead of `libtorch_cpu`/`libc10` (hidden via `--exclude-libs,libstdc++.a`) to prevent split `std::generic_category` singletons on `std::filesystem` calls.
  - Strip `InstalledDir:` from DeepJIT compiler version hashing and canonicalize `ASCEND_HOME_PATH` so symlinked CANN paths achieve 100% JIT cache hits (`patches/deepgemm_compiler_hash.patch`, `patches/deepep_compiler_hash.patch`).
  - Fix `deep-select-ascend` pure-CPU builds in minimal containers and pin static `tile-kernels` versioning without `setuptools-scm`.

### JIT Cache Coverage
- Expand DeepGEMM prefill sweeps (C2, QKV, LMHead, MegaGate) to 32K (`1..1024` dense + `1040..32768` step 16), plus `TransformSF` and `MegaGate` with `has_image_bias=True`.
- Add `mnbt=384` decode capacity (EP8/16/32/64/128), EP8 Prefill `5120`/`16384`/`32768`, EP8 EPLB 416-expert (`384+32`) Target & DSpark shared-base MegaMoE shapes, and DP8 (`256..32768`) DeepEP Engram/barrier shapes.
- Precompile non-paged FP4/FP8 MQA logits kernels (`fp8_fp4_mqa_logits`) across 32/36-core configs.

### CI & Publishing
- Build on GitHub hosted ARM64 runners with `manylinux_2_35_aarch64` ABI baseline (SWR CANN Ubuntu 22.04, GCC 13) and publish wheels to Huawei Cloud OBS (`repo.huaweicloud.com/ascend/repos/pypi`).
- Add automated `watch-vllm-ascend` workflow to detect A5 CANN base image upgrades in `vllm-ascend` PRs and trigger matching wheel builds.
- Exclude `torch-npu` nightlies when installing exact manifest dependency pins.

---

## Initial Baseline (`public-release-26-12-a5-cann9.3.0`) — 2026-12-08 ~ 2026-12-09

- Pure-CPU offline build pipeline for 5 operator wheels (`deep-gemm-ascend`, `deep-ep-ascend`, `deep-select-ascend`, `flash-mla-ascend`, `tile-kernels`) and unified precompiled JIT cache wheel (`deep-jit-cache-a5`) targeting DeepSeek-V4.1-Flash on Ascend 950DT (A5) / CANN 9.3.0.
- PEP 440 `+g<sha>.cann<ver>.<build>` versioning, `auditwheel` ABI gating, clean-import validation, and `v41f_wv_o_proj` multi-tile (`m > 256`) precompilation.
