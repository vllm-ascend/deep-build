#!/usr/bin/env bash
# Pure-CPU end-to-end build for Ascend 950 (A5) DeepSeek-V4.1-Flash wheels + JIT cache bundle.
set -eo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
SRC_DIR=${SRC_DIR:-"$REPO_ROOT/src"}
OUT_DIR=${OUT_DIR:-"$REPO_ROOT/dist"}
PLAT=${PLAT:-manylinux_2_34_aarch64}
PATCH_REV=${PATCH_REV:-}
WORKERS=${WORKERS:-$(nproc)}
(( WORKERS > 16 )) && WORKERS=16

source /usr/local/Ascend/ascend-toolkit/set_env.sh
if [ -f /usr/local/Ascend/nnal/atb/set_env.sh ]; then
  source /usr/local/Ascend/nnal/atb/set_env.sh
fi
set -u

export TORCH_DEVICE_BACKEND_AUTOLOAD=0
mkdir -p "$OUT_DIR"
OUT_DIR=$(cd "$OUT_DIR" && pwd)
mkdir -p "$OUT_DIR/wheels" "$OUT_DIR/cache" "$OUT_DIR/work" "$OUT_DIR/release"

echo "=== [0/6] Preflight toolchain & ABI environment ==="
REPO_ROOT="$REPO_ROOT" python3 - <<'PY'
import json, os, platform, sys
from pathlib import Path
import torch, torch_npu, tilelang

manifest = json.loads((Path(os.environ["REPO_ROOT"]) / "manifest.json").read_text(encoding="utf-8"))
tgt = manifest["target"]

assert platform.machine() == "aarch64", f"Expected aarch64, got {platform.machine()}"
py_ver = f"{sys.version_info[0]}.{sys.version_info[1]}"
assert py_ver == tgt["python"], f"Expected Python {tgt['python']}, got {py_ver}"
assert torch.compiled_with_cxx11_abi(), "Expected PyTorch compiled with CXX11_ABI=1"
assert torch.__version__.startswith(tgt["torch"]), f"Expected torch {tgt['torch']}, got {torch.__version__}"
assert torch_npu.__version__.startswith(tgt["torch"]), f"Expected torch_npu {tgt['torch']}, got {torch_npu.__version__}"
assert tilelang.__version__ == tgt["tilelang"], f"Expected tilelang {tgt['tilelang']}, got {tilelang.__version__}"

cann_info = Path("/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascend_toolkit_install.info")
assert cann_info.is_file(), f"Missing CANN install info: {cann_info}"
cann_ver = ""
for line in cann_info.read_text(encoding="utf-8").splitlines():
    if line.startswith("version="):
        cann_ver = line.split("=", 1)[1].strip()
        break
assert cann_ver.startswith(tgt["cann"]), f"Expected CANN {tgt['cann']}, got {cann_ver!r}"
print(
    f"[PREFLIGHT OK] Python {sys.version.split()[0]}, CANN={cann_ver}, "
    f"torch={torch.__version__}, torch_npu={torch_npu.__version__}, tilelang={tilelang.__version__}"
)
PY

echo "=== [1/6] Fetch pinned upstream sources ==="
if [ "${SKIP_FETCH:-0}" = "1" ]; then
  python3 "$REPO_ROOT/build/fetch_sources.py" --src-dir "$SRC_DIR" --verify-only
else
  python3 "$REPO_ROOT/build/fetch_sources.py" --src-dir "$SRC_DIR"
fi

PATCH_ARG=()
if [ -n "$PATCH_REV" ]; then
  PATCH_ARG=(--patch-rev "$PATCH_REV")
fi

echo "=== [2/6] Build 5 ABI-compatible wheels on CPU ==="
rm -f "$OUT_DIR/wheels/"*.whl
python3 "$REPO_ROOT/build/build_deep_gemm.py" \
  --src "$SRC_DIR/DeepGEMM-Ascend" --patches "$REPO_ROOT/patches" --out "$OUT_DIR/wheels" --plat "$PLAT" "${PATCH_ARG[@]}"
python3 "$REPO_ROOT/build/build_deep_ep.py" \
  --src "$SRC_DIR/DeepEP-Ascend" --patches "$REPO_ROOT/patches" --out "$OUT_DIR/wheels" --plat "$PLAT" "${PATCH_ARG[@]}"
python3 "$REPO_ROOT/build/build_deep_select.py" \
  --src "$SRC_DIR/DeepSelect" --patches "$REPO_ROOT/patches" --out "$OUT_DIR/wheels" --plat "$PLAT" "${PATCH_ARG[@]}"
python3 "$REPO_ROOT/build/build_flash_mla.py" \
  --flashmla-src "$SRC_DIR/FlashMLA" --deepinfer-src "$SRC_DIR/DeepInfer" --out "$OUT_DIR/wheels" --plat "$PLAT" "${PATCH_ARG[@]}"
python3 "$REPO_ROOT/build/build_tile_kernels.py" \
  --src "$SRC_DIR/TileKernels" --out "$OUT_DIR/wheels" "${PATCH_ARG[@]}"

echo "=== [3/6] Verify strict ABI gate & clean CPU import ==="
python3 "$REPO_ROOT/tests/test_wheel_abi.py" --max-glibc 2.34 "$OUT_DIR/wheels/"*.whl
python3 -m pip install -q --no-deps --force-reinstall "$OUT_DIR/wheels/"*.whl
python3 "$REPO_ROOT/tests/test_clean_import.py"

echo "=== [4/6] Precompile DG_JIT, TILELANG, and EP_JIT caches on pure CPU ==="
rm -rf "$OUT_DIR/work/dg_jit" "$OUT_DIR/work/tilelang" "$OUT_DIR/work/ep_jit"
python3 "$REPO_ROOT/build/precompile_deepep.py" \
  --cache-dir "$OUT_DIR/work/ep_jit" --workers "$WORKERS"
python3 "$REPO_ROOT/build/precompile_tilelang.py" \
  --cache-dir "$OUT_DIR/work/tilelang" --deepinfer-src "$SRC_DIR/DeepInfer" --workers "$WORKERS"
python3 "$REPO_ROOT/build/precompile_deepgemm.py" \
  --cache-dir "$OUT_DIR/work/dg_jit" --workers "$WORKERS"

echo "=== [5/6] Pack unified JIT cache wheel & archive and verify integrity ==="
rm -f "$OUT_DIR/cache/"dsv41_jit_cache-*.tar.gz "$OUT_DIR/wheels/"deep_jit_cache_a5-*.whl
RELEASE_TAG=$(python3 -c "import json; print(json.load(open('$REPO_ROOT/manifest.json'))['release_tag'])")
CACHE_ARCHIVE="$OUT_DIR/cache/dsv41_jit_cache-${RELEASE_TAG}.tar.gz"
python3 "$REPO_ROOT/build/pack_cache.py" \
  --dg-dir "$OUT_DIR/work/dg_jit" \
  --tl-dir "$OUT_DIR/work/tilelang" \
  --ep-dir "$OUT_DIR/work/ep_jit" \
  --wheel-out "$OUT_DIR/wheels" \
  --out "$CACHE_ARCHIVE"
CACHE_WHEEL=$(ls "$OUT_DIR/wheels/"deep_jit_cache_a5-*.whl)
python3 "$REPO_ROOT/tests/test_wheel_abi.py" --max-glibc 2.34 "$CACHE_WHEEL"
python3 "$REPO_ROOT/tests/test_cache_integrity.py" "$CACHE_WHEEL"
python3 "$REPO_ROOT/tests/test_cache_integrity.py" --no-dg-scan "$CACHE_ARCHIVE"

echo "=== [6/6] Stage flat release directory & verify SHA256SUMS ==="
rm -rf "$OUT_DIR/release"
mkdir -p "$OUT_DIR/release"
cp -f "$OUT_DIR/wheels/"*.whl "$OUT_DIR/cache/"*.tar.gz "$OUT_DIR/release/"
(
  cd "$OUT_DIR/release"
  sha256sum *.whl *.tar.gz > SHA256SUMS
  sha256sum -c SHA256SUMS
)
ls -lh "$OUT_DIR/release/"
echo "BUILD_ALL_DONE"
