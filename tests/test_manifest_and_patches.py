#!/usr/bin/env python3
"""L1 fast static tests: manifest schema, patch files, and Python syntax."""

import json
import py_compile
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
EXPECTED_PACKAGES = {
    "deep-gemm-ascend",
    "deep-ep-ascend",
    "deep-select-ascend",
    "flash-mla-ascend",
    "tile-kernels",
}


def test_manifest_schema_and_commits():
    manifest = json.loads((REPO_ROOT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["release_tag"].startswith("public-release-")
    target = manifest["target"]
    assert target["npu_arch"] == "dav-3510"
    assert target["num_aicore_cores"] == 32
    assert target["num_vec_cores"] == 64
    assert target["torch_npu"].startswith(target["torch"]), "torch_npu must track the torch pin"

    model = manifest["model_profile"]
    assert model["prefill_ep_sizes"] == [8]
    assert set(model["decode_ep_sizes"]) >= {8, 16, 32, 64, 128}

    pkgs = manifest["packages"]
    assert set(pkgs.keys()) == EXPECTED_PACKAGES
    for name, spec in pkgs.items():
        assert HEX40_RE.match(spec["commit"]), f"{name}: commit must be a 40-char SHA"
        assert spec["base_version"], f"{name}: missing base_version"
        for patch_name in spec.get("patches", []):
            patch_path = REPO_ROOT / "patches" / patch_name
            assert patch_path.is_file(), f"{name}: missing patch file {patch_path}"
            assert patch_path.stat().st_size > 0, f"{name}: empty patch file {patch_path}"
    fmla = pkgs["flash-mla-ascend"]
    assert HEX40_RE.match(fmla["deepinfer_commit"]), "flash-mla-ascend: deepinfer_commit must be 40-char SHA"


def test_all_python_scripts_compile():
    py_files = sorted(list((REPO_ROOT / "build").glob("*.py")) + list((REPO_ROOT / "tests").glob("*.py")))
    assert py_files, "Expected Python scripts under build/ and tests/"
    for path in py_files:
        py_compile.compile(str(path), doraise=True)


def test_version_formatting():
    import sys

    sys.path.insert(0, str(REPO_ROOT / "build"))
    from common import format_version

    assert format_version("0.1.6", "fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7") == "0.1.6+gfd5d22d"
    assert format_version("0.1.6", "012345685e17d6b47bab5587a53cde4a7c3c7cf7") == "0.1.6+g0123456"
    assert format_version("0.1.6", "fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7", "r2") == "0.1.6+gfd5d22d.r2"


def test_wheel_abi_gate_rejects_empty_native_wheel(tmp_path):
    import sys
    from zipfile import ZipFile

    sys.path.insert(0, str(REPO_ROOT / "tests"))
    from test_wheel_abi import verify_wheel

    empty_native = tmp_path / "deep_gemm_ascend-0.1.6+gfd5d22d-cp312-cp312-manylinux_2_34_aarch64.whl"
    with ZipFile(empty_native, "w") as zf:
        zf.writestr("deep_gemm/__init__.py", "")
    errs = verify_wheel(empty_native, max_glibc=(2, 34))
    assert any("expected native .so payload" in e for e in errs), f"Expected rejection, got: {errs}"


def test_replace_exact_fails_on_drift():
    import pytest
    import sys

    sys.path.insert(0, str(REPO_ROOT / "build"))
    from common import replace_exact

    assert replace_exact("a=1\nb=2", "a=1", "a=9") == "a=9\nb=2"
    with pytest.raises(RuntimeError):
        replace_exact("a=2", "a=1", "a=9")
