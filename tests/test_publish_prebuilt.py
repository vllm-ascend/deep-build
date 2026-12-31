"""Unit tests for build/download_prebuilt.py and publish-prebuilt workflow."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "build"))

import download_prebuilt as dp  # noqa: E402


from zipfile import ZipFile, ZipInfo


def _write_wheel(path: Path, data: bytes) -> str:
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _write_zip_wheel(path: Path, member_bytes: bytes, timestamp: tuple[int, int, int, int, int, int]) -> str:
    with ZipFile(path, "w") as zf:
        info = ZipInfo("tile_kernels/__init__.py", date_time=timestamp)
        zf.writestr(info, member_bytes)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_load_allowed_projects_matches_six_public_packages():
    allowed = dp.load_allowed_projects()
    assert allowed == {
        "deep-gemm-ascend",
        "deep-ep-ascend",
        "deep-select-ascend",
        "flash-mla-ascend",
        "tile-kernels",
        "deep-jit-cache-a5",
    }


def test_parse_sha256sums_rejects_unlisted_and_unsafe_entries():
    allowed = dp.load_allowed_projects()
    valid_sha = "a" * 64
    ok = dp.parse_sha256sums(
        f"{valid_sha}  deep_gemm_ascend-0.1.6+gfd5d22d.p6.cann9.3.0.20261222201300-cp312-cp312-manylinux_2_35_x86_64.whl\n",
        allowed,
    )
    assert len(ok) == 1

    for bad_line in (
        f"{valid_sha}  unknown_pkg-0.1.0-cp312-cp312-manylinux_2_35_x86_64.whl",
        f"{valid_sha}  ../deep_gemm_ascend-0.1.6-cp312-cp312-manylinux_2_35_x86_64.whl",
        f"{valid_sha}  deep_gemm_ascend-0.1.6.tar.gz",
        "notahash  deep_gemm_ascend-0.1.6-cp312-cp312-manylinux_2_35_x86_64.whl",
    ):
        with pytest.raises(ValueError):
            dp.parse_sha256sums(bad_line + "\n", allowed)


def test_sibling_wheel_url_encodes_plus_and_requires_https():
    url = dp.sibling_wheel_url(
        "https://example.invalid/staging/x86_64/SHA256SUMS",
        "deep_gemm_ascend-0.1.6+gfd5d22d.p6.cann9.3.0.20261222201300-cp312-cp312-manylinux_2_35_x86_64.whl",
    )
    assert url == (
        "https://example.invalid/staging/x86_64/"
        "deep_gemm_ascend-0.1.6%2Bgfd5d22d.p6.cann9.3.0.20261222201300-cp312-cp312-manylinux_2_35_x86_64.whl"
    )
    with pytest.raises(ValueError):
        dp.sibling_wheel_url("http://example.invalid/SHA256SUMS", "tile_kernels-2.2.0-py3-none-any.whl")


def test_stage_from_dir_merges_multi_arch_and_dedups_pure_python(tmp_path: Path):
    arm_dir = tmp_path / "in" / "arm"
    x86_dir = tmp_path / "in" / "x86"
    arm_dir.mkdir(parents=True)
    x86_dir.mkdir(parents=True)

    arm_whl = "deep_gemm_ascend-0.1.6+gfd5d22d.p6-cp312-cp312-manylinux_2_35_aarch64.whl"
    x86_whl = "deep_gemm_ascend-0.1.6+gfd5d22d.p6-cp312-cp312-manylinux_2_35_x86_64.whl"
    any_whl = "tile_kernels-2.2.0+g370fc7f.p6-py3-none-any.whl"

    sha_arm = _write_wheel(arm_dir / arm_whl, b"arm-bytes")
    sha_x86 = _write_wheel(x86_dir / x86_whl, b"x86-bytes")
    sha_any_1 = _write_zip_wheel(arm_dir / any_whl, b"x = 1\n", (2026, 12, 31, 1, 0, 0))
    sha_any_2 = _write_zip_wheel(x86_dir / any_whl, b"x = 1\n", (2026, 12, 31, 2, 0, 0))
    assert sha_any_1 != sha_any_2

    (arm_dir / "SHA256SUMS").write_text(f"{sha_arm}  {arm_whl}\n{sha_any_1}  {any_whl}\n", encoding="utf-8")
    (x86_dir / "SHA256SUMS").write_text(f"{sha_x86}  {x86_whl}\n{sha_any_2}  {any_whl}\n", encoding="utf-8")

    out = tmp_path / "release"
    assert dp.main(["--out", str(out), "--merge-dir", str(tmp_path / "in")]) == 0
    assert sorted(p.name for p in out.glob("*.whl")) == sorted([arm_whl, x86_whl, any_whl])
    assert (out / any_whl).read_bytes() == (arm_dir / any_whl).read_bytes()

    # Differing member bytes in pure-Python wheels must fail.
    sha_any_bad = _write_zip_wheel(x86_dir / any_whl, b"x = 2\n", (2026, 12, 31, 2, 0, 0))
    (x86_dir / "SHA256SUMS").write_text(f"{sha_x86}  {x86_whl}\n{sha_any_bad}  {any_whl}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting pure-Python wheel contents"):
        dp.main(["--out", str(tmp_path / "release2"), "--merge-dir", str(tmp_path / "in")])


def test_stage_from_dir_rejects_checksum_mismatch(tmp_path: Path):
    src = tmp_path / "in"
    src.mkdir()
    whl = "deep_gemm_ascend-0.1.6+gfd5d22d.p6-cp312-cp312-manylinux_2_35_x86_64.whl"
    _write_wheel(src / whl, b"real-bytes")
    (src / "SHA256SUMS").write_text(f"{'0' * 64}  {whl}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="sha256 mismatch"):
        dp.stage_from_dir(src, tmp_path / "out", dp.load_allowed_projects(), {})


def test_resolve_staging_url_joins_relative_paths_and_blocks_traversal():
    url = dp.resolve_staging_url(
        "https://example.invalid/staging/wheels/",
        "deep-build/p6/cann9.3.0.20261222201300/x86_64/SHA256SUMS",
    )
    assert url == "https://example.invalid/staging/wheels/deep-build/p6/cann9.3.0.20261222201300/x86_64/SHA256SUMS"
    for bad in ("../secret/SHA256SUMS", "https://other.invalid/SHA256SUMS", ""):
        with pytest.raises(ValueError):
            dp.resolve_staging_url("https://example.invalid/staging/wheels", bad)
    with pytest.raises(ValueError):
        dp.resolve_staging_url("http://example.invalid/staging/wheels", "deep-build/p6/SHA256SUMS")
