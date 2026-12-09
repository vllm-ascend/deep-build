#!/usr/bin/env python3
"""L1 tests for the package-selection contract shared by build_all.sh and fetch_sources.py.

The set of buildable packages lives in three places (manifest.json, the
`ALL_PACKAGES` string in scripts/build_all.sh, and `PKG_SOURCES` in
build/fetch_sources.py). These tests keep them from drifting apart.
"""

import json
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "build"))

import fetch_sources  # noqa: E402

MANIFEST = json.loads((REPO_ROOT / "manifest.json").read_text(encoding="utf-8"))
MANIFEST_PACKAGES = set(MANIFEST["packages"]) | {MANIFEST["cache_package"]["name"]}
ALL_SOURCES = {
    "DeepGEMM-Ascend",
    "DeepEP-Ascend",
    "DeepSelect",
    "FlashMLA",
    "TileKernels",
    "DeepInfer",
}


def _build_all_packages() -> str:
    text = (REPO_ROOT / "scripts" / "build_all.sh").read_text(encoding="utf-8")
    match = re.search(r'^ALL_PACKAGES="([^"]+)"', text, re.MULTILINE)
    assert match, "ALL_PACKAGES not found in scripts/build_all.sh"
    return match.group(1)


def test_package_sets_agree_across_manifest_script_and_fetcher() -> None:
    assert set(fetch_sources.PKG_SOURCES) == MANIFEST_PACKAGES
    assert set(_build_all_packages().split(",")) == MANIFEST_PACKAGES


def test_empty_selection_fetches_every_source() -> None:
    assert fetch_sources.selected_folders("") == ALL_SOURCES
    assert fetch_sources.selected_folders("   ") == ALL_SOURCES


@pytest.mark.parametrize(
    "packages, expected",
    [
        ("tile-kernels", {"TileKernels"}),
        ("flash-mla-ascend", {"FlashMLA", "DeepInfer"}),
        ("deep-jit-cache-a5", ALL_SOURCES),
        ("deep-gemm-ascend,deep-select-ascend", {"DeepGEMM-Ascend", "DeepSelect"}),
        (" deep-ep-ascend , flash-mla-ascend ", {"DeepEP-Ascend", "FlashMLA", "DeepInfer"}),
    ],
)
def test_selected_folders_maps_subsets(packages: str, expected: set[str]) -> None:
    assert fetch_sources.selected_folders(packages) == expected


def test_selected_folders_rejects_unknown_package() -> None:
    with pytest.raises(SystemExit, match="Unknown package"):
        fetch_sources.selected_folders("deep-gemm,not-a-package")
