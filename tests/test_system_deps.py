#!/usr/bin/env python3
"""L1 tests for the in-container system build dependencies."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "install_system_deps.sh"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
BUILD_ALL = REPO_ROOT / "scripts" / "build_all.sh"


def test_script_installs_elfutils_headers() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash")
    assert "set -euo pipefail" in text
    # DeepJIT's deep_jit/utils/exception.hpp includes this header.
    assert "/usr/include/elfutils/libdwfl.h" in text
    assert "elfutils-devel" in text
    assert "elfutils-libelf-devel" in text
    # ninja avoids setuptools' slow distutils fallback.
    assert "ninja" in text


def test_workflow_installs_system_deps_before_building() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "scripts/install_system_deps.sh" in text
    assert text.index("scripts/install_system_deps.sh") < text.index("build/install_deps.py")


def test_build_all_fails_fast_when_header_is_missing() -> None:
    text = BUILD_ALL.read_text(encoding="utf-8")
    assert "/usr/include/elfutils/libdwfl.h" in text
    assert "install_system_deps.sh" in text
