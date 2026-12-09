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


def test_script_supports_ubuntu_apt_images() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    # The SWR CANN image is Ubuntu 22.04 and needs apt + the native toolchain.
    assert "apt-get" in text
    assert "libdw-dev" in text
    assert "build-essential" in text
    # g++ 11 on jammy is too old for the C++20 sources; g++-12 is explicit.
    assert "gcc-12" in text
    assert "g++-12" in text
    # DeepGEMM/DeepEP need <format>, which libstdc++ only ships from GCC 13.
    assert "gcc-13" in text
    assert "g++-13" in text
    assert "ppa:ubuntu-toolchain-r/test" in text
    assert "#include <format>" in text


def test_workflow_uses_swr_ubuntu_cann_image() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    # The tag drives the wheel version suffix and is the default image.
    assert (
        "swr.ap-southeast-1.myhuaweicloud.com/base_image/ascend-ci/atlas_inference/cann:"
        "9.3.0_20261203200000-950-ubuntu22.04-py3.12"
    ) in text
    assert "scripts/parse_cann_image.py" in text
    # The tag is the only source: no manual version/build inputs.
    assert "cann_version" not in text
    assert "cann_build" not in text
    assert "INPUT_CANN_VERSION" not in text
    assert "INPUT_CANN_BUILD" not in text
    assert (
        'python3 scripts/parse_cann_image.py --image "$BUILD_IMAGE" --github-env "$GITHUB_ENV"' in text
    )
    # The parsed baseline must reach the container.
    for var in ("DEEP_CANN_VERSION", "DEEP_CANN_BUILD", "DEEP_CANN_IMAGE"):
        assert f"-e {var}=" in text


def test_build_all_preflight_accepts_injected_cann_baseline() -> None:
    text = BUILD_ALL.read_text(encoding="utf-8")
    assert "DEEP_CANN_VERSION" in text
    assert "DEEP_CANN_BUILD" in text
    # The tag only carries X.Y.Z while the toolkit reports a patch suffix
    # (9.3.0.P253), so the preflight must compare the numeric core.
    assert "cann_version_core(expected_cann)" in text
    assert "cann_version_core(cann_ver)" in text
    # DeepGEMM/DeepEP need C++20 <format>; fail before the long build if the
    # selected compiler lacks it.
    assert "select_cxx20_compiler(cann_home(), require_format=True)" in text


def test_workflow_installs_system_deps_before_building() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "scripts/install_system_deps.sh" in text
    assert text.index("scripts/install_system_deps.sh") < text.index("build/install_deps.py")


def test_build_all_fails_fast_when_header_is_missing() -> None:
    text = BUILD_ALL.read_text(encoding="utf-8")
    assert "/usr/include/elfutils/libdwfl.h" in text
    assert "install_system_deps.sh" in text
