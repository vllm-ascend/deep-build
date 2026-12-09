#!/usr/bin/env python3
"""L1 unit tests for scripts/parse_cann_image.py (no docker, no network)."""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import parse_cann_image  # noqa: E402

IMAGE = "swr.cn-north-12.myhuaweicloud.com/atlas_inference/cann"


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        (
            f"{IMAGE}:9.3.0_20261203200000-950-ubuntu22.04-py3.12",
            {"version": "9.3.0", "build": "20261203200000", "arch": "950", "python": "3.12"},
        ),
        (
            f"{IMAGE}:9.3.0-beta.2-950-ubuntu22.04-py3.11",
            {"version": "9.3.0-beta.2", "build": "", "arch": "950", "python": "3.11"},
        ),
        (
            f"{IMAGE}:9.2.1-950-ubuntu22.04-py3.12",
            {"version": "9.2.1", "build": "", "arch": "950", "python": "3.12"},
        ),
        (
            f"{IMAGE}:9.3.0-beta.2_20261203200000-950-ubuntu22.04-py3.11",
            {"version": "9.3.0-beta.2", "build": "20261203200000", "arch": "950", "python": "3.11"},
        ),
    ],
)
def test_parses_supported_tags(ref: str, expected: dict) -> None:
    baseline = parse_cann_image.resolve(ref)
    for key, value in expected.items():
        assert baseline[key] == value
    assert baseline["image"] == ref


@pytest.mark.parametrize(
    ("ref", "suffix"),
    [
        (
            f"{IMAGE}:9.3.0_20261203200000-950-ubuntu22.04-py3.12",
            "cann9.3.0.20261203200000",
        ),
        (f"{IMAGE}:9.3.0-beta.2-950-ubuntu22.04-py3.11", "cann9.3.0.beta.2"),
        (f"{IMAGE}:9.2.1-950-ubuntu22.04-py3.12", "cann9.2.1"),
        (
            f"{IMAGE}:9.3.0-beta.2_20261203200000-950-ubuntu22.04-py3.11",
            "cann9.3.0.beta.2.20261203200000",
        ),
    ],
)
def test_suffix_is_pep440_local(ref: str, suffix: str) -> None:
    from packaging.version import Version

    baseline = parse_cann_image.resolve(ref)
    assert baseline["suffix"] == suffix
    # The suffix is embedded in a local version; it must already be normalized.
    assert str(Version(f"1.0+{suffix}")) == f"1.0+{suffix}"


def test_digest_is_stripped_before_parsing() -> None:
    ref = f"{IMAGE}:9.3.0_20261203200000-950-ubuntu22.04-py3.12@sha256:9317491e"
    baseline = parse_cann_image.resolve(ref)
    assert baseline["version"] == "9.3.0"
    assert baseline["build"] == "20261203200000"
    assert baseline["image"] == ref


def test_explicit_version_overrides_tag() -> None:
    baseline = parse_cann_image.resolve(f"{IMAGE}:unparseable", version="9.4.0", build="20270101000000")
    assert baseline["version"] == "9.4.0"
    assert baseline["build"] == "20270101000000"
    assert baseline["suffix"] == "cann9.4.0.20270101000000"


def test_explicit_version_without_build_drops_timestamp() -> None:
    baseline = parse_cann_image.resolve(f"{IMAGE}:unparseable", version="9.4.0")
    assert baseline["build"] == ""
    assert baseline["suffix"] == "cann9.4.0"


@pytest.mark.parametrize("ref", [f"{IMAGE}:latest", f"{IMAGE}@sha256:9317491e", IMAGE])
def test_unparseable_references_fail_loudly(ref: str) -> None:
    with pytest.raises(parse_cann_image.ImageTagError):
        parse_cann_image.resolve(ref)


def test_build_requires_version() -> None:
    with pytest.raises(parse_cann_image.ImageTagError):
        parse_cann_image.resolve(f"{IMAGE}:latest", build="20270101000000")


def test_github_env_output(tmp_path) -> None:
    env_file = tmp_path / "github_env"
    env_file.write_text("EXISTING=1\n", encoding="utf-8")
    ref = f"{IMAGE}:9.3.0_20261203200000-950-ubuntu22.04-py3.12"
    parse_cann_image.main(["--image", ref, "--github-env", str(env_file)])
    text = env_file.read_text(encoding="utf-8")
    assert "EXISTING=1" in text
    assert "DEEP_CANN_VERSION=9.3.0" in text
    assert "DEEP_CANN_BUILD=20261203200000" in text
    assert f"DEEP_CANN_IMAGE={ref}" in text
    assert "DEEP_CANN_SUFFIX=cann9.3.0.20261203200000" in text
