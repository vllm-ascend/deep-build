#!/usr/bin/env python3
"""L1 unit tests for scripts/select_packages.py."""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import select_packages  # noqa: E402

ALL = list(select_packages.ALL_PACKAGES)


def flags(**enabled: bool) -> dict[str, bool]:
    values = {flag: False for flag in select_packages.FLAG_ENV}
    values.update(enabled)
    return values


def clear_input_env(monkeypatch) -> None:
    for env in select_packages.FLAG_ENV.values():
        monkeypatch.delenv(env, raising=False)


def test_default_manual_dispatch_builds_all() -> None:
    assert select_packages.select("workflow_dispatch", flags(**{f: True for f in select_packages.FLAG_ENV})) == ALL


def test_subset_selection() -> None:
    assert select_packages.select("workflow_dispatch", flags(tile_kernels=True)) == ["tile-kernels"]
    assert select_packages.select(
        "workflow_dispatch", flags(deep_gemm=True, deep_select=True)
    ) == ["deep-gemm-ascend", "deep-select-ascend"]


def test_jit_cache_implies_all_operator_wheels() -> None:
    assert select_packages.select("workflow_dispatch", flags(jit_cache=True)) == ALL
    assert select_packages.select(
        "workflow_dispatch", flags(jit_cache=True, tile_kernels=True)
    ) == ALL


def test_empty_manual_dispatch_fails() -> None:
    with pytest.raises(select_packages.SelectionError, match="no packages selected"):
        select_packages.select("workflow_dispatch", flags())


def test_tag_push_builds_all() -> None:
    # Empty PACKAGES is build_all.sh's "everything" sentinel.
    assert select_packages.select("push", flags()) == []


def test_read_flags_from_environment(monkeypatch) -> None:
    clear_input_env(monkeypatch)
    monkeypatch.setenv("INPUT_TILE_KERNELS", "true")
    monkeypatch.setenv("INPUT_DEEP_GEMM", "false")
    values = select_packages.read_flags()
    assert values["tile_kernels"] is True
    assert values["deep_gemm"] is False
    assert values["jit_cache"] is False


def test_github_env_output(monkeypatch, tmp_path) -> None:
    clear_input_env(monkeypatch)
    monkeypatch.setenv("INPUT_DEEP_EP", "true")
    env_file = tmp_path / "github_env"
    env_file.write_text("EXISTING=1\n", encoding="utf-8")

    assert select_packages.main(
        ["--event", "workflow_dispatch", "--github-env", str(env_file)]
    ) == 0

    text = env_file.read_text(encoding="utf-8")
    assert "EXISTING=1" in text
    assert "PACKAGES=deep-ep-ascend" in text


def test_tag_push_writes_empty_packages(monkeypatch, tmp_path) -> None:
    clear_input_env(monkeypatch)
    env_file = tmp_path / "github_env"
    assert select_packages.main(["--event", "push", "--github-env", str(env_file)]) == 0
    assert "PACKAGES=\n" in env_file.read_text(encoding="utf-8")


def test_empty_dispatch_exits(monkeypatch) -> None:
    clear_input_env(monkeypatch)
    with pytest.raises(SystemExit) as excinfo:
        select_packages.main(["--event", "workflow_dispatch"])
    assert excinfo.value.code == 2


def test_workflow_exposes_one_checkbox_per_package() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    # The old free-form string input is gone.
    assert "      packages:" not in text
    for flag in select_packages.FLAG_ENV:
        assert f"      {flag}:\n" in text
    assert "type: boolean" in text
    assert "python3 scripts/select_packages.py" in text
    # The resolved list must be passed to the container.
    assert '-e PACKAGES="$PACKAGES"' in text
