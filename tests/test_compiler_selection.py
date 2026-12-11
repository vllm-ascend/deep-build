#!/usr/bin/env python3
"""L1 tests for selecting a C++ compiler with the C++20 ``<format>`` header."""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "build"))

import common  # noqa: E402


def fake_compilers(tmp_path: Path, *names: str) -> tuple[Path, ...]:
    paths = []
    for name in names:
        path = tmp_path / name
        path.write_text("", encoding="utf-8")
        paths.append(path)
    return tuple(paths)


def isolate_candidates(monkeypatch, candidates: tuple[Path, ...]) -> None:
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr(common, "CXX_PATH_CANDIDATES", candidates)
    monkeypatch.setattr(common, "CXX_NAME_CANDIDATES", ())
    monkeypatch.setattr(common.platform, "machine", lambda: "x86_64")


def test_candidate_list_contains_gcc13() -> None:
    assert any("g++-13" in str(path) for path in common.CXX_PATH_CANDIDATES)
    assert "g++-13" in common.CXX_NAME_CANDIDATES


def test_format_build_skips_gcc12(monkeypatch, tmp_path) -> None:
    gcc12, gcc13 = fake_compilers(tmp_path, "g++-12", "g++-13")
    isolate_candidates(monkeypatch, (gcc12, gcc13))
    monkeypatch.setattr(
        common, "compiler_supports_format", lambda cxx: Path(cxx).name == "g++-13"
    )

    assert common.select_cxx20_compiler(tmp_path, require_format=True) == (str(gcc13), False)


def test_flash_mla_keeps_gcc12(monkeypatch, tmp_path) -> None:
    gcc12, gcc13 = fake_compilers(tmp_path, "g++-12", "g++-13")
    isolate_candidates(monkeypatch, (gcc12, gcc13))
    monkeypatch.setattr(
        common, "compiler_supports_format", lambda cxx: Path(cxx).name == "g++-13"
    )

    # require_format=False must not probe, and must preserve the old preference.
    assert common.select_cxx20_compiler(tmp_path) == (str(gcc12), False)


def test_env_cxx_without_format_fails(monkeypatch, tmp_path) -> None:
    (gcc12,) = fake_compilers(tmp_path, "g++-12")
    isolate_candidates(monkeypatch, (gcc12,))
    monkeypatch.setenv("CXX", str(gcc12))
    monkeypatch.setattr(common, "compiler_supports_format", lambda cxx: False)

    with pytest.raises(RuntimeError, match="does not provide"):
        common.select_cxx20_compiler(tmp_path, require_format=True)


def test_no_format_compiler_fails(monkeypatch, tmp_path) -> None:
    (gcc12,) = fake_compilers(tmp_path, "g++-12")
    isolate_candidates(monkeypatch, (gcc12,))
    monkeypatch.setattr(common, "compiler_supports_format", lambda cxx: False)

    with pytest.raises(RuntimeError, match="no C\\+\\+ compiler with"):
        common.select_cxx20_compiler(tmp_path, require_format=True)


def test_missing_compiler_has_no_format() -> None:
    assert common.compiler_supports_format("definitely-not-a-real-compiler-xyz") is False


def test_only_format_dependent_builders_require_gcc13() -> None:
    build = REPO_ROOT / "build"
    for name in ("build_deep_gemm.py", "build_deep_ep.py"):
        text = (build / name).read_text(encoding="utf-8")
        assert "base_abi_env(cann, require_format=True)" in text, name
    # DeepSelect patches out std::format and may keep the older compiler.
    text = (build / "build_deep_select.py").read_text(encoding="utf-8")
    assert "require_format" not in text


def test_static_libstdcxx_path_resolves_file(monkeypatch, tmp_path) -> None:
    archive = tmp_path / "libstdc++.a"
    archive.write_bytes(b"!<arch>\n")
    monkeypatch.setattr(common.subprocess, "check_output", lambda cmd, text=True: f"{archive}\n")
    assert common.static_libstdcxx_path("g++-13") == str(archive.resolve())


def test_static_libstdcxx_path_fails_when_missing(monkeypatch) -> None:
    monkeypatch.setattr(common.subprocess, "check_output", lambda cmd, text=True: "libstdc++.a\n")
    with pytest.raises(RuntimeError, match="Could not locate static libstdc\\+\\+\\.a"):
        common.static_libstdcxx_path("g++-13")


def test_static_libstdcxx_builders_pass_extra_objects() -> None:
    build = REPO_ROOT / "build"
    for name in ("build_deep_gemm.py", "build_deep_ep.py", "build_deep_select.py"):
        text = (build / name).read_text(encoding="utf-8")
        assert "static_libstdcxx_path(" in text, name
        assert "extra_objects=[" in text, name


def test_abi_gate_flags_leaked_std_symbols(monkeypatch, tmp_path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "tests"))
    import test_wheel_abi  # noqa: E402

    fake_dyn_syms = (
        "Symbol table '.dynsym' contains 5 entries:\n"
        "   Num:    Value          Size Type    Bind   Vis      Ndx Name\n"
        "     0: 0000000000000000     0 NOTYPE  LOCAL  DEFAULT  UND\n"
        "     1: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND _ZNSt10filesystem6statusERKNS_7__cxx114pathERSt10error_code\n"
        "     2: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND _ZSt21ios_base_library_initv\n"
        "     3: 0000000000000000     0 FUNC    GLOBAL DEFAULT  UND _ZN3c106detail14torchCheckFailEPKcS2_jRKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE\n"
        "     4: 0000000000010000    32 FUNC    GLOBAL DEFAULT   12 _ZNSt10filesystem6statusERKNS_7__cxx114pathERSt10error_code\n"
    )
    monkeypatch.setattr(
        test_wheel_abi.subprocess,
        "check_output",
        lambda cmd, text=True, stderr=None: fake_dyn_syms,
    )
    leaked = test_wheel_abi.find_leaked_std_symbols(tmp_path / "fake.so")
    assert leaked == [
        "_ZNSt10filesystem6statusERKNS_7__cxx114pathERSt10error_code",
        "_ZSt21ios_base_library_initv",
    ]
