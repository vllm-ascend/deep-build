#!/usr/bin/env python3
"""ABI verification gate for Ascend 950 (A5) deep-series wheels."""

import argparse
import re
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

MAX_GLIBC = (2, 35)
MAX_GLIBCXX = (3, 4, 30)  # manylinux_2_35 / Ubuntu 22.04 ship 3.4.30

# Expected native binary presence and libstdc++ policy per distribution prefix.
WHEEL_POLICIES = {
    "deep_gemm_ascend": {"expect_so": True, "allow_libstdcxx": False},
    "deep_ep_ascend": {"expect_so": True, "allow_libstdcxx": False},
    "deep_select_ascend": {"expect_so": True, "allow_libstdcxx": False},
    "flash_mla_ascend": {"expect_so": True, "allow_libstdcxx": True},
    "tile_kernels": {"expect_so": False, "allow_libstdcxx": False},
    "deep_jit_cache_a5": {"expect_so": True, "allow_libstdcxx": True},
}

ALLOWED_NEEDED_PATTERNS = (
    r"^libc\.so\.\d+$",
    r"^libm\.so\.\d+$",
    r"^libdl\.so\.\d+$",
    r"^libpthread\.so\.\d+$",
    r"^librt\.so\.\d+$",
    r"^ld-linux-aarch64\.so\.\d+$",
    r"^ld-linux-x86-64\.so\.\d+$",
    r"^libgcc_s\.so\.\d+$",
    r"^libstdc\+\+\.so\.6$",  # gated per-wheel via allow_libstdcxx + MAX_GLIBCXX
    r"^libtorch(_cpu|_python|_npu)?\.so$",
    r"^libc10\.so$",
    r"^libshm\.so$",
    r"^libascendcl\.so$",
    r"^libnnopbase\.so$",
    r"^libopapi\.so$",
    r"^libhccl(_fwk)?\.so$",
    r"^libhcomm\.so$",
    r"^libtopoaddrinfo\.so$",
    r"^libaclnn_.*\.so$",
    r"^libruntime\.so$",
    r"^libprofapi\.so$",
    r"^liberror_manager\.so$",
    r"^libunified_dlog\.so$",
    r"^libmmpa\.so$",
    r"^libascend_dump\.so$",
    r"^libc_sec\.so$",
    r"^libz\.so\.\d+$",
    r"^libdw-[0-9a-f]+\.so\.\d+$",
    r"^libelf-[0-9a-f]+\.so\.\d+$",
    r"^libz-[0-9a-f]+\.so\.\d+$",
    r"^libbz2-[0-9a-f]+\.so\.\d+$",
    r"^liblzma-[0-9a-f]+\.so\.\d+$",
    r"^libzstd-[0-9a-f]+\.so\.\d+$",
)

FORBIDDEN_NEEDED = ("liboptiling.so",)
# Undefined dynamic symbols matching libstdc++ (std::* functions, methods,
# RTTI, vtables). Private-static-libstdc++ wheels must resolve these from their
# own libstdc++.a; leaking them to libtorch_cpu.so / libc10.so splits
# error_category singletons across libraries and breaks std::errc comparisons.
LEAKED_STD_SYMBOL_RE = re.compile(r"^(?:_Z(?:N?K?St|T[ISV]St)|__cxa_throw_bad_array_new_length$)")
FORBIDDEN_VENDORED_PREFIXES = (
    "libtorch",
    "libc10",
    "libascend",
    "libhccl",
    "libhcomm",
    "libopapi",
    "libnnopbase",
    "libruntime",
    "liberror_manager",
    "libunified_dlog",
    "libmmpa",
    "libc_sec",
)


def parse_version(ver: str) -> tuple[int, ...]:
    return tuple(int(x) for x in ver.split("."))


def find_leaked_std_symbols(so_path: Path) -> list[str]:
    """Return undefined dynamic symbols belonging to libstdc++."""
    out = subprocess.check_output(
        ["readelf", "--dyn-syms", "-W", str(so_path)],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    leaked: list[str] = []
    for line in out.splitlines():
        parts = line.split()
        # readelf --dyn-syms -W columns: Num: Value Size Type Bind Vis Ndx Name
        if len(parts) >= 8 and parts[6] == "UND":
            sym = parts[7].split("@", 1)[0]
            if LEAKED_STD_SYMBOL_RE.match(sym):
                leaked.append(sym)
    return leaked


ELF_MACHINE_BY_ARCH = {
    "aarch64": "AArch64",
    "x86_64": "Advanced Micro Devices X86-64",
}


def expected_elf_machine(wheel_name: str) -> str:
    """Infer the expected readelf Machine header string from a wheel filename."""
    stem = wheel_name[:-4] if wheel_name.endswith(".whl") else wheel_name
    plat_tag = stem.rsplit("-", 1)[-1]
    if "x86_64" in plat_tag:
        return ELF_MACHINE_BY_ARCH["x86_64"]
    if "aarch64" in plat_tag:
        return ELF_MACHINE_BY_ARCH["aarch64"]
    return ELF_MACHINE_BY_ARCH["aarch64"]


def inspect_elf(
    so_path: Path,
    rel_name: str,
    *,
    max_glibc: tuple[int, ...],
    allow_libstdcxx: bool,
    expected_machine: str = ELF_MACHINE_BY_ARCH["aarch64"],
) -> list[str]:
    errors: list[str] = []

    hdr = subprocess.check_output(["readelf", "-h", str(so_path)], text=True)
    if expected_machine not in hdr:
        errors.append(f"{rel_name}: expected {expected_machine} ELF machine header")

    dyn = subprocess.check_output(["readelf", "-d", str(so_path)], text=True)
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", dyn)
    rpaths = re.findall(r"\((?:RPATH|RUNPATH)\)\s+Library (?:rpath|runpath): \[([^\]]+)\]", dyn)

    print(f"  ELF: {rel_name}")
    print(f"    DT_NEEDED: {needed}")
    print(f"    RUNPATH:   {rpaths}")

    for lib in needed:
        if lib in FORBIDDEN_NEEDED:
            errors.append(f"{rel_name}: forbidden DT_NEEDED {lib}")
        if lib == "libstdc++.so.6" and not allow_libstdcxx:
            errors.append(f"{rel_name}: unexpected direct DT_NEEDED libstdc++.so.6 (must use private static libstdc++)")
        if not any(re.match(pat, lib) for pat in ALLOWED_NEEDED_PATTERNS):
            errors.append(f"{rel_name}: unexpected DT_NEEDED {lib}")

    for rp in rpaths:
        for entry in rp.split(":"):
            if entry and not entry.startswith("$ORIGIN"):
                errors.append(f"{rel_name}: non-relocatable RUNPATH entry '{entry}'")

    ver_out = subprocess.check_output(["readelf", "--version-info", "-W", str(so_path)], text=True)
    glibc_vers = sorted({parse_version(v) for v in re.findall(r"Name:\s+GLIBC_(\d+\.\d+(?:\.\d+)?)", ver_out)})
    glibcxx_vers = sorted({parse_version(v) for v in re.findall(r"Name:\s+GLIBCXX_(\d+\.\d+(?:\.\d+)?)", ver_out)})
    if glibc_vers:
        print(f"    max GLIBC:   {'.'.join(map(str, glibc_vers[-1]))}")
        if glibc_vers[-1] > max_glibc:
            errors.append(f"{rel_name}: GLIBC_{'.'.join(map(str, glibc_vers[-1]))} exceeds {'.'.join(map(str, max_glibc))}")
    if glibcxx_vers:
        print(f"    max GLIBCXX: {'.'.join(map(str, glibcxx_vers[-1]))}")
        if not allow_libstdcxx:
            errors.append(f"{rel_name}: exposes external GLIBCXX symbols despite static libstdc++ policy")
        elif glibcxx_vers[-1] > MAX_GLIBCXX:
            errors.append(
                f"{rel_name}: GLIBCXX_{'.'.join(map(str, glibcxx_vers[-1]))} exceeds {'.'.join(map(str, MAX_GLIBCXX))}"
            )
    if not allow_libstdcxx:
        leaked_std = find_leaked_std_symbols(so_path)
        if leaked_std:
            sample = ", ".join(leaked_std[:6])
            more = f" (+{len(leaked_std) - 6} more)" if len(leaked_std) > 6 else ""
            errors.append(
                f"{rel_name}: leaks {len(leaked_std)} undefined dynamic libstdc++ symbol(s) "
                f"despite static libstdc++ policy (risk of split error_category with libtorch): "
                f"{sample}{more}"
            )
    return errors


def verify_wheel(wheel_path: Path, *, max_glibc: tuple[int, ...] = MAX_GLIBC) -> list[str]:
    print(f"\n=== Checking wheel: {wheel_path.name} ===")
    errors: list[str] = []
    dist_prefix = wheel_path.name.split("-", 1)[0]
    policy = WHEEL_POLICIES.get(dist_prefix, {"expect_so": False, "allow_libstdcxx": False})

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp).resolve()
        with ZipFile(wheel_path) as zf:
            members = zf.namelist()
            so_files = [m for m in members if m.endswith(".so") or ".so." in Path(m).name]
            if not so_files:
                if policy["expect_so"]:
                    errors.append(f"{wheel_path.name}: expected native .so payload but wheel contains none")
                else:
                    print("  Pure Python wheel (no ELF binaries)")
                return errors

            if not policy["expect_so"]:
                errors.append(f"{wheel_path.name}: unexpected native .so files in pure-Python wheel: {so_files}")

            machine = expected_elf_machine(wheel_path.name)
            for m in so_files:
                base = Path(m).name
                if ".libs/" in m and any(base.startswith(p) for p in FORBIDDEN_VENDORED_PREFIXES):
                    errors.append(f"{wheel_path.name}: forbidden vendored runtime library {m}")
                dst = (tmp_root / m).resolve()
                if tmp_root not in dst.parents:
                    errors.append(f"{wheel_path.name}: unsafe zip member path {m}")
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(zf.read(m))
                errors.extend(
                    inspect_elf(
                        dst,
                        m,
                        max_glibc=max_glibc,
                        allow_libstdcxx=policy["allow_libstdcxx"],
                        expected_machine=machine,
                    )
                )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheels", nargs="+", type=Path)
    parser.add_argument("--max-glibc", default="2.35")
    args = parser.parse_args()

    max_glibc = parse_version(args.max_glibc)
    all_errors: list[str] = []
    for whl in args.wheels:
        all_errors.extend(verify_wheel(whl, max_glibc=max_glibc))

    if all_errors:
        print("\nABI CHECK FAILED:")
        for err in all_errors:
            print(f"  [FAIL] {err}")
        return 1
    print("\nALL ABI CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
