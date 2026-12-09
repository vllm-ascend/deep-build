#!/usr/bin/env bash
# Install the system (non-Python) build dependencies inside the CANN container.
#
# The manylinux image ships the compilers and cmake, but not the elfutils
# development headers. DeepGEMM-Ascend vendors DeepJIT, whose
# deep_jit/utils/exception.hpp includes <elfutils/libdwfl.h> unconditionally, so
# building deep_gemm._C fails without them:
#
#   fatal error: elfutils/libdwfl.h: No such file or directory
#
# libdw itself is dlopen("libdw.so.1")ed at runtime, never linked, so the
# installed package does not add a DT_NEEDED entry and nothing leaks into the
# wheel. Only the header is needed at compile time.
#
# Idempotent: re-running is a no-op once the headers and ninja are present.
set -euo pipefail

HEADER=/usr/include/elfutils/libdwfl.h

if command -v dnf >/dev/null 2>&1; then
  PM=dnf
elif command -v yum >/dev/null 2>&1; then
  PM=yum
else
  echo "Neither dnf nor yum is available; cannot install elfutils-devel" >&2
  exit 1
fi

if [ "$(id -u)" -ne 0 ]; then
  echo "This script must run as root (the build container does)" >&2
  exit 1
fi

if [ -f "$HEADER" ]; then
  echo "[system deps OK] $HEADER already present"
else
  echo "[system deps] installing elfutils-devel elfutils-libelf-devel via $PM"
  "$PM" install -y elfutils-devel elfutils-libelf-devel
  if [ ! -f "$HEADER" ]; then
    echo "elfutils-devel did not provide $HEADER" >&2
    exit 1
  fi
  echo "[system deps OK] elfutils headers installed"
fi

# ninja is a speedup, not a requirement: torch's BuildExtension falls back to
# the much slower distutils backend when it is missing. Do not fail the build
# if this optional package cannot be installed.
if command -v ninja >/dev/null 2>&1; then
  echo "[system deps OK] ninja already present"
else
  echo "[system deps] installing ninja via $PM"
  if ! "$PM" install -y ninja-build; then
    "$PM" install -y ninja || echo "[system deps] WARNING: ninja unavailable, builds will use the slow distutils backend" >&2
  fi
fi
