#!/usr/bin/env bash
# Install the system (non-Python) build dependencies inside the CANN container.
#
# The SWR Ubuntu 22.04 CANN image does not ship the native compiler/cmake or the
# elfutils headers; the older manylinux image (openEuler based) ships the
# toolchain but not the headers. DeepGEMM-Ascend vendors DeepJIT, whose
# deep_jit/utils/exception.hpp includes <elfutils/libdwfl.h> unconditionally, so
# building deep_gemm._C fails without them:
#
#   fatal error: elfutils/libdwfl.h: No such file or directory
#
# libdw itself is dlopen("libdw.so.1")ed at runtime, never linked, so the
# installed package does not add a DT_NEEDED entry and nothing leaks into the
# wheel. Only the header is needed at compile time.
#
# Idempotent: re-running is a no-op once the toolchain, headers and ninja are
# present.
set -euo pipefail

HEADER=/usr/include/elfutils/libdwfl.h

if [ "$(id -u)" -ne 0 ]; then
  echo "This script must run as root (the build container does)" >&2
  exit 1
fi

if command -v apt-get >/dev/null 2>&1; then
  PM=apt-get
elif command -v dnf >/dev/null 2>&1; then
  PM=dnf
elif command -v yum >/dev/null 2>&1; then
  PM=yum
else
  echo "No supported package manager (apt-get/dnf/yum) found" >&2
  exit 1
fi

APT_UPDATED=0
install_pkgs() {
  if [ "$PM" = apt-get ]; then
    if [ "$APT_UPDATED" -eq 0 ]; then
      apt-get -o DPkg::Lock::Timeout=120 update -y
      APT_UPDATED=1
    fi
    DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 install -y --no-install-recommends "$@"
  else
    "$PM" install -y "$@"
  fi
}

pkg_installed() {
  if [ "$PM" = apt-get ]; then
    dpkg -s "$1" >/dev/null 2>&1
  else
    rpm -q "$1" >/dev/null 2>&1
  fi
}

# Install only the packages that are actually missing so re-runs are cheap.
ensure_pkgs() {
  local missing=() pkg
  for pkg in "$@"; do
    pkg_installed "$pkg" || missing+=("$pkg")
  done
  if [ "${#missing[@]}" -eq 0 ]; then
    return 0
  fi
  echo "[system deps] installing via $PM: ${missing[*]}"
  install_pkgs "${missing[@]}"
}

# The manylinux image already ships gcc/g++/cmake; the SWR Ubuntu image does
# not, so install the native toolchain when it is missing. g++-12 is used
# explicitly (see build/common.py) because jammy's default g++ 11 has
# incomplete C++20 support and the CANN hcc cross compiler would otherwise be
# selected on aarch64.
if [ "$PM" = apt-get ]; then
  ensure_pkgs build-essential gcc-12 g++-12 cmake
fi

# C++20 <format> only exists in libstdc++ 13+. DeepGEMM's vendored DeepJIT and
# DeepEP's csrc use std::format, so g++-12 is not enough for those builds.
# jammy does not ship GCC 13; install it from the Ubuntu toolchain PPA. g++-12
# stays installed for FlashMLA, whose host objects are linked by bisheng and
# have historically been compiled with GCC 12.
format_cxx_ok() {
  local cxx=$1
  command -v "$cxx" >/dev/null 2>&1 || return 1
  printf '#include <format>\n' | "$cxx" -std=c++20 -x c++ -E - >/dev/null 2>&1
}

ensure_format_cxx() {
  if format_cxx_ok g++-13 || format_cxx_ok g++-14; then
    echo "[system deps OK] C++20 <format> compiler already present"
    return 0
  fi

  if [ "$PM" != apt-get ]; then
    echo "[system deps] ERROR: a C++ compiler with <format> (GCC 13+) is required" >&2
    exit 1
  fi

  echo "[system deps] installing g++-13 from ppa:ubuntu-toolchain-r/test"
  ensure_pkgs software-properties-common gnupg dirmngr
  if ! add-apt-repository -y ppa:ubuntu-toolchain-r/test; then
    echo "[system deps] ERROR: could not add ppa:ubuntu-toolchain-r/test" >&2
    exit 1
  fi
  APT_UPDATED=0
  apt-get -o DPkg::Lock::Timeout=120 update -y
  APT_UPDATED=1
  ensure_pkgs gcc-13 g++-13
  if ! format_cxx_ok g++-13; then
    echo "[system deps] ERROR: g++-13 is installed but <format> is still missing" >&2
    exit 1
  fi
  echo "[system deps OK] g++-13 installed"
}

if [ "$PM" = apt-get ]; then
  ensure_format_cxx
fi

# Headers used by the DeepEP / DeepGEMM offline builds (mirrors the vllm-ascend
# A5 Dockerfile). Harmless on images that already provide them.
if [ "$PM" = apt-get ]; then
  ensure_pkgs libnuma-dev libibverbs-dev libhiredis-dev
fi

if [ -f "$HEADER" ]; then
  echo "[system deps OK] $HEADER already present"
else
  echo "[system deps] installing elfutils headers via $PM"
  if [ "$PM" = apt-get ]; then
    ensure_pkgs libdw-dev libelf-dev
  else
    ensure_pkgs elfutils-devel elfutils-libelf-devel
  fi
  if [ ! -f "$HEADER" ]; then
    echo "elfutils headers did not provide $HEADER" >&2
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
  if [ "$PM" = apt-get ]; then
    install_pkgs ninja-build
  elif ! "$PM" install -y ninja-build; then
    "$PM" install -y ninja || echo "[system deps] WARNING: ninja unavailable, builds will use the slow distutils backend" >&2
  fi
fi
