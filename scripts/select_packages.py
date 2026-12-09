#!/usr/bin/env python3
"""Resolve the build package list from the workflow_dispatch checkboxes.

GitHub Actions has no multi-select input type, so the workflow exposes one
boolean per package. This script turns those flags into the comma-separated
``PACKAGES`` value understood by ``scripts/build_all.sh``:

* a non-dispatch run (tag push) builds everything, because ``PACKAGES`` is left
  empty and ``build_all.sh`` treats empty as all;
* ``jit_cache`` implies all five operator wheels, because the cache cannot be
  packed without them;
* a manual dispatch with no boxes ticked fails instead of silently building all.
"""

import argparse
import os
from pathlib import Path

OPERATOR_PACKAGES = (
    ("deep_gemm", "deep-gemm-ascend"),
    ("deep_ep", "deep-ep-ascend"),
    ("deep_select", "deep-select-ascend"),
    ("flash_mla", "flash-mla-ascend"),
    ("tile_kernels", "tile-kernels"),
)
CACHE_FLAG = "jit_cache"
CACHE_PACKAGE = "deep-jit-cache-a5"
ALL_PACKAGES = tuple(name for _, name in OPERATOR_PACKAGES) + (CACHE_PACKAGE,)
FLAG_ENV = {
    "deep_gemm": "INPUT_DEEP_GEMM",
    "deep_ep": "INPUT_DEEP_EP",
    "deep_select": "INPUT_DEEP_SELECT",
    "flash_mla": "INPUT_FLASH_MLA",
    "tile_kernels": "INPUT_TILE_KERNELS",
    "jit_cache": "INPUT_JIT_CACHE",
}


class SelectionError(ValueError):
    """Raised when a manual dispatch selects no packages."""


def _enabled(value: str) -> bool:
    return value.strip().lower() == "true"


def read_flags(environ: dict[str, str] | None = None) -> dict[str, bool]:
    """Read the boolean inputs from the environment."""
    values = os.environ if environ is None else environ
    return {flag: _enabled(values.get(env, "")) for flag, env in FLAG_ENV.items()}


def select(event: str, flags: dict[str, bool]) -> list[str]:
    """Return the selected package names, or ``[]`` for an all-packages run."""
    if event != "workflow_dispatch":
        # Tag pushes have no inputs; an empty list means "all" downstream.
        return []
    if flags.get(CACHE_FLAG):
        return list(ALL_PACKAGES)
    selected = [name for flag, name in OPERATOR_PACKAGES if flags.get(flag)]
    if not selected:
        raise SelectionError(
            "no packages selected; tick at least one package box "
            "(or use a tag push to build all six)"
        )
    return selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--event", default=os.environ.get("GITHUB_EVENT_NAME", ""))
    parser.add_argument("--github-env", type=Path, default=None, help="Append PACKAGES to this file")
    args = parser.parse_args(argv)

    try:
        packages = select(args.event, read_flags())
    except SelectionError as exc:
        parser.exit(2, f"error: {exc}\n")

    value = ",".join(packages)
    if args.github_env is not None:
        with args.github_env.open("a", encoding="utf-8") as fh:
            fh.write(f"PACKAGES={value}\n")
    print(f"[selection] PACKAGES={value or '(all)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
