#!/usr/bin/env python3
"""Derive the CANN version/build suffix from a CANN image reference.

The CANN image only reports ``CANN_VERSION`` (e.g. ``9.3.0``) at runtime; the
build timestamp exists only in the tag, so CI parses it from the image
reference and passes it to the build scripts as ``DEEP_CANN_*`` environment
variables.

Supported tags::

    9.3.0_20261203200000-950-ubuntu22.04-py3.12   # nightly -> version + build
    9.3.0-beta.2-950-ubuntu22.04-py3.11           # formal  -> version only
    9.3.0-beta.2_20261203200000-950-ubuntu22.04-py3.11

A digest may be appended to the tag (``repo:tag@sha256:...``); the tag is still
parsed and the digest keeps the pull reproducible.
"""

import argparse
import re
from pathlib import Path

TAG_RE = re.compile(
    r"^(?P<version>\d+\.\d+\.\d+(?:-[0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*)?)"
    r"(?:[_-](?P<build>\d{8,14}))?"
    r"-(?P<arch>\d{2,4})-ubuntu(?:\d+\.\d+)?-py(?P<python>\d+\.\d+)$"
)


class ImageTagError(ValueError):
    """Raised when the CANN baseline cannot be derived from the image reference."""


def image_tag(image: str) -> str:
    """Return the tag part of an image reference, ignoring any ``@sha256:`` digest."""
    ref = image.split("@", 1)[0]
    name = ref.rsplit("/", 1)[-1]
    if ":" not in name:
        raise ImageTagError(f"image {image!r} has no tag; pass a tag or explicit --version/--build")
    tag = name.rsplit(":", 1)[1]
    if not tag:
        raise ImageTagError(f"image {image!r} has an empty tag")
    return tag


def parse_tag(tag: str) -> dict[str, str]:
    """Parse a CANN image tag into version/build/arch/python fields."""
    match = TAG_RE.match(tag)
    if not match:
        raise ImageTagError(
            f"cannot parse CANN baseline from image tag {tag!r}; expected a tag like "
            "'9.3.0_20261203200000-950-ubuntu22.04-py3.12' or "
            "'9.3.0-beta.2-950-ubuntu22.04-py3.11'"
        )
    return {
        "version": match.group("version"),
        "build": match.group("build") or "",
        "arch": match.group("arch"),
        "python": match.group("python"),
    }


def normalize_component(value: str) -> str:
    """Normalize an image-tag version segment to its PEP 440 local form."""
    return value.replace("-", ".").replace("_", ".").lower()


def make_suffix(version: str, build: str = "") -> str:
    """Return the wheel version suffix, e.g. ``cann9.3.0.20261203200000``."""
    suffix = f"cann{normalize_component(version)}"
    return f"{suffix}.{build}" if build else suffix


def resolve(image: str, version: str = "", build: str = "") -> dict[str, str]:
    """Resolve the CANN baseline from explicit values or the image tag."""
    if version:
        baseline = {
            "version": version,
            "build": build,
            "arch": "",
            "python": "",
        }
    elif build:
        raise ImageTagError("--build requires --version")
    else:
        baseline = parse_tag(image_tag(image))
        baseline["image"] = image
    baseline["suffix"] = make_suffix(baseline["version"], baseline["build"])
    baseline.setdefault("image", image)
    return baseline


def write_github_env(path: Path, baseline: dict[str, str]) -> None:
    """Append the resolved baseline to a GitHub Actions environment file."""
    lines = [
        f"DEEP_CANN_VERSION={baseline['version']}",
        f"DEEP_CANN_BUILD={baseline['build']}",
        f"DEEP_CANN_IMAGE={baseline['image']}",
        f"DEEP_CANN_SUFFIX={baseline['suffix']}",
    ]
    with path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True, help="Full CANN image reference used for the build")
    parser.add_argument("--version", default="", help="Explicit CANN version (for digest-only image references)")
    parser.add_argument("--build", default="", help="Explicit CANN build timestamp (requires --version)")
    parser.add_argument("--github-env", type=Path, default=None, help="Append DEEP_CANN_* variables to this file")
    args = parser.parse_args(argv)

    try:
        baseline = resolve(args.image, args.version, args.build)
    except ImageTagError as exc:
        parser.exit(2, f"error: {exc}\n")

    print(f"CANN image:    {baseline['image']}")
    print(f"CANN version:  {baseline['version']}")
    print(f"CANN build:    {baseline['build'] or '(none)'}")
    if baseline.get("arch"):
        print(f"CANN arch:     {baseline['arch']} (python {baseline['python']})")
    print(f"version suffix: {baseline['suffix']}")

    if args.github_env is not None:
        write_github_env(args.github_env, baseline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
