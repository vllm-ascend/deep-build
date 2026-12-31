#!/usr/bin/env python3
"""Download, merge, and verify prebuilt deep-build wheels before OBS publishing.

Used by ``.github/workflows/publish-prebuilt.yml`` to stage wheels from either:
  - a prior GitHub Actions run's artifacts (``--merge-dir``), and/or
  - one or more HTTPS ``SHA256SUMS`` URLs whose sibling ``.whl`` files live at
    the same URL directory prefix (``--sha256sums-url``).

Security & hygiene invariants enforced before any wheel reaches ``publish_obs.py``:
  1. Only HTTPS URLs are accepted for remote downloads.
  2. Every wheel filename must be a flat basename (no path separators or ``..``)
     belonging to the six packages declared in ``manifest.json``.
  3. Every wheel's SHA-256 must match its ``SHA256SUMS`` entry.
  4. Duplicate filenames across inputs must be byte-identical (only pure-Python
     ``*-any.whl`` wheels may legitimately appear across multiple architectures).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import urllib.parse
import urllib.request
from pathlib import Path
from zipfile import ZipFile

REPO_ROOT = Path(__file__).resolve().parent.parent
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        parsed = urllib.parse.urlsplit(resolved)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError(f"Blocked non-HTTPS redirect (scheme={parsed.scheme!r})")
        return super().redirect_request(req, fp, code, msg, headers, resolved)


_HTTPS_OPENER = urllib.request.build_opener(_HttpsOnlyRedirectHandler)


def canonical_project(filename: str) -> str:
    """Return the PEP 503 normalized project name from a wheel filename."""
    dist = filename.split("-", 1)[0]
    return re.sub(r"[-_.]+", "-", dist).lower()


def load_allowed_projects(manifest_path: Path | None = None) -> frozenset[str]:
    """Return the normalized package names defined in ``manifest.json``."""
    path = manifest_path or (REPO_ROOT / "manifest.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    allowed = {re.sub(r"[-_.]+", "-", name).lower() for name in manifest.get("packages", {})}
    allowed.add("deep-jit-cache-a5")
    return frozenset(allowed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_sha256sums(text: str, allowed_projects: frozenset[str]) -> dict[str, str]:
    """Parse and validate a ``SHA256SUMS`` file, returning ``{filename: sha256}``."""
    entries: dict[str, str] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"SHA256SUMS:{lineno}: expected '<sha256> <filename>', got {raw!r}")
        digest = parts[0].lower()
        name = parts[1].lstrip("*")
        if not HEX64_RE.match(digest):
            raise ValueError(f"SHA256SUMS:{lineno}: invalid sha256 {digest!r}")
        if "/" in name or "\\" in name or ".." in name or Path(name).name != name:
            raise ValueError(f"SHA256SUMS:{lineno}: unsafe filename {name!r}")
        if not name.endswith(".whl"):
            raise ValueError(f"SHA256SUMS:{lineno}: non-wheel entry {name!r}")
        project = canonical_project(name)
        if project not in allowed_projects:
            raise ValueError(
                f"SHA256SUMS:{lineno}: package {project!r} ({name}) is not in allowed manifest packages "
                f"{sorted(allowed_projects)}"
            )
        if name in entries and entries[name] != digest:
            raise ValueError(f"SHA256SUMS:{lineno}: conflicting duplicate digest for {name}")
        entries[name] = digest
    if not entries:
        raise ValueError("SHA256SUMS contains no wheel entries")
    return entries


def sibling_wheel_url(sums_url: str, filename: str) -> str:
    """Resolve a wheel filename relative to its ``SHA256SUMS`` URL, encoding ``+`` etc."""
    parsed = urllib.parse.urlsplit(sums_url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Only https:// URLs are allowed, got: {sums_url!r}")
    parent_path = parsed.path.rsplit("/", 1)[0]
    encoded = urllib.parse.quote(filename, safe="")
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, f"{parent_path}/{encoded}", "", ""))


def _download_bytes(url: str, timeout: int = 120) -> bytes:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Only https:// URLs are allowed (got scheme={parsed.scheme!r})")
    req = urllib.request.Request(url, headers={"User-Agent": "deep-build-publish-prebuilt/1.0"})
    with _HTTPS_OPENER.open(req, timeout=timeout) as resp:
        return resp.read()


def _download_to_file(url: str, dest: Path, timeout: int = 600) -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Only https:// URLs are allowed (got scheme={parsed.scheme!r})")
    req = urllib.request.Request(url, headers={"User-Agent": "deep-build-publish-prebuilt/1.0"})
    digest = hashlib.sha256()
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with _HTTPS_OPENER.open(req, timeout=timeout) as resp, tmp.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                fh.write(chunk)
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return digest.hexdigest()


def _zip_members_equal(a: Path, b: Path) -> bool:
    with ZipFile(a) as za, ZipFile(b) as zb:
        names_a = sorted(za.namelist())
        names_b = sorted(zb.namelist())
        if names_a != names_b:
            return False
        return all(za.read(n) == zb.read(n) for n in names_a)


def _stage_wheel(
    src_or_url: Path | str,
    name: str,
    expected_sha: str,
    out_dir: Path,
    staged: dict[str, str],
) -> None:
    dest = out_dir / name
    if name in staged:
        if staged[name] == expected_sha:
            print(f"[dedup] identical wheel already staged: {name}")
            return
        if not name.endswith("-any.whl"):
            raise ValueError(
                f"Conflicting duplicate platform wheel {name}: existing={staged[name]} vs new={expected_sha}"
            )
        # Pure-Python wheels built on different hosts may differ only in ZIP timestamps.
        # Verify archive member contents match byte-for-byte before deduplicating.
        candidate = out_dir / f".dup-{name}"
        try:
            if isinstance(src_or_url, Path):
                actual = sha256_file(src_or_url)
                if actual != expected_sha:
                    raise ValueError(f"{name}: sha256 mismatch (expected {expected_sha}, got {actual})")
                shutil.copy2(src_or_url, candidate)
            else:
                actual = _download_to_file(src_or_url, candidate)
                if actual != expected_sha:
                    raise ValueError(f"{name}: sha256 mismatch after download (expected {expected_sha}, got {actual})")
            if not _zip_members_equal(dest, candidate):
                raise ValueError(
                    f"Conflicting pure-Python wheel contents for {name}: existing={staged[name]} vs new={expected_sha}"
                )
            print(f"[dedup] verified identical zip member contents for pure-Python wheel: {name}")
            return
        finally:
            candidate.unlink(missing_ok=True)

    if isinstance(src_or_url, Path):
        actual = sha256_file(src_or_url)
        if actual != expected_sha:
            raise ValueError(f"{name}: sha256 mismatch (expected {expected_sha}, got {actual})")
        shutil.copy2(src_or_url, dest)
    else:
        print(f"[download] {name}", flush=True)
        actual = _download_to_file(src_or_url, dest)
        if actual != expected_sha:
            dest.unlink(missing_ok=True)
            raise ValueError(f"{name}: sha256 mismatch after download (expected {expected_sha}, got {actual})")

    staged[name] = actual
    print(f"[ok] {name} ({dest.stat().st_size} bytes, sha256={actual[:12]}...)", flush=True)


def stage_from_dir(root: Path, out_dir: Path, allowed: frozenset[str], staged: dict[str, str]) -> int:
    """Merge verified wheel directories (each containing ``SHA256SUMS``) under ``root``."""
    count = 0
    sums_files = sorted(root.rglob("SHA256SUMS"))
    if not sums_files:
        raise ValueError(f"No SHA256SUMS found under {root}")
    for sums_file in sums_files:
        entries = parse_sha256sums(sums_file.read_text(encoding="utf-8"), allowed)
        for name, expected_sha in entries.items():
            whl = sums_file.parent / name
            if not whl.is_file():
                raise ValueError(f"{sums_file}: referenced wheel missing: {whl}")
            _stage_wheel(whl, name, expected_sha, out_dir, staged)
            count += 1
    return count


def stage_from_sums_url(
    sums_url: str,
    out_dir: Path,
    allowed: frozenset[str],
    staged: dict[str, str],
    expected_sums_sha: str | None = None,
) -> int:
    """Download ``SHA256SUMS`` and all referenced wheels from an HTTPS directory."""
    raw = _download_bytes(sums_url)
    if expected_sums_sha:
        norm = expected_sums_sha.strip().lower()
        if not HEX64_RE.match(norm):
            raise ValueError(f"Invalid expected SHA256SUMS digest: {expected_sums_sha!r}")
        actual_sums = hashlib.sha256(raw).hexdigest()
        if actual_sums != norm:
            raise ValueError(f"SHA256SUMS digest mismatch: expected {norm}, got {actual_sums}")
    entries = parse_sha256sums(raw.decode("utf-8"), allowed)
    for name, expected_sha in entries.items():
        url = sibling_wheel_url(sums_url, name)
        _stage_wheel(url, name, expected_sha, out_dir, staged)
    return len(entries)


def resolve_staging_url(base_url: str, rel_path: str) -> str:
    """Join a secret HTTPS staging base URL with a validated relative SHA256SUMS path."""
    parsed = urllib.parse.urlsplit(base_url.strip())
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"STAGING_BASE_URL must be https:// (got scheme={parsed.scheme!r})")
    clean = rel_path.strip().lstrip("/")
    if not clean or "://" in clean or "\\" in clean or ".." in clean.split("/"):
        raise ValueError(f"Unsafe relative staging path: {rel_path!r}")
    base_path = parsed.path.rstrip("/")
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, f"{base_path}/{clean}", "", ""))


def parse_url_list(raw_values: list[str]) -> list[str]:
    urls: list[str] = []
    for raw in raw_values:
        for tok in re.split(r"[\s,]+", raw.strip()):
            if tok:
                urls.append(tok)
    return urls


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output release directory")
    parser.add_argument("--merge-dir", type=Path, action="append", default=[], help="Local artifact directory to merge")
    parser.add_argument(
        "--sha256sums-url",
        action="append",
        default=[],
        help="HTTPS URL(s) to SHA256SUMS (comma/whitespace-separated or repeated)",
    )
    parser.add_argument(
        "--staging-base-url",
        default="",
        help="Optional secret HTTPS base URL prepended to --staging-sums-path entries",
    )
    parser.add_argument(
        "--staging-sums-path",
        action="append",
        default=[],
        help="Relative SHA256SUMS path(s) under --staging-base-url (comma/whitespace-separated or repeated)",
    )
    parser.add_argument(
        "--expected-sums-sha256",
        action="append",
        default=[],
        help="Optional SHA-256 digest(s) corresponding 1:1 to resolved SHA256SUMS URLs",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Path to manifest.json")
    args = parser.parse_args(argv)

    urls = parse_url_list(args.sha256sums_url)
    rel_paths = parse_url_list(args.staging_sums_path)
    if rel_paths:
        if not args.staging_base_url.strip():
            parser.error("--staging-sums-path requires --staging-base-url")
        urls.extend(resolve_staging_url(args.staging_base_url, rel) for rel in rel_paths)
    expected_digests = parse_url_list(args.expected_sums_sha256)
    if expected_digests and len(expected_digests) != len(urls):
        parser.error("--expected-sums-sha256 count must match total SHA256SUMS URL count")
    if not args.merge_dir and not urls:
        parser.error("Provide at least one --merge-dir, --staging-sums-path, or --sha256sums-url")

    allowed = load_allowed_projects(args.manifest)
    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    staged: dict[str, str] = {}
    for directory in args.merge_dir:
        stage_from_dir(directory, args.out, allowed, staged)
    for idx, url in enumerate(urls):
        exp = expected_digests[idx] if expected_digests else None
        stage_from_sums_url(url, args.out, allowed, staged, expected_sums_sha=exp)

    sums_lines = [f"{digest}  {name}" for name, digest in sorted(staged.items())]
    (args.out / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    print(f"[done] staged {len(staged)} verified wheel(s) in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
