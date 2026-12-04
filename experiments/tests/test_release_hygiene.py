"""
Release hygiene checks covering licensing files, cross-platform line endings,
pinned lockfile, release documentation, and GitHub file-size limits.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MAX_BYTES = 50 * 1024 * 1024
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache"}


def test_license_and_third_party_notices():
    lic = (PROJECT_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in lic
    assert "Version 2.0" in lic

    notice = (PROJECT_ROOT / "NOTICE").read_text(encoding="utf-8")
    assert len(notice.strip()) > 0
    assert "Apache-2.0" in notice

    tp = (PROJECT_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "CC BY-SA 4.0" in tp
    assert "MIT" in tp
    assert "Apache-2.0" in tp or "Apache License 2.0" in tp


def test_gitattributes_and_lockfile():
    ga = (PROJECT_ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "outputs/** -text" in ga
    assert "datasets/** binary" in ga

    lock_lines = (PROJECT_ROOT / "requirements-lock.txt").read_text(encoding="utf-8").splitlines()
    pkg_lines = [ln.strip() for ln in lock_lines if ln.strip() and not ln.strip().startswith("#")]
    assert len(pkg_lines) >= 10
    for ln in pkg_lines:
        assert "==" in ln, f"Unpinned line in requirements-lock.txt: {ln}"


def test_release_docs_and_github_file_size_limit():
    for rel in ("REPRODUCIBILITY.md", "CHANGELOG.md", "docs/release_v1.0.0.md"):
        fp = PROJECT_ROOT / rel
        assert fp.is_file() and fp.stat().st_size > 0, f"Missing/empty release doc: {rel}"

    oversized = []
    for p in PROJECT_ROOT.rglob("*"):
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.is_file() and p.stat().st_size > MAX_BYTES:
            oversized.append((str(p), p.stat().st_size))
    assert not oversized, f"Files exceed 50 MiB limit: {oversized}"
