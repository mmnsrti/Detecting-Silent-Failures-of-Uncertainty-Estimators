"""
Unit tests for reliable Kaggle job management in `kaggle/submit_and_fetch.py`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "kaggle"))

import submit_and_fetch as saf


def test_manage_kernel_run_prevents_duplicate_push_when_queued(tmp_path: Path, monkeypatch):
    kdir = tmp_path / "k"
    odir = tmp_path / "out"
    kdir.mkdir()
    (kdir / "kernel-metadata.json").write_text(json.dumps({"id": "user/slug"}), encoding="utf-8")

    calls = []

    def fake_run_cli(args, check=True, max_retries=2, retry_delay=3.0):
        calls.append(args)
        if args[:2] == ["kaggle", "quota"]:
            return SimpleNamespace(returncode=0, stdout='[{"resource":"GPU","remaining":"29.90h"}]', stderr="")
        if args[:3] == ["kaggle", "kernels", "status"]:
            # First check QUEUED, then COMPLETE on first poll
            st_count = sum(1 for c in calls if c[:3] == ["kaggle", "kernels", "status"])
            st = 'user/slug has status "KernelWorkerStatus.QUEUED"' if st_count == 1 else 'user/slug has status "KernelWorkerStatus.COMPLETE"'
            return SimpleNamespace(returncode=0, stdout=st, stderr="")
        if args[:3] == ["kaggle", "kernels", "output"]:
            odir.mkdir(parents=True, exist_ok=True)
            (odir / "run.log").write_text("Bearer secret.jwt.tok", encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")
        raise AssertionError(f"Unexpected command (duplicate push?): {args}")

    monkeypatch.setattr(saf, "run_cli", fake_run_cli)
    monkeypatch.setattr(saf.time, "sleep", lambda _: None)

    res = saf.manage_kernel_run(kdir, odir, poll_interval=1)
    assert res["status"] == "COMPLETE"
    assert res["pushed_new"] is False
    assert not any(c[:3] == ["kaggle", "kernels", "push"] for c in calls)
    assert "secret.jwt.tok" not in (odir / "run.log").read_text(encoding="utf-8")


def test_manage_kernel_run_retrieves_existing_complete_without_push(tmp_path: Path, monkeypatch):
    kdir = tmp_path / "k"
    odir = tmp_path / "out"
    kdir.mkdir()
    (kdir / "kernel-metadata.json").write_text(json.dumps({"id": "user/slug"}), encoding="utf-8")

    def fake_run_cli(args, check=True, max_retries=2, retry_delay=3.0):
        if args[:2] == ["kaggle", "quota"]:
            return SimpleNamespace(returncode=0, stdout='[{"resource":"GPU","remaining":"29.90h"}]', stderr="")
        if args[:3] == ["kaggle", "kernels", "status"]:
            return SimpleNamespace(returncode=0, stdout='user/slug has status "KernelWorkerStatus.COMPLETE"', stderr="")
        if args[:3] == ["kaggle", "kernels", "output"]:
            odir.mkdir(parents=True, exist_ok=True)
            (odir / "dev_summary.json").write_text("{}", encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="ok", stderr="")
        raise AssertionError(f"Unexpected command: {args}")

    monkeypatch.setattr(saf, "run_cli", fake_run_cli)
    res = saf.manage_kernel_run(kdir, odir)
    assert res["status"] == "COMPLETE"
    assert res["attached_to_existing"] is True
    assert "dev_summary.json" in res["files"]


def test_manage_kernel_run_queue_timeout(tmp_path: Path, monkeypatch):
    kdir = tmp_path / "k"
    odir = tmp_path / "out"
    kdir.mkdir()
    (kdir / "kernel-metadata.json").write_text(json.dumps({"id": "user/slug"}), encoding="utf-8")

    def fake_run_cli(args, check=True, max_retries=2, retry_delay=3.0):
        if args[:2] == ["kaggle", "quota"]:
            return SimpleNamespace(returncode=0, stdout='[{"resource":"GPU","remaining":"29.90h"}]', stderr="")
        if args[:3] == ["kaggle", "kernels", "status"]:
            return SimpleNamespace(returncode=0, stdout='user/slug has status "KernelWorkerStatus.QUEUED"', stderr="")
        if args[:3] == ["kaggle", "kernels", "output"]:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    t = {"val": 0.0}

    def fake_mono():
        t["val"] += 10.0
        return t["val"]

    monkeypatch.setattr(saf, "run_cli", fake_run_cli)
    monkeypatch.setattr(saf.time, "sleep", lambda _: None)
    monkeypatch.setattr(saf.time, "monotonic", fake_mono)

    res = saf.manage_kernel_run(kdir, odir, max_queue_seconds=15, poll_interval=1)
    assert res["status"] == "QUEUE_TIMEOUT"


def test_ensure_authenticated_fails_fast(monkeypatch):
    def fake_run_cli(args, check=True, max_retries=2, retry_delay=3.0):
        return SimpleNamespace(returncode=1, stdout="Authentication required", stderr="")

    monkeypatch.setattr(saf, "run_cli", fake_run_cli)
    with pytest.raises(RuntimeError, match="authentication invalid or expired"):
        saf.ensure_authenticated()
