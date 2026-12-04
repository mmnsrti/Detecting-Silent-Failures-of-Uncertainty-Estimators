"""
Reliable Kaggle CLI/SDK job manager:
- Pre-flight authentication and GPU quota validation
- Duplicate-submission and overlapping-run prevention
- Existing-output retrieval before new submissions
- Bounded polling with separate queue-timeout and runtime-timeout guards
- Transient-error retry limits and stale interactive-session cancellation
- Log sanitization (redacting tokens and signed URLs)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

SENSITIVE_PATTERNS = [
    (re.compile(r"Bearer\s+[A-Za-z0-9._\-]+"), "Bearer [REDACTED]"),
    (re.compile(r"KGAT_[A-Za-z0-9_\-]+"), "KGAT_[REDACTED]"),
    (re.compile(r"https://www\.kaggleusercontent\.com/kf/[^\s\"']+"), "[SIGNED_OUTPUT_URL_REDACTED]"),
]


def sanitize_text(text: str) -> str:
    cleaned = text
    for pattern, repl in SENSITIVE_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


def run_cli(
    args: List[str],
    check: bool = True,
    max_retries: int = 2,
    retry_delay: float = 3.0,
) -> subprocess.CompletedProcess[str]:
    """Run a Kaggle CLI command with bounded retries on transient errors only."""
    last_proc: Optional[subprocess.CompletedProcess[str]] = None
    for attempt in range(max_retries + 1):
        proc = subprocess.run(args, capture_output=True, text=True, check=False)
        last_proc = proc
        combined = f"{proc.stdout}\n{proc.stderr}"
        # Never retry auth failures or batch slot limit errors
        if (
            "Authentication required" in combined
            or "Maximum batch GPU session count" in combined
            or "Permission" in combined
        ):
            if check and proc.returncode != 0:
                raise RuntimeError(combined.strip())
            return proc
        if proc.returncode == 0:
            return proc
        if attempt < max_retries:
            time.sleep(retry_delay * (attempt + 1))
    assert last_proc is not None
    if check and last_proc.returncode != 0:
        raise RuntimeError(f"Command failed ({last_proc.returncode}): {last_proc.stderr or last_proc.stdout}")
    return last_proc


def ensure_authenticated() -> List[Dict[str, Any]]:
    """Validate Kaggle authentication and return parsed quota list."""
    proc = run_cli(["kaggle", "quota", "--format", "json"], check=False, max_retries=1)
    combined = f"{proc.stdout}\n{proc.stderr}"
    if proc.returncode != 0 or "Authentication required" in combined:
        raise RuntimeError(
            "Kaggle authentication invalid or expired. Run `kaggle auth login` or refresh ~/.kaggle/access_token."
        )
    return json.loads(proc.stdout)


def get_kernel_status_string(kernel_slug: str) -> str:
    proc = run_cli(["kaggle", "kernels", "status", kernel_slug], check=False, max_retries=1)
    return (proc.stdout or proc.stderr).strip()


def retrieve_outputs(kernel_slug: str, output_dir: Path) -> List[Path]:
    """Download kernel outputs/logs and sanitize all .log files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    proc = run_cli(
        ["kaggle", "kernels", "output", kernel_slug, "-p", str(output_dir)],
        check=False,
        max_retries=1,
    )
    if proc.stdout.strip():
        print(proc.stdout.strip())
    for log_file in output_dir.glob("*.log"):
        raw = log_file.read_text(encoding="utf-8", errors="replace")
        log_file.write_text(sanitize_text(raw), encoding="utf-8")
    return sorted(output_dir.iterdir())


def cancel_interactive_session(kernel_session_id: int) -> Dict[str, Any]:
    """Cancel an active interactive Kaggle kernel session using kagglesdk."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiCancelKernelSessionRequest

    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as kc:
        req = ApiCancelKernelSessionRequest()
        req.kernel_session_id = int(kernel_session_id)
        resp = kc.kernels.kernels_api_client.cancel_kernel_session(req)
        return {"cancelled": True, "kernel_session_id": int(kernel_session_id), "response": str(resp)}


def record_job_state(state_path: Path, payload: Dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def manage_kernel_run(
    kernel_dir: Path,
    output_dir: Path,
    accelerator: str = "NvidiaTeslaT4",
    max_queue_seconds: int = 1200,
    max_runtime_seconds: int = 2700,
    poll_interval: int = 30,
    allow_push_if_idle: bool = True,
    state_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Safely manage a Kaggle kernel run:
    1. Validate auth & GPU quota.
    2. Check existing run state; retrieve existing outputs first if COMPLETE.
    3. Prevent duplicate pushes when already QUEUED or RUNNING (attach & monitor instead).
    4. Poll with separate bounded queue and runtime limits.
    """
    quota = ensure_authenticated()
    meta = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    kernel_slug = meta["id"]
    state_file = state_path or (output_dir / ".job_state.json")

    status_line = get_kernel_status_string(kernel_slug)
    print(f"[pre-flight] {status_line}")

    if "COMPLETE" in status_line:
        files = retrieve_outputs(kernel_slug, output_dir)
        res = {"status": "COMPLETE", "attached_to_existing": True, "files": [p.name for p in files], "quota": quota}
        record_job_state(state_file, res)
        return res

    pushed_new = False
    if "QUEUED" in status_line or "RUNNING" in status_line:
        print(f"[guard] {kernel_slug} is already active ({status_line}); monitoring without duplicate push.")
    elif allow_push_if_idle:
        print(f"[push] Submitting {kernel_slug} (--accelerator {accelerator})...")
        push_proc = run_cli(
            ["kaggle", "kernels", "push", "-p", str(kernel_dir), "--accelerator", accelerator],
            check=False,
            max_retries=1,
        )
        combined = f"{push_proc.stdout}\n{push_proc.stderr}"
        if push_proc.returncode != 0 or "error" in combined.lower():
            res = {"status": "PUSH_BLOCKED", "detail": combined.strip(), "quota": quota}
            record_job_state(state_file, res)
            return res
        print(push_proc.stdout.strip())
        pushed_new = True
    else:
        return {"status": "IDLE_NO_PUSH", "detail": status_line, "quota": quota}

    queue_start = time.monotonic()
    run_start: Optional[float] = None
    final_status = "UNKNOWN"

    while True:
        time.sleep(poll_interval)
        # Re-validate auth periodically / on status error
        st_proc = run_cli(["kaggle", "kernels", "status", kernel_slug], check=False, max_retries=1)
        line = (st_proc.stdout or st_proc.stderr).strip()
        if "Authentication required" in line:
            final_status = "AUTH_EXPIRED"
            break

        print(f"[poll] {line}")
        if "COMPLETE" in line:
            final_status = "COMPLETE"
            break
        if "ERROR" in line or "CANCEL_ACKNOWLEDGED" in line:
            final_status = "ERROR"
            break
        if "RUNNING" in line:
            if run_start is None:
                run_start = time.monotonic()
            if (time.monotonic() - run_start) > max_runtime_seconds:
                final_status = "RUNTIME_TIMEOUT"
                break
        elif "QUEUED" in line:
            if (time.monotonic() - queue_start) > max_queue_seconds:
                final_status = "QUEUE_TIMEOUT"
                break

    files = retrieve_outputs(kernel_slug, output_dir)
    res = {
        "status": final_status,
        "pushed_new": pushed_new,
        "files": [p.name for p in files],
        "quota": ensure_authenticated(),
    }
    record_job_state(state_file, res)
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Reliable Kaggle job manager.")
    parser.add_argument("--kernel-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--accelerator", default="NvidiaTeslaT4")
    parser.add_argument("--max-queue-seconds", type=int, default=1200)
    parser.add_argument("--max-runtime-seconds", type=int, default=2700)
    parser.add_argument("--poll-interval", type=int, default=30)
    parser.add_argument("--no-push", action="store_true")
    args = parser.parse_args()

    result = manage_kernel_run(
        kernel_dir=args.kernel_dir,
        output_dir=args.output_dir,
        accelerator=args.accelerator,
        max_queue_seconds=args.max_queue_seconds,
        max_runtime_seconds=args.max_runtime_seconds,
        poll_interval=args.poll_interval,
        allow_push_if_idle=not args.no_push,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
