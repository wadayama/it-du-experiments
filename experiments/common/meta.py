"""Run metadata for reproducibility: software versions, cmi-dag commit, timestamp."""

from __future__ import annotations

import datetime
import importlib.metadata as md
import json
import platform
import subprocess
from pathlib import Path


def _cmi_dag_commit() -> str:
    try:
        info = json.loads(md.distribution("cmi-dag").read_text("direct_url.json"))
        return info["vcs_info"]["commit_id"]
    except Exception:  # noqa: BLE001 - metadata only
        return "unknown"


def _repo_commit(repo_root: Path) -> dict:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True, text=True, check=False,
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD") or "unknown",
        "dirty": bool(git("status", "--porcelain")),
    }


def collect(repo_root: Path) -> dict:
    """Return a JSON-serializable description of the execution environment."""
    packages = {}
    for name in ("torch", "numpy", "cvxpy", "clarabel", "scipy", "cmi-dag"):
        try:
            packages[name] = md.version(name)
        except md.PackageNotFoundError:
            packages[name] = "not installed"
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "cmi_dag_commit": _cmi_dag_commit(),
        "repository": _repo_commit(repo_root),
    }
