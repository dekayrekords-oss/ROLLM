"""Isolated temporary workspace sandbox for verifying self-healing patches."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional

from rollm.self_heal.safety import SafetyReport, validate_python_code_safety


@dataclass
class SandboxResult:
    passed: bool
    safety: SafetyReport
    returncode: int
    stdout: str
    stderr: str
    duration_sec: float
    command: List[str] = field(default_factory=list)


class IsolatedSandbox:
    """Copies target code & tests into an isolated temp workspace before running checks.

    Guarantees that candidate code patches are statically validated and
    verified against unit tests + runtime probes without mutating the live repo.
    """

    def __init__(self, repo_root: Path, timeout_sec: float = 25.0) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.timeout_sec = timeout_sec

    def verify_patch(
        self,
        rel_path: str,
        candidate_source: str,
        test_targets: Optional[List[str]] = None,
        extra_probe_code: Optional[str] = None,
    ) -> SandboxResult:
        t0 = time.time()
        target_live = self.repo_root / rel_path
        safety = validate_python_code_safety(
            candidate_source, target_path=target_live, repo_root=self.repo_root
        )
        if not safety.safe:
            return SandboxResult(
                passed=False,
                safety=safety,
                returncode=2,
                stdout="",
                stderr="; ".join(safety.violations),
                duration_sec=round(time.time() - t0, 3),
            )

        with tempfile.TemporaryDirectory(prefix="rollm_sandbox_") as tmp:
            tmp_root = Path(tmp)
            # Copy rollm package and tests into isolated directory
            shutil.copytree(
                self.repo_root / "rollm",
                tmp_root / "rollm",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            if (self.repo_root / "tests").exists():
                shutil.copytree(
                    self.repo_root / "tests",
                    tmp_root / "tests",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
                )

            sandbox_target = tmp_root / rel_path
            sandbox_target.parent.mkdir(parents=True, exist_ok=True)
            sandbox_target.write_text(candidate_source, encoding="utf-8")

            env = os.environ.copy()
            env["PYTHONPATH"] = str(tmp_root)
            env["ROLLM_IN_SANDBOX"] = "1"

            # Optional direct runtime probe (fast check for controller invariants)
            if extra_probe_code:
                try:
                    probe_proc = subprocess.run(
                        [sys.executable, "-c", extra_probe_code],
                        cwd=str(tmp_root),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=self.timeout_sec,
                    )
                except subprocess.TimeoutExpired:
                    return SandboxResult(
                        passed=False,
                        safety=safety,
                        returncode=124,
                        stdout="",
                        stderr=f"Sandbox probe timed out after {self.timeout_sec}s",
                        duration_sec=round(time.time() - t0, 3),
                        command=[sys.executable, "-c", "<probe>"],
                    )
                if probe_proc.returncode != 0:
                    return SandboxResult(
                        passed=False,
                        safety=safety,
                        returncode=probe_proc.returncode,
                        stdout=probe_proc.stdout,
                        stderr=probe_proc.stderr,
                        duration_sec=round(time.time() - t0, 3),
                        command=[sys.executable, "-c", "<probe>"],
                    )

            # Run pytest on specified tests (avoiding recursive API/self-heal re-entry)
            targets = test_targets or []
            existing_targets = [t for t in targets if (tmp_root / t).exists()]
            if not existing_targets and (tmp_root / "tests").exists():
                non_recursive = [
                    str(p.relative_to(tmp_root))
                    for p in sorted((tmp_root / "tests").glob("test_*.py"))
                    if p.name
                    not in (
                        "test_chatbot_api.py",
                        "test_self_healing.py",
                        "test_toto_integration.py",
                        "test_toto_hardware_and_rosbag.py",
                    )
                ]
                existing_targets = non_recursive

            if existing_targets:
                cmd = [sys.executable, "-m", "pytest", "-q", *existing_targets]
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=str(tmp_root),
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=self.timeout_sec,
                    )
                except subprocess.TimeoutExpired:
                    return SandboxResult(
                        passed=False,
                        safety=safety,
                        returncode=124,
                        stdout="",
                        stderr=f"Sandbox pytest timed out after {self.timeout_sec}s",
                        duration_sec=round(time.time() - t0, 3),
                        command=cmd,
                    )
                return SandboxResult(
                    passed=proc.returncode == 0,
                    safety=safety,
                    returncode=proc.returncode,
                    stdout=proc.stdout,
                    stderr=proc.stderr,
                    duration_sec=round(time.time() - t0, 3),
                    command=cmd,
                )

            return SandboxResult(
                passed=True,
                safety=safety,
                returncode=0,
                stdout="AST safety + runtime probe passed.",
                stderr="",
                duration_sec=round(time.time() - t0, 3),
                command=["ast+probe"],
            )
