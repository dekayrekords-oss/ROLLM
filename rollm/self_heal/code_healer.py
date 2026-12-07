"""Self-Healing Code Engine inspired by NVIDIA Voyager & Eureka repair loops."""

from __future__ import annotations

import ast
import difflib
import importlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

from rollm.learning.replay_buffer import ExperienceReplayBuffer
from rollm.self_heal.safety import validate_python_code_safety
from rollm.self_heal.sandbox import IsolatedSandbox


# Runtime probe that verifies key robotics safety and kinematic invariants for controllers.py
CONTROLLER_INVARIANT_PROBE = """
import math
from rollm.skills import controllers as c

# 1. Zero-distance target must not raise ZeroDivisionError
a0 = c.compute_navigation_action(2.0, 2.0, 0.0, 2.0, 2.0, [(5.0, 5.0, 0.7)])
assert len(a0) == 4 and all(math.isfinite(v) for v in a0), f"Bad zero-dist action: {a0}"

# 2. Must steer TOWARD target (positive vx/vy when target is north-east)
a1 = c.compute_navigation_action(1.0, 1.0, 0.0, 6.0, 6.0, [])
assert a1[0] > 0.1 and a1[1] > 0.1, f"Inverted navigation vector: {a1}"

# 3. Must respect joint / velocity limits (both direct clamp and controller output)
clamped = c.validate_joint_limits([99.0, -99.0, 50.0, 5.0], max_linear=1.2, max_angular=1.5)
assert abs(clamped[0]) <= 1.2 + 1e-6 and abs(clamped[1]) <= 1.2 + 1e-6
assert abs(clamped[2]) <= 1.5 + 1e-6 and abs(clamped[3]) <= 1.0 + 1e-6
a_lim = c.compute_navigation_action(1.0, 1.0, -3.1, 6.0, 6.0, [], gripper_cmd=5.0, max_speed=1.2)
assert abs(a_lim[0]) <= 1.2 + 1e-6 and abs(a_lim[1]) <= 1.2 + 1e-6
assert abs(a_lim[2]) <= 1.5 + 1e-6 and abs(a_lim[3]) <= 1.0 + 1e-6, f"Unclamped controller output: {a_lim}"

# 4. Obstacle repulsion must push AWAY from nearby obstacle
a_obs = c.compute_navigation_action(4.0, 5.0, 0.0, 4.0, 5.0, [(4.8, 5.0, 0.5)])
assert a_obs[0] < -0.05, f"Obstacle repulsion failed to push away: {a_obs}"

# 5. Reward function must penalize collision & reward delivery
r_ok = c.compute_manipulation_reward(0.2, 1.0, 0.3, grasped=True, delivered=True, collided=False)
r_bad = c.compute_manipulation_reward(5.0, 0.0, 1.0, grasped=False, delivered=False, collided=True)
assert r_ok["total"] > r_bad["total"], "Reward ranking violated"
"""


class CodeHealer:
    """Autonomously detects, diagnoses, patches, sandbox-tests, and learns from code bugs.

    Safety guarantees:
      - Every candidate patch is AST safety checked and tested inside IsolatedSandbox
      - Live files are backed up prior to atomic write for instant rollback
      - Every verified `(bug -> patch)` repair is recorded into `ExperienceReplayBuffer`
        so ROLLM's continual weight trainer improves its own code-repair skills over time
    """

    def __init__(
        self,
        repo_root: Path,
        replay: ExperienceReplayBuffer,
        state_dir: Optional[Path] = None,
        timeout_sec: float = 25.0,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.replay = replay
        self.state_dir = Path(state_dir or (self.repo_root / ".rollm_state"))
        self.backup_dir = self.state_dir / "code_backups"
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        self.sandbox = IsolatedSandbox(self.repo_root, timeout_sec=timeout_sec)

    def _probe_for_file(self, rel_path: str) -> Optional[str]:
        if rel_path.replace("\\", "/").endswith("rollm/skills/controllers.py"):
            return CONTROLLER_INVARIANT_PROBE
        return None

    def _default_tests_for_file(self, rel_path: str) -> Optional[List[str]]:
        if rel_path.replace("\\", "/").endswith("rollm/skills/controllers.py"):
            return ["tests/test_os_bridge_and_sim.py"]
        return None

    def _backup_file(self, rel_path: str) -> Path:
        live = self.repo_root / rel_path
        stamp = int(time.time() * 1000)
        safe_name = rel_path.replace("/", "__")
        dst = self.backup_dir / f"{stamp}__{safe_name}"
        dst.write_text(live.read_text(encoding="utf-8"), encoding="utf-8")
        return dst

    def latest_backup_for(self, rel_path: str) -> Optional[Path]:
        safe_name = rel_path.replace("/", "__")
        matches = sorted(self.backup_dir.glob(f"*__{safe_name}"))
        return matches[-1] if matches else None

    def rollback_file(self, rel_path: str) -> Dict[str, Any]:
        bk = self.latest_backup_for(rel_path)
        if bk is None:
            return {"ok": False, "error": f"No backup found for {rel_path}"}
        live = self.repo_root / rel_path
        live.write_text(bk.read_text(encoding="utf-8"), encoding="utf-8")
        self._reload_module(rel_path)
        self.replay.record_heal_event(
            target_file=rel_path,
            bug_summary="manual_or_guard_rollback",
            patch_summary=f"Restored backup {bk.name}",
            sandbox_passed=True,
            applied=True,
            rolled_back=True,
        )
        return {"ok": True, "restored_from": str(bk), "target_file": rel_path}

    def _reload_module(self, rel_path: str) -> None:
        mod_path = rel_path.replace("\\", "/")
        if mod_path.endswith(".py"):
            mod_name = mod_path[:-3].replace("/", ".")
            if mod_name in importlib.sys.modules:
                try:
                    importlib.reload(importlib.sys.modules[mod_name])
                except Exception:
                    pass

    def diagnose(
        self,
        rel_path: str = "rollm/skills/controllers.py",
        test_targets: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Run static safety + sandbox test diagnostics on a repo Python file."""
        live = self.repo_root / rel_path
        if not live.exists():
            return {"healthy": False, "error": f"File not found: {rel_path}"}

        source = live.read_text(encoding="utf-8")
        res = self.sandbox.verify_patch(
            rel_path=rel_path,
            candidate_source=source,
            test_targets=test_targets or self._default_tests_for_file(rel_path),
            extra_probe_code=self._probe_for_file(rel_path),
        )
        error_text = (res.stderr + "\n" + res.stdout).strip()
        exc_type = self._extract_error_type(error_text)
        return {
            "healthy": res.passed,
            "target_file": rel_path,
            "syntax_ok": res.safety.syntax_ok,
            "safety_violations": res.safety.violations,
            "error_type": exc_type,
            "stderr": res.stderr[-1200:],
            "stdout": res.stdout[-1200:],
            "duration_sec": res.duration_sec,
        }

    def _extract_error_type(self, text: str) -> str:
        for name in [
            "SyntaxError",
            "ZeroDivisionError",
            "NameError",
            "IndexError",
            "KeyError",
            "ValueError",
            "TypeError",
            "AssertionError",
        ]:
            if name in text:
                return name
        return "None" if not text else "TestFailure"

    def _try_external_llm_patch(
        self, rel_path: str, source: str, error_report: str
    ) -> Optional[str]:
        """Optional hook: if user sets ROLLM_EXTERNAL_LLM_URL + API key, query external LLM."""
        url = os.environ.get("ROLLM_EXTERNAL_LLM_URL", "").strip()
        key = os.environ.get("ROLLM_EXTERNAL_LLM_API_KEY", "").strip()
        model = os.environ.get("ROLLM_EXTERNAL_LLM_MODEL", "gpt-4o-mini").strip()
        if not url or not key:
            return None
        payload = {
            "model": model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "system",
                    "content": "You are ROLLM's robotics code-repair engine. Return ONLY valid complete fixed Python source code without markdown fences.",
                },
                {
                    "role": "user",
                    "content": f"File: {rel_path}\nError:\n{error_report}\n\nSource:\n{source}",
                },
            ],
        }
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"].strip()
                content = re.sub(r"^```(?:python)?\s*|\s*```$", "", content, flags=re.S)
                return content
        except Exception:
            return None

    def generate_patch_candidates(
        self, rel_path: str, source: str, diagnosis: Dict[str, Any]
    ) -> List[Tuple[str, str]]:
        """Generate ordered `(description, candidate_source)` patches from AST + error analysis."""
        candidates: List[Tuple[str, str]] = []
        err_text = (diagnosis.get("stderr", "") + "\n" + diagnosis.get("stdout", "")).strip()
        err_type = diagnosis.get("error_type", "")

        # Strategy 0: Optional external coding LLM if configured
        ext = self._try_external_llm_patch(rel_path, source, err_text)
        if ext and ext != source:
            candidates.append(("External coding LLM synthesis", ext))

        # Strategy 1: SyntaxError auto-repair (missing colon on def/if/for/elif/else/while/class)
        if not diagnosis.get("syntax_ok", True) or err_type == "SyntaxError":
            lines = source.splitlines()
            fixed_lines = []
            changed = False
            for ln in lines:
                stripped = ln.rstrip()
                if (
                    re.match(r"^\s*(def|class|if|elif|else|for|while|try|except|finally)\b.*[^:]$", stripped)
                    and not stripped.endswith(("\\", "(", "[", "{", ","))
                    and "#" not in stripped
                ):
                    fixed_lines.append(stripped + ":")
                    changed = True
                else:
                    fixed_lines.append(ln)
            if changed:
                candidates.append(
                    ("AST syntax repair: restore missing block colon", "\n".join(fixed_lines) + "\n")
                )

        # Strategy 2: ZeroDivisionError guard on normalization / clearance divisions
        if err_type == "ZeroDivisionError" or "division by zero" in err_text.lower():
            patched = source
            # Repair `err_x / dist` when `if dist > 1e-6:` guard was broken or removed
            patched = re.sub(
                r"if\s+dist\s*>=\s*0(?:\.0)?\s*:",
                "if dist > 1e-6:",
                patched,
            )
            patched = re.sub(
                r"(\b(?:err_x|err_y|dx_o|dy_o)\s*/\s*)(dist|d_center)\b",
                r"\1max(\2, 1e-6)",
                patched,
            )
            patched = re.sub(
                r"(\b1\.0\s*/\s*)clearance\b",
                r"\1max(clearance, 0.05)",
                patched,
            )
            if patched != source:
                candidates.append(
                    ("ZeroDivisionError repair: inject epsilon division guards", patched)
                )

        # Strategy 3: NameError typo correction via AST identifier fuzzy match
        if err_type == "NameError":
            m = re.search(r"name '([A-Za-z_][A-Za-z0-9_]*)' is not defined", err_text)
            if m:
                bad_name = m.group(1)
                defined = self._collect_defined_identifiers(source)
                matches = difflib.get_close_matches(bad_name, list(defined), n=2, cutoff=0.65)
                for match in matches:
                    patched = re.sub(rf"\b{re.escape(bad_name)}\b", match, source)
                    if patched != source:
                        candidates.append(
                            (f"NameError repair: replace undefined '{bad_name}' with '{match}'", patched)
                        )

        # Strategy 4: Robotics kinematic / steering / obstacle / joint-limit invariant repairs
        if "Inverted navigation vector" in err_text or "AssertionError" in err_text or "TestFailure" in err_text:
            # 4a: Inverted target vector (robot_x - target_x -> target_x - robot_x)
            p_nav = source.replace("robot_x - target_x", "target_x - robot_x").replace(
                "robot_y - target_y", "target_y - robot_y"
            )
            p_nav = re.sub(r"vx\s*=\s*-\s*\(err_x", "vx = (err_x", p_nav)
            p_nav = re.sub(r"vy\s*=\s*-\s*\(err_y", "vy = (err_y", p_nav)
            if p_nav != source:
                candidates.append(
                    ("Kinematic repair: restore target-attraction vector sign", p_nav)
                )

            # 4b: Inverted obstacle repulsion (vx -= ... -> vx += ...)
            p_obs = re.sub(
                r"vx\s*-=\s*\(dx_o\s*/\s*d_center\)\s*\*\s*strength",
                "vx += (dx_o / d_center) * strength",
                source,
            )
            p_obs = re.sub(
                r"vy\s*-=\s*\(dy_o\s*/\s*d_center\)\s*\*\s*strength",
                "vy += (dy_o / d_center) * strength",
                p_obs,
            )
            if p_obs != source:
                candidates.append(
                    ("Safety repair: restore repulsive obstacle potential sign", p_obs)
                )

            # 4c: Missing joint limit clamp in return statement
            if "return [vx, vy, dtheta, gripper_cmd]" in source:
                p_clamp = source.replace(
                    "return [vx, vy, dtheta, gripper_cmd]",
                    "return validate_joint_limits([vx, vy, dtheta, gripper_cmd], max_linear=max_speed)",
                )
                candidates.append(
                    ("Safety repair: enforce validate_joint_limits() on action output", p_clamp)
                )

            # 4d: Inverted collision penalty sign in reward function
            if "collision_penalty = 6.0" in source or "collision_penalty = +6.0" in source:
                p_rew = source.replace("collision_penalty = 6.0", "collision_penalty = -6.0").replace(
                    "collision_penalty = +6.0", "collision_penalty = -6.0"
                )
                candidates.append(
                    ("Reward repair: restore negative collision penalty", p_rew)
                )

        # Strategy 5: Verified last-known-good backup fallback (always verified in sandbox)
        bk = self.latest_backup_for(rel_path)
        if bk is not None:
            bk_src = bk.read_text(encoding="utf-8")
            if bk_src != source:
                candidates.append(
                    (f"Verified backup recovery ({bk.name})", bk_src)
                )

        return candidates

    def _collect_defined_identifiers(self, source: str) -> set[str]:
        names: set[str] = set()
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return names
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                names.add(node.name)
                for a in node.args.args:
                    names.add(a.arg)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names.add(node.target.id)
        return names

    def heal_file(
        self,
        rel_path: str = "rollm/skills/controllers.py",
        test_targets: Optional[List[str]] = None,
        auto_apply: bool = True,
    ) -> Dict[str, Any]:
        """Full autonomous self-healing loop: diagnose -> patch -> sandbox verify -> apply -> learn."""
        diag = self.diagnose(rel_path, test_targets=test_targets)
        if diag.get("healthy"):
            return {
                "healed": False,
                "already_healthy": True,
                "target_file": rel_path,
                "message": f"{rel_path} passed all AST safety, invariant, and pytest checks.",
                "diagnosis": diag,
            }

        live = self.repo_root / rel_path
        buggy_source = live.read_text(encoding="utf-8")
        candidates = self.generate_patch_candidates(rel_path, buggy_source, diag)
        attempts: List[Dict[str, Any]] = []

        for desc, cand_source in candidates:
            res = self.sandbox.verify_patch(
                rel_path=rel_path,
                candidate_source=cand_source,
                test_targets=test_targets or self._default_tests_for_file(rel_path),
                extra_probe_code=self._probe_for_file(rel_path),
            )
            diff_lines = list(
                difflib.unified_diff(
                    buggy_source.splitlines(),
                    cand_source.splitlines(),
                    fromfile=f"a/{rel_path}",
                    tofile=f"b/{rel_path}",
                    lineterm="",
                )
            )
            attempt_info = {
                "strategy": desc,
                "sandbox_passed": res.passed,
                "safety_ok": res.safety.safe,
                "duration_sec": res.duration_sec,
                "diff_preview": "\n".join(diff_lines[:40]),
            }
            attempts.append(attempt_info)

            if res.passed:
                backup_path = None
                if auto_apply:
                    backup_path = self._backup_file(rel_path)
                    live.write_text(cand_source, encoding="utf-8")
                    self._reload_module(rel_path)

                self.replay.record_heal_event(
                    target_file=rel_path,
                    bug_summary=f"{diag.get('error_type')}: {diag.get('stderr', '')[:180]}",
                    patch_summary=desc,
                    sandbox_passed=True,
                    applied=auto_apply,
                    details={"diff": attempt_info["diff_preview"], "backup": str(backup_path or "")},
                )
                # Feed verified fix into ExperienceReplayBuffer so ROLLM's weights learn from it!
                self.replay.add_text_experience(
                    prompt=f"<code> Fix {diag.get('error_type')} in {rel_path}: {diag.get('stderr', '')[:160]}",
                    response=f"<fix> Applied verified patch ({desc}): {attempt_info['diff_preview'][:260]}",
                    intent="code_heal",
                    reward=2.5,
                    source="self_heal",
                )
                return {
                    "healed": True,
                    "already_healthy": False,
                    "target_file": rel_path,
                    "applied": auto_apply,
                    "strategy": desc,
                    "diff": attempt_info["diff_preview"],
                    "backup_path": str(backup_path or ""),
                    "attempts": attempts,
                    "diagnosis": diag,
                }

        self.replay.record_heal_event(
            target_file=rel_path,
            bug_summary=f"{diag.get('error_type')}: {diag.get('stderr', '')[:180]}",
            patch_summary="No candidate passed sandbox verification",
            sandbox_passed=False,
            applied=False,
            details={"attempts": len(attempts)},
        )
        return {
            "healed": False,
            "already_healthy": False,
            "target_file": rel_path,
            "applied": False,
            "attempts": attempts,
            "diagnosis": diag,
            "message": "No candidate patch passed isolated sandbox safety and test verification.",
        }

    def run_live_self_heal_demo(
        self, fault_mode: str = "inverted_steering"
    ) -> Dict[str, Any]:
        """Inject a real reversible defect into controllers.py and prove ROLLM heals itself."""
        rel_path = "rollm/skills/controllers.py"
        live = self.repo_root / rel_path
        original = live.read_text(encoding="utf-8")
        # Save clean backup first
        self._backup_file(rel_path)

        if fault_mode == "zero_division":
            buggy = original.replace("if dist > 1e-6:", "if dist >= 0.0:")
            fault_desc = "Broken zero-distance guard (`if dist >= 0.0:`) causing ZeroDivisionError"
        elif fault_mode == "unclamped_velocity":
            buggy = original.replace(
                "return validate_joint_limits([vx, vy, dtheta, gripper_cmd], max_linear=max_speed)",
                "return [vx, vy, dtheta, gripper_cmd]",
            )
            fault_desc = "Removed `validate_joint_limits()` hardware safety clamp"
        else:
            buggy = original.replace("err_x = target_x - robot_x", "err_x = robot_x - target_x").replace(
                "err_y = target_y - robot_y", "err_y = robot_y - target_y"
            )
            fault_desc = "Inverted navigation vector (`robot_x - target_x`) causing robot to flee target"

        if buggy == original:
            return {"ok": False, "error": f"Could not inject fault mode '{fault_mode}'"}

        try:
            live.write_text(buggy, encoding="utf-8")
            self._reload_module(rel_path)
            result = self.heal_file(rel_path=rel_path, auto_apply=True)
            # Ensure clean state if unexpected failure occurred
            if not result.get("healed"):
                live.write_text(original, encoding="utf-8")
                self._reload_module(rel_path)
            result["injected_fault"] = fault_desc
            return result
        except Exception as exc:
            live.write_text(original, encoding="utf-8")
            self._reload_module(rel_path)
            return {"ok": False, "healed": False, "error": str(exc)}
