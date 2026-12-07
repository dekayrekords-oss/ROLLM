"""Tests for AST safety validation, isolated sandbox, and autonomous self-healing code repair."""

from pathlib import Path
import shutil

from rollm.learning import ExperienceReplayBuffer
from rollm.self_heal import CodeHealer, validate_python_code_safety


def _make_isolated_repo(tmp_path: Path) -> Path:
    repo_src = Path(__file__).resolve().parents[1]
    dst = tmp_path / "repo"
    shutil.copytree(
        repo_src / "rollm",
        dst / "rollm",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    return dst


def test_ast_safety_blocks_dangerous_code_and_syntax_errors(tmp_path: Path) -> None:
    bad_import = validate_python_code_safety("import subprocess\nsubprocess.run(['ls'])\n")
    assert not bad_import.safe
    assert any("subprocess" in v for v in bad_import.violations)

    bad_eval = validate_python_code_safety("def f(x):\n    return eval(x)\n")
    assert not bad_eval.safe
    assert any("eval" in v for v in bad_eval.violations)

    bad_syntax = validate_python_code_safety("def broken(x)\n    return x\n")
    assert not bad_syntax.safe and not bad_syntax.syntax_ok

    good = validate_python_code_safety("def safe_add(a: float, b: float) -> float:\n    return a + b\n")
    assert good.safe and good.syntax_ok


def test_self_healer_repairs_inverted_steering_zero_div_and_clamp(tmp_path: Path) -> None:
    repo = _make_isolated_repo(tmp_path)
    replay = ExperienceReplayBuffer(tmp_path / "replay.db")
    healer = CodeHealer(repo_root=repo, replay=replay, state_dir=tmp_path / "state")

    # Initially healthy
    diag = healer.diagnose("rollm/skills/controllers.py")
    assert diag["healthy"] is True

    # Test all 3 real injected robotics bugs
    for fault in ("inverted_steering", "zero_division", "unclamped_velocity"):
        res = healer.run_live_self_heal_demo(fault_mode=fault)
        assert res["healed"] is True, f"Failed to self-heal {fault}: {res}"
        assert res["applied"] is True
        post = healer.diagnose("rollm/skills/controllers.py")
        assert post["healthy"] is True

    # Verify audit ledger and experience replay learned from repairs
    heal_log = replay.get_heal_history(limit=10)
    assert len(heal_log) >= 3
    learned = replay.get_learned_corrections(limit=10)
    assert any(item["source"] == "self_heal" for item in learned)
