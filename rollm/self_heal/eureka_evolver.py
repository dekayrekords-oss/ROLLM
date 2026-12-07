"""NVIDIA Eureka-inspired Evolutionary Controller & Reward Code Synthesizer."""

from __future__ import annotations

import importlib
from pathlib import Path
import random
import re
from typing import Any, Dict, List, Optional

from rollm.learning.replay_buffer import ExperienceReplayBuffer
from rollm.os_bridge.simulator import RoboticsSimulator
from rollm.self_heal.code_healer import CONTROLLER_INVARIANT_PROBE
from rollm.self_heal.sandbox import IsolatedSandbox
from rollm.skills import controllers


_PARAM_NAMES = [
    "NAV_KP_LINEAR",
    "NAV_KP_ANGULAR",
    "OBSTACLE_REPULSION_GAIN",
    "OBSTACLE_INFLUENCE_RADIUS",
    "REWARD_DIST_WEIGHT",
    "REWARD_SMOOTHNESS_PENALTY",
    "REWARD_CLEARANCE_BONUS",
]

_PARAM_BOUNDS = {
    "NAV_KP_LINEAR": (0.55, 1.85),
    "NAV_KP_ANGULAR": (0.80, 2.20),
    "OBSTACLE_REPULSION_GAIN": (0.80, 2.80),
    "OBSTACLE_INFLUENCE_RADIUS": (1.20, 2.40),
    "REWARD_DIST_WEIGHT": (1.00, 2.40),
    "REWARD_SMOOTHNESS_PENALTY": (0.02, 0.25),
    "REWARD_CLEARANCE_BONUS": (0.15, 0.90),
}


class EurekaSkillEvolver:
    """Evolutionarily optimizes robotics control & reward code using simulation reflection.

    Directly mirrors NVIDIA Eureka / DrEureka:
      1. Reads current controller/reward code in `rollm/skills/controllers.py`
      2. Mutates candidate code variants guided by diagnostic reflection
         (collisions -> stronger repulsion; slow convergence -> higher proportional gain)
      3. Evaluates every candidate across multi-task robotics simulation rollouts
      4. Verifies the winning Python code in `IsolatedSandbox` before applying
      5. Appends winning trajectories & code evolution records into `ExperienceReplayBuffer`
    """

    def __init__(
        self,
        repo_root: Path,
        replay: ExperienceReplayBuffer,
        seed: int = 42,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.replay = replay
        self.rng = random.Random(seed)
        self.sandbox = IsolatedSandbox(self.repo_root)
        self.rel_path = "rollm/skills/controllers.py"

    def _read_params(self, source: str) -> Dict[str, float]:
        params: Dict[str, float] = {}
        for name in _PARAM_NAMES:
            m = re.search(rf"^{name}\s*:\s*float\s*=\s*([0-9.]+)", source, flags=re.M)
            if m:
                params[name] = float(m.group(1))
        return params

    def _render_source_with_params(self, source: str, params: Dict[str, float]) -> str:
        out = source
        for name, val in params.items():
            out = re.sub(
                rf"^({name}\s*:\s*float\s*=\s*)[0-9.]+",
                rf"\g<1>{val:.4f}",
                out,
                flags=re.M,
            )
        return out

    def _evaluate_params(self, params: Dict[str, float]) -> Dict[str, Any]:
        """Run a multi-task simulation benchmark with temporary controller parameters."""
        saved = {k: getattr(controllers, k) for k in _PARAM_NAMES}
        try:
            for k, v in params.items():
                setattr(controllers, k, v)

            sim = RoboticsSimulator(seed=101)
            tasks = [
                ("red_cube", True),
                ("blue_cube", True),
                ("red_cube", False),
            ]
            successes = 0
            total_collisions = 0
            total_steps = 0
            total_reward = 0.0
            collected_trajs: List[Dict[str, Any]] = []

            for target, place in tasks:
                sim.reset(randomize=False)
                ep = sim.run_controller_episode(
                    target_name=target,
                    place_in_bin=place,
                    max_steps=42,
                    action_horizon=6,
                )
                if ep["success"]:
                    successes += 1
                total_collisions += ep["collisions"]
                total_steps += ep["steps"]
                total_reward += ep["total_reward"]
                collected_trajs.extend(ep["trajectories"])

            success_rate = successes / len(tasks)
            # Composite Eureka fitness: strongly reward task completion, zero collisions, speed
            fitness = (
                100.0 * success_rate
                - 18.0 * total_collisions
                - 0.45 * total_steps
                + 0.15 * (total_reward / len(tasks))
            )
            return {
                "fitness": round(fitness, 3),
                "success_rate": round(success_rate, 3),
                "collisions": total_collisions,
                "total_steps": total_steps,
                "avg_reward": round(total_reward / len(tasks), 3),
                "trajectories": collected_trajs,
            }
        finally:
            for k, v in saved.items():
                setattr(controllers, k, v)

    def _mutate_with_reflection(
        self, parent: Dict[str, float], eval_info: Dict[str, Any]
    ) -> Dict[str, float]:
        """NVIDIA Eureka-style diagnostic reflection guiding mutation directions."""
        child = dict(parent)
        for name, val in parent.items():
            lo, hi = _PARAM_BOUNDS[name]
            bias = 0.0
            if eval_info["collisions"] > 0 and name in (
                "OBSTACLE_REPULSION_GAIN",
                "OBSTACLE_INFLUENCE_RADIUS",
            ):
                bias = 0.18
            elif eval_info["success_rate"] < 1.0 and name == "NAV_KP_LINEAR":
                bias = 0.22
            elif eval_info["total_steps"] > 65 and name == "NAV_KP_LINEAR":
                bias = 0.15
            delta = self.rng.gauss(bias, 0.16 * (hi - lo))
            child[name] = round(max(lo, min(hi, val + delta)), 4)
        return child

    def evolve(
        self,
        generations: int = 3,
        candidates_per_gen: int = 4,
        apply_if_improved: bool = True,
    ) -> Dict[str, Any]:
        """Run multi-generation Eureka simulation search and sandbox-verified code update."""
        live = self.repo_root / self.rel_path
        base_source = live.read_text(encoding="utf-8")
        base_params = self._read_params(base_source)
        baseline_eval = self._evaluate_params(base_params)

        best_params = dict(base_params)
        best_eval = baseline_eval
        history: List[Dict[str, Any]] = [
            {
                "generation": 0,
                "fitness": baseline_eval["fitness"],
                "success_rate": baseline_eval["success_rate"],
                "collisions": baseline_eval["collisions"],
                "total_steps": baseline_eval["total_steps"],
            }
        ]

        for gen in range(1, generations + 1):
            gen_best_params = best_params
            gen_best_eval = best_eval
            for _ in range(candidates_per_gen):
                cand = self._mutate_with_reflection(best_params, best_eval)
                ev = self._evaluate_params(cand)
                if ev["fitness"] > gen_best_eval["fitness"]:
                    gen_best_params = cand
                    gen_best_eval = ev
            best_params = gen_best_params
            best_eval = gen_best_eval
            history.append(
                {
                    "generation": gen,
                    "fitness": best_eval["fitness"],
                    "success_rate": best_eval["success_rate"],
                    "collisions": best_eval["collisions"],
                    "total_steps": best_eval["total_steps"],
                }
            )

        improved = best_eval["fitness"] > baseline_eval["fitness"] + 0.05
        applied = False
        sandbox_passed = False

        if improved and apply_if_improved:
            new_source = self._render_source_with_params(base_source, best_params)
            sb = self.sandbox.verify_patch(
                rel_path=self.rel_path,
                candidate_source=new_source,
                test_targets=["tests/test_os_bridge_and_sim.py"],
                extra_probe_code=CONTROLLER_INVARIANT_PROBE,
            )
            sandbox_passed = sb.passed
            if sb.passed:
                live.write_text(new_source, encoding="utf-8")
                importlib.reload(controllers)
                applied = True
                # Feed winning trajectories into replay buffer so System 1 weights also improve!
                for tr in best_eval["trajectories"][:18]:
                    self.replay.add_trajectory(
                        instruction=tr["instruction"],
                        state=tr["state"],
                        next_state=tr["next_state"],
                        action_chunk=tr["action_chunk"],
                        reward=tr["reward"] + 1.0,
                        collided=tr["collided"],
                        source="eureka_evolved",
                    )
                self.replay.record_heal_event(
                    target_file=self.rel_path,
                    bug_summary=f"Eureka optimization baseline fitness={baseline_eval['fitness']}",
                    patch_summary=f"Evolved controller/reward params -> fitness={best_eval['fitness']}",
                    sandbox_passed=True,
                    applied=True,
                    details={"params": best_params, "history": history},
                )

        return {
            "improved": improved,
            "applied": applied,
            "sandbox_passed": sandbox_passed,
            "baseline_fitness": baseline_eval["fitness"],
            "best_fitness": best_eval["fitness"],
            "baseline_steps": baseline_eval["total_steps"],
            "best_steps": best_eval["total_steps"],
            "best_success_rate": best_eval["success_rate"],
            "best_collisions": best_eval["collisions"],
            "best_params": best_params,
            "history": history,
        }
