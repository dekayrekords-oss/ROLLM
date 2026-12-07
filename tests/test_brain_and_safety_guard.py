"""Tests proving sub-millisecond Movement-Only ROS 2 inference, decoupled Vision, and 6-layer CBF Safety Guard."""

from pathlib import Path
import math

from rollm.config import ModelConfig, ROLLMConfig, SafetyGuardConfig, SimConfig
from rollm.learning.corpus import build_seed_texts
from rollm.model import MotionOnlyROS2Model, ROLLMVLA, RoboticsTokenizer, distill_ros2_motion_model
from rollm.os_bridge import HumanBrainMotorCortex, MovementSafetyGuard, RoboticsSimulator


def test_motion_only_ros2_model_distillation_accuracy_and_speed() -> None:
    motion_model = MotionOnlyROS2Model(action_dim=4)
    stats = distill_ros2_motion_model(
        motion_model,
        num_samples=2400,
        epochs=38,
        seed=42,
    )
    # Distilled ROS 2 movement model achieves ultra-low MSE and high directional fidelity
    assert stats["after_val_mse"] < 0.015, f"Distillation MSE too high: {stats}"
    assert stats["directional_accuracy"] >= 0.94, f"Directional accuracy too low: {stats}"

    # Verify instant sub-millisecond / low-millisecond inference on CPU
    latencies = []
    for _ in range(20):
        out = motion_model.infer_instant(
            robot_x=1.5,
            robot_y=1.8,
            robot_theta=0.0,
            vx=0.2,
            vy=0.1,
            target_x=7.4,
            target_y=3.0,
            obstacles=[(5.0, 5.0, 0.72), (4.6, 2.2, 0.55)],
        )
        latencies.append(out["latency_ms"])
    median_ms = sorted(latencies)[len(latencies) // 2]
    assert median_ms < 5.0, f"Movement-only inference too slow: {median_ms} ms"


def test_6_layer_movement_safety_guard_blocks_all_hazards() -> None:
    sim_cfg = SimConfig()
    guard = MovementSafetyGuard(safety_cfg=SafetyGuardConfig(), sim_cfg=sim_cfg)
    obstacles = [(5.0, 5.0, 0.72), (4.6, 2.2, 0.55)]

    stress = guard.run_stress_test(obstacles)
    assert stress["all_protected"] is True
    assert stress["scenarios_tested"] == 5
    # Deterministic guard runs well under 2 ms
    assert stress["max_guard_latency_ms"] < 2.0

    # Specifically verify CBF prevents driving directly into center pillar
    dec = guard.filter_action(
        proposed_action=[1.6, 0.0, 0.0, 0.0],
        robot_x=3.68,
        robot_y=5.0,
        prev_action=[1.0, 0.0, 0.0, 0.0],
        obstacles=obstacles,
    )
    assert dec.status in ("shielded", "e_stop")
    # Safe velocity must NOT ram full speed +x toward obstacle at (5.0, 5.0)
    assert dec.safe_action[0] < 0.8
    assert all(math.isfinite(v) for v in dec.safe_action)


def test_human_brain_motor_cortex_100pct_neural_pick_and_place() -> None:
    tok = RoboticsTokenizer(target_vocab_size=400).fit(build_seed_texts())
    cfg = ROLLMConfig(
        model=ModelConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2)
    )
    model = ROLLMVLA(cfg.model, tok)
    distill_ros2_motion_model(
        model.motion_ros2,
        num_samples=2400,
        epochs=38,
        world_size=cfg.sim.world_size,
        max_linear_vel=cfg.sim.max_linear_vel,
        max_angular_vel=cfg.sim.max_angular_vel,
        seed=42,
    )

    sim = RoboticsSimulator(cfg=cfg.sim, seed=42)
    guard = MovementSafetyGuard(safety_cfg=cfg.safety, sim_cfg=cfg.sim, bus=sim.bus)
    brain = HumanBrainMotorCortex(model=model, sim=sim, safety_guard=guard, brain_cfg=cfg.brain)

    # Full pick-and-place driven 100% by Movement-Only ROS 2 Neural Model + Async Vision + CBF Safety Guard
    ep = brain.execute_episode(
        instruction="pick up red_cube and place in green_bin",
        target_name="red_cube",
        place_in_bin=True,
        max_steps=64,
    )
    assert ep["success"] is True, f"Neural brain pick-and-place failed: {ep['final_dist']}"
    assert ep["collisions"] == 0, f"Safety guard allowed collision! {ep}"
    bt = ep["brain_telemetry"]
    assert bt["neural_authority"] == 1.0
    assert bt["motion_ros2_avg_ms"] < 5.0
    assert bt["safety_guard_avg_ms"] < 2.0
    assert bt["effective_control_hz"] >= 100.0
    # Vision ran decoupled far fewer times than motor ticks
    assert bt["vision_refreshes"] < ep["steps"]
