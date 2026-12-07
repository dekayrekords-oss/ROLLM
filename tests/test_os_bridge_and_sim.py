"""Tests for NITROS topic bus, Perceptor vision pipeline, RoboticsSimulator, and Eureka evolver."""

from pathlib import Path
import shutil

from rollm.learning import ExperienceReplayBuffer
from rollm.os_bridge import NITROSTopicBus, QoSProfile, RoboticsSimulator
from rollm.self_heal import EurekaSkillEvolver


def test_nitros_bus_pubsub_and_transient_local() -> None:
    bus = NITROSTopicBus()
    bus.declare_topic("/robot/state", "ProprioState", QoSProfile("RELIABLE", "TRANSIENT_LOCAL", 8))
    bus.publish("/robot/state", [1.0, 2.0])

    received = []
    bus.subscribe("/robot/state", lambda m: received.append(m.payload))
    assert len(received) == 1 and received[0] == [1.0, 2.0]

    bus.publish("/robot/state", [3.0, 4.0])
    assert len(received) == 2
    stats = bus.topic_stats()
    assert stats[0]["count"] == 2 and stats[0]["zero_copy"] is True


def test_simulator_vision_and_pick_and_place() -> None:
    sim = RoboticsSimulator(seed=42)
    rgb = sim.render_camera_rgb()
    assert rgb.shape == (32, 32, 3)

    perception = sim.perceptor.analyze(rgb)
    labels = {o.label for o in perception.objects}
    assert {"red_cube", "blue_cube", "green_bin", "robot_amr"}.issubset(labels)
    assert len(perception.occupancy_grid) == 8

    ep = sim.run_controller_episode(target_name="red_cube", place_in_bin=True, max_steps=48)
    assert ep["success"] is True
    assert ep["collisions"] == 0
    assert "red_cube" in sim.delivered_objects


def test_eureka_evolver_preserves_safety(tmp_path: Path) -> None:
    repo_src = Path(__file__).resolve().parents[1]
    repo = tmp_path / "repo"
    shutil.copytree(
        repo_src / "rollm",
        repo / "rollm",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    replay = ExperienceReplayBuffer(tmp_path / "replay.db")
    evolver = EurekaSkillEvolver(repo_root=repo, replay=replay, seed=9)
    res = evolver.evolve(generations=2, candidates_per_gen=3, apply_if_improved=True)
    assert len(res["history"]) == 3
    assert res["best_fitness"] >= res["baseline_fitness"]
    assert res["best_collisions"] == 0
