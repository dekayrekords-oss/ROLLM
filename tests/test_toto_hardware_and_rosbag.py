"""Tests for Toto Jetson Orin Nano 8GB hardware drivers (ROS 2 + STS3250) and rosbag2 / LeRobot distillation."""

import json
from pathlib import Path
import sqlite3
from fastapi.testclient import TestClient

from rollm.chatbot.engine import ROLLMChatbotEngine
from rollm.config import ModelConfig, ROLLMConfig, TrainingConfig
from rollm.os_bridge.nitros_bus import NITROSTopicBus
from rollm.toto import (
    NeuralMode,
    STS3250SerialDriver,
    TotoHardwareBus,
    TotoHardwareConfig,
    TotoMotionModel,
    TotoOrinRuntime,
    V14_PARK_POSE_DEG,
    build_sts3250_sync_write_packet,
    create_toto_app,
    deg_to_sts_ticks,
    distill_toto_from_real_data,
    load_lerobot_puppets,
    load_rosbag2_sqlite,
    sts3250_checksum,
    sts_ticks_to_deg,
)


def _create_mock_rosbag2_db3(db3_path: Path, n_frames: int = 24) -> None:
    """Create a valid ROS 2 rosbag2 SQLite `.db3` file with ToF, IMU, odom, V14, and /cmd_vel topics."""
    conn = sqlite3.connect(str(db3_path))
    conn.executescript(
        """
        CREATE TABLE topics (id INTEGER PRIMARY KEY, name TEXT, type TEXT, serialization_format TEXT);
        CREATE TABLE messages (id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, data BLOB);
        """
    )
    topics = [
        (1, "/toto/tof_8x8", "std_msgs/msg/Float32MultiArray", "json"),
        (2, "/imu/data", "sensor_msgs/msg/Imu", "json"),
        (3, "/odom", "nav_msgs/msg/Odometry", "json"),
        (4, "/v14/joint_states", "sensor_msgs/msg/JointState", "json"),
        (5, "/v14/joint_commands", "sensor_msgs/msg/JointState", "json"),
        (6, "/cmd_vel", "geometry_msgs/msg/Twist", "json"),
    ]
    conn.executemany("INSERT INTO topics VALUES (?, ?, ?, ?)", topics)

    ts = 1_700_000_000_000_000_000
    open_tof = [[2.4] * 8 for _ in range(7)] + [[0.30] * 8]
    for i in range(n_frames):
        t_cur = ts + i * 50_000_000  # 20 Hz
        conn.execute(
            "INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)",
            (1, t_cur, json.dumps({"tof_8x8": open_tof}).encode()),
        )
        conn.execute(
            "INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)",
            (2, t_cur + 1_000_000, json.dumps({"tilt_deg": 0.8, "yaw_rate": 0.1}).encode()),
        )
        conn.execute(
            "INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)",
            (3, t_cur + 2_000_000, json.dumps({"vx": 0.35, "wz": 0.05, "goal_dist_m": 2.0, "goal_bearing_rad": 0.1}).encode()),
        )
        conn.execute(
            "INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)",
            (4, t_cur + 3_000_000, json.dumps({"position_deg": [0.0, -15.0, 18.0, 0.0, -10.0, 0.0]}).encode()),
        )
        conn.execute(
            "INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)",
            (5, t_cur + 4_000_000, json.dumps({"position_deg": [1.2, -15.0, 18.0, 0.0, -10.5, 0.0]}).encode()),
        )
        conn.execute(
            "INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)",
            (6, t_cur + 5_000_000, json.dumps({"linear_x": 0.42, "angular_z": 0.11}).encode()),
        )
    conn.commit()
    conn.close()


def test_sts3250_binary_packet_checksum_and_v14_clamping() -> None:
    # Angle <-> tick roundtrip
    ticks = deg_to_sts_ticks(90.0)
    assert abs(sts_ticks_to_deg(ticks) - 90.0) < 0.2

    # Valid Feetech SYNC_WRITE header, broadcast ID, instruction, and checksum
    pkt = build_sts3250_sync_write_packet([1, 2, 3, 4, 5, 6], V14_PARK_POSE_DEG, speed_dps=30.0)
    assert pkt[0] == 0xFF and pkt[1] == 0xFF
    assert pkt[2] == 0xFE and pkt[4] == 0x83
    assert pkt[-1] == sts3250_checksum(list(pkt[2:-1]))

    # Driver enforces V14 safe envelope even on extreme inputs
    drv = STS3250SerialDriver(dry_run=True)
    res = drv.write_v14_angles([999.0, -999.0, 200.0, -200.0, 50.0, 200.0])
    assert res["dry_run"] is True
    assert res["angles_deg"][0] == 90.0
    assert res["angles_deg"][4] == 5.0   # V14 max tilt +5°
    assert res["angles_deg"][5] == 100.0

    park_res = drv.park()
    assert park_res["angles_deg"] == V14_PARK_POSE_DEG


def test_toto_hardware_bus_ros2_nitros_publish() -> None:
    bus = NITROSTopicBus()
    hw_bus = TotoHardwareBus(bus=bus, enable_hardware=False)
    out = hw_bus.apply_verified_command([0.3, -0.2], [0.0, -15.0, 18.0, 0.0, -10.0, 0.0])
    assert out["ros2_published"] is True
    assert bus.latest("/cmd_vel").payload == {"linear_x": 0.3, "angular_z": -0.2}  # type: ignore[union-attr]
    assert len(bus.latest("/v14/joint_commands").payload["position_deg"]) == 6      # type: ignore[union-attr]


def test_rosbag2_sqlite_lerobot_puppet_and_real_data_distillation(tmp_path: Path) -> None:
    bag_path = tmp_path / "toto_run_0.db3"
    _create_mock_rosbag2_db3(bag_path, n_frames=24)
    bag_samples = load_rosbag2_sqlite(bag_path)
    assert len(bag_samples) == 24
    assert len(bag_samples[0][0]) == 30 and len(bag_samples[0][1]) == 8

    # Create mock LeRobot puppet_record JSON
    puppet_path = tmp_path / "puppets.json"
    puppet_path.write_text(
        json.dumps(
            {
                "greet_wave": [
                    {"v14_deg": [0.0, -15.0, 18.0, 0.0, -10.0, 0.0], "target_v14_deg": [15.0, -20.0, 12.0, 5.0, -18.0, 10.0]},
                    {"v14_deg": [5.0, -17.0, 16.0, 2.0, -13.0, 4.0], "target_v14_deg": [15.0, -20.0, 12.0, 5.0, -18.0, 10.0]},
                ]
            }
        ),
        encoding="utf-8",
    )
    pup_samples = load_lerobot_puppets(puppet_path, augment_factor=3)
    assert len(pup_samples) == 8  # 2 base + 6 GR00T-Mimic augmented

    # Distill TotoMotionModel from real rosbag2 + puppets + safety anchors + export TorchScript
    model = TotoMotionModel()
    ts_out = tmp_path / "toto_motion_orin_nano.pt"
    stats = distill_toto_from_real_data(
        model=model,
        input_paths=[tmp_path],
        cfg=TotoHardwareConfig(orin_ram_gb=8),
        safety_anchor_samples=600,
        epochs=20,
        export_torchscript_path=ts_out,
    )
    assert stats["real_samples_ingested"] == 32
    assert stats["real_sources"]["rosbag2_db3"] == 24
    assert stats["real_sources"]["lerobot_puppet"] == 8
    assert stats["after_val_mse"] < stats["before_val_mse"] * 0.25
    assert ts_out.exists() and ts_out.stat().st_size > 10_000


def test_toto_bridge_hardware_status_shadow_log_and_distill_api(tmp_path: Path) -> None:
    cfg = ROLLMConfig(
        model=ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=450),
        training=TrainingConfig(pretrain_steps=10, continual_steps=6, batch_size=8),
        state_dir=str(tmp_path / "state"),
        device="cpu",
    )
    engine = ROLLMChatbotEngine(cfg=cfg)
    engine.initialize()
    rt = TotoOrinRuntime(
        rollm_engine=engine,
        hw_cfg=TotoHardwareConfig(orin_ram_gb=8),
        initial_mode=NeuralMode.SHADOW,
        distill_on_init=False,
        enable_hardware=False,
    )
    app = create_toto_app(runtime=rt)
    client = TestClient(app)

    # Verify Orin Nano 8GB auto-selects Qwen3.5-4B (never OOM Qwen4-35B)
    st = client.get("/api/toto/rollm/status").json()
    assert st["system2_backend"]["active_model"] == "Qwen/Qwen3.5-4B"

    # Send 5 live telemetry ticks + 1 puppet_record -> auto-recorded to shadow_log.jsonl & puppets.json
    open_tof = [[2.5] * 8 for _ in range(7)] + [[0.30] * 8]
    for i in range(5):
        r = client.post(
            "/api/meowmba/telemetry",
            json={"sequence": i + 1, "mounted": True, "tof_8x8": open_tof},
        )
        assert r.status_code == 200
        assert r.json()["hardware"]["ros2_published"] is True

    client.post("/api/meowmba/intent", json={"intent": "puppet_record", "name": "nod_yes"})

    hw_st = client.get("/api/toto/hardware/status").json()
    assert hw_st["shadow_log_frames"] == 5
    assert hw_st["hardware"]["sts3250"]["packets_sent"] >= 5

    # Distill real-data endpoint works while tethered
    r_dist = client.post(
        "/api/toto/distill/real-data",
        json={"epochs": 8, "safety_anchor_samples": 200, "export_torchscript": True},
    )
    assert r_dist.status_code == 200
    d = r_dist.json()["distill"]
    assert d["real_sources"]["shadow_jsonl"] == 5
    assert d["real_sources"]["lerobot_puppet"] >= 4
    assert Path(d["torchscript_path"]).exists()

    # Untether -> distill endpoint MUST block with HTTP 409
    client.post("/api/meowmba/intent", json={"intent": "tether_mode", "tethered": False})
    r_blk = client.post("/api/toto/distill/real-data", json={"epochs": 6, "safety_anchor_samples": 150})
    assert r_blk.status_code == 409
