"""End-to-end tests for the Toto robot integration (V14 Imperial neck, VL53L5CX 8x8 ToF, SPRacingF3 IMU, SHADOW mode, :8448 bridge, Qwen4 profiles)."""

from pathlib import Path
from fastapi.testclient import TestClient

from rollm.chatbot.engine import ROLLMChatbotEngine
from rollm.config import ModelConfig, ROLLMConfig, TrainingConfig
from rollm.toto import (
    FallbackReason,
    NeuralMode,
    TotoHardwareConfig,
    TotoMotionModel,
    TotoOrinRuntime,
    TotoSafetyGuard,
    TotoShadowArbiter,
    V14_PARK_POSE_DEG,
    create_toto_app,
    distill_toto_motion_model,
    recommend_system2_profile,
)


def _open_tof() -> list[list[float]]:
    return [[2.6] * 8 for _ in range(7)] + [[0.30] * 8]


def test_qwen4_and_qwen35_edge_hardware_recommendations() -> None:
    agx = recommend_system2_profile(ram_gb=64)
    assert agx["model_id"] == "Qwen/Qwen4-35B-A3B"

    nx = recommend_system2_profile(ram_gb=16)
    assert nx["model_id"] == "Qwen/Qwen3.5-9B"

    nano = recommend_system2_profile(ram_gb=8)
    assert nano["model_id"] == "Qwen/Qwen3.5-4B"

    iphone = recommend_system2_profile(ram_gb=8, is_mobile=True)
    assert iphone["model_id"] == "Qwen/Qwen3.5-0.8B"


def test_toto_motion_model_distillation_and_torchscript_export(tmp_path: Path) -> None:
    hw = TotoHardwareConfig()
    model = TotoMotionModel()
    stats = distill_toto_motion_model(model, num_samples=1600, epochs=28, cfg=hw, seed=7)
    assert stats["after_val_mse"] < 0.03, f"Toto distillation MSE too high: {stats}"
    assert stats["after_val_mse"] < stats["before_val_mse"] * 0.15

    ts_path = model.export_torchscript(tmp_path / "toto_motion_orin.pt")
    assert ts_path.exists() and ts_path.stat().st_size > 10_000


def test_toto_10_layer_safety_guard_hardware_interlocks() -> None:
    hw = TotoHardwareConfig()
    guard = TotoSafetyGuard(cfg=hw)
    cur_v14 = [0.0, -15.0, 18.0, 0.0, -10.0, 0.0]

    # 1. Wheel tether lock zeros base while keeping V14 neck active
    d_tether = guard.filter_action(
        proposed_base=[0.5, 0.4],
        proposed_v14_delta_deg=[1.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        current_base=[0.0, 0.0],
        current_v14_deg=cur_v14,
        tof_8x8=_open_tof(),
        tethered=True,
    )
    assert d_tether.base_cmd == [0.0, 0.0]
    assert "wheel_tether_lock" in d_tether.interventions
    assert d_tether.v14_joint_cmd_deg[0] > 0.5  # V14 neck still moves!

    # 2. VL53L5CX bottom-row cliff / stairs triggers immediate E-STOP
    cliff_tof = _open_tof()
    cliff_tof[7] = [1.2] * 8
    d_cliff = guard.filter_action(
        proposed_base=[0.4, 0.0],
        proposed_v14_delta_deg=[0.0] * 6,
        current_base=[0.3, 0.0],
        current_v14_deg=cur_v14,
        tof_8x8=cliff_tof,
        tethered=False,
    )
    assert d_cliff.status == "e_stop" and d_cliff.cliff_detected is True
    assert d_cliff.base_cmd == [0.0, 0.0]

    # 3. VL53L5CX front obstacle CBF projects forward speed down and steers toward open side
    obs_tof = _open_tof()
    for r in range(1, 6):
        for col in range(0, 6):
            obs_tof[r][col] = 0.36
    d_cbf = guard.filter_action(
        proposed_base=[0.6, 0.0],
        proposed_v14_delta_deg=[0.0] * 6,
        current_base=[0.5, 0.0],
        current_v14_deg=cur_v14,
        tof_8x8=obs_tof,
        tethered=False,
    )
    assert d_cbf.base_cmd[0] < 0.5
    assert "tof_cbf_projection" in d_cbf.interventions

    # 4. STS3250 over-torque / undock triggers auto-park toward [0, 0, 25, 5, 0, 90]
    d_park = guard.filter_action(
        proposed_base=[0.0, 0.0],
        proposed_v14_delta_deg=[0.0] * 6,
        current_base=[0.0, 0.0],
        current_v14_deg=cur_v14,
        tof_8x8=_open_tof(),
        sts3250_max_load_pct=75.0,
    )
    assert d_park.auto_park_requested is True
    assert d_park.v14_joint_cmd_deg[5] > cur_v14[5]  # rolling toward 90° park pose

    # 5. SPRacingF3 IMU tip triggers E-STOP
    d_imu = guard.filter_action(
        proposed_base=[0.3, 0.0],
        proposed_v14_delta_deg=[0.0] * 6,
        current_base=[0.3, 0.0],
        current_v14_deg=cur_v14,
        tof_8x8=_open_tof(),
        imu_tilt_deg=24.0,
    )
    assert d_imu.status == "e_stop" and "imu_stability_e_stop" in d_imu.interventions
    assert d_imu.guard_latency_ms < 2.0


def test_toto_shadow_arbiter_and_orin_8448_bridge(tmp_path: Path) -> None:
    cfg = ROLLMConfig(
        model=ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=450),
        training=TrainingConfig(pretrain_steps=12, continual_steps=6, batch_size=8),
        state_dir=str(tmp_path / "state"),
        device="cpu",
    )
    engine = ROLLMChatbotEngine(cfg=cfg)
    engine.initialize()
    rt = TotoOrinRuntime(
        rollm_engine=engine,
        hw_cfg=TotoHardwareConfig(orin_ram_gb=64),
        initial_mode=NeuralMode.SHADOW,
        distill_on_init=True,
    )
    app = create_toto_app(runtime=rt)
    client = TestClient(app)

    # Status shows Qwen4-35B-A3B recommended for 64GB AGX Orin and SHADOW mode active
    st = client.get("/api/toto/rollm/status").json()
    assert st["neural_mode"] == "SHADOW"
    assert st["tethered"] is True
    assert st["system2_backend"]["active_model"] == "Qwen/Qwen4-35B-A3B"

    # Run 12 shadow telemetry ticks -> divergence logged
    for i in range(12):
        r_tel = client.post(
            "/api/meowmba/telemetry",
            json={
                "sequence": i + 1,
                "mounted": True,
                "imu": {"tilt_deg": 1.0, "yaw_rate": 0.0, "accel_g": 1.0},
                "vision": {"face_detected": True, "face_x": 0.2, "face_y": -0.1, "goal_dist_m": 1.5, "goal_bearing_rad": 0.1},
                "tof_8x8": _open_tof(),
            },
        )
        assert r_tel.status_code == 200
        assert r_tel.json()["arbiter"]["active_source"] == "legacy"

    # Promote to NEURAL mode and verify neural authority
    assert client.post("/api/toto/rollm/mode", json={"mode": "NEURAL"}).status_code == 200
    r_neural = client.post(
        "/api/meowmba/telemetry",
        json={"sequence": 20, "mounted": True, "tof_8x8": _open_tof()},
    )
    assert r_neural.json()["arbiter"]["active_source"] == "neural"

    # Test sticky DEADLINE fallback in arbiter
    for _ in range(3):
        rt.arbiter.step(
            tof_8x8=_open_tof(),
            imu_tilt_deg=0.0,
            imu_yaw_rate=0.0,
            imu_accel_g=1.0,
            goal_dist_m=1.0,
            goal_bearing_rad=0.0,
            cur_base=[0.0, 0.0],
            face_err_x=0.0,
            face_err_y=0.0,
            face_visible=False,
            cur_v14_deg=rt.cur_v14_deg,
            target_v14_deg=rt.target_v14_deg,
            simulated_latency_override_ms=45.0,
        )
    assert rt.arbiter.fallback == FallbackReason.DEADLINE

    # Speech, puppet_record, and tether-gated sleep-training endpoints
    r_sp = client.post("/api/meowmba/speech", json={"text": "How does NVIDIA Isaac GR00T work?"})
    assert r_sp.status_code == 200 and r_sp.json()["ok"] is True

    r_pup = client.post("/api/meowmba/intent", json={"intent": "puppet_record", "name": "wave_hello"})
    assert r_pup.status_code == 200 and r_pup.json()["samples"] == 1

    # Sleep training works while tethered & idle
    r_sleep_ok = client.post("/api/toto/rollm/sleep-train?steps=6")
    assert r_sleep_ok.status_code == 200 and r_sleep_ok.json()["ok"] is True

    # Untether -> sleep training MUST be blocked (HTTP 409)
    client.post("/api/meowmba/intent", json={"intent": "tether_mode", "tethered": False})
    r_sleep_blocked = client.post("/api/toto/rollm/sleep-train?steps=6")
    assert r_sleep_blocked.status_code == 409

    # Undock phone -> V14 moves to park pose [0, 0, 25, 5, 0, 90]
    r_undock = client.post("/api/meowmba/intent", json={"intent": "undock_phone"})
    assert r_undock.json()["v14_preset"] == "park"
    assert rt.target_v14_deg == V14_PARK_POSE_DEG
