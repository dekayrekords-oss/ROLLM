"""End-to-end tests for ROLLMChatbotEngine and FastAPI web server endpoints."""

from pathlib import Path
from fastapi.testclient import TestClient

from rollm.chatbot.engine import ROLLMChatbotEngine
from rollm.chatbot.server import create_app
from rollm.config import ModelConfig, ROLLMConfig, TrainingConfig


def test_chatbot_engine_and_api_end_to_end(tmp_path: Path) -> None:
    cfg = ROLLMConfig(
        model=ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=450),
        training=TrainingConfig(pretrain_steps=14, continual_steps=8, batch_size=8),
        state_dir=str(tmp_path / "state"),
        device="cpu",
    )
    engine = ROLLMChatbotEngine(cfg=cfg)
    engine.initialize()
    app = create_app(engine=engine)
    client = TestClient(app)

    # 1. Index page & status endpoint
    r_idx = client.get("/")
    assert r_idx.status_code == 200 and "ROLLM" in r_idx.text

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    assert r_status.json()["model_summary"]["total_params"] > 0

    # 2. Robotics Q&A about NVIDIA GR00T
    r_qa = client.post("/api/chat", json={"message": "How does NVIDIA Isaac GR00T work?", "auto_improve": False})
    assert r_qa.status_code == 200
    d_qa = r_qa.json()
    assert d_qa["intent"] == "chat_qa"
    assert "System 2" in d_qa["reply"] and "System 1" in d_qa["reply"]

    # 3. Robot pick-and-place command
    r_cmd = client.post(
        "/api/chat",
        json={"message": "pick up the red cube and place it in the green bin", "auto_improve": False},
    )
    assert r_cmd.status_code == 200
    d_cmd = r_cmd.json()
    assert d_cmd["intent"] == "robot_command"
    assert d_cmd["tool_data"]["episode"]["success"] is True

    # 4. Vision inspection
    r_vis = client.post("/api/chat", json={"message": "inspect the camera frame", "auto_improve": False})
    assert r_vis.status_code == 200
    assert r_vis.json()["intent"] == "vision_inspect"

    # 5. ROS 2 / NITROS telemetry
    r_ros = client.post("/api/chat", json={"message": "show active ROS 2 and NITROS topics", "auto_improve": False})
    assert r_ros.status_code == 200
    assert r_ros.json()["intent"] == "ros_inspect"
    assert len(r_ros.json()["tool_data"]["topics"]) >= 4

    # 6. User teach + feedback + continual weight improvement API
    r_teach = client.post(
        "/api/chat",
        json={"message": "teach: What is cuMotion? => cuMotion is NVIDIA CUDA-accelerated parallel motion planning.", "auto_improve": False},
    )
    assert r_teach.status_code == 200

    r_fb = client.post(
        "/api/feedback",
        json={"experience_id": d_qa["experience_id"], "rating": 1, "trigger_improve": False},
    )
    assert r_fb.status_code == 200 and r_fb.json()["ok"] is True

    r_imp = client.post("/api/weights/improve", json={"trigger": "api_test", "steps": 8})
    assert r_imp.status_code == 200
    assert r_imp.json()["version"] >= 2

    # 7. Self-heal diagnose endpoint
    r_diag = client.post("/api/self-heal/diagnose")
    assert r_diag.status_code == 200 and r_diag.json()["healthy"] is True

    # 8. 6-Layer Movement Safety Guard stress-test endpoint
    r_safe = client.post("/api/safety/stress-test")
    assert r_safe.status_code == 200
    assert r_safe.json()["all_protected"] is True
    assert r_safe.json()["max_guard_latency_ms"] < 2.0
