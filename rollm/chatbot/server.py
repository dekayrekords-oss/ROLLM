"""FastAPI Web Server for the ROLLM Robotics Chatbot & Live Telemetry Workbench."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from rollm.chatbot.engine import ROLLMChatbotEngine


STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    image_base64: Optional[str] = None
    auto_improve: bool = True


class FeedbackRequest(BaseModel):
    experience_id: int
    rating: int = Field(..., ge=-1, le=1)
    corrected_response: Optional[str] = None
    trigger_improve: bool = False


class ImproveRequest(BaseModel):
    trigger: str = "ui_manual"
    steps: Optional[int] = Field(default=None, ge=4, le=120)


class RollbackRequest(BaseModel):
    version: int = Field(..., ge=1)


class HealDemoRequest(BaseModel):
    fault_mode: str = "inverted_steering"


class WaypointRequest(BaseModel):
    x: float
    y: float


def _decode_base64_image(b64_data: str) -> np.ndarray:
    if "," in b64_data:
        b64_data = b64_data.split(",", 1)[1]
    raw = base64.b64decode(b64_data)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.asarray(img, dtype=np.float32) / 255.0


def create_app(engine: Optional[ROLLMChatbotEngine] = None) -> FastAPI:
    app = FastAPI(
        title="ROLLM — Self-Healing, Self-Improving Robotics LLM",
        version="0.1.0",
    )
    bot = engine or ROLLMChatbotEngine()
    bot.initialize()
    app.state.engine = bot

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/api/status")
    def status() -> Dict[str, Any]:
        return bot.get_system_status()

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> Dict[str, Any]:
        img_arr = None
        if req.image_base64:
            try:
                img_arr = _decode_base64_image(req.image_base64)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc
        return bot.chat(
            req.message, image_rgb=img_arr, auto_improve_if_ready=req.auto_improve
        )

    @app.post("/api/feedback")
    def feedback(req: FeedbackRequest) -> Dict[str, Any]:
        return bot.record_feedback(
            experience_id=req.experience_id,
            rating=req.rating,
            corrected_response=req.corrected_response,
            trigger_improve=req.trigger_improve,
        )

    @app.post("/api/weights/improve")
    def improve_weights(req: ImproveRequest) -> Dict[str, Any]:
        res = bot.trainer.improve_weights(trigger=req.trigger, steps=req.steps)
        bot._refresh_kb_embeddings()
        res["status"] = bot.get_system_status()
        return res

    @app.post("/api/weights/rollback")
    def rollback_weights(req: RollbackRequest) -> Dict[str, Any]:
        res = bot.trainer.rollback_to_version(req.version)
        if not res.get("ok"):
            raise HTTPException(status_code=404, detail=res.get("error", "Rollback failed"))
        bot._refresh_kb_embeddings()
        res["status"] = bot.get_system_status()
        return res

    @app.post("/api/self-heal/diagnose")
    def diagnose_code() -> Dict[str, Any]:
        return bot.healer.diagnose("rollm/skills/controllers.py")

    @app.post("/api/safety/stress-test")
    def safety_stress_test() -> Dict[str, Any]:
        obs = [(o.x, o.y, o.radius) for o in bot.sim.obstacles]
        res = bot.safety_guard.run_stress_test(obs)
        res["status"] = bot.get_system_status()
        return res

    @app.post("/api/self-heal/demo")
    def heal_demo(req: HealDemoRequest) -> Dict[str, Any]:
        res = bot.healer.run_live_self_heal_demo(fault_mode=req.fault_mode)
        res["status"] = bot.get_system_status()
        return res

    @app.post("/api/eureka/evolve")
    def eureka_evolve() -> Dict[str, Any]:
        res = bot.evolver.evolve(
            generations=bot.cfg.self_heal.eureka_generations,
            candidates_per_gen=bot.cfg.self_heal.eureka_candidates_per_gen,
            apply_if_improved=True,
        )
        res["status"] = bot.get_system_status()
        return res

    @app.post("/api/sim/reset")
    def sim_reset(randomize: bool = False) -> Dict[str, Any]:
        snap = bot.sim.reset(randomize=randomize)
        return {"snapshot": snap, "topics": bot.bus.topic_stats()}

    @app.post("/api/sim/navigate")
    def sim_navigate(req: WaypointRequest) -> Dict[str, Any]:
        msg = f"navigate to waypoint ({req.x:.2f}, {req.y:.2f})"
        return bot.chat(msg, auto_improve_if_ready=False)

    return app
