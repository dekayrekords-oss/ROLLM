"""Toto Jetson Orin (:8448) FastAPI Bridge matching TotoRobotBridge.kt protocol."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rollm.chatbot.engine import ROLLMChatbotEngine
from rollm.toto.config import TotoHardwareConfig, V14_PARK_POSE_DEG, V14_PRESETS_DEG
from rollm.toto.shadow_arbiter import NeuralMode, TotoShadowArbiter
from rollm.toto.system2_backend import System2BackendClient
from rollm.toto.toto_motion_model import (
    TotoMotionModel,
    distill_toto_motion_model,
    extract_toto_motion_features,
)
from rollm.toto.toto_safety_guard import TotoSafetyGuard


class SpeechPayload(BaseModel):
    session_id: str = "default"
    sequence: int = 1
    text: str = Field(..., min_length=1, max_length=600)
    is_final: bool = True
    confidence: Optional[float] = None
    face_detected: bool = False
    source: str = "ios_sfspeech"


class TelemetryPayload(BaseModel):
    sequence: int = 1
    session_id: str = "default"
    mounted: bool = True
    imu: Dict[str, Any] = Field(default_factory=dict)
    screen_guard: Dict[str, Any] = Field(default_factory=dict)
    vision: Dict[str, Any] = Field(default_factory=dict)
    tof_8x8: Optional[List[List[float]]] = None
    sts3250_load_pct: float = 33.0
    sts3250_temp_c: float = 38.0


class ControlPayload(BaseModel):
    session_id: str = "default"
    behavior_id: str = "manual"
    sequence: int = 1
    stage: str = "start"  # start | renew | cancel
    action: str = "stop"  # forward | back | left | right | tilt_up | tilt_down | stop
    lease_ms: int = 500


class EmotionPayload(BaseModel):
    emotion: str = "happy"
    intensity: float = 0.85
    head_accent: bool = True
    play_sound: bool = True


class ModePayload(BaseModel):
    mode: str = Field(..., pattern="^(LEGACY|SHADOW|NEURAL)$")


class TotoOrinRuntime:
    """Stateful Toto Orin runtime coupling ROLLM's sub-ms TotoMotionModel + SafetyGuard to :8448."""

    def __init__(
        self,
        rollm_engine: Optional[ROLLMChatbotEngine] = None,
        hw_cfg: Optional[TotoHardwareConfig] = None,
        initial_mode: NeuralMode = NeuralMode.SHADOW,
        distill_on_init: bool = True,
    ) -> None:
        self.hw = hw_cfg or TotoHardwareConfig()
        self.rollm = rollm_engine or ROLLMChatbotEngine()
        if self.rollm.model is None:
            self.rollm.initialize()

        self.motion_model = TotoMotionModel()
        self.distill_stats: Dict[str, Any] = {}
        if distill_on_init:
            self.distill_stats = distill_toto_motion_model(
                self.motion_model,
                num_samples=1600,
                epochs=28,
                cfg=self.hw,
            )
        self.safety_guard = TotoSafetyGuard(cfg=self.hw, bus=self.rollm.bus)
        self.arbiter = TotoShadowArbiter(
            motion_model=self.motion_model,
            safety_guard=self.safety_guard,
            cfg=self.hw,
            initial_mode=initial_mode,
        )
        self.system2_client = System2BackendClient(orin_ram_gb=self.hw.orin_ram_gb)

        # Live hardware state mirrored to TotoRobotBridge.kt
        self.tethered: bool = True  # Safe default on boot!
        self.mounted: bool = True
        self.base_ready: bool = True
        self.tilt_ready: bool = True
        self.tracking_enabled: bool = True
        self.motion_phase: str = "idle"
        self.motion_blockers: List[str] = []
        self.lease_expires_at: float = 0.0
        self.cur_base: List[float] = [0.0, 0.0]
        self.cur_v14_deg: List[float] = list(V14_PRESETS_DEG["live_neutral"])
        self.target_v14_deg: List[float] = list(V14_PRESETS_DEG["live_neutral"])
        self.cur_v14_preset: str = "live_neutral"
        self.last_tof_8x8: List[List[float]] = [[2.5] * 8 for _ in range(7)] + [[0.30] * 8]
        self.last_emotion: str = "neutral"
        self.recorded_puppets: Dict[str, List[Dict[str, Any]]] = {}

    def handle_speech(self, payload: SpeechPayload) -> Dict[str, Any]:
        ctx = (
            f"tethered={self.tethered}, mounted={self.mounted}, "
            f"v14_preset={self.cur_v14_preset}, mode={self.arbiter.mode.value}, "
            f"motion_phase={self.motion_phase}"
        )
        ext_reply = self.system2_client.chat_completion(payload.text, robot_context=ctx)
        if ext_reply:
            self.rollm.replay.add_text_experience(
                prompt=payload.text,
                response=ext_reply[:480],
                intent="chat_qa",
                reward=1.2,
                source="toto_speech_s2",
            )
            return {
                "ok": True,
                "provider": self.system2_client.model_id,
                "reply": ext_reply,
                "sequence": payload.sequence,
            }

        out = self.rollm.chat(payload.text, auto_improve_if_ready=False)
        return {
            "ok": True,
            "provider": "rollm_builtin_system2",
            "reply": out["reply"],
            "intent": out["intent"],
            "experience_id": out["experience_id"],
            "sequence": payload.sequence,
        }

    def handle_intent(self, body: Dict[str, Any]) -> Dict[str, Any]:
        intent = str(body.get("intent", "")).strip().lower()
        if intent == "tether_mode":
            self.tethered = bool(body.get("tethered", True))
            if self.tethered:
                self.cur_base = [0.0, 0.0]
                self.motion_phase = "idle"
            return {"ok": True, "tethered": self.tethered, "reason": "Wheel tether updated"}

        if intent == "dock_phone":
            self.mounted = True
            self.cur_v14_preset = "live_neutral"
            self.target_v14_deg = list(V14_PRESETS_DEG["live_neutral"])
            return {"ok": True, "mounted": True, "v14_preset": self.cur_v14_preset}

        if intent == "undock_phone":
            self.mounted = False
            self.cur_v14_preset = "park"
            self.target_v14_deg = list(V14_PARK_POSE_DEG)
            return {"ok": True, "mounted": False, "v14_preset": "park"}

        if intent == "tracking_mode":
            self.tracking_enabled = bool(body.get("enabled", True))
            return {"ok": True, "tracking_enabled": self.tracking_enabled}

        if intent == "v14_preset":
            preset = str(body.get("preset", "live_neutral"))
            if preset in V14_PRESETS_DEG:
                self.cur_v14_preset = preset
                self.target_v14_deg = list(V14_PRESETS_DEG[preset])
                return {"ok": True, "v14_preset": preset, "target_v14_deg": self.target_v14_deg}
            return {"ok": False, "reason": f"Unknown V14 preset '{preset}'"}

        if intent == "v14_jog":
            if bool(body.get("reset", False)):
                self.target_v14_deg = list(V14_PRESETS_DEG["live_neutral"])
            else:
                self.target_v14_deg[4] += float(body.get("delta_pitch_deg", 0.0))
                self.target_v14_deg[5] += float(body.get("delta_roll_deg", 0.0))
                self.target_v14_deg[2] += float(body.get("delta_elbow_deg", 0.0))
            return {"ok": True, "target_v14_deg": [round(x, 2) for x in self.target_v14_deg]}

        if intent == "puppet_record":
            name = str(body.get("name", "mobile_gesture"))
            sample = {
                "timestamp": time.time(),
                "v14_deg": list(self.cur_v14_deg),
                "target_v14_deg": list(self.target_v14_deg),
            }
            self.recorded_puppets.setdefault(name, []).append(sample)
            # Log LeRobot puppet gesture directly into ROLLM replay buffer!
            self.rollm.replay.add_text_experience(
                prompt=f"v14 puppet gesture {name}",
                response=f"V14 joints {self.cur_v14_deg}",
                intent="robot_command",
                reward=2.0,
                source="toto_puppet_record",
            )
            return {"ok": True, "gesture": name, "samples": len(self.recorded_puppets[name])}

        if intent == "puppet_play":
            name = str(body.get("name", "mobile_gesture"))
            seq = self.recorded_puppets.get(name, [])
            if seq:
                self.target_v14_deg = list(seq[-1]["target_v14_deg"])
            return {"ok": True, "gesture": name, "played_samples": len(seq)}

        if intent == "stop":
            return self.handle_stop()

        return {"ok": True, "intent": intent, "reason": "Intent acknowledged by Toto ROLLM bridge"}

    def handle_telemetry(self, payload: TelemetryPayload) -> Dict[str, Any]:
        self.mounted = payload.mounted
        if payload.tof_8x8 and len(payload.tof_8x8) == 8:
            self.last_tof_8x8 = payload.tof_8x8

        imu_tilt = float(payload.imu.get("tilt_deg", 0.0))
        imu_yr = float(payload.imu.get("yaw_rate", 0.0))
        imu_g = float(payload.imu.get("accel_g", 1.0))
        brake = bool(payload.screen_guard.get("brake_active", False))
        face_vis = bool(payload.vision.get("face_detected", False)) and self.tracking_enabled
        face_x = float(payload.vision.get("face_x", 0.0))
        face_y = float(payload.vision.get("face_y", 0.0))
        goal_dist = float(payload.vision.get("goal_dist_m", 0.0))
        goal_bearing = float(payload.vision.get("goal_bearing_rad", 0.0))

        lease_active = (time.time() <= self.lease_expires_at) or (goal_dist == 0.0)
        tick = self.arbiter.step(
            tof_8x8=self.last_tof_8x8,
            imu_tilt_deg=imu_tilt,
            imu_yaw_rate=imu_yr,
            imu_accel_g=imu_g,
            goal_dist_m=goal_dist,
            goal_bearing_rad=goal_bearing,
            cur_base=self.cur_base,
            face_err_x=face_x,
            face_err_y=face_y,
            face_visible=face_vis,
            cur_v14_deg=self.cur_v14_deg,
            target_v14_deg=self.target_v14_deg,
            sts3250_max_load_pct=payload.sts3250_load_pct,
            sts3250_max_temp_c=payload.sts3250_temp_c,
            tethered=self.tethered,
            base_ready=self.base_ready,
            lease_active=lease_active,
            screen_guard_brake=brake,
            motion_blockers=self.motion_blockers,
            mounted=self.mounted,
        )
        saf = tick["safety"]
        self.cur_base = list(saf["base_cmd"])
        self.cur_v14_deg = list(saf["v14_joint_cmd_deg"])

        return {
            "ok": True,
            "sequence": payload.sequence,
            "screen_guard": {"brake_active": brake or saf["status"] == "e_stop"},
            "arbiter": tick,
        }

    def handle_control(self, payload: ControlPayload) -> Dict[str, Any]:
        if payload.stage == "cancel" or payload.action == "stop":
            self.cur_base = [0.0, 0.0]
            self.motion_phase = "idle"
            self.lease_expires_at = 0.0
            return {
                "ok": True,
                "session_id": payload.session_id,
                "behavior_id": payload.behavior_id,
                "sequence": payload.sequence,
                "action": payload.action,
                "reason": "Motion canceled",
            }

        # Kinect tilt works even when wheels are tethered (matching TotoTetherControl.kt!)
        if payload.action.startswith("tilt_"):
            return {
                "ok": True,
                "session_id": payload.session_id,
                "behavior_id": payload.behavior_id,
                "sequence": payload.sequence,
                "action": payload.action,
                "reason": f"Kinect tilt executed: {payload.action}",
            }

        # Map manual hold command to proposed base velocity and filter through TotoSafetyGuard
        action_map = {
            "forward": [0.45, 0.0],
            "back": [-0.35, 0.0],
            "left": [0.0, 0.75],
            "right": [0.0, -0.75],
        }
        proposed = action_map.get(payload.action, [0.0, 0.0])
        self.lease_expires_at = time.time() + max(payload.lease_ms, 100) / 1000.0
        saf = self.safety_guard.filter_action(
            proposed_base=proposed,
            proposed_v14_delta_deg=[0.0] * 6,
            current_base=self.cur_base,
            current_v14_deg=self.cur_v14_deg,
            tof_8x8=self.last_tof_8x8,
            tethered=self.tethered,
            base_ready=self.base_ready,
            lease_active=True,
            mounted=self.mounted,
        )
        self.cur_base = list(saf.base_cmd)
        self.motion_phase = "active" if any(abs(v) > 1e-3 for v in self.cur_base) else "idle"
        return {
            "ok": not self.tethered and saf.status != "e_stop",
            "session_id": payload.session_id,
            "behavior_id": payload.behavior_id,
            "sequence": payload.sequence,
            "action": payload.action,
            "safety": saf.to_dict(),
            "reason": saf.reason,
        }

    def handle_stop(self) -> Dict[str, Any]:
        self.cur_base = [0.0, 0.0]
        self.motion_phase = "idle"
        self.lease_expires_at = 0.0
        return {"ok": True, "motion_phase": "idle", "reason": "STOP accepted by Toto ROLLM controller"}

    def run_docked_sleep_training(self, steps: int = 12) -> Dict[str, Any]:
        """Safety-gated continual learning: ONLY allowed when wheels are tethered and robot is idle."""
        if not self.tethered or self.motion_phase != "idle":
            return {
                "ok": False,
                "blocked": True,
                "reason": (
                    f"Refused weight/code training while active: "
                    f"tethered={self.tethered}, motion_phase={self.motion_phase}. "
                    "Lock Wheel Tether and stop motion first."
                ),
            }
        ewc_res = self.rollm.trainer.improve_weights(trigger="toto_docked_sleep", steps=steps)
        return {
            "ok": True,
            "blocked": False,
            "weight_update": ewc_res,
            "divergence": self.arbiter.divergence_report().to_dict(),
        }

    def status(self) -> Dict[str, Any]:
        return {
            "tethered": self.tethered,
            "mounted": self.mounted,
            "base_ready": self.base_ready,
            "tilt_ready": self.tilt_ready,
            "motion_phase": self.motion_phase,
            "v14_preset": self.cur_v14_preset,
            "cur_v14_deg": [round(x, 2) for x in self.cur_v14_deg],
            "cur_base": [round(x, 3) for x in self.cur_base],
            "neural_mode": self.arbiter.mode.value,
            "fallback": self.arbiter.fallback.value,
            "divergence": self.arbiter.divergence_report().to_dict(),
            "safety_stats": self.safety_guard.stats(),
            "distill_stats": self.distill_stats,
            "system2_backend": self.system2_client.status(),
            "recorded_puppets": {k: len(v) for k, v in self.recorded_puppets.items()},
        }


def create_toto_app(runtime: Optional[TotoOrinRuntime] = None) -> FastAPI:
    app = FastAPI(title="Toto Jetson Orin Bridge + ROLLM", version="0.1.0")
    rt = runtime or TotoOrinRuntime()
    app.state.toto = rt

    @app.get("/api/toto/rollm/status")
    def toto_status() -> Dict[str, Any]:
        return rt.status()

    @app.post("/api/toto/rollm/mode")
    def set_mode(req: ModePayload) -> Dict[str, Any]:
        rt.arbiter.set_mode(NeuralMode(req.mode))
        return {"ok": True, "mode": rt.arbiter.mode.value, "fallback": rt.arbiter.fallback.value}

    @app.post("/api/toto/rollm/sleep-train")
    def sleep_train(steps: int = 12) -> Dict[str, Any]:
        res = rt.run_docked_sleep_training(steps=steps)
        if res.get("blocked"):
            raise HTTPException(status_code=409, detail=res["reason"])
        return res

    @app.post("/api/meowmba/speech")
    def meowmba_speech(req: SpeechPayload) -> Dict[str, Any]:
        return rt.handle_speech(req)

    @app.post("/api/meowmba/telemetry")
    def meowmba_telemetry(req: TelemetryPayload) -> Dict[str, Any]:
        return rt.handle_telemetry(req)

    @app.post("/api/meowmba/intent")
    def meowmba_intent(body: Dict[str, Any]) -> Dict[str, Any]:
        return rt.handle_intent(body)

    @app.post("/api/meowmba/control")
    def meowmba_control(req: ControlPayload) -> Dict[str, Any]:
        return rt.handle_control(req)

    @app.post("/api/meowmba/control/stop")
    def meowmba_stop() -> Dict[str, Any]:
        return rt.handle_stop()

    @app.post("/api/meowmba/emotion")
    def meowmba_emotion(req: EmotionPayload) -> Dict[str, Any]:
        rt.last_emotion = req.emotion
        return {"ok": True, "emotion": req.emotion, "intensity": req.intensity}

    return app
