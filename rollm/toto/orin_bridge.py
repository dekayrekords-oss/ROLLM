"""Toto Jetson Orin (:8448 / :8449 sidecar) FastAPI Bridge matching TotoRobotBridge.kt protocol."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rollm.chatbot.engine import ROLLMChatbotEngine
from rollm.toto.config import TotoHardwareConfig, V14_PARK_POSE_DEG, V14_PRESETS_DEG
from rollm.toto.hardware_drivers import TotoHardwareBus
from rollm.toto.rosbag_distiller import ShadowLogRecorder, distill_toto_from_real_data
from rollm.toto.shadow_arbiter import NeuralMode, TotoShadowArbiter
from rollm.toto.system2_backend import System2BackendClient
from rollm.toto.toto_motion_model import (
    TotoMotionModel,
    distill_toto_motion_model,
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


class RealDataDistillPayload(BaseModel):
    input_paths: List[str] = Field(default_factory=list)
    epochs: int = Field(default=20, ge=4, le=80)
    safety_anchor_samples: int = Field(default=600, ge=100, le=3000)
    export_torchscript: bool = True


class TotoOrinRuntime:
    """Stateful Toto Orin runtime coupling ROLLM's sub-ms TotoMotionModel, SafetyGuard, and Hardware Bus."""

    def __init__(
        self,
        rollm_engine: Optional[ROLLMChatbotEngine] = None,
        hw_cfg: Optional[TotoHardwareConfig] = None,
        initial_mode: NeuralMode = NeuralMode.SHADOW,
        distill_on_init: bool = True,
        sts_port: str = "/dev/ttyUSB0",
        enable_hardware: bool = False,
        upstream_url: Optional[str] = None,
        upstream_token: str = "",
        record_shadow_logs: bool = True,
    ) -> None:
        self.hw = hw_cfg or TotoHardwareConfig(orin_ram_gb=8)
        self.rollm = rollm_engine or ROLLMChatbotEngine()
        if self.rollm.model is None:
            self.rollm.initialize()

        self.recordings_dir = self.rollm.state_dir / "toto_recordings"
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.record_shadow_logs = record_shadow_logs
        self.shadow_recorder = ShadowLogRecorder(self.recordings_dir / "shadow_log.jsonl")
        self.puppets_file = self.recordings_dir / "puppets.json"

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
        self.hardware = TotoHardwareBus(
            bus=self.rollm.bus,
            cfg=self.hw,
            sts_port=sts_port,
            enable_hardware=enable_hardware,
            upstream_url=upstream_url,
            upstream_token=upstream_token,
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
        if self.hardware.proxy.enabled:
            self.hardware.proxy.forward_post("/api/meowmba/intent", body)

        if intent == "tether_mode":
            self.tethered = bool(body.get("tethered", True))
            if self.tethered:
                self.cur_base = [0.0, 0.0]
                self.motion_phase = "idle"
                self.hardware.apply_verified_command([0.0, 0.0], self.cur_v14_deg, is_e_stop=False)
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
            self.hardware.sts3250.park()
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
            self.puppets_file.write_text(
                json.dumps(self.recorded_puppets, indent=2), encoding="utf-8"
            )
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
        prev_v14 = list(self.cur_v14_deg)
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
        v14_delta = [self.cur_v14_deg[i] - prev_v14[i] for i in range(6)]

        # Dispatch verified output to ROS 2 + Feetech STS3250 (dry-run unless --enable-hardware)
        hw_out = self.hardware.apply_verified_command(
            base_cmd=self.cur_base,
            v14_angles_deg=self.cur_v14_deg,
            is_e_stop=(saf["status"] == "e_stop"),
        )

        # Log live frame to shadow_log.jsonl for real-data distillation
        if self.record_shadow_logs:
            self.shadow_recorder.record_frame(
                tof_8x8=self.last_tof_8x8,
                imu_tilt_deg=imu_tilt,
                imu_yaw_rate=imu_yr,
                goal_dist_m=goal_dist,
                goal_bearing_rad=goal_bearing,
                cur_base=self.cur_base,
                face_err_x=face_x,
                face_err_y=face_y,
                face_visible=face_vis,
                cur_v14_deg=prev_v14,
                target_v14_deg=self.target_v14_deg,
                executed_base=self.cur_base,
                executed_v14_delta_deg=v14_delta,
                tethered=self.tethered,
                mounted=self.mounted,
                source=f"toto_{tick['mode'].lower()}",
            )

        return {
            "ok": True,
            "sequence": payload.sequence,
            "screen_guard": {"brake_active": brake or saf["status"] == "e_stop"},
            "arbiter": tick,
            "hardware": hw_out,
        }

    def handle_control(self, payload: ControlPayload) -> Dict[str, Any]:
        if payload.stage == "cancel" or payload.action == "stop":
            self.cur_base = [0.0, 0.0]
            self.motion_phase = "idle"
            self.lease_expires_at = 0.0
            self.hardware.apply_verified_command([0.0, 0.0], self.cur_v14_deg, is_e_stop=False)
            return {
                "ok": True,
                "session_id": payload.session_id,
                "behavior_id": payload.behavior_id,
                "sequence": payload.sequence,
                "action": payload.action,
                "reason": "Motion canceled",
            }

        if payload.action.startswith("tilt_"):
            if self.hardware.proxy.enabled:
                self.hardware.proxy.forward_post("/api/meowmba/control", payload.model_dump())
            return {
                "ok": True,
                "session_id": payload.session_id,
                "behavior_id": payload.behavior_id,
                "sequence": payload.sequence,
                "action": payload.action,
                "reason": f"Kinect tilt executed: {payload.action}",
            }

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
        self.hardware.apply_verified_command(
            self.cur_base, self.cur_v14_deg, is_e_stop=(saf.status == "e_stop")
        )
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
        self.hardware.apply_verified_command([0.0, 0.0], self.cur_v14_deg, is_e_stop=True)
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

    def run_real_data_distillation(
        self,
        extra_paths: Optional[List[str]] = None,
        epochs: int = 20,
        safety_anchor_samples: int = 600,
        export_torchscript: bool = True,
    ) -> Dict[str, Any]:
        """Distill real rosbag2 (.db3), shadow_log.jsonl, and LeRobot puppets while tethered."""
        if not self.tethered or self.motion_phase != "idle":
            return {
                "ok": False,
                "blocked": True,
                "reason": "Refused real-data distillation while untethered or moving. Lock Wheel Tether first.",
            }
        paths: List[Path] = [self.recordings_dir]
        for p in extra_paths or []:
            paths.append(Path(p))
        ts_path = (
            self.rollm.state_dir / "toto_motion_orin_nano.pt"
            if export_torchscript
            else None
        )
        stats = distill_toto_from_real_data(
            model=self.motion_model,
            input_paths=paths,
            cfg=self.hw,
            safety_anchor_samples=safety_anchor_samples,
            epochs=epochs,
            export_torchscript_path=ts_path,
        )
        self.distill_stats = stats
        return {"ok": True, "blocked": False, "distill": stats}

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
            "hardware": self.hardware.status(),
            "shadow_log_frames": self.shadow_recorder.frames_recorded,
            "recorded_puppets": {k: len(v) for k, v in self.recorded_puppets.items()},
        }


def create_toto_app(runtime: Optional[TotoOrinRuntime] = None) -> FastAPI:
    app = FastAPI(title="Toto Jetson Orin Bridge + ROLLM", version="0.2.0")
    rt = runtime or TotoOrinRuntime()
    app.state.toto = rt

    @app.get("/api/toto/rollm/status")
    def toto_status() -> Dict[str, Any]:
        return rt.status()

    @app.get("/api/toto/hardware/status")
    def hardware_status() -> Dict[str, Any]:
        return {
            "hardware": rt.hardware.status(),
            "shadow_log_path": str(rt.shadow_recorder.log_path),
            "shadow_log_frames": rt.shadow_recorder.frames_recorded,
        }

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

    @app.post("/api/toto/distill/real-data")
    def distill_real(req: RealDataDistillPayload) -> Dict[str, Any]:
        res = rt.run_real_data_distillation(
            extra_paths=req.input_paths,
            epochs=req.epochs,
            safety_anchor_samples=req.safety_anchor_samples,
            export_torchscript=req.export_torchscript,
        )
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
