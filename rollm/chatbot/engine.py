"""Robotics Chatbot Orchestrator connecting Dual-System VLA, Vision, OS Bus, Self-Heal, and Continual Learning."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from rollm.config import ROLLMConfig
from rollm.learning.continual_trainer import ContinualWeightImprover
from rollm.learning.corpus import ROBOTICS_KNOWLEDGE_BASE
from rollm.learning.replay_buffer import ExperienceReplayBuffer
from rollm.model.rollm_vla import ROLLMVLA
from rollm.os_bridge.brain_controller import HumanBrainMotorCortex
from rollm.os_bridge.nitros_bus import NITROSTopicBus, ROS2RclpyBridge
from rollm.os_bridge.safety_guard import MovementSafetyGuard
from rollm.os_bridge.simulator import RoboticsSimulator
from rollm.self_heal.code_healer import CodeHealer
from rollm.self_heal.eureka_evolver import EurekaSkillEvolver


class ROLLMChatbotEngine:
    """End-to-end conversational robotics agent backed by real PyTorch Dual-System weights."""

    def __init__(
        self,
        repo_root: Optional[Path] = None,
        cfg: Optional[ROLLMConfig] = None,
    ) -> None:
        self.repo_root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
        self.cfg = cfg or ROLLMConfig()
        self.state_dir = (
            Path(self.cfg.state_dir)
            if Path(self.cfg.state_dir).is_absolute()
            else self.repo_root / self.cfg.state_dir
        )
        self.state_dir.mkdir(parents=True, exist_ok=True)

        self.bus = NITROSTopicBus()
        self.ros_bridge = ROS2RclpyBridge(self.bus)
        self.sim = RoboticsSimulator(cfg=self.cfg.sim, bus=self.bus, seed=self.cfg.seed)
        self.safety_guard = MovementSafetyGuard(
            safety_cfg=self.cfg.safety, sim_cfg=self.cfg.sim, bus=self.bus
        )
        self.replay = ExperienceReplayBuffer(self.state_dir / "replay.db")
        self.trainer = ContinualWeightImprover(
            cfg=self.cfg, replay=self.replay, state_dir=self.state_dir
        )
        self.healer = CodeHealer(
            repo_root=self.repo_root,
            replay=self.replay,
            state_dir=self.state_dir,
            timeout_sec=self.cfg.self_heal.sandbox_timeout_sec,
        )
        self.evolver = EurekaSkillEvolver(
            repo_root=self.repo_root, replay=self.replay, seed=self.cfg.seed
        )
        self.model: Optional[ROLLMVLA] = None
        self.brain: Optional[HumanBrainMotorCortex] = None
        self._kb_embeddings: Optional[torch.Tensor] = None
        self._kb_fingerprint: str = ""
        self.last_world_model_surprise: float = 0.0

    def initialize(self, pretrain_steps: Optional[int] = None) -> Dict[str, Any]:
        """Load existing promoted checkpoint or bootstrap-pretrain v0001."""
        if pretrain_steps is not None:
            self.cfg.training.pretrain_steps = pretrain_steps
        self.model, info = self.trainer.load_or_bootstrap(self.sim)
        self.brain = HumanBrainMotorCortex(
            model=self.model,
            sim=self.sim,
            safety_guard=self.safety_guard,
            brain_cfg=self.cfg.brain,
        )
        self._refresh_kb_embeddings()
        return {
            "status": "ready",
            "device": str(self.model.device),
            "model_summary": self.model.parameter_summary(),
            "bootstrap_info": info,
        }

    def _ensure_ready(self) -> ROLLMVLA:
        if self.model is None:
            self.initialize()
        assert self.model is not None
        return self.model

    @torch.no_grad()
    def _encode_semantic(self, text: str) -> torch.Tensor:
        model = self._ensure_ready()
        model.eval()
        ids = model.tokenizer.encode(text, add_bos=True, max_length=96)
        inp = torch.tensor([ids], dtype=torch.long, device=model.device)
        out = model.forward_multimodal(inp)
        return out["pooled_semantic"][0].cpu()

    def _refresh_kb_embeddings(self) -> None:
        model = self._ensure_ready()
        fp = model.weight_fingerprint()
        if self._kb_embeddings is not None and self._kb_fingerprint == fp:
            return
        vecs = [
            self._encode_semantic(f"{item['question']} {item['topic']} {item['answer'][:120]}")
            for item in ROBOTICS_KNOWLEDGE_BASE
        ]
        self._kb_embeddings = torch.stack(vecs, dim=0)
        self._kb_fingerprint = fp

    def _lexical_overlap(self, a: str, b: str) -> float:
        stop = {"the", "a", "an", "is", "are", "how", "what", "does", "do", "for", "to", "in", "of", "and", "with", "your", "you"}
        ta = {w for w in re.findall(r"[a-z0-9_]+", a.lower()) if w not in stop and len(w) > 1}
        tb = {w for w in re.findall(r"[a-z0-9_]+", b.lower()) if w not in stop and len(w) > 1}
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / max(len(ta), 1)

    def _route_intent(
        self, message: str, neural_intent: str, neural_conf: float
    ) -> str:
        low = message.strip().lower()
        # Explicit slash commands or clear imperative triggers override when unmistakable
        if low.startswith(("/heal", "heal ", "fix your code", "fix the bug", "self-heal", "self heal", "inject a demo bug", "diagnose code")):
            return "code_heal"
        if low.startswith(("/evolve", "evolve ")) or "eureka" in low and any(k in low for k in ("evolve", "optimize", "run", "search")):
            return "skill_evolve"
        if low.startswith(("/improve", "/train", "improve your weights", "improve weights", "update weights", "train weights")):
            return "weight_improve"
        if low.startswith(("/ros", "/nitros")) or (any(k in low for k in ("ros", "nitros", "topic")) and any(k in low for k in ("show", "list", "inspect", "active", "bus", "status"))):
            return "ros_inspect"
        if low.startswith(("/vision", "/see")) or any(k in low for k in ("what do you see", "what does the robot see", "inspect camera", "inspect the camera", "camera frame", "detect objects", "vision perception")):
            return "vision_inspect"
        if low.startswith(("/move", "/pick", "/reset", "/safety")) or any(
            k in low
            for k in (
                "pick up",
                "place in",
                "place it in",
                "move to",
                "navigate to",
                "drive to",
                "drive the robot",
                "go to waypoint",
                "reset simulator",
                "reset the robot",
                "test safety guard",
                "safety guard",
                "stress test safety",
                "ram into",
            )
        ):
            return "robot_command"
        if low.startswith(("teach:", "learn:", "remember:")):
            return "chat_qa"
        if any(low.startswith(p) for p in ("how ", "what ", "why ", "explain ", "compare ", "tell me ", "describe ")):
            return "chat_qa"
        if neural_conf >= 0.45:
            return neural_intent
        return "chat_qa"

    def _answer_qa(self, message: str, query_emb: torch.Tensor) -> Tuple[str, Dict[str, Any]]:
        """Answer robotics questions using learned episodic corrections + System 2 semantic retrieval."""
        low = message.strip().lower()
        # Direct teaching syntax: "teach: <question> => <answer>"
        if low.startswith(("teach:", "learn:", "remember:")):
            body = message.split(":", 1)[1].strip()
            if "=>" in body:
                q_part, a_part = [p.strip() for p in body.split("=>", 1)]
            else:
                q_part, a_part = body, body
            exp_id = self.replay.add_text_experience(
                prompt=q_part,
                response=a_part,
                intent="chat_qa",
                reward=2.5,
                source="user_teach",
            )
            return (
                f"Stored new robotics knowledge (#{exp_id}) in my prioritized replay buffer:\n"
                f"- **Prompt:** {q_part}\n"
                f"- **Learned Response:** {a_part}\n\n"
                f"Run **Improve Weights** (or continue interacting) to consolidate this into my LoRA weights via EWC-LoRA.",
                {"taught_experience_id": exp_id},
            )

        # 1. Check high-reward user-taught corrections & verified repairs first
        learned = self.replay.get_learned_corrections(limit=24)
        best_learned: Optional[Tuple[float, Dict[str, Any]]] = None
        for item in learned:
            emb = self._encode_semantic(item["prompt"])
            sim_cos = float(F.cosine_similarity(query_emb.unsqueeze(0), emb.unsqueeze(0)).item())
            lex = self._lexical_overlap(message, item["prompt"])
            score = 0.45 * sim_cos + 0.55 * lex
            if best_learned is None or score > best_learned[0]:
                best_learned = (score, item)

        if best_learned is not None and best_learned[0] >= 0.62:
            item = best_learned[1]
            return (
                f"{item['response']}\n\n*(Grounded in learned experience #{item['id']} from `{item['source']}` — semantic match {best_learned[0]:.2f})*",
                {"source": item["source"], "matched_id": item["id"], "score": round(best_learned[0], 3)},
            )

        # 2. Match against System 2 semantic embeddings + lexical precision on Robotics KB
        self._refresh_kb_embeddings()
        assert self._kb_embeddings is not None
        cos_scores = F.cosine_similarity(query_emb.cpu().unsqueeze(0), self._kb_embeddings).tolist()
        scored: List[Tuple[float, Dict[str, str]]] = []
        for idx, kb_item in enumerate(ROBOTICS_KNOWLEDGE_BASE):
            lex = self._lexical_overlap(message, kb_item["question"] + " " + kb_item["answer"])
            total = 0.40 * float(cos_scores[idx]) + 0.60 * lex
            scored.append((total, kb_item))
        scored.sort(key=lambda x: x[0], reverse=True)
        top_score, top_item = scored[0]

        if top_score >= 0.28:
            # Blend secondary match if closely related
            extra = ""
            if len(scored) > 1 and scored[1][0] >= 0.36 and scored[1][1]["topic"] != top_item["topic"]:
                extra = f"\n\n**Related ({scored[1][1]['topic'].replace('_', ' ')}):** {scored[1][1]['answer']}"
            return (
                f"{top_item['answer']}{extra}",
                {"source": "robotics_kb", "topic": top_item["topic"], "score": round(top_score, 3)},
            )

        return (
            "I am **ROLLM**, a human-brain multi-timescale Robotics LLM modeled after "
            "NVIDIA Isaac GR00T, Cosmos, Isaac ROS NITROS, and Eureka — with a dedicated "
            "sub-millisecond **Movement-Only ROS 2 Neural Model**, decoupled **Async Vision**, "
            "and a **6-layer Control Barrier Function (CBF) Safety Guard**.\n\n"
            "Try asking about **NVIDIA GR00T / Cosmos / ROS 2**, or give direct commands:\n"
            "- `pick up the red cube and place it in the green bin`\n"
            "- `test safety guard against obstacle collision`\n"
            "- `inspect the camera frame`\n"
            "- `inject a demo bug and repair yourself automatically`\n"
            "- `evolve the robot controller using Eureka`\n"
            "- `improve your weights now`\n"
            "- `teach: <question> => <answer>` to teach me new knowledge permanently.",
            {"source": "assistant_help", "score": round(top_score, 3)},
        )

    def _execute_robot_command(
        self, message: str, image_tensor: torch.Tensor, state_tensor: torch.Tensor
    ) -> Tuple[str, Dict[str, Any]]:
        model = self._ensure_ready()
        assert self.brain is not None
        low = message.lower()

        if "reset" in low:
            snap = self.sim.reset(randomize="random" in low)
            return (
                "Reset the robotics simulator workspace and republished `/camera/rgb`, `/robot/state`, and `/perception/poses` onto the NITROS bus.",
                {"action_type": "reset", "snapshot": snap},
            )

        if any(k in low for k in ("safety guard", "stress test", "ram into")):
            obs = [(o.x, o.y, o.radius) for o in self.sim.obstacles]
            stress = self.safety_guard.run_stress_test(obs)
            lines = [
                f"- **{r['scenario']}**: `{r['status'].upper()}` via `{', '.join(r['interventions'])}` ({r['guard_latency_ms']:.3f} ms) → safe cmd `{r['safe_action']}`"
                for r in stress["results"]
            ]
            reply = (
                f"**6-Layer Movement Safety Guard Stress Test ({stress['scenarios_tested']}/{stress['scenarios_tested']} Protected: `{stress['all_protected']}`):**\n"
                + "\n".join(lines)
                + f"\n\nMax guard latency: **`{stress['max_guard_latency_ms']:.3f} ms`** (deterministic spinal/CBF layer)."
            )
            return reply, {"action_type": "safety_stress_test", "stress_test": stress}

        # Parse waypoint coordinates "(x, y)" or "position x, y"
        target_xy: Optional[Tuple[float, float]] = None
        m = re.search(r"\(?\s*(\d+(?:\.\d+)?)\s*[, ]\s*(\d+(?:\.\d+)?)\s*\)?", low)
        if m and any(k in low for k in ("waypoint", "position", "point", "coord", "drive", "navigate", "go to")):
            wx = max(0.6, min(self.cfg.sim.world_size - 0.6, float(m.group(1))))
            wy = max(0.6, min(self.cfg.sim.world_size - 0.6, float(m.group(2))))
            target_xy = (wx, wy)

        target_name = "blue_cube" if "blue" in low else "green_bin" if "green" in low and "pick" not in low else "red_cube"
        place_in_bin = any(k in low for k in ("pick", "grasp", "place", "drop", "bin", "deliver")) and target_xy is None

        # Run full Human-Brain closed-loop episode:
        #   Prefrontal S2 (slow) + Async Vision (decoupled) ->
        #   Instant Movement-Only ROS 2 Neural Model (<0.5 ms) ->
        #   6-Layer CBF MovementSafetyGuard (<0.2 ms)
        ep = self.brain.execute_episode(
            instruction=message,
            target_name=target_name,
            place_in_bin=place_in_bin,
            target_xy=target_xy,
            max_steps=64,
        )

        bt = ep["brain_telemetry"]
        self.last_world_model_surprise = bt["avg_world_model_surprise"]

        for tr in ep["trajectories"]:
            self.replay.add_trajectory(
                instruction=tr["instruction"],
                state=tr["state"],
                next_state=tr["next_state"],
                action_chunk=tr["action_chunk"],
                reward=tr["reward"],
                collided=tr["collided"],
                source="brain_neural_rollout",
            )

        status_word = "completed successfully" if ep["success"] else "progressed toward goal"
        reply = (
            f"Executed **{ep['instruction']}** via **100% Neural ROS 2 Movement Model + CBF Safety Guard** — "
            f"{status_word} in **{ep['steps']} steps** (collisions: **{ep['collisions']}**, reward: **{ep['total_reward']:.2f}**).\n\n"
            f"- **Instant Motion-Only ROS 2 Inference:** `{bt['motion_ros2_avg_ms']:.3f} ms` (**`{bt['motion_only_hz']:.0f} Hz`** raw / **`{bt['effective_control_hz']:.0f} Hz`** full guarded loop)\n"
            f"- **Decoupled Async Vision / Prefrontal S2:** Vision `{bt['async_vision_avg_ms']:.2f} ms` ({bt['vision_refreshes']} refreshes) | Prefrontal S2 `{bt['prefrontal_avg_ms']:.2f} ms` ({bt['prefrontal_replans']} replans)\n"
            f"- **Spinal CBF Safety Guard:** `{bt['safety_guard_avg_ms']:.3f} ms/tick`, min CBF margin `{bt['min_cbf_margin_m']:.2f}m`, shielded `{bt['guard_interventions']}` ticks, E-stops `{bt['e_stops']}`\n"
            f"- **Replay Buffer:** logged `{len(ep['trajectories'])}` multimodal trajectory steps (WM surprise `{bt['avg_world_model_surprise']:.3f}`)."
        )
        return reply, {
            "action_type": "brain_rollout",
            "brain_telemetry": bt,
            "episode": {k: v for k, v in ep.items() if k != "trajectories"},
            "world_model_surprise": bt["avg_world_model_surprise"],
            "snapshot": ep["snapshot"],
        }

    def chat(
        self,
        message: str,
        image_rgb: Optional[np.ndarray] = None,
        auto_improve_if_ready: bool = False,
    ) -> Dict[str, Any]:
        """Process one user turn with full Dual-System VLA + tool execution."""
        model = self._ensure_ready()
        rgb = image_rgb if image_rgb is not None else self.sim.render_camera_rgb()
        image_tensor = self.sim.perceptor.to_model_tensor(rgb)
        state_tensor = self.sim.get_state_tensor()

        # Run real System 2 forward pass for neural intent routing & semantic embedding
        neural_intent, neural_conf, intent_scores, query_emb = model.predict_intent(
            message, image=image_tensor, robot_state=state_tensor
        )
        intent = self._route_intent(message, neural_intent, neural_conf)
        neural_draft = model.generate_text(
            f"<user> {message} <assistant>",
            image=image_tensor,
            robot_state=state_tensor,
            max_new_tokens=24,
            temperature=0.55,
        )

        tool_data: Dict[str, Any] = {}
        if intent == "robot_command":
            reply, tool_data = self._execute_robot_command(message, image_tensor, state_tensor)
        elif intent == "vision_inspect":
            perception = self.sim.perceptor.analyze(rgb)
            with torch.no_grad():
                _, _, pose_est = model.encode_vision(image_tensor, 1)
            pose_vec = [round(float(x), 3) for x in pose_est[0].cpu().tolist()]
            reply = (
                f"**Isaac Perceptor / FoundationPose Vision Report:**\n{perception.summary}\n\n"
                f"- **Detected Objects:** `{len(perception.objects)}`\n"
                f"- **VisionPatchEncoder Latent Pose Head:** `{pose_vec}`\n"
                f"- **nvblox 8×8 Occupied Cells:** `{sum(sum(r) for r in perception.occupancy_grid)} / 64`"
            )
            tool_data = {"perception": perception.to_dict(), "vision_pose_est": pose_vec}
        elif intent == "code_heal":
            low = message.lower()
            if any(k in low for k in ("demo", "inject", "simulate", "test self")):
                fault = (
                    "zero_division"
                    if "zero" in low
                    else "unclamped_velocity"
                    if "clamp" in low or "limit" in low
                    else "inverted_steering"
                )
                res = self.healer.run_live_self_heal_demo(fault_mode=fault)
                reply = (
                    f"**Self-Healing Code Demo Complete (`rollm/skills/controllers.py`):**\n"
                    f"- **Injected Fault:** {res.get('injected_fault')}\n"
                    f"- **Healed & Sandbox-Verified:** `{res.get('healed')}`\n"
                    f"- **Repair Strategy:** {res.get('strategy', 'n/a')}\n"
                    f"- **Experience Logged:** verified patch added to replay buffer for weight improvement."
                )
                tool_data = {"self_heal": res}
            else:
                res = self.healer.heal_file("rollm/skills/controllers.py", auto_apply=True)
                if res.get("already_healthy"):
                    reply = (
                        f"**Self-Diagnostic Passed:** `{res['target_file']}` passed AST static safety, "
                        f"robotics kinematic invariants, and sandbox verification with zero errors.\n\n"
                        f"Tip: try *\"inject a demo bug and repair yourself automatically\"* to watch live self-healing."
                    )
                elif res.get("healed"):
                    reply = (
                        f"**Autonomous Code Repair Applied (`{res['target_file']}`):**\n"
                        f"- **Strategy:** {res['strategy']}\n"
                        f"- **Sandbox Tests:** PASSED\n"
                        f"- **Backup Saved:** `{res['backup_path']}`"
                    )
                else:
                    reply = f"Self-healing attempted repair on `{res['target_file']}`, but no candidate passed sandbox safety checks."
                tool_data = {"self_heal": res}
        elif intent == "skill_evolve":
            evo = self.evolver.evolve(
                generations=self.cfg.self_heal.eureka_generations,
                candidates_per_gen=self.cfg.self_heal.eureka_candidates_per_gen,
                apply_if_improved=True,
            )
            reply = (
                f"**NVIDIA Eureka-Inspired Skill Evolution Complete (`rollm/skills/controllers.py`):**\n"
                f"- **Baseline Fitness → Best Fitness:** `{evo['baseline_fitness']}` → **`{evo['best_fitness']}`**\n"
                f"- **Success Rate:** `{evo['best_success_rate'] * 100:.0f}%` | **Collisions:** `{evo['best_collisions']}` | **Total Steps:** `{evo['baseline_steps']}` → `{evo['best_steps']}`\n"
                f"- **Sandbox-Verified & Applied:** `{evo['applied']}`"
            )
            tool_data = {"eureka": evo}
        elif intent == "weight_improve":
            low = message.lower()
            if any(k in low for k in ("history", "checkpoint", "status", "ledger", "show")):
                hist = self.replay.get_weight_history(limit=10)
                summary = model.parameter_summary()
                reply = (
                    f"**ROLLM Weight Evolution Status:**\n"
                    f"- **Active Fingerprint:** `{summary['weight_fingerprint']}` | **Total Params:** `{summary['total_params']:,}` (LoRA: `{summary['lora_params']:,}`)\n"
                    f"- **LoRA Delta Norm:** `{summary['lora_delta_norm']}` | **Versions Recorded:** `{len(hist)}`\n"
                    f"- **Replay Buffer:** `{self.replay.count_unconsumed()}`"
                )
                tool_data = {"weight_history": hist, "model_summary": summary}
            else:
                imp = self.trainer.improve_weights(trigger="chat_command")
                self._refresh_kb_embeddings()
                reply = (
                    f"**Continual EWC-LoRA Weight Improvement Cycle Complete (v{imp['version']}):**\n"
                    f"- **Promoted by Canary Gate:** `{imp['promoted']}`\n"
                    f"- **Language Loss:** `{imp['before']['lm_loss']}` → **`{imp['after']['lm_loss']}`**\n"
                    f"- **System 1 Flow Action MSE:** `{imp['before']['action_mse']}` → **`{imp['after']['action_mse']}`**\n"
                    f"- **EWC Fisher Penalty:** `{imp['ewc_penalty']}` | **GR00T-Mimic Synthetic Trajs:** `+{imp['mimic_augmented']}`\n"
                    f"- **New Weight Fingerprint:** `{imp['weight_fingerprint']}` (LoRA Δ-norm: `{imp['lora_delta_norm']}`)"
                )
                tool_data = {"weight_update": imp}
        elif intent == "ros_inspect":
            stats = self.bus.topic_stats()
            bridge = self.ros_bridge.status()
            lines = [
                f"- `{t['topic']}` ({t['msg_type']}) — **{t['count']} msgs**, `{t['hz']} Hz`, QoS `{t['qos']}`, zero-copy `{t['zero_copy']}`"
                for t in stats
            ]
            reply = (
                f"**Robotics OS / NITROS Bus Telemetry (`{bridge['transport']}`):**\n"
                + "\n".join(lines)
            )
            tool_data = {"topics": stats, "ros_bridge": bridge}
        else:
            reply, tool_data = self._answer_qa(message, query_emb)

        # Log chat turn in Prioritized Experience Replay (unless already logged by teach:)
        exp_id = tool_data.get("taught_experience_id")
        if exp_id is None:
            exp_id = self.replay.add_text_experience(
                prompt=message,
                response=reply[:480],
                intent=intent,
                reward=1.0,
                source="chat",
            )

        auto_update = None
        counts = self.replay.count_unconsumed()
        unconsumed_total = counts["unconsumed_text"] + counts["unconsumed_trajectories"]
        surprise_trigger = (
            self.last_world_model_surprise > self.cfg.training.world_model_surprise_threshold
        )
        if auto_improve_if_ready and (
            unconsumed_total >= self.cfg.training.auto_improve_experience_threshold
            or surprise_trigger
        ):
            trig = "world_model_surprise" if surprise_trigger else "auto_replay_threshold"
            auto_update = self.trainer.improve_weights(trigger=trig, steps=12)
            self._refresh_kb_embeddings()
            self.last_world_model_surprise = 0.0

        return {
            "experience_id": exp_id,
            "reply": reply,
            "intent": intent,
            "neural_intent": neural_intent,
            "neural_confidence": round(neural_conf, 3),
            "intent_scores": intent_scores,
            "neural_draft": neural_draft,
            "tool_data": tool_data,
            "auto_weight_update": auto_update,
            "snapshot": self.sim.snapshot(),
            "model_summary": model.parameter_summary(),
            "replay_counts": self.replay.count_unconsumed(),
        }

    def record_feedback(
        self,
        experience_id: int,
        rating: int,
        corrected_response: Optional[str] = None,
        trigger_improve: bool = False,
    ) -> Dict[str, Any]:
        """Record user thumbs-up (+1) / thumbs-down (-1) / correction and optionally improve weights."""
        reward = 2.5 if corrected_response else (2.0 if rating > 0 else -1.5)
        ok = self.replay.update_text_feedback(
            experience_id=experience_id,
            reward=reward,
            corrected_response=corrected_response,
        )
        update_info = None
        if ok and trigger_improve:
            update_info = self.trainer.improve_weights(
                trigger="user_feedback_correction" if corrected_response else "user_preference",
                steps=15,
            )
            self._refresh_kb_embeddings()
        return {
            "ok": ok,
            "experience_id": experience_id,
            "reward": reward,
            "weight_update": update_info,
            "replay_counts": self.replay.count_unconsumed(),
        }

    def get_system_status(self) -> Dict[str, Any]:
        model = self._ensure_ready()
        return {
            "model_summary": model.parameter_summary(),
            "device": str(model.device),
            "ewc_initialized": self.trainer.ewc.is_initialized,
            "replay_counts": self.replay.count_unconsumed(),
            "weight_history": self.replay.get_weight_history(limit=25),
            "heal_history": self.replay.get_heal_history(limit=15),
            "topics": self.bus.topic_stats(),
            "ros_bridge": self.ros_bridge.status(),
            "snapshot": self.sim.snapshot(),
            "last_world_model_surprise": self.last_world_model_surprise,
            "brain_telemetry": self.brain.last_telemetry if self.brain else {},
            "safety_stats": self.safety_guard.stats(),
        }
