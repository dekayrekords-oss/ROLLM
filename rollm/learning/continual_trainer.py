"""Continual EWC-LoRA + Reward-Weighted + Flow-Matching Weight Improvement Engine."""

from __future__ import annotations

import copy
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F

from rollm.config import INTENT_LABELS, ROLLMConfig
from rollm.learning.corpus import SEED_CORPUS, build_seed_texts
from rollm.learning.mimic_dreams import MimicDreamsAugmentor
from rollm.learning.replay_buffer import ExperienceReplayBuffer
from rollm.model.lora import EWCLoRARegularizer
from rollm.model.motion_ros2_model import distill_ros2_motion_model
from rollm.model.rollm_vla import ROLLMVLA
from rollm.model.tokenizer import RoboticsTokenizer
from rollm.os_bridge.simulator import RoboticsSimulator


INTENT_TO_IDX = {name: i for i, name in enumerate(INTENT_LABELS)}


class ContinualWeightImprover:
    """Manages bootstrap pretraining and continual self-improvement of ROLLM's weights.

    Implements:
      - Joint pretraining of System 2 (VLM + Intent Router), System 1 (Flow Matching),
        and Latent World Model on seed robotics knowledge + simulator demonstrations
      - Continual EWC-LoRA adaptation using Prioritized Replay + GR00T-Mimic synthetic
        augmentation + Reward-Weighted SFT / Preference Unlikelihood
      - Canary Evaluation Gate with automatic rollback if anchor performance regresses
      - Versioned `.pt` checkpoints + SQLite weight evolution ledger
    """

    def __init__(
        self,
        cfg: ROLLMConfig,
        replay: ExperienceReplayBuffer,
        state_dir: Optional[Path] = None,
    ) -> None:
        self.cfg = cfg
        self.replay = replay
        self.state_dir = Path(state_dir or cfg.state_dir)
        self.ckpt_dir = self.state_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.ewc_path = self.state_dir / "ewc_state.pt"
        self.ewc = EWCLoRARegularizer(ewc_lambda=cfg.training.ewc_lambda)
        self.augmentor = MimicDreamsAugmentor(seed=cfg.seed)
        self.rng = random.Random(cfg.seed)
        self.model: Optional[ROLLMVLA] = None

    def _collate_text_batch(
        self, model: ROLLMVLA, samples: List[Dict[str, Any]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tok = model.tokenizer
        max_len = min(model.cfg.max_seq_len, 128)
        inp_list: List[List[int]] = []
        tgt_list: List[List[int]] = []
        intents: List[int] = []
        rewards: List[float] = []

        for s in samples:
            full = f"<user> {s['prompt']} <assistant> {s['response']}"
            ids = tok.encode(full, add_bos=True, add_eos=True, max_length=max_len)
            if len(ids) < 3:
                ids = ids + [tok.eos_id, tok.eos_id]
            inp_list.append(ids[:-1])
            tgt_list.append(ids[1:])
            intents.append(INTENT_TO_IDX.get(s.get("intent", "chat_qa"), 0))
            rewards.append(float(s.get("reward", 1.0)))

        pad_len = max(len(x) for x in inp_list)
        inp_t = torch.full((len(samples), pad_len), tok.pad_id, dtype=torch.long)
        tgt_t = torch.full((len(samples), pad_len), tok.pad_id, dtype=torch.long)
        for i, (x, y) in enumerate(zip(inp_list, tgt_list)):
            inp_t[i, : len(x)] = torch.tensor(x, dtype=torch.long)
            tgt_t[i, : len(y)] = torch.tensor(y, dtype=torch.long)

        return (
            inp_t,
            tgt_t,
            torch.tensor(intents, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
        )

    def _collate_traj_batch(
        self, model: ROLLMVLA, trajs: List[Dict[str, Any]]
    ) -> Dict[str, torch.Tensor]:
        tok = model.tokenizer
        ids_list = [
            tok.encode(f"<user> {t['instruction']} <action>", add_bos=True, max_length=48)
            for t in trajs
        ]
        pad_len = max(len(x) for x in ids_list)
        inp_ids = torch.full((len(trajs), pad_len), tok.pad_id, dtype=torch.long)
        for i, x in enumerate(ids_list):
            inp_ids[i, : len(x)] = torch.tensor(x, dtype=torch.long)

        states = torch.tensor([t["state"] for t in trajs], dtype=torch.float32)
        next_states = torch.tensor([t["next_state"] for t in trajs], dtype=torch.float32)
        chunks = torch.tensor([t["action_chunk"] for t in trajs], dtype=torch.float32)
        # Scale actions into [-1, 1] matching tanh output of System 1
        max_lin = max(self.cfg.sim.max_linear_vel, 1e-3)
        max_ang = max(self.cfg.sim.max_angular_vel, 1e-3)
        chunks_norm = chunks.clone()
        chunks_norm[..., 0:2] = (chunks_norm[..., 0:2] / max_lin).clamp(-1.0, 1.0)
        chunks_norm[..., 2] = (chunks_norm[..., 2] / max_ang).clamp(-1.0, 1.0)
        chunks_norm[..., 3] = chunks_norm[..., 3].clamp(-1.0, 1.0)

        rewards = torch.tensor([float(t["reward"]) for t in trajs], dtype=torch.float32)
        collided = torch.tensor(
            [1.0 if t.get("collided", False) else 0.0 for t in trajs], dtype=torch.float32
        )
        # Advantage-style positive weights (GRPO/RWR)
        adv = rewards - rewards.mean()
        weights = torch.exp((adv / (rewards.std().clamp(min=0.5))).clamp(-2.0, 2.0))
        return {
            "input_ids": inp_ids,
            "states": states,
            "next_states": next_states,
            "action_chunks": chunks_norm,
            "rewards": rewards,
            "collided": collided,
            "weights": weights,
        }

    def _compute_text_objective(
        self,
        model: ROLLMVLA,
        inp: torch.Tensor,
        tgt: torch.Tensor,
        intents: torch.Tensor,
        rewards: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reward-Weighted SFT + Preference Unlikelihood + Intent Classification."""
        device = model.device
        out = model.forward_multimodal(inp)
        logits = out["logits"]
        bsz, seq_len, vocab = logits.shape
        per_tok = F.cross_entropy(
            logits.reshape(-1, vocab),
            tgt.to(device).reshape(-1),
            ignore_index=model.tokenizer.pad_id,
            reduction="none",
        ).view(bsz, seq_len)
        mask = (tgt.to(device) != model.tokenizer.pad_id).float()
        per_seq_nll = (per_tok * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

        rew = rewards.to(device)
        pos_mask = rew >= 0.0
        neg_mask = rew < 0.0

        loss = torch.tensor(0.0, device=device)
        if bool(pos_mask.any()):
            pos_w = rew[pos_mask].clamp(min=0.2, max=4.0)
            loss = loss + (per_seq_nll[pos_mask] * pos_w).sum() / pos_w.sum()
        if bool(neg_mask.any()):
            # Push negative-feedback generations down gently (capped margin for stability)
            neg_margin = F.relu(2.5 - per_seq_nll[neg_mask]).mean()
            loss = loss + self.cfg.training.preference_beta * neg_margin

        intent_loss = F.cross_entropy(out["intent_logits"], intents.to(device))
        return loss + 0.6 * intent_loss, per_seq_nll.mean().detach()

    @torch.no_grad()
    def evaluate_metrics(
        self,
        model: ROLLMVLA,
        text_samples: List[Dict[str, Any]],
        traj_samples: List[Dict[str, Any]],
    ) -> Dict[str, float]:
        model.eval()
        lm_loss = 0.0
        intent_acc = 0.0
        if text_samples:
            inp, tgt, intents, _ = self._collate_text_batch(model, text_samples)
            loss, out = model.language_loss(inp, tgt)
            lm_loss = float(loss.item())
            preds = out["intent_logits"].argmax(dim=-1).cpu()
            intent_acc = float((preds == intents).float().mean().item())

        action_mse = 0.0
        wm_loss_val = 0.0
        if traj_samples:
            batch = self._collate_traj_batch(model, traj_samples[:24])
            out = model.forward_multimodal(
                batch["input_ids"], robot_state=batch["states"]
            )
            pred_chunks = model.system1.sample_action_chunk(
                out["system2_latent"],
                out["vision_pooled"],
                out["robot_state"],
                steps=4,
                deterministic=True,
            )
            action_mse = float(
                F.mse_loss(pred_chunks, batch["action_chunks"].to(model.device)).item()
            )
            wm_l = model.world_model.world_model_loss(
                out["robot_state"],
                batch["action_chunks"][:, 0, :].to(model.device),
                out["vision_pooled"],
                batch["next_states"].to(model.device),
                batch["rewards"].to(model.device),
                batch["collided"].to(model.device),
            )
            wm_loss_val = float(wm_l.item())

        return {
            "lm_loss": round(lm_loss, 4),
            "intent_acc": round(intent_acc, 4),
            "action_mse": round(action_mse, 4),
            "wm_loss": round(wm_loss_val, 4),
        }

    def _refresh_ewc_fisher(
        self, model: ROLLMVLA, anchor_texts: List[Dict[str, Any]]
    ) -> Dict[str, float]:
        model.train()
        model.system2.freeze_for_lora()
        samples: List[torch.Tensor] = []
        for item in anchor_texts[:8]:
            inp, tgt, intents, rew = self._collate_text_batch(model, [item])
            loss, _ = self._compute_text_objective(model, inp, tgt, intents, rew)
            samples.append(loss)
        tracked = [
            (n, p)
            for n, p in model.named_parameters()
            if p.requires_grad and ("lora_" in n or "intent_head" in n)
        ]
        stats = self.ewc.update_fisher(model, tracked, samples)
        torch.save(self.ewc.state_dict(), self.ewc_path)
        return stats

    def load_or_bootstrap(self, sim: RoboticsSimulator) -> Tuple[ROLLMVLA, Dict[str, Any]]:
        """Load latest promoted checkpoint if present, else bootstrap-pretrain v0001."""
        latest = self.ckpt_dir / "latest.pt"
        if latest.exists():
            model, meta = ROLLMVLA.load_checkpoint(latest, device=self.cfg.device)
            if self.ewc_path.exists():
                self.ewc.load_state_dict(
                    torch.load(self.ewc_path, map_location=self.cfg.device, weights_only=False)
                )
            self.model = model
            return model, {"loaded_from": str(latest), "metadata": meta}
        return self.bootstrap_pretrain(sim)

    def bootstrap_pretrain(
        self, sim: RoboticsSimulator, steps: Optional[int] = None
    ) -> Tuple[ROLLMVLA, Dict[str, Any]]:
        """Fit tokenizer, collect seed sim demos, pretrain Dual-System ROLLM, save v0001."""
        torch.manual_seed(self.cfg.seed)
        tokenizer = RoboticsTokenizer(target_vocab_size=self.cfg.model.vocab_size)
        tokenizer.fit(build_seed_texts())
        self.cfg.model.vocab_size = tokenizer.vocab_size

        model = ROLLMVLA(self.cfg.model, tokenizer).to(self.cfg.device)
        model.system2.unfreeze_all()

        # Collect bootstrap demonstrations in simulator + GR00T-Mimic augmentation
        sim_trajs: List[Dict[str, Any]] = []
        for task_target, place in [
            ("red_cube", False),
            ("red_cube", True),
            ("blue_cube", False),
        ]:
            sim.reset(randomize=False)
            ep = sim.run_controller_episode(
                target_name=task_target,
                place_in_bin=place,
                max_steps=20,
                action_horizon=self.cfg.model.action_horizon,
            )
            for tr in ep["trajectories"]:
                self.replay.add_trajectory(
                    instruction=tr["instruction"],
                    state=tr["state"],
                    next_state=tr["next_state"],
                    action_chunk=tr["action_chunk"],
                    reward=tr["reward"],
                    collided=tr["collided"],
                    source="bootstrap_sim",
                )
                sim_trajs.append(tr)

        # Reset simulator to clean starting state
        sim.reset(randomize=False)

        aug_trajs = self.augmentor.augment(sim_trajs[:18], factor=2)
        all_trajs = sim_trajs + aug_trajs

        # Seed replay buffer if empty
        if self.replay.count_unconsumed()["total_text"] == 0:
            for item in SEED_CORPUS:
                self.replay.add_text_experience(
                    prompt=item["prompt"],
                    response=item["response"],
                    intent=item["intent"],
                    reward=1.0,
                    source="seed_corpus",
                )

        anchor_texts = [dict(x, reward=1.0) for x in SEED_CORPUS]
        before = self.evaluate_metrics(model, anchor_texts[:16], all_trajs[:16])

        n_steps = steps if steps is not None else self.cfg.training.pretrain_steps
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=self.cfg.training.learning_rate,
            weight_decay=self.cfg.training.weight_decay,
        )

        bsz = min(self.cfg.training.batch_size, len(anchor_texts))
        model.train()
        for step in range(n_steps):
            opt.zero_grad(set_to_none=True)
            text_batch = self.rng.sample(anchor_texts, k=bsz)
            inp, tgt, intents, rew = self._collate_text_batch(model, text_batch)
            text_loss, _ = self._compute_text_objective(model, inp, tgt, intents, rew)

            traj_loss = torch.tensor(0.0, device=model.device)
            if all_trajs:
                tb = self._collate_traj_batch(
                    model, self.rng.sample(all_trajs, k=min(bsz, len(all_trajs)))
                )
                out = model.forward_multimodal(
                    tb["input_ids"], robot_state=tb["states"]
                )
                fm_loss = model.system1.flow_matching_loss(
                    tb["action_chunks"].to(model.device),
                    out["system2_latent"].detach(),
                    out["vision_pooled"].detach(),
                    out["robot_state"],
                    sample_weights=tb["weights"],
                )
                wm_loss = model.world_model.world_model_loss(
                    out["robot_state"],
                    tb["action_chunks"][:, 0, :].to(model.device),
                    out["vision_pooled"].detach(),
                    tb["next_states"].to(model.device),
                    tb["rewards"].to(model.device),
                    tb["collided"].to(model.device),
                )
                traj_loss = fm_loss + 0.5 * wm_loss

            total_loss = text_loss + 0.8 * traj_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.cfg.training.grad_clip)
            opt.step()

        # Distill ROS 2 movement logic into the dedicated sub-millisecond MotionOnlyROS2Model
        motion_distill_info = distill_ros2_motion_model(
            model.motion_ros2,
            num_samples=2400,
            epochs=36,
            world_size=self.cfg.sim.world_size,
            max_linear_vel=self.cfg.sim.max_linear_vel,
            max_angular_vel=self.cfg.sim.max_angular_vel,
            seed=self.cfg.seed,
        )

        after = self.evaluate_metrics(model, anchor_texts[:16], all_trajs[:16])
        self._refresh_ewc_fisher(model, anchor_texts)

        ckpt_path = self.ckpt_dir / "v0001.pt"
        meta = {
            "version": 1,
            "trigger": "bootstrap_pretrain",
            "before": before,
            "after": after,
            "motion_ros2_distill": motion_distill_info,
            "steps": n_steps,
        }
        model.save_checkpoint(ckpt_path, metadata=meta)
        model.save_checkpoint(self.ckpt_dir / "latest.pt", metadata=meta)

        summary = model.parameter_summary()
        self.replay.record_weight_version(
            trigger="bootstrap_pretrain",
            prev_lm_loss=before["lm_loss"],
            new_lm_loss=after["lm_loss"],
            prev_action_mse=before["action_mse"],
            new_action_mse=after["action_mse"],
            ewc_penalty=0.0,
            lora_delta_norm=summary["lora_delta_norm"],
            promoted=True,
            weight_fingerprint=summary["weight_fingerprint"],
            checkpoint_path=str(ckpt_path),
            notes=(
                f"Bootstrap pretrain ({n_steps} steps); intent_acc={after['intent_acc']}; "
                f"ROS2-Motion dir_acc={motion_distill_info['directional_accuracy']*100:.1f}%"
            ),
        )
        self.model = model
        return model, {
            "before": before,
            "after": after,
            "motion_ros2_distill": motion_distill_info,
            "checkpoint": str(ckpt_path),
        }

    def improve_weights(
        self,
        trigger: str = "manual",
        steps: Optional[int] = None,
        extra_text: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Run one EWC-LoRA + Reward-Weighted + Flow-Matching continual improvement cycle."""
        if self.model is None:
            raise RuntimeError("Model must be bootstrapped or loaded before improving weights.")

        model = self.model
        n_steps = steps if steps is not None else self.cfg.training.continual_steps
        backup_state = copy.deepcopy({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

        recent_texts = self.replay.sample_text_experiences(limit=40, include_negative=True)
        if extra_text:
            recent_texts = list(extra_text) + recent_texts
        anchor_texts = [dict(x, reward=1.0) for x in SEED_CORPUS[:16]]

        recent_trajs = self.replay.sample_trajectories(limit=40)
        mimic_trajs = self.augmentor.augment(
            recent_trajs[:10], factor=self.cfg.training.mimic_augmentations
        )
        train_trajs = recent_trajs + mimic_trajs

        eval_texts = recent_texts[:12] if recent_texts else anchor_texts[:12]
        before_target = self.evaluate_metrics(model, eval_texts, recent_trajs[:16])
        before_anchor = self.evaluate_metrics(model, anchor_texts[:12], recent_trajs[:12])

        # Freeze base weights; adapt LoRA + Intent Head + System 1 Flow Head + World Model
        model.system2.freeze_for_lora()
        for p in model.system1.parameters():
            p.requires_grad = True
        for p in model.world_model.parameters():
            p.requires_grad = True

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(
            trainable_params,
            lr=self.cfg.training.lora_learning_rate,
            weight_decay=self.cfg.training.weight_decay,
        )

        # Mix recent experiences with anchor replay to stabilize continual learning
        pool_texts = recent_texts + anchor_texts
        bsz = min(self.cfg.training.batch_size, max(len(pool_texts), 1))
        last_ewc = 0.0
        loss_curve: List[float] = []

        model.train()
        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            batch_t = self.rng.sample(pool_texts, k=min(bsz, len(pool_texts)))
            inp, tgt, intents, rew = self._collate_text_batch(model, batch_t)
            text_loss, _ = self._compute_text_objective(model, inp, tgt, intents, rew)

            ewc_pen = self.ewc.penalty(model)
            last_ewc = float(ewc_pen.item())

            traj_loss = torch.tensor(0.0, device=model.device)
            if train_trajs:
                tb = self._collate_traj_batch(
                    model, self.rng.sample(train_trajs, k=min(bsz, len(train_trajs)))
                )
                out = model.forward_multimodal(
                    tb["input_ids"], robot_state=tb["states"]
                )
                fm_loss = model.system1.flow_matching_loss(
                    tb["action_chunks"].to(model.device),
                    out["system2_latent"].detach(),
                    out["vision_pooled"].detach(),
                    out["robot_state"],
                    sample_weights=tb["weights"],
                )
                wm_loss = model.world_model.world_model_loss(
                    out["robot_state"],
                    tb["action_chunks"][:, 0, :].to(model.device),
                    out["vision_pooled"].detach(),
                    tb["next_states"].to(model.device),
                    tb["rewards"].to(model.device),
                    tb["collided"].to(model.device),
                )
                traj_loss = fm_loss + 0.4 * wm_loss

            total_loss = text_loss + 0.8 * traj_loss + ewc_pen
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, self.cfg.training.grad_clip)
            opt.step()
            loss_curve.append(round(float(total_loss.item()), 4))

        after_target = self.evaluate_metrics(model, eval_texts, recent_trajs[:16])
        after_anchor = self.evaluate_metrics(model, anchor_texts[:12], recent_trajs[:12])

        # Canary Evaluation Gate: verify improvement without severe anchor regression
        target_improved = (
            after_target["lm_loss"] <= before_target["lm_loss"] + 0.01
            or after_target["action_mse"] < before_target["action_mse"]
        )
        anchor_regression = after_anchor["lm_loss"] - before_anchor["lm_loss"]
        promoted = bool(
            target_improved
            and anchor_regression <= self.cfg.training.canary_max_regression
            and not torch.isnan(torch.tensor(after_target["lm_loss"]))
        )

        hist = self.replay.get_weight_history(limit=100)
        next_ver = (hist[-1]["version"] + 1) if hist else 1
        ckpt_path = self.ckpt_dir / f"v{next_ver:04d}.pt"

        if promoted:
            self._refresh_ewc_fisher(model, anchor_texts)
            meta = {
                "version": next_ver,
                "trigger": trigger,
                "before": before_target,
                "after": after_target,
                "anchor_regression": round(anchor_regression, 4),
                "mimic_synthetic_count": len(mimic_trajs),
            }
            model.save_checkpoint(ckpt_path, metadata=meta)
            model.save_checkpoint(self.ckpt_dir / "latest.pt", metadata=meta)
            self.replay.mark_consumed(
                [int(r["id"]) for r in recent_texts if "id" in r],
                [int(r["id"]) for r in recent_trajs if "id" in r],
            )
            notes = (
                f"Promoted v{next_ver}: LM {before_target['lm_loss']}->{after_target['lm_loss']}, "
                f"Action MSE {before_target['action_mse']}->{after_target['action_mse']}, "
                f"Mimic+{len(mimic_trajs)}"
            )
        else:
            model.load_state_dict({k: v.to(model.device) for k, v in backup_state.items()})
            notes = (
                f"Canary gate rolled back: anchor_regression={anchor_regression:.4f}, "
                f"LM {before_target['lm_loss']}->{after_target['lm_loss']}"
            )

        summary = model.parameter_summary()
        ver_id = self.replay.record_weight_version(
            trigger=trigger,
            prev_lm_loss=before_target["lm_loss"],
            new_lm_loss=after_target["lm_loss"] if promoted else before_target["lm_loss"],
            prev_action_mse=before_target["action_mse"],
            new_action_mse=after_target["action_mse"] if promoted else before_target["action_mse"],
            ewc_penalty=round(last_ewc, 5),
            lora_delta_norm=summary["lora_delta_norm"],
            promoted=promoted,
            weight_fingerprint=summary["weight_fingerprint"],
            checkpoint_path=str(ckpt_path) if promoted else "rolled_back",
            notes=notes,
        )

        return {
            "version": ver_id,
            "promoted": promoted,
            "trigger": trigger,
            "steps": n_steps,
            "before": before_target,
            "after": after_target,
            "anchor_before": before_anchor,
            "anchor_after": after_anchor,
            "ewc_penalty": round(last_ewc, 5),
            "lora_delta_norm": summary["lora_delta_norm"],
            "weight_fingerprint": summary["weight_fingerprint"],
            "mimic_augmented": len(mimic_trajs),
            "loss_curve": loss_curve,
            "notes": notes,
        }

    def rollback_to_version(self, version: int) -> Dict[str, Any]:
        ckpt = self.ckpt_dir / f"v{version:04d}.pt"
        if not ckpt.exists():
            return {"ok": False, "error": f"Checkpoint v{version:04d} not found."}
        model, meta = ROLLMVLA.load_checkpoint(ckpt, device=self.cfg.device)
        self.model = model
        model.save_checkpoint(self.ckpt_dir / "latest.pt", metadata=meta)
        return {
            "ok": True,
            "restored_version": version,
            "weight_fingerprint": model.weight_fingerprint(),
        }
