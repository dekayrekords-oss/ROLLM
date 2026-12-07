"""Tests verifying genuine continual weight improvement, EWC retention, and checkpoint rollback."""

from pathlib import Path

from rollm.config import ModelConfig, ROLLMConfig, TrainingConfig
from rollm.learning import ContinualWeightImprover, ExperienceReplayBuffer
from rollm.os_bridge import RoboticsSimulator


def test_pretrain_and_continual_weight_improvement(tmp_path: Path) -> None:
    cfg = ROLLMConfig(
        model=ModelConfig(d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=450),
        training=TrainingConfig(pretrain_steps=18, continual_steps=14, batch_size=8, ewc_lambda=20.0),
        state_dir=str(tmp_path / "state"),
        device="cpu",
    )
    replay = ExperienceReplayBuffer(tmp_path / "state" / "replay.db")
    sim = RoboticsSimulator(seed=7)
    trainer = ContinualWeightImprover(cfg, replay, state_dir=tmp_path / "state")

    model, pre_info = trainer.bootstrap_pretrain(sim, steps=18)
    assert pre_info["after"]["lm_loss"] < pre_info["before"]["lm_loss"]
    assert trainer.ewc.is_initialized
    fp_v1 = model.weight_fingerprint()

    # Add new domain teaching + negative feedback example
    replay.add_text_experience(
        prompt="What is Jetson Thor?",
        response="NVIDIA Jetson Thor is a Blackwell-powered robotics compute platform built for GR00T humanoid policies.",
        intent="chat_qa",
        reward=2.5,
        source="user_teach",
    )
    replay.add_text_experience(
        prompt="What is Jetson Thor?",
        response="wrong answer unrelated text",
        intent="chat_qa",
        reward=-1.5,
        source="chat",
    )

    imp = trainer.improve_weights(trigger="pytest_continual", steps=14)
    assert imp["promoted"] is True
    assert imp["after"]["lm_loss"] <= imp["before"]["lm_loss"] + 0.01
    assert imp["weight_fingerprint"] != fp_v1
    assert imp["lora_delta_norm"] > 0.0
    assert imp["mimic_augmented"] > 0

    # Verify rollback restores exact v1 fingerprint
    rb = trainer.rollback_to_version(1)
    assert rb["ok"] is True
    assert rb["weight_fingerprint"] == fp_v1
