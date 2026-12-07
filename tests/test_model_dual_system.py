"""Tests for ROLLM Dual-System VLA neural architecture, LoRA, and EWC."""

from pathlib import Path
import torch

from rollm.config import ModelConfig
from rollm.learning.corpus import build_seed_texts
from rollm.model import EWCLoRARegularizer, ROLLMVLA, RoboticsTokenizer


def test_tokenizer_roundtrip_and_special_tokens() -> None:
    tok = RoboticsTokenizer(target_vocab_size=512).fit(build_seed_texts())
    sample = "<user> pick up red_cube with ros2 nitros <action>"
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id
    assert ids[-1] == tok.eos_id
    decoded = tok.decode(ids, skip_special=True)
    assert "red_cube" in decoded and "nitros" in decoded

    restored = RoboticsTokenizer.from_dict(tok.to_dict())
    assert restored.encode(sample) == tok.encode(sample)


def test_dual_system_forward_action_world_model_and_checkpoint(tmp_path: Path) -> None:
    tok = RoboticsTokenizer(target_vocab_size=400).fit(build_seed_texts())
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2)
    model = ROLLMVLA(cfg, tok)

    img = torch.rand(1, 3, 32, 32)
    state = torch.rand(1, cfg.state_dim)
    ids = torch.tensor([tok.encode("pick up red_cube", add_bos=True)], dtype=torch.long)

    out = model.forward_multimodal(ids, image=img, robot_state=state)
    assert out["logits"].shape == (1, ids.size(1), tok.vocab_size)
    assert out["system2_latent"].shape[2] == cfg.d_model
    assert out["intent_logits"].shape == (1, cfg.num_intents)

    pred = model.predict_action_chunk("pick up red_cube", img[0], state[0])
    assert len(pred["action_chunk"]) == cfg.action_horizon
    assert len(pred["action_chunk"][0]) == cfg.action_dim
    assert 0.0 <= pred["predicted_collision_prob"] <= 1.0

    # Save & reload checkpoint
    ckpt = tmp_path / "rollm_test.pt"
    model.save_checkpoint(ckpt, metadata={"tag": "unit"})
    reloaded, meta = ROLLMVLA.load_checkpoint(ckpt, device="cpu")
    assert meta["tag"] == "unit"
    assert reloaded.weight_fingerprint() == model.weight_fingerprint()


def test_lora_freeze_and_ewc_penalty() -> None:
    tok = RoboticsTokenizer(target_vocab_size=350).fit(build_seed_texts())
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2)
    model = ROLLMVLA(cfg, tok)
    model.system2.freeze_for_lora()

    # Verify base weights are frozen while LoRA adapters are trainable
    for mod in model.system2.lora_modules():
        assert mod.base.weight.requires_grad is False
        assert mod.lora_A is not None and mod.lora_A.requires_grad is True
        assert mod.lora_B is not None and mod.lora_B.requires_grad is True

    ewc = EWCLoRARegularizer(ewc_lambda=25.0)
    ids = torch.tensor([tok.encode("How does NVIDIA GR00T work?")], dtype=torch.long)
    loss, _ = model.language_loss(ids[:, :-1], ids[:, 1:])
    tracked = [(n, p) for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    stats = ewc.update_fisher(model, tracked, [loss])
    assert stats["tracked_params"] > 0
    assert float(ewc.penalty(model).item()) == 0.0

    # Perturb LoRA weights and verify EWC penalty becomes strictly positive
    with torch.no_grad():
        for _, p in tracked:
            p.add_(0.2)
    assert float(ewc.penalty(model).item()) > 0.0
