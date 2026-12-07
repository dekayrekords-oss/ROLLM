"""Interactive Terminal Chatbot CLI for ROLLM."""

from __future__ import annotations

from rollm.chatbot.engine import ROLLMChatbotEngine


def run_cli_chat(auto_improve: bool = True) -> None:
    print("Initializing ROLLM Dual-System Robotics LLM...")
    engine = ROLLMChatbotEngine()
    init = engine.initialize()
    ms = init["model_summary"]
    print(
        f"ROLLM ready on {init['device']} | params={ms['total_params']:,} "
        f"(LoRA={ms['lora_params']:,}) | fingerprint={ms['weight_fingerprint']}"
    )
    print(
        "Commands: type natural language, or /vision, /heal, /evolve, /improve, /ros, /good, /bad, /fix <correction>, /quit\n"
    )
    last_exp_id = None

    while True:
        try:
            user_input = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nShutting down ROLLM.")
            break
        if not user_input:
            continue
        if user_input.lower() in ("/quit", "/exit", "quit", "exit"):
            print("Goodbye.")
            break
        if user_input.lower() == "/good" and last_exp_id is not None:
            fb = engine.record_feedback(last_exp_id, rating=1, trigger_improve=False)
            print(f"[feedback] Saved positive reward for #{last_exp_id} (replay={fb['replay_counts']})\n")
            continue
        if user_input.lower() == "/bad" and last_exp_id is not None:
            fb = engine.record_feedback(last_exp_id, rating=-1, trigger_improve=False)
            print(f"[feedback] Saved negative preference for #{last_exp_id} (replay={fb['replay_counts']})\n")
            continue
        if user_input.lower().startswith("/fix ") and last_exp_id is not None:
            corr = user_input[5:].strip()
            fb = engine.record_feedback(
                last_exp_id, rating=1, corrected_response=corr, trigger_improve=True
            )
            upd = fb.get("weight_update") or {}
            print(
                f"[learned] Updated #{last_exp_id} and trained weights "
                f"(promoted={upd.get('promoted')}, fp={upd.get('weight_fingerprint')})\n"
            )
            continue

        out = engine.chat(user_input, auto_improve_if_ready=auto_improve)
        last_exp_id = out["experience_id"]
        print(
            f"\nrollm [{out['intent']} | conf={out['neural_confidence']:.2f} | fp={out['model_summary']['weight_fingerprint']}]:\n"
            f"{out['reply']}"
        )
        if out.get("auto_weight_update"):
            upd = out["auto_weight_update"]
            print(
                f"\n[auto-improve] Triggered {upd['trigger']} -> v{upd['version']} "
                f"(promoted={upd['promoted']}, LM {upd['before']['lm_loss']}->{upd['after']['lm_loss']})"
            )
        print()
