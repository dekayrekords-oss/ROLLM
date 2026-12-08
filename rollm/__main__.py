"""Unified CLI entrypoint for ROLLM (`python -m rollm <command>`)."""

from __future__ import annotations

import argparse
import json
import uvicorn

from rollm.chatbot.cli import run_cli_chat
from rollm.chatbot.engine import ROLLMChatbotEngine
from rollm.chatbot.server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rollm",
        description="ROLLM: Self-Healing, Continually Learning Dual-System Robotics LLM",
    )
    sub = parser.add_subparsers(dest="command", required=False)

    sub.add_parser("chat", help="Launch interactive terminal Robotics Chatbot")

    p_serve = sub.add_parser("serve", help="Launch FastAPI Robotics Chatbot Web UI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)

    p_pre = sub.add_parser("pretrain", help="Bootstrap-pretrain Dual-System ROLLM v0001")
    p_pre.add_argument("--steps", type=int, default=80)

    p_imp = sub.add_parser("improve", help="Run EWC-LoRA continual weight improvement cycle")
    p_imp.add_argument("--steps", type=int, default=25)

    p_heal = sub.add_parser("heal", help="Diagnose & self-heal controllers (or run live demo)")
    p_heal.add_argument("--demo", action="store_true", help="Inject a reversible bug and heal it live")
    p_heal.add_argument(
        "--fault",
        default="inverted_steering",
        choices=["inverted_steering", "zero_division", "unclamped_velocity"],
    )

    sub.add_parser("evolve", help="Run NVIDIA Eureka-inspired simulation skill evolution")
    sub.add_parser("safety-test", help="Stress-test the 6-layer MovementSafetyGuard (CBF + E-STOP)")
    p_toto = sub.add_parser("toto-serve", help="Launch Toto Jetson Orin Bridge + ROLLM")
    p_toto.add_argument("--host", default="0.0.0.0")
    p_toto.add_argument("--port", type=int, default=8448)
    p_toto.add_argument("--orin-ram", type=int, default=8, help="Jetson Orin RAM in GB (8, 16, or 64)")
    p_toto.add_argument("--mode", default="SHADOW", choices=["LEGACY", "SHADOW", "NEURAL"])
    p_toto.add_argument("--sts-port", default="/dev/ttyUSB0", help="Feetech STS3250 serial device")
    p_toto.add_argument("--upstream-toto", default="", help="Optional existing Toto :8448 URL for sidecar proxy mode")
    p_toto.add_argument("--enable-hardware", action="store_true", help="Energize live rclpy + STS3250 serial bus (default: dry-run)")

    p_dist = sub.add_parser("toto-distill", help="Distill TotoMotionModel from rosbag2 (.db3), shadow JSONL, and LeRobot puppets")
    p_dist.add_argument("--input", nargs="+", required=True, help="One or more paths to .db3, .jsonl, .json, or recording directories")
    p_dist.add_argument("--epochs", type=int, default=24)
    p_dist.add_argument("--safety-anchors", type=int, default=800)
    p_dist.add_argument("--out-ts", default=".rollm_state/toto_motion_orin_nano.pt", help="Output TorchScript path")

    sub.add_parser("demo", help="Run full end-to-end verification showcase in terminal")

    args = parser.parse_args()
    cmd = args.command or "chat"

    if cmd == "chat":
        run_cli_chat()
    elif cmd == "serve":
        app = create_app()
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    elif cmd == "toto-serve":
        from rollm.toto import NeuralMode, TotoHardwareConfig, TotoOrinRuntime, create_toto_app

        hw = TotoHardwareConfig(orin_port=args.port, orin_ram_gb=args.orin_ram)
        rt = TotoOrinRuntime(
            hw_cfg=hw,
            initial_mode=NeuralMode(args.mode),
            sts_port=args.sts_port,
            enable_hardware=args.enable_hardware,
            upstream_url=args.upstream_toto or None,
        )
        app = create_toto_app(runtime=rt)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    elif cmd == "toto-distill":
        from pathlib import Path
        from rollm.toto import TotoHardwareConfig, TotoMotionModel, distill_toto_from_real_data

        model = TotoMotionModel()
        stats = distill_toto_from_real_data(
            model=model,
            input_paths=[Path(p) for p in args.input],
            cfg=TotoHardwareConfig(orin_ram_gb=8),
            safety_anchor_samples=args.safety_anchors,
            epochs=args.epochs,
            export_torchscript_path=Path(args.out_ts),
        )
        print(json.dumps(stats, indent=2))
    elif cmd == "pretrain":
        eng = ROLLMChatbotEngine()
        _, info = eng.trainer.bootstrap_pretrain(eng.sim, steps=args.steps)
        print(json.dumps(info, indent=2))
    elif cmd == "improve":
        eng = ROLLMChatbotEngine()
        eng.initialize()
        res = eng.trainer.improve_weights(trigger="cli_manual", steps=args.steps)
        print(json.dumps({k: v for k, v in res.items() if k != "loss_curve"}, indent=2))
    elif cmd == "heal":
        eng = ROLLMChatbotEngine()
        eng.initialize()
        res = (
            eng.healer.run_live_self_heal_demo(fault_mode=args.fault)
            if args.demo
            else eng.healer.heal_file("rollm/skills/controllers.py")
        )
        print(json.dumps(res, indent=2))
    elif cmd == "evolve":
        eng = ROLLMChatbotEngine()
        eng.initialize()
        res = eng.evolver.evolve()
        print(json.dumps(res, indent=2))
    elif cmd == "safety-test":
        eng = ROLLMChatbotEngine()
        eng.initialize()
        obs = [(o.x, o.y, o.radius) for o in eng.sim.obstacles]
        print(json.dumps(eng.safety_guard.run_stress_test(obs), indent=2))
    elif cmd == "demo":
        eng = ROLLMChatbotEngine()
        init = eng.initialize()
        print("=== 1. ROLLM DUAL-SYSTEM VLA INITIALIZED ===")
        print(json.dumps(init["model_summary"], indent=2))
        print("\n=== 2. CHATBOT Q&A (NVIDIA GR00T + HUMAN-BRAIN MOTOR CORTEX) ===")
        r1 = eng.chat("How does ROLLM think like a human brain to make fast and safe movement decisions?")
        print(r1["reply"])
        print("\n=== 3. HUMAN-BRAIN FAST VLA PICK-AND-PLACE WITH CBF SAFETY GUARD ===")
        r2 = eng.chat("pick up the red cube and place it in the green bin")
        print(r2["reply"])
        print("\n=== 4. 6-LAYER MOVEMENT SAFETY GUARD STRESS TEST ===")
        r_saf = eng.chat("test safety guard against obstacle collision")
        print(r_saf["reply"])
        print("\n=== 5. LIVE SELF-HEALING CODE DEMO ===")
        r3 = eng.chat("inject a demo bug and repair yourself automatically")
        print(r3["reply"])
        print("\n=== 6. CONTINUAL EWC-LoRA WEIGHT IMPROVEMENT ===")
        r4 = eng.chat("improve your weights now")
        print(r4["reply"])


if __name__ == "__main__":
    main()
