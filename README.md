# ROLLM — Robotics Operating Large Language Model

**ROLLM** is a PyTorch **Dual-System Vision-Language-Action (VLA) Robotics LLM** with a built-in **Chatbot (Web Workbench + CLI)**, **autonomous sandbox-verified self-healing code**, **NVIDIA Eureka-inspired controller evolution**, and **continual EWC-LoRA weight improvement over time**.

Its architecture translates core Physical AI ideas from **NVIDIA Isaac GR00T (N1–N1.7)**, **NVIDIA Cosmos (Predict / Transfer / Reason)**, **NVIDIA Isaac ROS (NITROS, Perceptor, FoundationPose, cuMotion)**, and **NVIDIA Research Eureka / Voyager** into a self-contained, runnable codebase that runs cleanly on CPU and scales automatically to NVIDIA CUDA GPUs.

> Read the full technical survey in [`docs/RESEARCH_NVIDIA_ROBOTICS_LLM_OS.md`](docs/RESEARCH_NVIDIA_ROBOTICS_LLM_OS.md).

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│                  ROLLM Chatbot (Web UI + Terminal CLI)               │
│  Natural Language · RGB Camera Frames · Feedback (👍/👎/Teach)        │
└───────────────────────────────┬──────────────────────────────────────┘
                                │
        ┌───────────────────────┴────────────────────────┐
        ▼                                                ▼
┌────────────────────────────────────────┐  ┌──────────────────────────┐
│   System 2: Deliberative VLM Backbone  │  │  Self-Healing & Eureka   │
│  (GR00T / Cosmos-Reason inspired)      │  │  (Eureka / Voyager)      │
│  • VisionPatchEncoder (RGB -> tokens)  │  │  • AST Static Safety     │
│  • Causal Transformer (RoPE, GQA,      │  │  • Isolated Sandbox      │
│    RMSNorm, SwiGLU + LoRA Adapters)    │  │  • Patch Synthesis &     │
│  • Intent Router + Semantic Embeddings │  │    Atomic Apply/Rollback │
└──────────────┬─────────────────────────┘  │  • Evolutionary Reward/  │
               │ intermediate latents       │    Controller Search     │
               ▼                            └────────────┬─────────────┘
┌────────────────────────────────────────┐               │ verified fixes
│ System 1: Rectified Flow-Matching Head │               ▼
│  (GR00T DiT / Flow-Matching Policy)    │  ┌──────────────────────────┐
│  • AdaLN DiT Velocity Network          │  │ Continual Weight Engine  │
│  • RK2 ODE continuous action chunks    │  │  • EWC-LoRA (Fisher)     │
└──────────────┬─────────────────────────┘  │  • Reward-Weighted SFT & │
               │                            │    Preference Margin     │
               ▼                            │  • GR00T-Mimic Synthetic │
┌────────────────────────────────────────┐  │    Trajectory Multiplier │
│ Cosmos-Predict World Model & NITROS OS │  │  • Canary Validation Gate│
│  • Forward state/reward/collision pred │  │  • Versioned Checkpoints │
│  • Residual surprise novelty detector  │  └──────────────────────────┘
│  • NITROS Zero-Copy ROS 2 Topic Bus    │
│  • Perceptor + FoundationPose Sim      │
└────────────────────────────────────────┘
```

---

## Key Capabilities

1. **Human-Brain Multi-Timescale VLA + Instant Movement-Only ROS 2 Model (`rollm/model/` & `rollm/os_bridge/`)**
   - **Prefrontal System 2 (`System2RoboticsLLM`)**: Multimodal causal Transformer (`RoPE`, `RMSNorm`, `SwiGLU`, `Grouped-Query Attention`) with **`LoRALinear`** adapters, intent routing, and language reasoning (~2–10 Hz, never blocks motors).
   - **Async Vision Cortex (`VisionPatchEncoder` + `PerceptorVisionPipeline`)**: Decoupled RGB perception (~10–30 Hz) updating compact metric object & obstacle beliefs so heavy vision never stalls real-time motion.
   - **Dedicated Movement-Only ROS 2 Neural Model (`MotionOnlyROS2Model`)**: ~24K-parameter movement-only neural model embedding ROS 2 `Nav2` / `cuMotion` / `ros2_control` logic purely on 20D invariant kinematics for **< 0.5 ms (2,000+ Hz)** instant neural inference, distilled from ROS 2 trajectories with built-in LoRA adapters.
   - **System 1 Flow-Matching Head (`System1FlowActionHead`) & Cosmos World Model (`LatentWorldModel`)**: Rectified flow-matching continuous action chunking + forward state/reward/collision prediction & novelty surprise detection.
   - **6-Layer Spinal CBF Safety Guard (`MovementSafetyGuard`, < 0.2 ms)**: Enforces NaN/Inf sanitization, real-time latency watchdog, velocity & acceleration/jerk limits, geofence barrier, Control Barrier Function (CBF) obstacle projection, and imminent-impact E-STOP retreat on every LLM movement decision.

2. **Continual Self-Improving Weights (`rollm/learning/`)**
   - **SQLite Prioritized Experience Replay**: Logs chat turns, user 👍/👎 feedback, explicit corrections (`teach: Q => A`), simulator rollouts, and verified self-healed code patches.
   - **GR00T-Mimic Augmentation**: Multiplies successful trajectories with coherent spatial shifts and instruction paraphrases.
   - **EWC-LoRA + Canary Validation Gate**: Adapts LoRA, System 1, and World Model weights with diagonal Fisher Information regularization to prevent catastrophic forgetting; promotes versioned `.pt` checkpoints only when target loss improves safely without anchor regression, with one-command rollback.

3. **Autonomous Self-Healing Code & Eureka Evolution (`rollm/self_heal/`)**
   - **Static AST Safety Validator**: Blocks syntax errors, path escapes, and unsafe imports/calls (`subprocess`, `eval`, `exec`, etc.).
   - **Isolated Sandbox Verifier**: Tests every candidate patch inside a temporary copy of the codebase with runtime kinematic invariants and `pytest` before touching live files.
   - **Live Self-Heal Loop**: Detects bugs (e.g., inverted steering, `ZeroDivisionError`, missing joint clamps, `NameError`, `SyntaxError`), patches atomically with timestamped backups + rollback, and adds every verified fix back to the replay buffer so weights learn from repairs.
   - **Eureka Skill Evolver**: Evolves controller & reward shaping parameters across generations in simulation, verifying improvements in the sandbox.

4. **Robotics OS Middleware & Simulator (`rollm/os_bridge/`)**
   - **NITROS-Inspired Topic Bus**: Zero-copy typed pub/sub (`RELIABLE` / `BEST_EFFORT`, `TRANSIENT_LOCAL`) on standard ROS 2 topics (`/camera/rgb`, `/robot/state`, `/cmd_vel`, `/perception/poses`, `/safety/events`) with an optional `rclpy` bridge for Ubuntu/Jetson robots.
   - **Perceptor Vision + Interactive Simulator**: Synthetic RGB camera rendering, object pose/bbox detection, 8×8 `nvblox`-style occupancy grid, and collision-checked pick-and-place physics.

---

## Quickstart

```bash
pip install -e ".[dev]"

# Run the full pytest test suite
pytest

# Launch the interactive Web Chatbot & Live Robotics Workbench
python3 -m rollm serve --host 127.0.0.1 --port 8080

# Or launch the terminal Robotics Chatbot CLI
python3 -m rollm chat

# Or run an end-to-end terminal showcase (VLA + Vision + Self-Heal + EWC-LoRA)
python3 -m rollm demo

# Launch the Toto Jetson Orin Nano 8GB Sidecar Bridge (SHADOW mode, dry-run hardware by default)
./scripts/orin_nano_8gb_launch.sh

# Or launch manually with live ROS 2 rclpy + Feetech STS3250 serial bus
python3 -m rollm toto-serve --port 8449 --orin-ram 8 --mode SHADOW --upstream-toto http://127.0.0.1:8448 --sts-port /dev/ttyUSB0 --enable-hardware

# Distill TotoMotionModel from real binary-CDR ROS 2 rosbag2 (.db3 / .mcap), shadow logs (.jsonl), and LeRobot puppets (.json)
python3 -m rollm toto-distill --input .rollm_state/toto_recordings /path/to/toto_bag.mcap --out-ts .rollm_state/toto_motion_orin_nano.pt

# Install as an auto-starting Jetson Orin Nano 8GB systemd service (add --with-qwen35 to also run Qwen3.5-4B on :8000)
sudo ./scripts/install_orin_nano_systemd.sh
```

### Toto Robot Integration (`rollm/toto/`) & Qwen 4 / Qwen 3.5 Edge Profiles
ROLLM includes a drop-in Jetson Orin `:8448` adapter matching `TotoRobotBridge.kt` (`/api/meowmba/speech`, `/api/meowmba/telemetry`, `/api/meowmba/intent`, `/api/meowmba/control`, `/api/meowmba/control/stop`, `/api/toto/rollm/sleep-train`), a **10-layer `TotoSafetyGuard`** (Wheel Tether, VL53L5CX 8×8 ToF CBF & cliff E-STOP, SPRacingF3 IMU tip guard, `screen_guard`/lease interlock, V14 `STS3250` `-165°..+5°` & auto-park `[0, 0, 25, 5, 0, 90]`), and `LEGACY → SHADOW → NEURAL` rollout arbitration.

| Toto Hardware Tier | Recommended System 2 LLM (`TOTO_LLM_MODEL`) | Quant / VRAM | Motor Loop Impact |
| :--- | :--- | :--- | :--- |
| **Jetson AGX Orin 64GB / Thor** | **`Qwen/Qwen4-35B-A3B`** (`reasoning_effort="off"`/`"low"`) | Q4_K_M (~26 GB) | **None** — decoupled `< 0.5 ms` `TotoMotionModel` |
| **Jetson Orin NX 16GB** | **`Qwen/Qwen3.5-9B`** | W4A16 (~6.5 GB) | **None** (Qwen4-35B-A3B would OOM on 16GB) |
| **Jetson Orin Nano 8GB** | **`Qwen/Qwen3.5-4B`** or **`Cosmos-Reason2-2B`** | W4A16 (~3.2 GB) | **None** |
| **MagSafe iPhone (Offline)** | **`Qwen/Qwen3.5-0.8B`** (upgrade over Qwen3-0.6B) | Q4_K_M (~1.2 GB) | On-device fallback |

### Optional External Coding / System 2 LLM Hooks
Point Toto's System 2 speech lane at a local `llama.cpp` (`>= b12969` for Qwen 4), `vLLM`, or `Ollama` server on Orin:

```bash
export TOTO_LLM_URL="http://127.0.0.1:8000/v1/chat/completions"
export TOTO_LLM_MODEL="Qwen/Qwen4-35B-A3B"
export TOTO_LLM_REASONING_EFFORT="off"
```

For open-ended code repairs beyond ROLLM's built-in AST & robotics repair synthesizers:

```bash
export ROLLM_EXTERNAL_LLM_URL="https://api.openai.com/v1/chat/completions"
export ROLLM_EXTERNAL_LLM_API_KEY="your-key"
export ROLLM_EXTERNAL_LLM_MODEL="gpt-4o-mini"
```
