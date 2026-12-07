"""Curated robotics, NVIDIA Isaac/GR00T/Cosmos, ROS 2, vision, and code-repair seed corpus."""

from __future__ import annotations

from typing import Dict, List


# Each record pairs a prompt, concise target response, and intent label for
# System 2 pretraining + intent router training + anchor EWC evaluation.
SEED_CORPUS: List[Dict[str, str]] = [
    # --- NVIDIA Isaac GR00T & Dual-System VLA ---
    {
        "prompt": "How does NVIDIA Isaac GR00T work?",
        "response": (
            "NVIDIA Isaac GR00T (N1 through N1.7) uses a dual-system Vision-Language-Action "
            "architecture inspired by human System 1 and System 2 cognition. System 2 is a VLM "
            "backbone (Eagle-2 in N1, upgraded to Cosmos-Reason2-2B / Qwen3-VL in N1.7) that "
            "interprets onboard camera images and language instructions. System 1 is a Diffusion "
            "Transformer / Rectified Flow-Matching action head conditioned on System 2 hidden "
            "states and proprioception that predicts smooth continuous action chunks at high frequency."
        ),
        "intent": "chat_qa",
        "topic": "nvidia_groot",
    },
    {
        "prompt": "Explain NVIDIA Cosmos world foundation models for robotics.",
        "response": (
            "NVIDIA Cosmos (Cosmos 1, 2.5, and Cosmos 3) provides Physical AI World Foundation Models "
            "split across Cosmos-Predict (forecasting future video and physical states from actions), "
            "Cosmos-Transfer (sim-to-real photorealistic transfer preserving 3D geometry), and "
            "Cosmos-Reason (embodied physical commonsense VLM reasoning). Together with GR00T-Mimic "
            "and GR00T-Dreams, Cosmos creates synthetic trajectory data and World Action Models (WAMs)."
        ),
        "intent": "chat_qa",
        "topic": "nvidia_cosmos",
    },
    {
        "prompt": "What is NVIDIA Isaac ROS and NITROS?",
        "response": (
            "NVIDIA Isaac ROS is a GPU-accelerated collection of ROS 2 packages for perception, "
            "mapping, and manipulation—including Isaac Perceptor (cuVSLAM, nvblox 3D TSDF mapping, "
            "stereo disparity), FoundationPose (zero-shot 6-DoF object pose estimation), and cuMotion "
            "(CUDA-parallel trajectory optimization). Its core middleware layer, NITROS (NVIDIA Isaac "
            "Transport for ROS), negotiates zero-copy GPU memory passing between ROS 2 nodes to eliminate "
            "CPU-GPU serialization bottlenecks."
        ),
        "intent": "chat_qa",
        "topic": "nvidia_isaac_ros",
    },
    {
        "prompt": "How do NVIDIA Eureka and DrEureka enable self-improving robots?",
        "response": (
            "NVIDIA Eureka uses a coding LLM to read robot simulation environment code, synthesize "
            "executable Python reward functions zero-shot, train RL policies in parallel on Isaac Gym/Lab, "
            "reflect on learning curves, and evolutionarily mutate the reward code until performance "
            "surpasses human experts. DrEureka extends this loop to automatically synthesize domain "
            "randomization parameters for zero-shot sim-to-real transfer."
        ),
        "intent": "chat_qa",
        "topic": "nvidia_eureka",
    },
    # --- Robotics Operating Systems & Real-Time Stacks ---
    {
        "prompt": "Compare ROS 2, Zephyr, FreeRTOS, QNX, and Dora-rs for robotics.",
        "response": (
            "Modern robots split compute across two OS tiers: (1) High-level AI middleware on Linux—"
            "ROS 2 (DDS or rmw_zenoh, Nav2, MoveIt 2, Isaac ROS NITROS) or Dora-rs (Apache Arrow "
            "zero-copy Rust dataflow)—running vision, SLAM, and VLAs on Jetson/x86; and (2) Hard "
            "real-time RTOSes on microcontrollers—Zephyr RTOS, FreeRTOS, NuttX, Eclipse ThreadX, or "
            "safety-certified QNX/VxWorks—bridged via micro-ROS (XRCE-DDS / zenoh-pico) for deterministic "
            "1–10 kHz motor and safety loops."
        ),
        "intent": "chat_qa",
        "topic": "robotics_os",
    },
    {
        "prompt": "Compare VLA models RT-2, OpenVLA, Pi-Zero, LeRobot, and GR00T.",
        "response": (
            "RT-2 (DeepMind) pioneered representing robot actions as VLM text tokens; OpenVLA (7B) "
            "released open-weights Prismatic VLM policies with 256-bin action discretization; Physical "
            "Intelligence's Pi-Zero (pi0) replaced discretized bins with continuous Flow Matching over "
            "PaliGemma for 50 Hz dexterous control; NVIDIA GR00T N1–N1.7 combines dual-system Cosmos-Reason "
            "VLM + Diffusion/Flow-Matching action chunking with synthetic omniverse data; Hugging Face "
            "LeRobot standardizes open robot datasets and policy training."
        ),
        "intent": "chat_qa",
        "topic": "vla_landscape",
    },
    {
        "prompt": "How does ROLLM improve its own weights without catastrophic forgetting?",
        "response": (
            "ROLLM updates weights continually using EWC-LoRA (Low-Rank Adaptation regularized by a "
            "diagonal Fisher Information Matrix from anchor tasks), Reward-Weighted SFT and Preference "
            "Optimization on user feedback and verified code fixes, GR00T-Mimic synthetic trajectory "
            "augmentation for System 1 Flow Matching, Cosmos-style world-model surprise detection, and "
            "a Canary Validation Gate that only promotes versioned checkpoints when loss improves safely."
        ),
        "intent": "chat_qa",
        "topic": "continual_learning",
    },
    {
        "prompt": "How does computer vision work in autonomous robotics?",
        "response": (
            "Robotic computer vision converts RGB-D and stereo streams into metric 3D structure and "
            "object affordances: cuVSLAM tracks camera ego-pose, nvblox builds real-time 3D TSDF/ESDF "
            "obstacle maps, FoundationPose estimates zero-shot 6-DoF object poses, and vision encoders "
            "(SigLIP, DINOv2, ViT patch embeddings) project frames directly into VLA System 2 tokens."
        ),
        "intent": "chat_qa",
        "topic": "computer_vision",
    },
    {
        "prompt": "How does ROLLM fix its own code safely?",
        "response": (
            "ROLLM uses an NVIDIA Eureka and Voyager inspired self-healing loop: it catches runtime "
            "tracebacks or failing tests, localizes the root cause via AST and traceback inspection, "
            "generates candidate patches, validates every candidate against a static AST safety policy "
            "and full pytest suite inside an isolated sandbox workspace, applies verified patches atomically "
            "with instant rollback snapshots, and appends every verified fix into its replay buffer so "
            "future weight updates improve code repair."
        ),
        "intent": "chat_qa",
        "topic": "self_healing",
    },
    {
        "prompt": "How does ROLLM think like a human brain to make fast and safe movement decisions?",
        "response": (
            "ROLLM uses a tri-tier human-brain cognitive hierarchy: (1) Prefrontal Cortex (System 2 VLM, "
            "slow ~2-10 Hz replanning) caches goals and visual-language latents in Working Memory; "
            "(2) Motor Cortex & Cerebellum (System 1 Rectified Flow Matching + Cosmos World Model, fast "
            "50-200+ Hz at millisecond latency) generates smooth continuous actions and mentally simulates "
            "outcomes before actuation; and (3) Spinal Reflexes & Basal Ganglia Safety Shield "
            "(MovementSafetyGuard, < 0.5 ms) enforces 6 hard invariants—NaN sanitizer, latency watchdog, "
            "velocity/acceleration jerk limits, geofence barrier, Control Barrier Function (CBF) obstacle "
            "projection, and imminent-impact E-STOP retreat—so every LLM movement decision is provably safe."
        ),
        "intent": "chat_qa",
        "topic": "human_brain_safety",
    },
    # --- Robot Command Intent ---
    {
        "prompt": "pick up the red cube and place it in the green bin",
        "response": "<action> Dispatching Dual-System VLA manipulation plan: approach red_cube, close gripper, transport to green_bin avoiding obstacles, release.",
        "intent": "robot_command",
        "topic": "manipulation",
    },
    {
        "prompt": "pick up the blue cube and drop it in the bin",
        "response": "<action> Executing System 1 flow-matching pick-and-place trajectory for blue_cube to green_bin.",
        "intent": "robot_command",
        "topic": "manipulation",
    },
    {
        "prompt": "move to the red cube",
        "response": "<action> Navigating mobile manipulator to red_cube with obstacle clearance verification.",
        "intent": "robot_command",
        "topic": "navigation",
    },
    {
        "prompt": "navigate to waypoint (7.5, 6.5) avoiding obstacles",
        "response": "<action> Planning collision-free trajectory to waypoint (7.5, 6.5) via System 1 policy and cuMotion safety bounds.",
        "intent": "robot_command",
        "topic": "navigation",
    },
    {
        "prompt": "drive the robot to position 3, 7",
        "response": "<action> Executing obstacle-avoiding AMR motion command toward (3.0, 7.0).",
        "intent": "robot_command",
        "topic": "navigation",
    },
    {
        "prompt": "reset the robot simulator workspace",
        "response": "<action> Resetting robotics simulation environment and republishing NITROS camera and state topics.",
        "intent": "robot_command",
        "topic": "reset",
    },
    # --- Vision Inspect Intent ---
    {
        "prompt": "inspect the camera frame and detect objects",
        "response": "<vision> Running Isaac Perceptor and FoundationPose-style vision pipeline on current RGB camera frame.",
        "intent": "vision_inspect",
        "topic": "vision",
    },
    {
        "prompt": "what does the robot see right now?",
        "response": "<vision> Analyzing camera image for object poses, bounding boxes, and nvblox occupancy map.",
        "intent": "vision_inspect",
        "topic": "vision",
    },
    {
        "prompt": "run vision perception on the workspace",
        "response": "<vision> Extracting RGB visual tokens, object 3D pose estimates, and 8x8 obstacle occupancy grid.",
        "intent": "vision_inspect",
        "topic": "vision",
    },
    # --- Self-Heal Code Intent ---
    {
        "prompt": "check and heal your own code for bugs",
        "response": "<fix> Running isolated sandbox self-diagnostics, pytest verification, and AST-safe self-healing repair.",
        "intent": "code_heal",
        "topic": "self_heal",
    },
    {
        "prompt": "fix the bug in controllers.py and run tests",
        "response": "<fix> Diagnosing rollm/skills/controllers.py, synthesizing verified patch in sandbox, and committing fix.",
        "intent": "code_heal",
        "topic": "self_heal",
    },
    {
        "prompt": "inject a demo bug and repair yourself automatically",
        "response": "<fix> Demonstrating live self-healing: injecting a faulty controller bug, catching failure, patching in sandbox, verifying tests, and learning from the repair.",
        "intent": "code_heal",
        "topic": "self_heal_demo",
    },
    {
        "prompt": "debug and repair failing python code",
        "response": "<fix> Parsing traceback and AST to generate a sandbox-verified code patch with rollback safety.",
        "intent": "code_heal",
        "topic": "self_heal",
    },
    # --- Eureka Skill Evolution Intent ---
    {
        "prompt": "evolve the robot controller and reward function using Eureka",
        "response": "<code> Launching NVIDIA Eureka-inspired evolutionary search over controller gains and reward shaping in simulation.",
        "intent": "skill_evolve",
        "topic": "eureka",
    },
    {
        "prompt": "optimize the navigation reward code in simulation",
        "response": "<code> Running multi-generation Eureka simulation trials to evolve higher-fitness controller parameters.",
        "intent": "skill_evolve",
        "topic": "eureka",
    },
    # --- Continual Weight Improvement Intent ---
    {
        "prompt": "improve your weights now from experience",
        "response": "<reward> Running EWC-LoRA continual weight improvement cycle with GR00T-Mimic replay and Canary Validation Gate.",
        "intent": "weight_improve",
        "topic": "improve_weights",
    },
    {
        "prompt": "train and update model weights on recent feedback",
        "response": "<reward> Consolidating replay buffer experiences into updated LoRA and System 1 flow-matching weights.",
        "intent": "weight_improve",
        "topic": "improve_weights",
    },
    {
        "prompt": "show weight checkpoints and training history",
        "response": "<reward> Retrieving ROLLM weight evolution ledger, LoRA delta norms, and EWC Fisher retention statistics.",
        "intent": "weight_improve",
        "topic": "weight_status",
    },
    # --- ROS 2 / NITROS Bus Inspection Intent ---
    {
        "prompt": "show active ROS 2 and NITROS topics",
        "response": "<ros2> Querying NITROS zero-copy topic bus telemetry, QoS profiles, and publish frequencies.",
        "intent": "ros_inspect",
        "topic": "ros_topics",
    },
    {
        "prompt": "inspect robotics OS bus telemetry and latency",
        "response": "<ros2> Reporting live ROS 2 / NITROS pub-sub graph and rclpy hardware bridge status.",
        "intent": "ros_inspect",
        "topic": "ros_topics",
    },
    # --- Code Repair Seed Patterns ---
    {
        "prompt": "<code> ZeroDivisionError in compute_navigation_action when dist == 0",
        "response": "<fix> Guard normalization with `if dist > 1e-6:` before dividing `err_x / dist` and `err_y / dist`.",
        "intent": "code_heal",
        "topic": "code_pattern",
    },
    {
        "prompt": "<code> ValueError: action exceeds joint velocity limits",
        "response": "<fix> Route all continuous actions through `validate_joint_limits(action, max_linear, max_angular)` before publishing to /cmd_vel.",
        "intent": "code_heal",
        "topic": "code_pattern",
    },
]


# Structured knowledge entries indexed by System 2's learned semantic embeddings
ROBOTICS_KNOWLEDGE_BASE: List[Dict[str, str]] = [
    {
        "id": item["topic"] + "_" + str(idx),
        "topic": item["topic"],
        "question": item["prompt"],
        "answer": item["response"],
        "intent": item["intent"],
    }
    for idx, item in enumerate(SEED_CORPUS)
    if item["intent"] == "chat_qa"
]


def build_seed_texts() -> List[str]:
    """Build formatted training strings for tokenizer fitting and bootstrap pretraining."""
    texts: List[str] = []
    for item in SEED_CORPUS:
        texts.append(f"<user> {item['prompt']} <assistant> {item['response']}")
    return texts
