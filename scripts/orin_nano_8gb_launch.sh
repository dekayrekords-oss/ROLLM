#!/usr/bin/env bash
# ROLLM + Toto Launch Script tuned for NVIDIA Jetson Orin Nano 8GB
# Runs ROLLM as a safe SHADOW-mode sidecar on :8449 alongside Toto's existing :8448 service
# (or standalone on :8448 if UPSTREAM_TOTO is unset).
set -euo pipefail

# --- Orin Nano 8GB Memory & Thread Discipline ---
export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:64"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

# --- System 2 Edge LLM Choice for 8GB Unified Memory ---
# Recommended on Orin Nano 8GB: Qwen3.5-4B (Q4_K_M, ~3.0GB) or Qwen3.5-0.8B (~1.2GB if Kinect+depth active)
# Do NOT load Qwen4-35B-A3B on 8GB Orin Nano (requires ~26GB RAM).
export TOTO_LLM_MODEL="${TOTO_LLM_MODEL:-Qwen/Qwen3.5-4B}"
export TOTO_LLM_REASONING_EFFORT="${TOTO_LLM_REASONING_EFFORT:-off}"
# Point to local llama-server / Ollama / vLLM if running on Orin Nano:
#   llama-server -hf Qwen/Qwen3.5-4B-GGUF:Q4_K_M --port 8000 --ctx-size 4096 --n-gpu-layers 99 --cache-type-k q8_0 --cache-type-v q8_0
export TOTO_LLM_URL="${TOTO_LLM_URL:-}"

# --- Bridge & Hardware Options ---
PORT="${TOTO_ROLLM_PORT:-8449}"
UPSTREAM="${UPSTREAM_TOTO:-http://127.0.0.1:8448}"
STS_PORT="${TOTO_STS_PORT:-/dev/ttyUSB0}"
MODE="${TOTO_NEURAL_MODE:-SHADOW}"        # Start in SHADOW; promote to NEURAL once divergence < 0.20
ENABLE_HW="${TOTO_ENABLE_HW:-0}"          # Set TOTO_ENABLE_HW=1 to energize STS3250 + live rclpy

ARGS=(
  --host 0.0.0.0
  --port "$PORT"
  --orin-ram 8
  --mode "$MODE"
  --sts-port "$STS_PORT"
)

if [[ -n "$UPSTREAM" ]]; then
  ARGS+=(--upstream-toto "$UPSTREAM")
fi

if [[ "$ENABLE_HW" == "1" ]]; then
  ARGS+=(--enable-hardware)
  echo "[ROLLM-Toto] LIVE HARDWARE ENABLED (rclpy + STS3250 @ $STS_PORT)"
else
  echo "[ROLLM-Toto] Dry-run hardware mode (safe telemetry + Feetech frame logging; set TOTO_ENABLE_HW=1 for live bus)"
fi

echo "[ROLLM-Toto] Launching on Jetson Orin Nano 8GB | port=$PORT | mode=$MODE | model=$TOTO_LLM_MODEL"
exec python3 -m rollm toto-serve "${ARGS[@]}"
