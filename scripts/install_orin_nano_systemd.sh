#!/usr/bin/env bash
# Idempotent systemd installer for Toto's Jetson Orin Nano 8GB
# Usage: sudo ./scripts/install_orin_nano_systemd.sh [--with-qwen35]
set -euo pipefail

if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
  echo "Please run with sudo: sudo $0 $*" >&2
  exit 1
fi

ROLLM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOTO_USER="${SUDO_USER:-$(stat -c '%U' "$ROLLM_DIR")}"
WITH_QWEN=0
if [[ "${1:-}" == "--with-qwen35" ]]; then
  WITH_QWEN=1
fi

echo "[install] Installing Toto ROLLM systemd service"
echo "  ROLLM_DIR : $ROLLM_DIR"
echo "  TOTO_USER : $TOTO_USER"

# Ensure user can access /dev/ttyUSB0 / /dev/ttyACM0 for STS3250 serial bus
usermod -aG dialout "$TOTO_USER" || true

# Install /etc/default/toto-rollm if not already present (preserve user edits on re-run)
if [[ ! -f /etc/default/toto-rollm ]]; then
  cp "$ROLLM_DIR/deploy/systemd/toto-rollm.env.example" /etc/default/toto-rollm
  echo "[install] Created /etc/default/toto-rollm (edit to toggle TOTO_ENABLE_HW=1 or TOTO_NEURAL_MODE=NEURAL)"
else
  echo "[install] Keeping existing /etc/default/toto-rollm"
fi

chmod +x "$ROLLM_DIR/scripts/orin_nano_8gb_launch.sh"

# Render and install toto-rollm.service
sed \
  -e "s|__TOTO_USER__|$TOTO_USER|g" \
  -e "s|__ROLLM_DIR__|$ROLLM_DIR|g" \
  "$ROLLM_DIR/deploy/systemd/toto-rollm.service" \
  > /etc/systemd/system/toto-rollm.service

if [[ "$WITH_QWEN" == "1" ]]; then
  sed \
    -e "s|__TOTO_USER__|$TOTO_USER|g" \
    -e "s|__ROLLM_DIR__|$ROLLM_DIR|g" \
    "$ROLLM_DIR/deploy/systemd/toto-qwen35-llama.service" \
    > /etc/systemd/system/toto-qwen35-llama.service
  echo "[install] Installed toto-qwen35-llama.service"
fi

systemctl daemon-reload
systemctl enable toto-rollm.service
systemctl restart toto-rollm.service

if [[ "$WITH_QWEN" == "1" ]]; then
  systemctl enable toto-qwen35-llama.service
  systemctl restart toto-qwen35-llama.service
fi

echo "[install] Done! Inspect live logs with:"
echo "  sudo journalctl -u toto-rollm -f"
echo "  curl http://127.0.0.1:8449/api/toto/rollm/status"
