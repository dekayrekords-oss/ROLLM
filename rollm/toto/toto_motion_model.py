"""Toto Movement-Only ROS 2 Neural Model (VL53L5CX 8x8 ToF + SPRacingF3 IMU + V14 6-Axis STS3250).

Zero raw camera pixels and zero text tokens at motor-control time:
  - Input (30D): pooled VL53L5CX 8x8 ToF sectors + cliff depth, SPRacingF3 IMU,
                 base odom + goal vector, iOS face-gaze error, V14 6-axis joint angles,
                 and tether/mounted state flags.
  - Output (8D): continuous [vx_norm, wz_norm, dq0..dq5_norm] for simultaneous
                 obstacle-aware base navigation + smooth V14 Imperial neck tracking.
  - Latency: < 0.5 ms on CPU, < 0.1 ms on Jetson Orin CUDA / TorchScript.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from rollm.model.motion_ros2_model import GatedMotionBlock
from rollm.toto.config import TotoHardwareConfig, V14_PRESETS_DEG


TOTO_FEATURE_DIM = 30
TOTO_ACTION_DIM = 8  # [vx, wz, dq0, dq1, dq2, dq3, dq4, dq5]


def extract_toto_motion_features(
    tof_8x8: Sequence[Sequence[float]],
    imu_tilt_deg: float,
    imu_yaw_rate: float,
    goal_dist_m: float,
    goal_bearing_rad: float,
    cur_vx: float,
    cur_wz: float,
    face_err_x: float,
    face_err_y: float,
    face_visible: bool,
    cur_v14_deg: Sequence[float],
    target_v14_deg: Sequence[float],
    tethered: bool = False,
    mounted: bool = True,
    cfg: Optional[TotoHardwareConfig] = None,
) -> List[float]:
    """Encode Toto's live onboard sensors (no RGB pixels) into 30 normalized features."""
    c = cfg or TotoHardwareConfig()

    # Pool VL53L5CX 8x8 into 4 directional clearances + bottom-row cliff depth (5 dims)
    left_v, mid_l, mid_r, right_v, bot_v = [], [], [], [], []
    if tof_8x8 and len(tof_8x8) >= 8:
        for r in range(1, 6):
            row = tof_8x8[r]
            for col in range(min(8, len(row))):
                d = float(row[col])
                if not math.isfinite(d) or d <= 0.01:
                    continue
                if col <= 1:
                    left_v.append(d)
                elif col <= 3:
                    mid_l.append(d)
                elif col <= 5:
                    mid_r.append(d)
                else:
                    right_v.append(d)
        bot_v = [float(d) for d in tof_8x8[7][:8] if math.isfinite(float(d)) and float(d) > 0.01]

    def norm_d(vals: List[float], default: float = 3.0) -> float:
        return max(0.0, min(1.0, (min(vals) if vals else default) / 3.0))

    d_l = norm_d(left_v)
    d_ml = norm_d(mid_l)
    d_mr = norm_d(mid_r)
    d_r = norm_d(right_v)
    d_cliff = max(0.0, min(1.0, (max(bot_v) if bot_v else 0.30) / 1.5))

    # Base goal + velocity + IMU (9 dims)
    dist_n = max(0.0, min(1.0, goal_dist_m / 4.0))
    sin_b = math.sin(goal_bearing_rad)
    cos_b = math.cos(goal_bearing_rad)
    vx_n = max(-1.0, min(1.0, cur_vx / max(c.max_base_vx_mps, 1e-3)))
    wz_n = max(-1.0, min(1.0, cur_wz / max(c.max_base_wz_rps, 1e-3)))
    tilt_n = max(-1.0, min(1.0, imu_tilt_deg / 30.0))
    yr_n = max(-1.0, min(1.0, imu_yaw_rate / 2.0))

    # Face/gaze tracking target from mounted iPhone (3 dims)
    fx = max(-1.0, min(1.0, face_err_x)) if face_visible else 0.0
    fy = max(-1.0, min(1.0, face_err_y)) if face_visible else 0.0
    f_vis = 1.0 if face_visible else 0.0

    # V14 6-axis joint angles normalized & delta-to-target (12 dims)
    j_cur_n: List[float] = []
    j_err_n: List[float] = []
    for i in range(6):
        lo, hi = c.v14_joint_limits_deg[i]
        span = max(hi - lo, 1.0)
        cur_a = float(cur_v14_deg[i]) if i < len(cur_v14_deg) else 0.0
        tgt_a = float(target_v14_deg[i]) if i < len(target_v14_deg) else cur_a
        j_cur_n.append(max(-1.0, min(1.0, 2.0 * (cur_a - lo) / span - 1.0)))
        j_err_n.append(max(-1.0, min(1.0, (tgt_a - cur_a) / 45.0)))

    # Flags: tethered (1 dim — total = 5 + 7 + 3 + 12 + 2 + 1 = 30 dims)
    feats = [
        d_l, d_ml, d_mr, d_r, d_cliff,
        dist_n, sin_b, cos_b, vx_n, wz_n, tilt_n, yr_n,
        fx, fy, f_vis,
        *j_cur_n,
        *j_err_n,
        1.0 if tethered else 0.0,
        1.0 if mounted else 0.0,
        1.0 if min(d_l, d_ml, d_mr, d_r) * 3.0 < c.tof_min_obstacle_m + 0.25 else 0.0,
    ]
    assert len(feats) == TOTO_FEATURE_DIM
    return feats


class TotoMotionModel(nn.Module):
    """Dedicated Movement-Only Neural Model for Toto's Base + V14 6-Axis Imperial Neck.

    Built with continual LoRA adapters so Toto learns smoothly from ROS 2 rosbags
    and LeRobot `puppet_record` gestures while executing in < 0.5 ms.
    """

    def __init__(
        self,
        feature_dim: int = TOTO_FEATURE_DIM,
        hidden_dim: int = 72,
        action_dim: int = TOTO_ACTION_DIM,
        lora_rank: int = 4,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.action_dim = action_dim
        self.in_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.block1 = GatedMotionBlock(hidden_dim, hidden_dim * 2, lora_rank=lora_rank)
        self.block2 = GatedMotionBlock(hidden_dim, hidden_dim * 2, lora_rank=lora_rank)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.action_head = nn.Linear(hidden_dim, action_dim)
        self.skip = nn.Linear(feature_dim, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(0)
        h = self.in_proj(x)
        h = self.block1(h)
        h = self.block2(h)
        h = self.out_norm(h)
        raw = self.action_head(h) + 0.5 * self.skip(x)
        return (1.05 * torch.tanh(raw)).clamp(-1.0, 1.0)

    def export_torchscript(self, out_path: Path) -> Path:
        """Export traced TorchScript binary ready for Jetson Orin C++/Python edge deployment."""
        self.eval()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        example = torch.zeros(1, self.feature_dim, dtype=torch.float32)
        traced = torch.jit.trace(self, example)
        traced.save(str(out_path))
        return out_path

    @torch.no_grad()
    def infer_toto_instant(
        self,
        features: Sequence[float],
        cfg: Optional[TotoHardwareConfig] = None,
    ) -> Dict[str, Any]:
        c = cfg or TotoHardwareConfig()
        t0 = time.perf_counter()
        self.eval()
        device = next(self.parameters()).device
        x = torch.tensor([list(features)], dtype=torch.float32, device=device)
        out = self.forward(x)[0].cpu().tolist()
        max_step_deg = c.v14_max_joint_vel_dps * c.control_dt
        base_cmd = [out[0] * c.max_base_vx_mps, out[1] * c.max_base_wz_rps]
        v14_deltas = [out[2 + i] * max_step_deg for i in range(6)]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "base_cmd": base_cmd,
            "v14_delta_deg": v14_deltas,
            "raw_norm": out,
            "latency_ms": round(latency_ms, 4),
        }


def compute_toto_legacy_reference(
    tof_8x8: Sequence[Sequence[float]],
    goal_dist_m: float,
    goal_bearing_rad: float,
    face_err_x: float,
    face_err_y: float,
    face_visible: bool,
    cur_v14_deg: Sequence[float],
    target_v14_deg: Sequence[float],
    tethered: bool,
    cfg: Optional[TotoHardwareConfig] = None,
) -> Tuple[List[float], List[float]]:
    """Reference ROS 2 Nav2 + V14 proportional controller used as LEGACY baseline & distillation teacher."""
    c = cfg or TotoHardwareConfig()

    # Check ToF left vs right obstacle clearances
    left_d = min((tof_8x8[r][col] for r in range(1, 6) for col in range(0, 4)), default=3.0)
    right_d = min((tof_8x8[r][col] for r in range(1, 6) for col in range(4, 8)), default=3.0)
    front_d = min(left_d, right_d)
    bottom_max = max((tof_8x8[7][col] for col in range(8)), default=0.30)

    if tethered or bottom_max >= c.tof_cliff_drop_m:
        vx, wz = 0.0, 0.0
    else:
        vx = min(c.max_base_vx_mps, 0.45 * goal_dist_m) * max(0.0, math.cos(goal_bearing_rad))
        wz = max(-c.max_base_wz_rps, min(c.max_base_wz_rps, 1.1 * goal_bearing_rad))
        if front_d < c.tof_min_obstacle_m + 0.35:
            scale = max(0.0, (front_d - c.tof_e_stop_m) / 0.50)
            vx *= scale
            wz += 0.65 if left_d >= right_d else -0.65
            wz = max(-c.max_base_wz_rps, min(c.max_base_wz_rps, wz))

    # V14 6-axis neck smooth tracking toward target preset + subtle face gaze offset
    max_step = c.v14_max_joint_vel_dps * c.control_dt
    v14_deltas: List[float] = []
    for i in range(6):
        tgt = float(target_v14_deg[i])
        if face_visible and i == 0:
            tgt = max(-90.0, min(90.0, cur_v14_deg[0] - face_err_x * 18.0))
        elif face_visible and i == 4:
            tgt = max(-165.0, min(5.0, cur_v14_deg[4] + face_err_y * 14.0))
        err = tgt - float(cur_v14_deg[i])
        v14_deltas.append(max(-max_step, min(max_step, 0.35 * err)))

    return [vx, wz], v14_deltas


def distill_toto_motion_model(
    model: TotoMotionModel,
    num_samples: int = 2200,
    epochs: int = 34,
    batch_size: int = 128,
    lr: float = 8e-3,
    extra_puppet_samples: Optional[List[Tuple[List[float], List[float]]]] = None,
    cfg: Optional[TotoHardwareConfig] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Distill Toto ROS 2 Nav2 + VL53L5CX + V14 STS3250 (+ optional LeRobot puppet_record) into neural weights."""
    t0 = time.perf_counter()
    c = cfg or TotoHardwareConfig()
    rng = random.Random(seed)
    presets = list(V14_PRESETS_DEG.values())
    max_step = c.v14_max_joint_vel_dps * c.control_dt

    X_rows: List[List[float]] = []
    Y_rows: List[List[float]] = []

    for _ in range(num_samples):
        # Synthesize realistic VL53L5CX 8x8 ToF frames (open floor, left/right obstacles, occasional ledge)
        base_d = rng.uniform(0.8, 3.2)
        tof = [[base_d + rng.uniform(-0.08, 0.08) for _ in range(8)] for _ in range(8)]
        mode = rng.choice(["open", "open", "obs_left", "obs_right", "obs_center", "cliff"])
        if mode == "obs_left":
            obs_d = rng.uniform(0.18, 0.65)
            for r in range(1, 6):
                for col in range(0, 4):
                    tof[r][col] = obs_d
        elif mode == "obs_right":
            obs_d = rng.uniform(0.18, 0.65)
            for r in range(1, 6):
                for col in range(4, 8):
                    tof[r][col] = obs_d
        elif mode == "obs_center":
            obs_d = rng.uniform(0.18, 0.65)
            for r in range(2, 6):
                for col in range(2, 6):
                    tof[r][col] = obs_d
        elif mode == "cliff":
            for col in range(8):
                tof[7][col] = rng.uniform(0.70, 1.40)
        else:
            for col in range(8):
                tof[7][col] = rng.uniform(0.22, 0.42)

        goal_dist = rng.uniform(0.0, 4.0)
        goal_bearing = rng.uniform(-math.pi, math.pi)
        cur_vx = rng.uniform(-0.3, c.max_base_vx_mps)
        cur_wz = rng.uniform(-c.max_base_wz_rps, c.max_base_wz_rps)
        face_vis = rng.random() < 0.45
        face_x = rng.uniform(-0.9, 0.9) if face_vis else 0.0
        face_y = rng.uniform(-0.9, 0.9) if face_vis else 0.0
        cur_j = [rng.uniform(lo * 0.8, hi * 0.8) for lo, hi in c.v14_joint_limits_deg]
        tgt_j = rng.choice(presets)
        tethered = rng.random() < 0.25

        feats = extract_toto_motion_features(
            tof_8x8=tof,
            imu_tilt_deg=rng.uniform(-6.0, 6.0),
            imu_yaw_rate=cur_wz,
            goal_dist_m=goal_dist,
            goal_bearing_rad=goal_bearing,
            cur_vx=cur_vx,
            cur_wz=cur_wz,
            face_err_x=face_x,
            face_err_y=face_y,
            face_visible=face_vis,
            cur_v14_deg=cur_j,
            target_v14_deg=tgt_j,
            tethered=tethered,
            mounted=True,
            cfg=c,
        )
        base_ref, v14_ref = compute_toto_legacy_reference(
            tof_8x8=tof,
            goal_dist_m=goal_dist,
            goal_bearing_rad=goal_bearing,
            face_err_x=face_x,
            face_err_y=face_y,
            face_visible=face_vis,
            cur_v14_deg=cur_j,
            target_v14_deg=tgt_j,
            tethered=tethered,
            cfg=c,
        )
        tgt_norm = [
            max(-1.0, min(1.0, base_ref[0] / c.max_base_vx_mps)),
            max(-1.0, min(1.0, base_ref[1] / c.max_base_wz_rps)),
            *[max(-1.0, min(1.0, d / max(max_step, 1e-3))) for d in v14_ref],
        ]
        X_rows.append(feats)
        Y_rows.append(tgt_norm)

    if extra_puppet_samples:
        for fx, fy in extra_puppet_samples:
            X_rows.append(fx)
            Y_rows.append(fy)

    device = next(model.parameters()).device
    X_t = torch.tensor(X_rows, dtype=torch.float32, device=device)
    Y_t = torch.tensor(Y_rows, dtype=torch.float32, device=device)
    split = int(len(X_rows) * 0.85)
    X_tr, Y_tr = X_t[:split], Y_t[:split]
    X_va, Y_va = X_t[split:], Y_t[split:]

    model.eval()
    with torch.no_grad():
        before_mse = float(F.mse_loss(model(X_va), Y_va).item())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    model.train()
    n = X_tr.size(0)
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            pred = model(X_tr[idx])
            loss = F.mse_loss(pred, Y_tr[idx]) + 0.5 * F.smooth_l1_loss(pred, Y_tr[idx], beta=0.04)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        p_va = model(X_va)
        after_mse = float(F.mse_loss(p_va, Y_va).item())
        v14_mae_norm = float((p_va[:, 2:] - Y_va[:, 2:]).abs().mean().item())

    return {
        "samples": len(X_rows),
        "params": sum(p.numel() for p in model.parameters()),
        "before_val_mse": round(before_mse, 5),
        "after_val_mse": round(after_mse, 5),
        "v14_mean_abs_err_norm": round(v14_mae_norm, 4),
        "distill_sec": round(time.perf_counter() - t0, 3),
    }
