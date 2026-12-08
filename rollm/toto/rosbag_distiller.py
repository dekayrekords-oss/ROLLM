"""Real-Data ROS 2 (`rosbag2` .db3 / .mcap), Shadow JSONL, and LeRobot `puppet_record` Distiller for Toto.

Turns Toto's actual Jetson Orin recordings into high-accuracy weights for `TotoMotionModel`:
  1. `ShadowLogRecorder`: streams live `LEGACY`/`SHADOW` ticks to JSONL with zero motor overhead
  2. `load_shadow_jsonl(path)`: loads live recorded Toto ticks
  3. `load_rosbag2_sqlite(db3_path)`: reads ROS 2 `rosbag2` `.db3` SQLite bags directly (stdlib sqlite3!)
  4. `load_lerobot_puppets(path)`: imports LeRobot `puppet_record` JSON/JSONL gesture trajectories
  5. `distill_toto_from_real_data(...)`: trains `TotoMotionModel` on real Toto recordings mixed
     with safety-boundary anchors (VL53L5CX cliff & obstacle CBF) and exports TorchScript for Orin Nano 8GB.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sqlite3
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn.functional as F

from rollm.toto.cdr_decoder import decode_ros2_cdr_by_type, read_mcap_messages
from rollm.toto.config import TotoHardwareConfig, V14_PRESETS_DEG
from rollm.toto.toto_motion_model import (
    TotoMotionModel,
    compute_toto_legacy_reference,
    distill_toto_motion_model,
    extract_toto_motion_features,
)


class ShadowLogRecorder:
    """Appends real-time Toto sensor + reference action frames to JSONL for offline distillation."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.frames_recorded = 0
        if self.log_path.exists():
            try:
                self.frames_recorded = sum(1 for _ in self.log_path.open("r", encoding="utf-8"))
            except Exception:
                self.frames_recorded = 0

    def record_frame(
        self,
        tof_8x8: Sequence[Sequence[float]],
        imu_tilt_deg: float,
        imu_yaw_rate: float,
        goal_dist_m: float,
        goal_bearing_rad: float,
        cur_base: Sequence[float],
        face_err_x: float,
        face_err_y: float,
        face_visible: bool,
        cur_v14_deg: Sequence[float],
        target_v14_deg: Sequence[float],
        executed_base: Sequence[float],
        executed_v14_delta_deg: Sequence[float],
        tethered: bool,
        mounted: bool,
        source: str = "toto_shadow",
    ) -> None:
        row = {
            "ts": round(time.time(), 4),
            "source": source,
            "tof_8x8": tof_8x8,
            "imu_tilt_deg": float(imu_tilt_deg),
            "imu_yaw_rate": float(imu_yaw_rate),
            "goal_dist_m": float(goal_dist_m),
            "goal_bearing_rad": float(goal_bearing_rad),
            "cur_base": [float(cur_base[0]), float(cur_base[1])],
            "face_err_x": float(face_err_x),
            "face_err_y": float(face_err_y),
            "face_visible": bool(face_visible),
            "cur_v14_deg": [float(x) for x in cur_v14_deg[:6]],
            "target_v14_deg": [float(x) for x in target_v14_deg[:6]],
            "action_base": [float(executed_base[0]), float(executed_base[1])],
            "action_v14_delta_deg": [float(x) for x in executed_v14_delta_deg[:6]],
            "tethered": bool(tethered),
            "mounted": bool(mounted),
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        self.frames_recorded += 1


def _row_to_sample(
    row: Dict[str, Any], cfg: TotoHardwareConfig
) -> Tuple[List[float], List[float]]:
    """Convert a normalized Toto telemetry+action dict into (30D_features, 8D_norm_target)."""
    max_step = max(cfg.v14_max_joint_vel_dps * cfg.control_dt, 1e-3)
    tof = row.get("tof_8x8") or ([[2.5] * 8 for _ in range(7)] + [[0.30] * 8])
    cur_base = row.get("cur_base", [0.0, 0.0])
    cur_v14 = row.get("cur_v14_deg", V14_PRESETS_DEG["live_neutral"])
    tgt_v14 = row.get("target_v14_deg", cur_v14)
    feats = extract_toto_motion_features(
        tof_8x8=tof,
        imu_tilt_deg=float(row.get("imu_tilt_deg", 0.0)),
        imu_yaw_rate=float(row.get("imu_yaw_rate", 0.0)),
        goal_dist_m=float(row.get("goal_dist_m", 0.0)),
        goal_bearing_rad=float(row.get("goal_bearing_rad", 0.0)),
        cur_vx=float(cur_base[0]),
        cur_wz=float(cur_base[1]),
        face_err_x=float(row.get("face_err_x", 0.0)),
        face_err_y=float(row.get("face_err_y", 0.0)),
        face_visible=bool(row.get("face_visible", False)),
        cur_v14_deg=cur_v14,
        target_v14_deg=tgt_v14,
        tethered=bool(row.get("tethered", False)),
        mounted=bool(row.get("mounted", True)),
        cfg=cfg,
    )
    act_base = row.get("action_base", [0.0, 0.0])
    act_v14 = row.get("action_v14_delta_deg", [0.0] * 6)
    target = [
        max(-1.0, min(1.0, float(act_base[0]) / max(cfg.max_base_vx_mps, 1e-3))),
        max(-1.0, min(1.0, float(act_base[1]) / max(cfg.max_base_wz_rps, 1e-3))),
        *[max(-1.0, min(1.0, float(act_v14[i]) / max_step)) for i in range(6)],
    ]
    return feats, target


def load_shadow_jsonl(
    path: Path, cfg: Optional[TotoHardwareConfig] = None
) -> List[Tuple[List[float], List[float]]]:
    """Load real-time Toto telemetry+action recordings from a JSONL file."""
    c = cfg or TotoHardwareConfig()
    samples: List[Tuple[List[float], List[float]]] = []
    p = Path(path)
    if not p.exists():
        return samples
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            samples.append(_row_to_sample(row, c))
        except Exception:
            continue
    return samples


def load_lerobot_puppets(
    path: Path,
    cfg: Optional[TotoHardwareConfig] = None,
    augment_factor: int = 3,
    seed: int = 42,
) -> List[Tuple[List[float], List[float]]]:
    """Import LeRobot `puppet_record` V14 gesture files (JSON list or dict of episodes).

    Expected JSON formats supported:
      - List of frames: `[{"v14_deg": [...], "next_v14_deg": [...]}]` or
        `[{"observation.state": [...6], "action": [...6]}]`
      - Dict of named gestures: `{"wave_hello": [{"v14_deg": [...], "target_v14_deg": [...]}]}`
    Applies GR00T-Mimic Gaussian joint-jitter augmentation for smooth generalization.
    """
    c = cfg or TotoHardwareConfig()
    rng = random.Random(seed)
    p = Path(path)
    if not p.exists():
        return []

    raw = json.loads(p.read_text(encoding="utf-8"))
    episodes: List[List[Dict[str, Any]]] = []
    if isinstance(raw, list):
        episodes.append(raw)
    elif isinstance(raw, dict):
        for val in raw.values():
            if isinstance(val, list):
                episodes.append(val)

    open_tof = [[2.5] * 8 for _ in range(7)] + [[0.30] * 8]
    samples: List[Tuple[List[float], List[float]]] = []

    for ep in episodes:
        for idx, frame in enumerate(ep):
            cur = frame.get("v14_deg") or frame.get("observation.state")
            if not cur or len(cur) < 6:
                continue
            cur = [float(x) for x in cur[:6]]
            if "action_v14_delta_deg" in frame:
                deltas = [float(x) for x in frame["action_v14_delta_deg"][:6]]
                tgt = [cur[i] + deltas[i] * 3.0 for i in range(6)]
            elif "action" in frame and len(frame["action"]) >= 6:
                act = [float(x) for x in frame["action"][:6]]
                # Treat action as next target angle if magnitude > 5 deg else delta
                if max(abs(act[i] - cur[i]) for i in range(6)) < 25.0 and max(abs(a) for a in act) > 5.0:
                    deltas = [act[i] - cur[i] for i in range(6)]
                    tgt = act
                else:
                    deltas = act
                    tgt = [cur[i] + act[i] * 3.0 for i in range(6)]
            elif "target_v14_deg" in frame:
                tgt = [float(x) for x in frame["target_v14_deg"][:6]]
                max_step = c.v14_max_joint_vel_dps * c.control_dt
                deltas = [max(-max_step, min(max_step, 0.35 * (tgt[i] - cur[i]))) for i in range(6)]
            elif idx + 1 < len(ep) and ("v14_deg" in ep[idx + 1] or "observation.state" in ep[idx + 1]):
                nxt = ep[idx + 1].get("v14_deg") or ep[idx + 1].get("observation.state")
                tgt = [float(x) for x in nxt[:6]]
                deltas = [tgt[i] - cur[i] for i in range(6)]
            else:
                continue

            base_row = {
                "tof_8x8": open_tof,
                "cur_base": [0.0, 0.0],
                "cur_v14_deg": cur,
                "target_v14_deg": tgt,
                "action_base": [0.0, 0.0],
                "action_v14_delta_deg": deltas,
                "tethered": True,
                "mounted": True,
            }
            samples.append(_row_to_sample(base_row, c))

            # GR00T-Mimic joint jitter augmentation
            for _ in range(augment_factor):
                jitter = [rng.gauss(0.0, 1.2) for _ in range(6)]
                aug_row = dict(base_row)
                aug_row["cur_v14_deg"] = [cur[i] + jitter[i] for i in range(6)]
                aug_row["target_v14_deg"] = [tgt[i] + jitter[i] for i in range(6)]
                samples.append(_row_to_sample(aug_row, c))

    return samples


def _decode_bag_message(msg_type: str, blob: bytes) -> Optional[Dict[str, Any]]:
    """Decode ROS 2 bag payloads: tries JSON first, then native OMG CDR v1 binary decoder."""
    if not blob:
        return None
    # 1. Direct UTF-8 JSON (fast path for shadow/custom JSON bags)
    if blob[:1] == b"{":
        try:
            return json.loads(blob.decode("utf-8"))
        except Exception:
            pass
    # 2. Native OMG CDR v1 binary decoder (standard ROS 2 Humble/Jazzy rosbag2)
    cdr = decode_ros2_cdr_by_type(msg_type, blob)
    if cdr is not None:
        return cdr
    # 3. CDR-encapsulated JSON fallback (e.g., std_msgs/String carrying JSON)
    start = blob.find(b"{")
    end = blob.rfind(b"}")
    if start != -1 and end > start:
        try:
            return json.loads(blob[start : end + 1].decode("utf-8"))
        except Exception:
            return None
    return None


def _align_topic_stream(
    records: Sequence[Tuple[str, str, int, bytes]],
    cfg: TotoHardwareConfig,
    max_sync_skew_ns: int = 150_000_000,
) -> List[Tuple[List[float], List[float]]]:
    """Synchronize `(topic_name, msg_type, timestamp_ns, blob)` stream into `(30D, 8D)` samples."""
    latest_tof: List[List[float]] = [[2.5] * 8 for _ in range(7)] + [[0.30] * 8]
    latest_tof_ts = -1
    latest_imu = {"tilt_deg": 0.0, "yaw_rate": 0.0}
    latest_odom = {"vx": 0.0, "wz": 0.0, "goal_dist_m": 1.0, "goal_bearing_rad": 0.0}
    latest_v14 = list(V14_PRESETS_DEG["live_neutral"])
    latest_target_v14 = list(V14_PRESETS_DEG["live_neutral"])
    latest_v14_delta = [0.0] * 6
    samples: List[Tuple[List[float], List[float]]] = []

    for tname, mtype, ts, blob in records:
        msg = _decode_bag_message(mtype, blob)
        if msg is None:
            continue

        if "tof" in tname:
            grid = msg.get("tof_8x8") or msg.get("data")
            if isinstance(grid, list) and len(grid) == 8 and isinstance(grid[0], list):
                latest_tof = grid
                latest_tof_ts = int(ts)
            elif isinstance(grid, list) and len(grid) == 64:
                latest_tof = [grid[r * 8 : (r + 1) * 8] for r in range(8)]
                latest_tof_ts = int(ts)
        elif "imu" in tname:
            latest_imu["tilt_deg"] = float(msg.get("tilt_deg", 0.0))
            latest_imu["yaw_rate"] = float(msg.get("yaw_rate", msg.get("angular_velocity_z", 0.0)))
        elif "odom" in tname:
            latest_odom["vx"] = float(msg.get("vx", msg.get("linear_x", 0.0)))
            latest_odom["wz"] = float(msg.get("wz", msg.get("angular_z", 0.0)))
            if "goal_dist_m" in msg:
                latest_odom["goal_dist_m"] = float(msg["goal_dist_m"])
            if "goal_bearing_rad" in msg:
                latest_odom["goal_bearing_rad"] = float(msg["goal_bearing_rad"])
        elif "v14/joint_states" in tname:
            pos = msg.get("position_deg") or msg.get("v14_deg")
            if isinstance(pos, list) and len(pos) >= 6:
                latest_v14 = [float(x) for x in pos[:6]]
        elif "v14/joint_commands" in tname:
            pos = msg.get("position_deg") or msg.get("target_v14_deg")
            if isinstance(pos, list) and len(pos) >= 6:
                latest_target_v14 = [float(x) for x in pos[:6]]
                latest_v14_delta = [latest_target_v14[i] - latest_v14[i] for i in range(6)]
        elif "cmd_vel" in tname:
            if latest_tof_ts >= 0 and abs(int(ts) - latest_tof_ts) > max_sync_skew_ns:
                continue
            vx = float(msg.get("linear_x", msg.get("vx", 0.0)))
            wz = float(msg.get("angular_z", msg.get("wz", 0.0)))
            sample_row = {
                "tof_8x8": latest_tof,
                "imu_tilt_deg": latest_imu["tilt_deg"],
                "imu_yaw_rate": latest_imu["yaw_rate"],
                "goal_dist_m": latest_odom["goal_dist_m"],
                "goal_bearing_rad": latest_odom["goal_bearing_rad"],
                "cur_base": [latest_odom["vx"], latest_odom["wz"]],
                "cur_v14_deg": latest_v14,
                "target_v14_deg": latest_target_v14,
                "action_base": [vx, wz],
                "action_v14_delta_deg": latest_v14_delta,
                "tethered": False,
                "mounted": True,
            }
            samples.append(_row_to_sample(sample_row, cfg))

    return samples


def load_rosbag2_sqlite(
    db3_path: Path,
    cfg: Optional[TotoHardwareConfig] = None,
    max_sync_skew_ns: int = 150_000_000,
) -> List[Tuple[List[float], List[float]]]:
    """Read a ROS 2 `rosbag2` `.db3` SQLite recording (native binary CDR or JSON)."""
    c = cfg or TotoHardwareConfig()
    p = Path(db3_path)
    if not p.exists():
        return []

    conn = sqlite3.connect(str(p))
    try:
        topics = {
            int(tid): (str(name), str(mtype))
            for tid, name, mtype in conn.execute("SELECT id, name, type FROM topics").fetchall()
        }
        rows = conn.execute(
            "SELECT topic_id, timestamp, data FROM messages ORDER BY timestamp ASC"
        ).fetchall()
    finally:
        conn.close()

    records: List[Tuple[str, str, int, bytes]] = []
    for tid, ts, blob in rows:
        tname, mtype = topics.get(int(tid), ("", ""))
        raw = blob if isinstance(blob, (bytes, bytearray)) else bytes(blob)
        records.append((tname, mtype, int(ts), raw))
    return _align_topic_stream(records, cfg=c, max_sync_skew_ns=max_sync_skew_ns)


def load_rosbag2_mcap(
    mcap_path: Path,
    cfg: Optional[TotoHardwareConfig] = None,
    max_sync_skew_ns: int = 150_000_000,
) -> List[Tuple[List[float], List[float]]]:
    """Read a ROS 2 `rosbag2` `.mcap` recording (native binary CDR, zero external deps)."""
    c = cfg or TotoHardwareConfig()
    p = Path(mcap_path)
    if not p.exists():
        return []
    records = read_mcap_messages(p.read_bytes())
    return _align_topic_stream(records, cfg=c, max_sync_skew_ns=max_sync_skew_ns)


def collect_real_samples_from_path(
    input_path: Path, cfg: Optional[TotoHardwareConfig] = None
) -> Dict[str, Any]:
    """Auto-detect and ingest `.db3`, `.mcap`, `.jsonl` shadow logs, or LeRobot `.json` puppets."""
    c = cfg or TotoHardwareConfig()
    p = Path(input_path)
    samples: List[Tuple[List[float], List[float]]] = []
    sources: Dict[str, int] = {
        "rosbag2_db3": 0,
        "rosbag2_mcap": 0,
        "shadow_jsonl": 0,
        "lerobot_puppet": 0,
    }

    files = [p] if p.is_file() else sorted(p.rglob("*")) if p.is_dir() else []
    for f in files:
        if not f.is_file():
            continue
        suf = f.suffix.lower()
        if suf == ".db3":
            s = load_rosbag2_sqlite(f, cfg=c)
            samples.extend(s)
            sources["rosbag2_db3"] += len(s)
        elif suf == ".mcap":
            s = load_rosbag2_mcap(f, cfg=c)
            samples.extend(s)
            sources["rosbag2_mcap"] += len(s)
        elif suf == ".jsonl":
            s = load_shadow_jsonl(f, cfg=c)
            samples.extend(s)
            sources["shadow_jsonl"] += len(s)
        elif suf == ".json":
            s = load_lerobot_puppets(f, cfg=c)
            samples.extend(s)
            sources["lerobot_puppet"] += len(s)

    return {"samples": samples, "sources": sources, "total_real_samples": len(samples)}


def distill_toto_from_real_data(
    model: TotoMotionModel,
    input_paths: Sequence[Path],
    cfg: Optional[TotoHardwareConfig] = None,
    safety_anchor_samples: int = 800,
    epochs: int = 24,
    export_torchscript_path: Optional[Path] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Distill real Toto recordings (`rosbag2` .db3/.mcap + `shadow_log` + `puppet_record`) + safety anchors."""
    c = cfg or TotoHardwareConfig()
    real_samples: List[Tuple[List[float], List[float]]] = []
    source_totals: Dict[str, int] = {
        "rosbag2_db3": 0,
        "rosbag2_mcap": 0,
        "shadow_jsonl": 0,
        "lerobot_puppet": 0,
    }

    for path in input_paths:
        res = collect_real_samples_from_path(Path(path), cfg=c)
        real_samples.extend(res["samples"])
        for k, v in res["sources"].items():
            source_totals[k] += v

    stats = distill_toto_motion_model(
        model=model,
        num_samples=safety_anchor_samples,
        epochs=epochs,
        extra_puppet_samples=real_samples,
        cfg=c,
        seed=seed,
    )
    ts_exported = None
    if export_torchscript_path is not None:
        ts_exported = str(model.export_torchscript(Path(export_torchscript_path)))

    stats["real_samples_ingested"] = len(real_samples)
    stats["real_sources"] = source_totals
    stats["safety_anchor_samples"] = safety_anchor_samples
    stats["torchscript_path"] = ts_exported
    return stats
