"""Zero-dependency OMG CDR v1 binary decoder/encoder & pure-Python MCAP v0 reader for ROS 2.

Decodes standard ROS 2 Humble/Jazzy `rosbag2` binary CDR payloads directly from
`.db3` SQLite bags and `.mcap` files using only Python's standard library (`struct`, `zlib`):
  - `geometry_msgs/msg/Twist`
  - `sensor_msgs/msg/Imu`
  - `nav_msgs/msg/Odometry`
  - `sensor_msgs/msg/JointState`
  - `std_msgs/msg/Float32MultiArray`
"""

from __future__ import annotations

import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib


CDR_LE_HEADER = b"\x00\x01\x00\x00"
CDR_BE_HEADER = b"\x00\x00\x00\x00"


class CDRReader:
    """Spec-compliant OMG CDR v1 reader (alignment relative to payload start after 4-byte header)."""

    def __init__(self, blob: bytes) -> None:
        if len(blob) < 4:
            raise ValueError("CDR buffer shorter than 4-byte encapsulation header")
        rep_id = (blob[0] << 8) | blob[1]
        # 0x0001 / 0x0003 = little-endian; 0x0000 / 0x0002 = big-endian
        self.endian = "<" if (rep_id & 1) == 1 else ">"
        self.buf = memoryview(blob)[4:]
        self.pos = 0

    def _align(self, n: int) -> None:
        rem = self.pos % n
        if rem:
            self.pos += n - rem

    def read_u32(self) -> int:
        self._align(4)
        val = struct.unpack_from(self.endian + "I", self.buf, self.pos)[0]
        self.pos += 4
        return int(val)

    def read_i32(self) -> int:
        self._align(4)
        val = struct.unpack_from(self.endian + "i", self.buf, self.pos)[0]
        self.pos += 4
        return int(val)

    def read_f32(self) -> float:
        self._align(4)
        val = struct.unpack_from(self.endian + "f", self.buf, self.pos)[0]
        self.pos += 4
        return float(val)

    def read_f64(self) -> float:
        self._align(8)
        val = struct.unpack_from(self.endian + "d", self.buf, self.pos)[0]
        self.pos += 8
        return float(val)

    def read_f64_array(self, count: int) -> List[float]:
        if count <= 0:
            return []
        self._align(8)
        vals = struct.unpack_from(f"{self.endian}{count}d", self.buf, self.pos)
        self.pos += 8 * count
        return [float(v) for v in vals]

    def read_f32_array(self, count: int) -> List[float]:
        if count <= 0:
            return []
        self._align(4)
        vals = struct.unpack_from(f"{self.endian}{count}f", self.buf, self.pos)
        self.pos += 4 * count
        return [float(v) for v in vals]

    def read_string(self) -> str:
        length = self.read_u32()
        if length == 0:
            return ""
        raw = bytes(self.buf[self.pos : self.pos + length])
        self.pos += length
        return raw.rstrip(b"\x00").decode("utf-8", errors="replace")

    def read_header(self) -> Dict[str, Any]:
        sec = self.read_i32()
        nanosec = self.read_u32()
        frame_id = self.read_string()
        return {"sec": sec, "nanosec": nanosec, "frame_id": frame_id}


class CDRWriter:
    """Spec-compliant OMG CDR v1 little-endian writer (for ROS 2 compatibility & unit tests)."""

    def __init__(self) -> None:
        self.buf = bytearray()

    def _align(self, n: int) -> None:
        rem = len(self.buf) % n
        if rem:
            self.buf.extend(b"\x00" * (n - rem))

    def write_u32(self, v: int) -> None:
        self._align(4)
        self.buf.extend(struct.pack("<I", int(v)))

    def write_i32(self, v: int) -> None:
        self._align(4)
        self.buf.extend(struct.pack("<i", int(v)))

    def write_f32_array(self, vals: Sequence[float]) -> None:
        if not vals:
            return
        self._align(4)
        self.buf.extend(struct.pack(f"<{len(vals)}f", *[float(x) for x in vals]))

    def write_f64_array(self, vals: Sequence[float]) -> None:
        if not vals:
            return
        self._align(8)
        self.buf.extend(struct.pack(f"<{len(vals)}d", *[float(x) for x in vals]))

    def write_string(self, s: str) -> None:
        enc = s.encode("utf-8") + b"\x00"
        self.write_u32(len(enc))
        self.buf.extend(enc)

    def write_header(self, sec: int = 0, nanosec: int = 0, frame_id: str = "base_link") -> None:
        self.write_i32(sec)
        self.write_u32(nanosec)
        self.write_string(frame_id)

    def finish(self) -> bytes:
        return CDR_LE_HEADER + bytes(self.buf)


def _quat_to_euler_deg(qx: float, qy: float, qz: float, qw: float) -> Tuple[float, float, float]:
    sinr = 2.0 * (qw * qx + qy * qz)
    cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.degrees(math.atan2(sinr, cosr))

    sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.degrees(math.asin(sinp))

    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.degrees(math.atan2(siny, cosy))
    return roll, pitch, yaw


# --- Standard ROS 2 Message Binary CDR Decoders ---


def decode_twist_cdr(blob: bytes) -> Dict[str, Any]:
    r = CDRReader(blob)
    lx, ly, lz, ax, ay, az = r.read_f64_array(6)
    return {
        "linear_x": lx,
        "linear_y": ly,
        "linear_z": lz,
        "angular_x": ax,
        "angular_y": ay,
        "angular_z": az,
    }


def decode_imu_cdr(blob: bytes) -> Dict[str, Any]:
    r = CDRReader(blob)
    hdr = r.read_header()
    qx, qy, qz, qw = r.read_f64_array(4)
    r.read_f64_array(9)  # orientation_covariance
    gx, gy, gz = r.read_f64_array(3)
    r.read_f64_array(9)  # angular_velocity_covariance
    ax, ay, az = r.read_f64_array(3)
    roll, pitch, yaw = _quat_to_euler_deg(qx, qy, qz, qw)
    accel_g = math.sqrt(ax * ax + ay * ay + az * az) / 9.80665
    return {
        "header": hdr,
        "roll_deg": round(roll, 3),
        "pitch_deg": round(pitch, 3),
        "yaw_deg": round(yaw, 3),
        "tilt_deg": round(math.hypot(roll, pitch), 3),
        "yaw_rate": gz,
        "angular_velocity_z": gz,
        "accel_g": round(accel_g, 3),
    }


def decode_odometry_cdr(blob: bytes) -> Dict[str, Any]:
    r = CDRReader(blob)
    hdr = r.read_header()
    child = r.read_string()
    px, py, pz, qx, qy, qz, qw = r.read_f64_array(7)
    r.read_f64_array(36)  # pose covariance
    lx, ly, lz, ax, ay, az = r.read_f64_array(6)
    _, _, yaw_deg = _quat_to_euler_deg(qx, qy, qz, qw)
    return {
        "header": hdr,
        "child_frame_id": child,
        "x": px,
        "y": py,
        "z": pz,
        "yaw_rad": math.radians(yaw_deg),
        "vx": lx,
        "vy": ly,
        "wz": az,
        "linear_x": lx,
        "angular_z": az,
    }


def decode_joint_state_cdr(blob: bytes) -> Dict[str, Any]:
    r = CDRReader(blob)
    hdr = r.read_header()
    n_names = r.read_u32()
    names = [r.read_string() for _ in range(n_names)]
    n_pos = r.read_u32()
    pos_rad = r.read_f64_array(n_pos)
    n_vel = r.read_u32()
    vel = r.read_f64_array(n_vel)
    n_eff = r.read_u32()
    eff = r.read_f64_array(n_eff)
    return {
        "header": hdr,
        "name": names,
        "position_rad": pos_rad,
        "position_deg": [round(math.degrees(x), 3) for x in pos_rad],
        "velocity": vel,
        "effort": eff,
    }


def decode_float32_multiarray_cdr(blob: bytes) -> Dict[str, Any]:
    r = CDRReader(blob)
    n_dims = r.read_u32()
    dims = []
    for _ in range(n_dims):
        label = r.read_string()
        size = r.read_u32()
        stride = r.read_u32()
        dims.append({"label": label, "size": size, "stride": stride})
    data_offset = r.read_u32()
    n_data = r.read_u32()
    data = r.read_f32_array(n_data)
    out: Dict[str, Any] = {"dims": dims, "data_offset": data_offset, "data": data}
    if len(data) == 64:
        out["tof_8x8"] = [data[i * 8 : (i + 1) * 8] for i in range(8)]
    return out


def decode_ros2_cdr_by_type(msg_type: str, blob: bytes) -> Optional[Dict[str, Any]]:
    """Dispatch binary CDR decoding based on ROS 2 message type string."""
    t = msg_type.lower()
    try:
        if "twist" in t and "stamped" not in t and "covariance" not in t:
            return decode_twist_cdr(blob)
        if "sensor_msgs" in t and "imu" in t:
            return decode_imu_cdr(blob)
        if "odometry" in t:
            return decode_odometry_cdr(blob)
        if "jointstate" in t:
            return decode_joint_state_cdr(blob)
        if "float32multiarray" in t:
            return decode_float32_multiarray_cdr(blob)
    except Exception:
        return None
    return None


# --- Matching Binary CDR Encoders (for hardware tools & deterministic bag tests) ---


def encode_twist_cdr(vx: float, wz: float, vy: float = 0.0) -> bytes:
    w = CDRWriter()
    w.write_f64_array([vx, vy, 0.0, 0.0, 0.0, wz])
    return w.finish()


def encode_imu_cdr(
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
    yaw_rate: float = 0.0,
    accel_z_mps2: float = 9.80665,
    frame_id: str = "imu_link",
) -> bytes:
    r = math.radians(roll_deg) * 0.5
    p = math.radians(pitch_deg) * 0.5
    qx = math.sin(r) * math.cos(p)
    qy = math.cos(r) * math.sin(p)
    qz = -math.sin(r) * math.sin(p)
    qw = math.cos(r) * math.cos(p)
    w = CDRWriter()
    w.write_header(frame_id=frame_id)
    w.write_f64_array([qx, qy, qz, qw])
    w.write_f64_array([0.0] * 9)
    w.write_f64_array([0.0, 0.0, yaw_rate])
    w.write_f64_array([0.0] * 9)
    w.write_f64_array([0.0, 0.0, accel_z_mps2])
    w.write_f64_array([0.0] * 9)
    return w.finish()


def encode_odometry_cdr(
    x: float, y: float, yaw_rad: float, vx: float, wz: float, frame_id: str = "odom"
) -> bytes:
    w = CDRWriter()
    w.write_header(frame_id=frame_id)
    w.write_string("base_link")
    w.write_f64_array([x, y, 0.0, 0.0, 0.0, math.sin(yaw_rad * 0.5), math.cos(yaw_rad * 0.5)])
    w.write_f64_array([0.0] * 36)
    w.write_f64_array([vx, 0.0, 0.0, 0.0, 0.0, wz])
    w.write_f64_array([0.0] * 36)
    return w.finish()


def encode_joint_state_cdr(
    names: Sequence[str], positions_deg: Sequence[float], frame_id: str = "v14_turret"
) -> bytes:
    w = CDRWriter()
    w.write_header(frame_id=frame_id)
    w.write_u32(len(names))
    for nm in names:
        w.write_string(nm)
    w.write_u32(len(positions_deg))
    w.write_f64_array([math.radians(a) for a in positions_deg])
    w.write_u32(0)  # velocity
    w.write_u32(0)  # effort
    return w.finish()


def encode_float32_multiarray_cdr(flat_data: Sequence[float], label: str = "tof_8x8") -> bytes:
    w = CDRWriter()
    w.write_u32(1)  # 1 dim
    w.write_string(label)
    w.write_u32(len(flat_data))
    w.write_u32(len(flat_data))
    w.write_u32(0)  # data_offset
    w.write_u32(len(flat_data))
    w.write_f32_array(flat_data)
    return w.finish()


# --- Pure-Python MCAP v0 Reader / Writer (zero external pip deps) ---

MCAP_MAGIC = b"\x89MCAP0\r\n"
MCAP_OP_HEADER = 0x01
MCAP_OP_FOOTER = 0x02
MCAP_OP_SCHEMA = 0x03
MCAP_OP_CHANNEL = 0x04
MCAP_OP_MESSAGE = 0x05
MCAP_OP_CHUNK = 0x06


def _read_mcap_str(buf: memoryview, pos: int) -> Tuple[str, int]:
    length = struct.unpack_from("<I", buf, pos)[0]
    pos += 4
    s = bytes(buf[pos : pos + length]).decode("utf-8", errors="replace")
    return s, pos + length


def read_mcap_messages(raw: bytes) -> List[Tuple[str, str, int, bytes]]:
    """Parse MCAP v0 records (uncompressed or zlib-chunked) into `(topic, msg_type, log_time_ns, data)`."""
    if not raw.startswith(MCAP_MAGIC):
        raise ValueError("Invalid MCAP v0 magic header")

    schemas: Dict[int, str] = {}
    channels: Dict[int, Tuple[str, int]] = {}
    messages: List[Tuple[str, str, int, bytes]] = []

    def parse_stream(view: memoryview) -> None:
        pos = 0
        end = len(view)
        while pos + 9 <= end:
            op = view[pos]
            rec_len = struct.unpack_from("<Q", view, pos + 1)[0]
            pos += 9
            if pos + rec_len > end:
                break
            body = view[pos : pos + rec_len]
            pos += rec_len

            if op == MCAP_OP_SCHEMA:
                sid = struct.unpack_from("<H", body, 0)[0]
                name, _ = _read_mcap_str(body, 2)
                schemas[sid] = name
            elif op == MCAP_OP_CHANNEL:
                cid, sid = struct.unpack_from("<HH", body, 0)
                topic, _ = _read_mcap_str(body, 4)
                channels[cid] = (topic, sid)
            elif op == MCAP_OP_MESSAGE:
                cid, _seq, log_time, _pub_time = struct.unpack_from("<HIQQ", body, 0)
                data = bytes(body[22:])
                topic, sid = channels.get(cid, ("", 0))
                msg_type = schemas.get(sid, "")
                messages.append((topic, msg_type, int(log_time), data))
            elif op == MCAP_OP_CHUNK:
                # start(8) + end(8) + uncompressed_size(8) + crc(4) + compression(str) + records(bytes)
                comp, p2 = _read_mcap_str(body, 28)
                rec_bytes_len = struct.unpack_from("<Q", body, p2)[0]
                comp_data = bytes(body[p2 + 8 : p2 + 8 + rec_bytes_len])
                if comp in ("", "none"):
                    parse_stream(memoryview(comp_data))
                elif comp == "zlib":
                    parse_stream(memoryview(zlib.decompress(comp_data)))
            elif op == MCAP_OP_FOOTER:
                break

    # Trim trailing magic if present
    end_idx = len(raw) - len(MCAP_MAGIC) if raw.endswith(MCAP_MAGIC) else len(raw)
    parse_stream(memoryview(raw)[len(MCAP_MAGIC) : end_idx])
    messages.sort(key=lambda m: m[2])
    return messages


def write_mcap_v0(
    channels: Sequence[Tuple[int, str, str]],
    messages: Sequence[Tuple[int, int, bytes]],
) -> bytes:
    """Write a valid MCAP v0 file (channels: `(cid, topic, schema_name)`, messages: `(cid, ts_ns, data)`)."""
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<I", len(b)) + b

    def pack_rec(op: int, body: bytes) -> bytes:
        return struct.pack("<BQ", op, len(body)) + body

    out = bytearray(MCAP_MAGIC)
    out.extend(pack_rec(MCAP_OP_HEADER, pack_str("ros2") + pack_str("rollm")))
    for cid, topic, schema_name in channels:
        out.extend(pack_rec(MCAP_OP_SCHEMA, struct.pack("<H", cid) + pack_str(schema_name) + pack_str("ros2msg") + struct.pack("<I", 0)))
        out.extend(pack_rec(MCAP_OP_CHANNEL, struct.pack("<HH", cid, cid) + pack_str(topic) + pack_str("cdr") + struct.pack("<I", 0)))
    for seq, (cid, ts_ns, data) in enumerate(messages):
        body = struct.pack("<HIQQ", cid, seq, int(ts_ns), int(ts_ns)) + data
        out.extend(pack_rec(MCAP_OP_MESSAGE, body))
    out.extend(pack_rec(MCAP_OP_FOOTER, struct.pack("<QQI", 0, 0, 0)))
    out.extend(MCAP_MAGIC)
    return bytes(out)
