"""Live Jetson Orin Nano Hardware Drivers for Toto: ROS 2 (rclpy), STS3250 Serial Bus & Sidecar Proxy.

Safety-first design:
  - Defaults to `dry_run=True` unless `--enable-hardware` is explicitly supplied on Orin.
  - Every command written to `/cmd_vel`, STS3250 servos, or upstream `:8448` MUST already
    have passed through `TotoSafetyGuard`.
  - Encodes genuine Feetech STS3250 serial protocol packets (`0xFF 0xFF ID LEN INSTR ... CKSUM`)
    with `SYNC_WRITE (0x83)` for atomic 6-axis V14 Imperial neck updates at 1 Mbps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import time
from typing import Any, Dict, List, Optional, Sequence
import urllib.request

from rollm.os_bridge.nitros_bus import NITROSTopicBus, QoSProfile
from rollm.toto.config import TotoHardwareConfig, V14_PARK_POSE_DEG, V14_PRESETS_DEG


# Feetech STS3250 protocol constants (12-bit 0..4095 position = 0..360 deg)
STS_HEADER = (0xFF, 0xFF)
STS_BROADCAST_ID = 0xFE
STS_INSTR_READ = 0x02
STS_INSTR_WRITE = 0x03
STS_INSTR_SYNC_WRITE = 0x83
STS_ADDR_TORQUE_ENABLE = 0x28
STS_ADDR_GOAL_POSITION = 0x2A
STS_ADDR_PRESENT_POSITION = 0x38
STS_TICKS_PER_DEG = 4096.0 / 360.0


def sts3250_checksum(packet_body: Sequence[int]) -> int:
    """Feetech STS/SCS checksum: (~sum(ID..last_param)) & 0xFF."""
    return (~sum(packet_body)) & 0xFF


def deg_to_sts_ticks(
    angle_deg: float, zero_tick: int = 2048, direction: int = 1
) -> int:
    ticks = int(round(zero_tick + direction * angle_deg * STS_TICKS_PER_DEG))
    return max(0, min(4095, ticks))


def sts_ticks_to_deg(
    ticks: int, zero_tick: int = 2048, direction: int = 1
) -> float:
    return round((int(ticks) - zero_tick) / (direction * STS_TICKS_PER_DEG), 2)


def build_sts3250_sync_write_packet(
    servo_ids: Sequence[int],
    angles_deg: Sequence[float],
    speed_dps: float = 45.0,
    zero_ticks: Sequence[int] = (2048, 2048, 2048, 2048, 2048, 2048),
    directions: Sequence[int] = (1, 1, 1, 1, 1, 1),
) -> bytes:
    """Build an atomic Feetech STS3250 SYNC_WRITE (0x83) packet for all 6 V14 neck axes.

    Each servo receives 6 bytes starting at `STS_ADDR_GOAL_POSITION` (0x2A):
      [pos_lo, pos_hi, time_lo=0, time_hi=0, speed_lo, speed_hi]
    """
    n = min(len(servo_ids), len(angles_deg))
    speed_ticks = max(40, min(2400, int(round(speed_dps * STS_TICKS_PER_DEG))))
    data_per_servo = 6
    body: List[int] = [
        STS_BROADCAST_ID,
        (data_per_servo + 1) * n + 4,
        STS_INSTR_SYNC_WRITE,
        STS_ADDR_GOAL_POSITION,
        data_per_servo,
    ]
    for i in range(n):
        sid = int(servo_ids[i]) & 0xFF
        ticks = deg_to_sts_ticks(
            float(angles_deg[i]),
            zero_tick=int(zero_ticks[i]) if i < len(zero_ticks) else 2048,
            direction=int(directions[i]) if i < len(directions) else 1,
        )
        body.extend(
            [
                sid,
                ticks & 0xFF,
                (ticks >> 8) & 0xFF,
                0x00,
                0x00,
                speed_ticks & 0xFF,
                (speed_ticks >> 8) & 0xFF,
            ]
        )
    ck = sts3250_checksum(body)
    return bytes(list(STS_HEADER) + body + [ck])


class STS3250SerialDriver:
    """Feetech STS3250 6-axis serial bus driver for Toto's V14 Imperial Neck.

    Opens `/dev/ttyUSB0` (1,000,000 baud) only when `dry_run=False` and `pyserial`
    is available on Toto's Jetson Orin. In dry-run mode, validates V14 angle bounds
    and stores the exact encoded Feetech `SYNC_WRITE` frame for inspection.
    """

    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        baudrate: int = 1_000_000,
        servo_ids: Sequence[int] = (1, 2, 3, 4, 5, 6),
        cfg: Optional[TotoHardwareConfig] = None,
        dry_run: bool = True,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.servo_ids = list(servo_ids)
        self.cfg = cfg or TotoHardwareConfig()
        self.dry_run = dry_run
        self._serial: Any = None
        self.connected = False
        self.last_packet_hex: str = ""
        self.last_angles_deg: List[float] = list(V14_PRESETS_DEG["live_neutral"])
        self.packets_sent: int = 0
        self.last_error: Optional[str] = None

        if not self.dry_run:
            self._open_serial()

    def _open_serial(self) -> None:
        try:
            import serial  # type: ignore[import-not-found]

            self._serial = serial.Serial(self.port, self.baudrate, timeout=0.02)
            self.connected = True
        except Exception as exc:
            self.last_error = f"Serial open failed ({self.port}): {exc}; staying in dry_run"
            self.dry_run = True
            self.connected = False

    def _clamp_v14(self, angles_deg: Sequence[float]) -> List[float]:
        out: List[float] = []
        for i in range(6):
            lo, hi = self.cfg.v14_joint_limits_deg[i]
            val = float(angles_deg[i]) if i < len(angles_deg) else 0.0
            out.append(round(max(lo, min(hi, val)), 2))
        return out

    def write_v14_angles(
        self, angles_deg: Sequence[float], speed_dps: Optional[float] = None
    ) -> Dict[str, Any]:
        safe_angles = self._clamp_v14(angles_deg)
        spd = min(
            self.cfg.v14_max_joint_vel_dps,
            speed_dps if speed_dps is not None else 45.0,
        )
        pkt = build_sts3250_sync_write_packet(
            self.servo_ids, safe_angles, speed_dps=spd
        )
        self.last_packet_hex = pkt.hex()
        self.last_angles_deg = safe_angles
        self.packets_sent += 1

        written = False
        if not self.dry_run and self._serial is not None:
            try:
                self._serial.write(pkt)
                written = True
            except Exception as exc:
                self.last_error = str(exc)

        return {
            "written_to_bus": written,
            "dry_run": self.dry_run,
            "angles_deg": safe_angles,
            "packet_bytes": len(pkt),
            "packet_hex": self.last_packet_hex,
        }

    def park(self) -> Dict[str, Any]:
        return self.write_v14_angles(V14_PARK_POSE_DEG, speed_dps=30.0)

    def status(self) -> Dict[str, Any]:
        return {
            "port": self.port,
            "baudrate": self.baudrate,
            "servo_ids": self.servo_ids,
            "dry_run": self.dry_run,
            "connected": self.connected,
            "packets_sent": self.packets_sent,
            "last_angles_deg": self.last_angles_deg,
            "last_packet_hex": self.last_packet_hex[:64],
            "last_error": self.last_error,
        }


class TotoROS2Driver:
    """Native ROS 2 (`rclpy`) + NITROS topic driver for Toto on Jetson Orin.

    Publishes verified commands to:
      - `/cmd_vel` (`geometry_msgs/Twist`)
      - `/v14/joint_commands` (`sensor_msgs/JointState`)
      - `/toto/safety/events` (`std_msgs/String`)
    And mirrors subscriptions to:
      - `/odom`, `/toto/tof_8x8`, `/imu/data`, `/v14/joint_states`
    Gracefully runs on ROLLM's in-process `NITROSTopicBus` when `rclpy` is not installed.
    """

    def __init__(
        self,
        bus: NITROSTopicBus,
        node_name: str = "toto_rollm_driver",
        enable_rclpy: bool = False,
    ) -> None:
        self.bus = bus
        self.node_name = node_name
        self.rclpy_available = False
        self.rclpy_active = False
        self._node: Any = None
        self._pub_cmd_vel: Any = None
        self._pub_v14: Any = None
        self.cmd_vel_count = 0
        self.v14_cmd_count = 0

        # Always declare NITROS topics mirroring ROS 2 names
        self.bus.declare_topic("/cmd_vel", "geometry_msgs/Twist", QoSProfile("RELIABLE", "VOLATILE", 16))
        self.bus.declare_topic("/v14/joint_commands", "sensor_msgs/JointState", QoSProfile("RELIABLE", "VOLATILE", 16))
        self.bus.declare_topic("/toto/tof_8x8", "std_msgs/Float32MultiArray", QoSProfile("BEST_EFFORT", "VOLATILE", 8))
        self.bus.declare_topic("/imu/data", "sensor_msgs/Imu", QoSProfile("BEST_EFFORT", "VOLATILE", 8))
        self.bus.declare_topic("/odom", "nav_msgs/Odometry", QoSProfile("BEST_EFFORT", "VOLATILE", 8))

        try:
            import rclpy  # type: ignore[import-not-found]

            self.rclpy_available = True
            if enable_rclpy:
                if not rclpy.ok():
                    rclpy.init(args=None)
                from geometry_msgs.msg import Twist  # type: ignore[import-not-found]
                from sensor_msgs.msg import JointState  # type: ignore[import-not-found]

                self._node = rclpy.create_node(self.node_name)
                self._pub_cmd_vel = self._node.create_publisher(Twist, "/cmd_vel", 10)
                self._pub_v14 = self._node.create_publisher(JointState, "/v14/joint_commands", 10)
                self._twist_cls = Twist
                self._joint_state_cls = JointState
                self.rclpy_active = True
        except Exception:
            self.rclpy_active = False

    def publish_commands(
        self, base_cmd: Sequence[float], v14_angles_deg: Sequence[float]
    ) -> None:
        vx = float(base_cmd[0])
        wz = float(base_cmd[1])
        angles = [float(a) for a in v14_angles_deg[:6]]

        self.bus.publish(
            "/cmd_vel",
            {"linear_x": vx, "angular_z": wz},
            msg_type="geometry_msgs/Twist",
            frame_id="base_link",
        )
        self.bus.publish(
            "/v14/joint_commands",
            {
                "names": ["j0_yaw", "j1_shoulder", "j2_elbow", "j3_wrist", "j4_tilt", "j5_roll"],
                "position_deg": angles,
                "position_rad": [round(math.radians(a), 4) for a in angles],
            },
            msg_type="sensor_msgs/JointState",
            frame_id="v14_turret",
        )
        self.cmd_vel_count += 1
        self.v14_cmd_count += 1

        if self.rclpy_active and self._pub_cmd_vel is not None:
            tw = self._twist_cls()
            tw.linear.x = vx
            tw.angular.z = wz
            self._pub_cmd_vel.publish(tw)

            js = self._joint_state_cls()
            js.name = ["j0_yaw", "j1_shoulder", "j2_elbow", "j3_wrist", "j4_tilt", "j5_roll"]
            js.position = [math.radians(a) for a in angles]
            self._pub_v14.publish(js)

    def status(self) -> Dict[str, Any]:
        return {
            "node_name": self.node_name,
            "rclpy_available": self.rclpy_available,
            "rclpy_active": self.rclpy_active,
            "transport": "ROS2-rclpy + NITROS" if self.rclpy_active else "NITROS-InProcess",
            "cmd_vel_published": self.cmd_vel_count,
            "v14_cmd_published": self.v14_cmd_count,
        }


class UpstreamTotoProxy:
    """Optional sidecar HTTP proxy forwarding verified intents/stops to Toto's existing :8448 service."""

    def __init__(self, upstream_url: Optional[str] = None, token: str = "") -> None:
        self.upstream_url = (upstream_url or "").rstrip("/")
        self.token = token
        self.forwarded_count = 0
        self.last_error: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return bool(self.upstream_url)

    def forward_post(self, path: str, body: Dict[str, Any], timeout: float = 1.5) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        url = f"{self.upstream_url}{path}"
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                self.forwarded_count += 1
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            self.last_error = str(exc)
            return None

    def status(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "upstream_url": self.upstream_url or "standalone",
            "forwarded_count": self.forwarded_count,
            "last_error": self.last_error,
        }


class TotoHardwareBus:
    """Unified hardware output facade composing ROS 2, STS3250 serial bus, and upstream sidecar proxy."""

    def __init__(
        self,
        bus: NITROSTopicBus,
        cfg: Optional[TotoHardwareConfig] = None,
        sts_port: str = "/dev/ttyUSB0",
        enable_hardware: bool = False,
        upstream_url: Optional[str] = None,
        upstream_token: str = "",
    ) -> None:
        self.cfg = cfg or TotoHardwareConfig()
        self.ros2 = TotoROS2Driver(bus=bus, enable_rclpy=enable_hardware)
        self.sts3250 = STS3250SerialDriver(
            port=sts_port, cfg=self.cfg, dry_run=not enable_hardware
        )
        self.proxy = UpstreamTotoProxy(upstream_url=upstream_url, token=upstream_token)

    def apply_verified_command(
        self,
        base_cmd: Sequence[float],
        v14_angles_deg: Sequence[float],
        is_e_stop: bool = False,
    ) -> Dict[str, Any]:
        """Dispatch a `TotoSafetyGuard`-verified command to ROS 2 + STS3250 (+ upstream E-STOP if needed)."""
        self.ros2.publish_commands(base_cmd, v14_angles_deg)
        sts_res = self.sts3250.write_v14_angles(v14_angles_deg)
        if is_e_stop and self.proxy.enabled:
            self.proxy.forward_post("/api/meowmba/control/stop", {})
        return {
            "ros2_published": True,
            "sts3250": sts_res,
            "proxy_enabled": self.proxy.enabled,
        }

    def status(self) -> Dict[str, Any]:
        return {
            "ros2": self.ros2.status(),
            "sts3250": self.sts3250.status(),
            "upstream_proxy": self.proxy.status(),
        }
