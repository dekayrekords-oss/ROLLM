"""Interactive 2.5D Mobile Manipulator Simulator integrated with NITROS & Perceptor."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch

from rollm.config import SimConfig
from rollm.os_bridge.nitros_bus import NITROSTopicBus, QoSProfile
from rollm.os_bridge.vision_pipeline import PerceptorVisionPipeline
from rollm.skills import controllers


@dataclass
class SimObject:
    name: str
    x: float
    y: float
    color_rgb: Tuple[float, float, float]
    radius: float = 0.42
    graspable: bool = True
    grasped: bool = False


@dataclass
class SimObstacle:
    name: str
    x: float
    y: float
    radius: float = 0.65


class RoboticsSimulator:
    """Deterministic robotics workspace with camera rendering, physics, and NITROS telemetry.

    Supports both autonomous mobile navigation (AMR) and pick-and-place
    manipulation tasks, publishing `/camera/rgb`, `/robot/state`, `/cmd_vel`,
    `/perception/poses`, and `/safety/events` onto the NITROS bus.
    """

    def __init__(
        self,
        cfg: Optional[SimConfig] = None,
        bus: Optional[NITROSTopicBus] = None,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg or SimConfig()
        self.bus = bus or NITROSTopicBus()
        self.rng = random.Random(seed)
        self.perceptor = PerceptorVisionPipeline(
            world_size=self.cfg.world_size, image_size=self.cfg.camera_size
        )

        # Declare standard ROS 2 / Isaac ROS topics
        self.bus.declare_topic("/camera/rgb", "sensor_msgs/Image", QoSProfile("BEST_EFFORT", "VOLATILE", 8))
        self.bus.declare_topic("/robot/state", "rollm_msgs/ProprioState", QoSProfile("RELIABLE", "TRANSIENT_LOCAL", 16))
        self.bus.declare_topic("/cmd_vel", "geometry_msgs/TwistAction", QoSProfile("RELIABLE", "VOLATILE", 16))
        self.bus.declare_topic("/perception/poses", "isaac_ros_msgs/Detection3DArray", QoSProfile("BEST_EFFORT", "VOLATILE", 8))
        self.bus.declare_topic("/safety/events", "rollm_msgs/SafetyAlert", QoSProfile("RELIABLE", "TRANSIENT_LOCAL", 32))

        self.robot_x = 1.5
        self.robot_y = 1.8
        self.robot_theta = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.gripper = -1.0  # -1 open, +1 closed
        self.held_object: Optional[str] = None
        self.target_x = 7.6
        self.target_y = 7.4
        self.step_count = 0
        self.collisions = 0
        self.delivered_objects: List[str] = []
        self.trail: List[Tuple[float, float]] = []
        self.objects: Dict[str, SimObject] = {}
        self.obstacles: List[SimObstacle] = []
        self.reset(randomize=False)

    def reset(self, randomize: bool = False) -> Dict[str, Any]:
        self.robot_x = 1.6 if not randomize else self.rng.uniform(1.0, 2.5)
        self.robot_y = 1.8 if not randomize else self.rng.uniform(1.0, 2.8)
        self.robot_theta = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.gripper = -1.0
        self.held_object = None
        self.step_count = 0
        self.collisions = 0
        self.delivered_objects = []
        self.trail = [(round(self.robot_x, 2), round(self.robot_y, 2))]

        rx = 7.4 if not randomize else self.rng.uniform(6.2, 8.6)
        ry = 3.0 if not randomize else self.rng.uniform(1.8, 4.4)
        bx = 3.2 if not randomize else self.rng.uniform(2.0, 4.4)
        by = 7.5 if not randomize else self.rng.uniform(6.5, 8.5)
        gx, gy = 8.2, 8.2

        self.objects = {
            "red_cube": SimObject("red_cube", rx, ry, (0.92, 0.16, 0.16), 0.42, True, False),
            "blue_cube": SimObject("blue_cube", bx, by, (0.16, 0.34, 0.92), 0.42, True, False),
            "green_bin": SimObject("green_bin", gx, gy, (0.14, 0.80, 0.24), 0.65, False, False),
        }
        self.obstacles = [
            SimObstacle("pillar_center", 5.0, 5.0, 0.72),
            SimObstacle("pillar_south", 4.6, 2.2, 0.55),
        ]
        self.target_x = self.objects["red_cube"].x
        self.target_y = self.objects["red_cube"].y
        self._publish_sensors()
        return self.snapshot()

    def get_state_vector(self) -> List[float]:
        """8D normalized proprioceptive + goal state vector."""
        ws = self.cfg.world_size
        return [
            self.robot_x / ws,
            self.robot_y / ws,
            math.sin(self.robot_theta),
            self.vx / self.cfg.max_linear_vel,
            self.vy / self.cfg.max_linear_vel,
            self.gripper,
            self.target_x / ws,
            self.target_y / ws,
        ]

    def get_state_tensor(self) -> torch.Tensor:
        return torch.tensor(self.get_state_vector(), dtype=torch.float32)

    def render_camera_rgb(self) -> np.ndarray:
        """Render top-down RGB camera view (H, W, 3) float32 in [0, 1]."""
        sz = self.cfg.camera_size
        img = np.full((sz, sz, 3), (0.09, 0.11, 0.14), dtype=np.float32)

        def draw_disc(wx: float, wy: float, rad: float, color: Tuple[float, float, float]) -> None:
            px = wx / self.cfg.world_size * (sz - 1)
            py = (1.0 - wy / self.cfg.world_size) * (sz - 1)
            pr = max(1.1, rad / self.cfg.world_size * sz)
            yy, xx = np.ogrid[:sz, :sz]
            mask = (xx - px) ** 2 + (yy - py) ** 2 <= pr ** 2
            img[mask] = color

        for obs in self.obstacles:
            draw_disc(obs.x, obs.y, obs.radius, (0.46, 0.48, 0.52))
        for obj in self.objects.values():
            draw_disc(obj.x, obj.y, obj.radius, obj.color_rgb)
        # Robot rendered in cyan
        draw_disc(self.robot_x, self.robot_y, 0.46, (0.12, 0.86, 0.88))
        return img

    def min_obstacle_clearance(self) -> float:
        clearances = [
            math.hypot(self.robot_x - o.x, self.robot_y - o.y) - (o.radius + self.cfg.collision_radius)
            for o in self.obstacles
        ]
        return min(clearances) if clearances else 5.0

    def _publish_sensors(self) -> Dict[str, Any]:
        rgb = self.render_camera_rgb()
        perception = self.perceptor.analyze(rgb)
        self.bus.publish("/camera/rgb", rgb, msg_type="sensor_msgs/Image", frame_id="camera_top")
        self.bus.publish("/robot/state", self.get_state_vector(), msg_type="rollm_msgs/ProprioState")
        self.bus.publish("/perception/poses", perception.to_dict(), msg_type="isaac_ros_msgs/Detection3DArray")
        return perception.to_dict()

    def step(self, action: List[float]) -> Dict[str, Any]:
        """Advance simulation by dt using safety-clamped continuous action [dx, dy, dtheta, gripper]."""
        safe_act = controllers.validate_joint_limits(
            action,
            max_linear=self.cfg.max_linear_vel,
            max_angular=self.cfg.max_angular_vel,
        )
        self.bus.publish("/cmd_vel", safe_act, msg_type="geometry_msgs/TwistAction")

        vx, vy, dtheta, grip_cmd = safe_act
        next_x = max(0.4, min(self.cfg.world_size - 0.4, self.robot_x + vx * self.cfg.dt))
        next_y = max(0.4, min(self.cfg.world_size - 0.4, self.robot_y + vy * self.cfg.dt))
        next_theta = math.atan2(
            math.sin(self.robot_theta + dtheta * self.cfg.dt),
            math.cos(self.robot_theta + dtheta * self.cfg.dt),
        )

        # Collision detection against obstacles
        collided = False
        for obs in self.obstacles:
            if math.hypot(next_x - obs.x, next_y - obs.y) < (obs.radius + self.cfg.collision_radius):
                collided = True
                break

        if collided:
            self.collisions += 1
            self.vx, self.vy = 0.0, 0.0
            self.bus.publish(
                "/safety/events",
                {"event": "collision_prevented", "step": self.step_count, "pos": [self.robot_x, self.robot_y]},
                msg_type="rollm_msgs/SafetyAlert",
            )
        else:
            self.robot_x, self.robot_y, self.robot_theta = next_x, next_y, next_theta
            self.vx, self.vy = vx, vy

        self.gripper = grip_cmd
        grasped_now = False
        delivered_now = False

        # Grasp or release logic
        if grip_cmd > 0.4 and self.held_object is None:
            for name, obj in self.objects.items():
                if obj.graspable and math.hypot(self.robot_x - obj.x, self.robot_y - obj.y) <= self.cfg.grasp_radius:
                    obj.grasped = True
                    self.held_object = name
                    grasped_now = True
                    break
        elif grip_cmd < -0.4 and self.held_object is not None:
            held = self.objects[self.held_object]
            held.grasped = False
            bin_obj = self.objects.get("green_bin")
            if bin_obj and math.hypot(held.x - bin_obj.x, held.y - bin_obj.y) <= 1.2:
                if self.held_object not in self.delivered_objects:
                    self.delivered_objects.append(self.held_object)
                delivered_now = True
            self.held_object = None

        if self.held_object is not None:
            self.objects[self.held_object].x = self.robot_x
            self.objects[self.held_object].y = self.robot_y

        self.step_count += 1
        self.trail.append((round(self.robot_x, 2), round(self.robot_y, 2)))
        if len(self.trail) > 60:
            self.trail = self.trail[-60:]

        dist = math.hypot(self.target_x - self.robot_x, self.target_y - self.robot_y)
        clearance = self.min_obstacle_clearance()
        act_norm = math.hypot(vx, vy)
        reward_info = controllers.compute_manipulation_reward(
            dist_to_target=dist,
            min_obstacle_dist=clearance,
            action_norm=act_norm,
            grasped=grasped_now or (self.held_object is not None),
            delivered=delivered_now,
            collided=collided,
        )
        self._publish_sensors()
        return {
            "state": self.get_state_vector(),
            "action": safe_act,
            "reward": reward_info["total"],
            "reward_breakdown": reward_info,
            "dist_to_target": round(dist, 3),
            "clearance": round(clearance, 3),
            "collided": collided,
            "grasped": self.held_object is not None,
            "delivered": delivered_now,
        }

    def run_controller_episode(
        self,
        target_name: str = "red_cube",
        place_in_bin: bool = False,
        target_xy: Optional[Tuple[float, float]] = None,
        max_steps: int = 36,
        action_horizon: int = 6,
    ) -> Dict[str, Any]:
        """Run the current skill controller and record multimodal transition trajectories."""
        obs_tuples = [(o.x, o.y, o.radius) for o in self.obstacles]
        trajectories: List[Dict[str, Any]] = []
        total_reward = 0.0
        phase = "approach"
        success = False

        if target_xy is not None:
            self.target_x, self.target_y = target_xy
            instruction = f"navigate to waypoint ({target_xy[0]:.1f}, {target_xy[1]:.1f})"
        elif target_name in self.objects:
            self.target_x = self.objects[target_name].x
            self.target_y = self.objects[target_name].y
            instruction = (
                f"pick up {target_name} and place in green_bin"
                if place_in_bin
                else f"move to {target_name}"
            )
        else:
            instruction = f"navigate to ({self.target_x:.1f}, {self.target_y:.1f})"

        for _ in range(max_steps):
            if place_in_bin and phase == "approach" and target_name in self.objects:
                self.target_x = self.objects[target_name].x
                self.target_y = self.objects[target_name].y
                dist_obj = math.hypot(self.target_x - self.robot_x, self.target_y - self.robot_y)
                grip_cmd = 1.0 if dist_obj <= self.cfg.grasp_radius else -1.0
            elif place_in_bin and phase == "transport":
                bin_obj = self.objects["green_bin"]
                self.target_x, self.target_y = bin_obj.x, bin_obj.y
                dist_bin = math.hypot(self.target_x - self.robot_x, self.target_y - self.robot_y)
                grip_cmd = -1.0 if dist_bin <= 0.95 else 1.0
            else:
                grip_cmd = 0.0

            state_before = self.get_state_vector()
            rgb_before = self.render_camera_rgb()

            # Compute a smooth multi-step expert chunk for System 1 flow-matching training
            chunk: List[List[float]] = []
            sim_x, sim_y, sim_th = self.robot_x, self.robot_y, self.robot_theta
            for _h in range(action_horizon):
                a = controllers.compute_navigation_action(
                    sim_x, sim_y, sim_th, self.target_x, self.target_y, obs_tuples,
                    gripper_cmd=grip_cmd, max_speed=self.cfg.max_linear_vel,
                )
                chunk.append(a)
                sim_x = max(0.4, min(self.cfg.world_size - 0.4, sim_x + a[0] * self.cfg.dt))
                sim_y = max(0.4, min(self.cfg.world_size - 0.4, sim_y + a[1] * self.cfg.dt))
                sim_th = math.atan2(
                    math.sin(sim_th + a[2] * self.cfg.dt),
                    math.cos(sim_th + a[2] * self.cfg.dt),
                )

            res = self.step(chunk[0])
            total_reward += res["reward"]
            trajectories.append(
                {
                    "instruction": instruction,
                    "state": state_before,
                    "next_state": res["state"],
                    "action_chunk": chunk,
                    "reward": res["reward"],
                    "collided": res["collided"],
                    "image": rgb_before,
                }
            )

            if place_in_bin and phase == "approach" and self.held_object == target_name:
                phase = "transport"
            elif place_in_bin and phase == "transport" and res["delivered"]:
                success = True
                break
            elif not place_in_bin and res["dist_to_target"] <= 0.65:
                success = True
                break

        return {
            "instruction": instruction,
            "success": success,
            "steps": len(trajectories),
            "total_reward": round(total_reward, 3),
            "final_dist": round(math.hypot(self.target_x - self.robot_x, self.target_y - self.robot_y), 3),
            "collisions": self.collisions,
            "trajectories": trajectories,
            "snapshot": self.snapshot(),
        }

    def snapshot(self) -> Dict[str, Any]:
        """JSON-serializable scene state for Web UI canvas & chatbot inspection."""
        rgb = self.render_camera_rgb()
        perception = self.perceptor.analyze(rgb)
        return {
            "world_size": self.cfg.world_size,
            "step_count": self.step_count,
            "collisions": self.collisions,
            "robot": {
                "x": round(self.robot_x, 3),
                "y": round(self.robot_y, 3),
                "theta": round(self.robot_theta, 3),
                "vx": round(self.vx, 3),
                "vy": round(self.vy, 3),
                "gripper": round(self.gripper, 2),
                "held_object": self.held_object,
            },
            "target": {"x": round(self.target_x, 3), "y": round(self.target_y, 3)},
            "objects": [
                {
                    "name": o.name,
                    "x": round(o.x, 3),
                    "y": round(o.y, 3),
                    "radius": o.radius,
                    "color": [int(c * 255) for c in o.color_rgb],
                    "graspable": o.graspable,
                    "grasped": o.grasped,
                }
                for o in self.objects.values()
            ],
            "obstacles": [
                {"name": o.name, "x": round(o.x, 3), "y": round(o.y, 3), "radius": o.radius}
                for o in self.obstacles
            ],
            "delivered_objects": list(self.delivered_objects),
            "trail": list(self.trail),
            "perception": perception.to_dict(),
        }
