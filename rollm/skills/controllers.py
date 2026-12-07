"""Robotics control & reward skills (Eureka-evolvable & self-healing target)."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple


# EUREKA_TUNABLE_PARAMS_START
NAV_KP_LINEAR: float = 0.85
NAV_KP_ANGULAR: float = 1.15
OBSTACLE_REPULSION_GAIN: float = 1.35
OBSTACLE_INFLUENCE_RADIUS: float = 1.65
REWARD_DIST_WEIGHT: float = 1.4
REWARD_SMOOTHNESS_PENALTY: float = 0.08
REWARD_CLEARANCE_BONUS: float = 0.35
# EUREKA_TUNABLE_PARAMS_END


def validate_joint_limits(
    action: Sequence[float],
    max_linear: float = 1.2,
    max_angular: float = 1.5,
) -> List[float]:
    """Clamp continuous robot action [dx, dy, dtheta, gripper] within safe hardware limits."""
    if len(action) < 4:
        raise ValueError(f"Expected 4D action vector, got length {len(action)}")
    dx = max(-max_linear, min(max_linear, float(action[0])))
    dy = max(-max_linear, min(max_linear, float(action[1])))
    dtheta = max(-max_angular, min(max_angular, float(action[2])))
    gripper = max(-1.0, min(1.0, float(action[3])))
    return [dx, dy, dtheta, gripper]


def compute_navigation_action(
    robot_x: float,
    robot_y: float,
    robot_theta: float,
    target_x: float,
    target_y: float,
    obstacles: Sequence[Tuple[float, float, float]],
    gripper_cmd: float = 0.0,
    max_speed: float = 1.2,
) -> List[float]:
    """Potential-field + proportional heading controller for collision-free motion.

    Args:
        robot_x, robot_y, robot_theta: Current robot pose in meters / radians.
        target_x, target_y: Desired goal position in meters.
        obstacles: Sequence of (ox, oy, radius) circular obstacles.
        gripper_cmd: -1.0 (open), 0.0 (hold), +1.0 (close).
        max_speed: Linear speed cap in m/s.
    """
    err_x = target_x - robot_x
    err_y = target_y - robot_y
    dist = math.hypot(err_x, err_y)

    if dist > 1e-6:
        speed = min(max_speed, NAV_KP_LINEAR * dist)
        vx = (err_x / dist) * speed
        vy = (err_y / dist) * speed
    else:
        vx, vy = 0.0, 0.0

    # Repulsive potential around obstacles (cuMotion-inspired safety margin)
    for ox, oy, radius in obstacles:
        dx_o = robot_x - ox
        dy_o = robot_y - oy
        d_center = math.hypot(dx_o, dy_o)
        clearance = max(d_center - radius, 0.05)
        if clearance < OBSTACLE_INFLUENCE_RADIUS and d_center > 1e-6:
            strength = OBSTACLE_REPULSION_GAIN * (
                1.0 / clearance - 1.0 / OBSTACLE_INFLUENCE_RADIUS
            )
            strength = min(strength, max_speed * 1.5)
            nx = dx_o / d_center
            ny = dy_o / d_center
            # Radial repulsion + tangential swirl prevents potential-field local minima
            vx += (nx - 0.45 * ny) * strength
            vy += (ny + 0.45 * nx) * strength

    # Normalize linear velocity if combined vector exceeds max_speed
    vel_mag = math.hypot(vx, vy)
    if vel_mag > max_speed and vel_mag > 1e-6:
        scale = max_speed / vel_mag
        vx *= scale
        vy *= scale

    desired_theta = math.atan2(vy, vx) if vel_mag > 0.05 else robot_theta
    ang_err = math.atan2(
        math.sin(desired_theta - robot_theta),
        math.cos(desired_theta - robot_theta),
    )
    dtheta = NAV_KP_ANGULAR * ang_err

    return validate_joint_limits([vx, vy, dtheta, gripper_cmd], max_linear=max_speed)


def compute_manipulation_reward(
    dist_to_target: float,
    min_obstacle_dist: float,
    action_norm: float,
    grasped: bool = False,
    delivered: bool = False,
    collided: bool = False,
) -> Dict[str, float]:
    """Eureka-evolvable dense reward function returning total reward and components."""
    dist_term = -REWARD_DIST_WEIGHT * dist_to_target
    smooth_term = -REWARD_SMOOTHNESS_PENALTY * (action_norm ** 2)
    clearance_term = (
        REWARD_CLEARANCE_BONUS * min(min_obstacle_dist, 1.5)
        if min_obstacle_dist > 0.0
        else -2.0
    )
    grasp_bonus = 2.0 if grasped else 0.0
    deliver_bonus = 5.0 if delivered else 0.0
    collision_penalty = -6.0 if collided else 0.0

    total = (
        dist_term
        + smooth_term
        + clearance_term
        + grasp_bonus
        + deliver_bonus
        + collision_penalty
    )
    return {
        "total": float(total),
        "dist_term": float(dist_term),
        "smooth_term": float(smooth_term),
        "clearance_term": float(clearance_term),
        "grasp_bonus": float(grasp_bonus),
        "deliver_bonus": float(deliver_bonus),
        "collision_penalty": float(collision_penalty),
    }
