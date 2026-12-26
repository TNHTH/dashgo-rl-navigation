"""训练与离线诊断共用的奖励参数及判据，不依赖 Isaac Lab。"""

import os

import torch


PHYSICS_DT = 1 / 60
CONTROL_DECIMATION = 3
EPISODE_LENGTH_S = 90.0


def get_env_float(name: str, default: float) -> float:
    """读取环境变量浮点配置，解析失败时回退默认值。"""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


REWARD_CONFIG = {
    "terminal_reward": 80.0,
    "goal_reward_threshold": 0.25,
    "collision_threshold": 120.0,
    "collision_penalty_grace_steps": 50,
    "collision_termination_grace_steps": 20,
    "collision_sustained_frames": 3,
    "out_of_bounds_threshold": 8.0,
    "undesired_contacts_threshold": 5.0,
    "unsafe_speed_threshold": 0.6,
    "goal_stop_velocity": 0.08,
    "progress_weight": 1.0,
    "target_speed": 0.22,
    "facing_threshold": 0.75,
    "high_speed_threshold": 0.18,
    "high_speed_reward": 0.1,
    "safe_distance": 0.35,
    "obstacle_penalty_threshold": 0.60,
    "collision_decay": 4.0,
    "facing_reward_scale": 0.3,
    "facing_angle_scale": 0.7,
    "alive_penalty": 1.0,
    "reward_clip_min": -20.0,
    "reward_clip_max": 120.0,
    "reverse_escape_term_weight": get_env_float("DASHGO_REVERSE_ESCAPE_WEIGHT", 0.0),
    "reverse_escape_front_blocked": get_env_float("DASHGO_REVERSE_ESCAPE_FRONT_BLOCKED", 0.55),
    "reverse_escape_rear_clear": get_env_float("DASHGO_REVERSE_ESCAPE_REAR_CLEAR", 0.80),
    "reverse_escape_progress_threshold": get_env_float("DASHGO_REVERSE_ESCAPE_PROGRESS_THRESHOLD", 0.02),
    "reverse_escape_ang_penalty": get_env_float("DASHGO_REVERSE_ESCAPE_ANG_PENALTY", 0.10),
    "progress_stall_term_weight": get_env_float("DASHGO_PROGRESS_STALL_WEIGHT", 3.5),
    "orbit_term_weight": get_env_float("DASHGO_ORBIT_WEIGHT", 3.0),
    "orbit_activation_distance": get_env_float("DASHGO_ORBIT_ACTIVATION_DISTANCE", 0.75),
    "orbit_min_progress": get_env_float("DASHGO_ORBIT_MIN_PROGRESS", 0.01),
    "orbit_min_angular_speed": get_env_float("DASHGO_ORBIT_MIN_ANGULAR_SPEED", 0.35),
    "orbit_max_forward_speed": get_env_float("DASHGO_ORBIT_MAX_FORWARD_SPEED", 0.18),
    "orbit_trigger_steps": get_env_float("DASHGO_ORBIT_TRIGGER_STEPS", 10.0),
}

# 仅包含当前 DashgoRewardsCfg 的各项权重。旧复合奖励中的同名参数不代表启用。
REWARD_WEIGHTS = {
    "reach_goal": REWARD_CONFIG["terminal_reward"],
    "shaping_distance": -0.5,
    "progress_velocity": 2.5,
    "target_speed": 0.3,
    "facing_goal": 0.05,
    "obstacle_proximity": -4.0,
    "progress_stall": -REWARD_CONFIG["progress_stall_term_weight"],
    "orbit_penalty": -REWARD_CONFIG["orbit_term_weight"],
    "reverse_escape": REWARD_CONFIG["reverse_escape_term_weight"],
    "action_smoothness": 0.02,
    "collision": -150.0,
    "undesired_contacts": -2.0,
    "unsafe_speed_penalty": -4.0,
    "alive_penalty": -0.02,
    "log_distance": 0.0,
    "log_velocity": 0.0,
    "out_of_bounds": -200.0,
}


def reached_goal(distance: torch.Tensor, velocity_x: torch.Tensor, threshold: float) -> torch.Tensor:
    """位置或速度无效时，不能将其替换为零并计为到达。"""
    return (distance < threshold) & (velocity_x.abs() < REWARD_CONFIG["goal_stop_velocity"])


def collision_indicator(force: torch.Tensor, steps: torch.Tensor, threshold: float) -> torch.Tensor:
    return ((force > threshold) & (steps >= REWARD_CONFIG["collision_penalty_grace_steps"])).float()
