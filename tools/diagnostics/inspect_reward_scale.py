"""打印训练默认的单项尺度与合成样例，支持从已记录的原始分项重算折扣贡献。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from dashgo_rl.envs.reward_terms import (
    CONTROL_DECIMATION,
    EPISODE_LENGTH_S,
    PHYSICS_DT,
    REWARD_CONFIG,
    REWARD_WEIGHTS,
    collision_indicator,
    reached_goal,
)
from dashgo_rl.project_paths import TRAINING_CONFIG_PATH


def contributions(raw: dict[str, float], step: int, gamma: float) -> dict[str, dict[str, float]]:
    """step 从 1 起。输入必须是 RewardManager 加权并乘 dt 之前的值。"""
    if not isinstance(step, int) or step < 1 or not 0 <= gamma <= 1:
        raise ValueError("step 必须为正整数且 gamma 在 [0, 1] 内")
    result = {}
    for name, value in raw.items():
        if name not in REWARD_WEIGHTS or not math.isfinite(value):
            raise ValueError(f"未知奖励项或无效原始值: {name}={value}")
        weighted = value * REWARD_WEIGHTS[name] * PHYSICS_DT * CONTROL_DECIMATION
        result[name] = {"raw": value, "undiscounted": weighted, "discounted": weighted * gamma ** (step - 1)}
    return result


def reward_report(gamma: float) -> dict:
    step_dt = PHYSICS_DT * CONTROL_DECIMATION
    timeout = math.ceil(EPISODE_LENGTH_S / step_dt)
    examples = {}
    for label, step, distance, velocity, force in (
        ("approach", 1, 0.30, 0.20, 0.0),
        ("stop", 25, 0.24, 0.01, 0.0),
        ("collision", 55, 0.55, 0.15, 140.0),
        ("timeout", timeout, 1.00, 0.00, 0.0),
    ):
        goal = reached_goal(torch.tensor(distance), torch.tensor(velocity), REWARD_CONFIG["goal_reward_threshold"])
        hit = collision_indicator(torch.tensor(force), torch.tensor(step), REWARD_CONFIG["collision_threshold"])
        examples[label] = {
            "step": step, "distance_m": distance, "velocity_x_m_s": velocity, "force_N": force,
            "terms": contributions(
                {"reach_goal": float(goal), "collision": float(hit), "alive_penalty": 1.0}, step, gamma
            ),
        }
    return {
        "scope": "独立合成样例只计算到达、碰撞和每步时间成本，未运行仿真，不代表整步总奖励。",
        "step_dt_s": step_dt, "timeout_steps": timeout, "gamma": gamma,
        "goal_requires_strictly_below": {
            "distance_m": REWARD_CONFIG["goal_reward_threshold"], "abs_velocity_x_m_s": REWARD_CONFIG["goal_stop_velocity"],
        },
        "weights": REWARD_WEIGHTS,
        "skipped_zero_weight_terms": [key for key, weight in REWARD_WEIGHTS.items() if weight == 0],
        "examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=TRAINING_CONFIG_PATH, help="读取 algorithm.gamma 的训练 YAML")
    parser.add_argument("--raw-json", type=Path, help='逐步原始分项 JSON 数组，每项格式 {"step": 1, "raw": {"reach_goal": 0}}')
    args = parser.parse_args()
    gamma = float(yaml.safe_load(args.config.read_text(encoding="utf-8"))["algorithm"]["gamma"])
    report = reward_report(gamma)
    if args.raw_json:
        rows = json.loads(args.raw_json.read_text(encoding="utf-8"))
        report["recorded_terms"] = [
            {"step": row["step"], "terms": contributions(row["raw"], row["step"], gamma)} for row in rows
        ]
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
