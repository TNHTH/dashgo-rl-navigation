"""仅检查奖励配置、固定张量和诊断器，无需启动 Isaac。"""

import ast
from pathlib import Path

import pytest
import torch

from dashgo_rl.envs.reward_terms import REWARD_CONFIG, REWARD_WEIGHTS, collision_indicator, reached_goal
from tools.diagnostics.inspect_reward_scale import contributions, reward_report


def test_goal_requires_distance_and_absolute_speed_strictly_below_limits():
    distance = torch.tensor([0.249, 0.250, 0.251, 0.2, 0.2, 0.2, 0.2, float("nan"), 0.2, 0.2])
    velocity = torch.tensor([0.079, 0, 0, 0.08, 0.081, -0.079, -0.08, 0, float("nan"), float("inf")])
    result = reached_goal(distance, velocity, REWARD_CONFIG["goal_reward_threshold"])
    assert result.tolist() == [True, False, False, False, False, True, False, False, False, False]


def test_collision_force_and_startup_boundaries():
    result = collision_indicator(torch.tensor([121, 120, 121, 119]), torch.tensor([49, 50, 50, 51]),
                                 REWARD_CONFIG["collision_threshold"])
    assert result.tolist() == [0.0, 0.0, 1.0, 0.0]


def test_training_config_uses_shared_weights_and_goal_threshold():
    source = Path(__file__).resolve().parents[1] / "src/dashgo_rl/dashgo_env_v2.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    for name in ("DashgoRewardsCfg", "DashgoTerminationsCfg"):
        assignments = {n.targets[0].id: n.value for n in classes[name].body if isinstance(n, ast.Assign)}
        if name == "DashgoRewardsCfg":
            assert set(assignments) == set(REWARD_WEIGHTS)
            for term, call in assignments.items():
                weight = next(arg.value for arg in call.keywords if arg.arg == "weight")
                assert ast.unparse(weight) == f"REWARD_WEIGHTS['{term}']"
        params = next(arg.value for arg in assignments["reach_goal"].keywords if arg.arg == "params")
        threshold = next(v for k, v in zip(params.keys, params.values) if k.value == "threshold")
        assert ast.unparse(threshold) == "REWARD_CONFIG['goal_reward_threshold']"


def test_scale_and_discount_for_fixed_examples():
    report = reward_report(0.99)
    assert report["step_dt_s"] == pytest.approx(0.05)
    assert report["timeout_steps"] == 1800
    assert {"log_velocity", "log_distance"} <= set(report["skipped_zero_weight_terms"])
    examples = report["examples"]
    assert examples["approach"]["terms"]["reach_goal"]["raw"] == 0
    assert examples["stop"]["terms"]["reach_goal"]["undiscounted"] == pytest.approx(4)
    assert examples["stop"]["terms"]["reach_goal"]["discounted"] == pytest.approx(4 * 0.99 ** 24)
    assert examples["collision"]["terms"]["collision"]["undiscounted"] == pytest.approx(-7.5)
    assert examples["timeout"]["terms"]["alive_penalty"]["undiscounted"] == pytest.approx(-0.001)
    assert contributions({"action_smoothness": -2}, 2, 0.9)["action_smoothness"]["discounted"] == pytest.approx(-0.0018)
    for raw in ({"unknown": 1}, {"reach_goal": float("nan")}):
        with pytest.raises(ValueError):
            contributions(raw, 1, 0.99)


def test_all_training_reward_keys_are_defined():
    source = Path(__file__).resolve().parents[1] / "src/dashgo_rl/dashgo_env_v2.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    referenced = {
        n.slice.value for n in ast.walk(tree)
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
        and n.value.id == "REWARD_CONFIG" and isinstance(n.slice, ast.Constant)
    }
    assert not referenced.difference(REWARD_CONFIG)
