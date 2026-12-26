"""固定合成输入验证传感器池化及 ROS2 历史布局，不需要运行 Isaac 或 rclpy。"""

import numpy as np
import pytest
import torch

from dashgo_rl.control.differential_drive import DifferentialDriveLimits, project_cmd_vel_to_feasible_set
from dashgo_rl.deployment.contracts import DashGoObservationContract
from dashgo_rl.envs.pooling import min_pool_resample_torch
from dashgo_rl.project_paths import ROS2_PACKAGE_ROOT


@pytest.fixture
def controller(monkeypatch):
    monkeypatch.syspath_prepend(str(ROS2_PACKAGE_ROOT))
    from dashgo_rl_ros2 import controller_core

    return controller_core


@pytest.mark.parametrize("length", [180, 181, 216, 720, 721])
def test_training_and_ros_minima_at_all_edges(controller, length):
    scans = torch.rand(4, length, generator=torch.Generator().manual_seed(42)) * 12.0
    for index, near in enumerate((0, length // 2, length // 2 - 1, length - 1)):
        scans[index, near] = 0.001
    centered = torch.roll(scans, shifts=-(length // 2), dims=1)
    expected = np.stack([controller.process_lidar_ranges(scan.numpy()) for scan in scans])
    np.testing.assert_array_equal((min_pool_resample_torch(centered, 72) / 12.0).numpy(), expected)


@pytest.mark.parametrize("length", [1, 17, 71, 72, 73, 179, 180, 181, 216, 720, 721])
def test_pool_preserves_rounding_empty_bins_and_gradients(length):
    x = torch.rand(3, length, generator=torch.Generator().manual_seed(length))
    x[1] = 1
    x[2, -1] = torch.nan
    with torch.inference_mode():
        min_pool_resample_torch(x, 72)  # 先在推理模式建缓存，再做有梯度的调用
    x.requires_grad_(True)
    edges = torch.linspace(0, length, 73).round().long().tolist()
    old = []
    for start, end in zip(edges, edges[1:]):
        if end <= start:
            start = min(start, length - 1)
            end = start + 1
        old.append(x[:, start:end].min(dim=1).values)
    expected = torch.stack(old, dim=1)
    actual = min_pool_resample_torch(x, 72)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    expected_grad, = torch.autograd.grad(expected.sum(), x)
    actual_grad, = torch.autograd.grad(actual.sum(), x)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0, equal_nan=True)


def test_three_frame_proposal_history_and_reset(controller):
    contract = DashGoObservationContract()
    limits = DifferentialDriveLimits(
        wheel_radius=0.0632, track_width=0.342, max_linear_velocity=0.3, max_reverse_velocity=0.0,
        max_angular_velocity=1.0, max_linear_acceleration=1.0, max_angular_acceleration=0.6,
        max_wheel_velocity=5.0, control_dt=0.05,
    )
    edges = (0, 72, 75, 78, 79, 80, 82)
    history = controller.ObservationBuffer(
        term_slices=[slice(a, b) for a, b in zip(edges, edges[1:])],
        repeat_first=contract.history_initialization == "repeat_first",
    )
    commands = torch.zeros(1, 2)
    previous_proposal = np.zeros(2, dtype=np.float32)
    frames = []
    proposals = ([1, 1], [-1, -1], [0.8, 0.5], [0.1, -0.2], [0, 0])
    for t, proposal in enumerate(proposals):
        scan = torch.linspace(0.01 + t, 12, 216)
        angle = (0.2, -0.4, 1.3, 0.1, 0.0)[t]
        waypoint = 0.6 + t * 0.3
        goal = 9.0 - t
        if t == 4:
            history.reset()
            frames.clear()
            commands.zero_()
            previous_proposal.fill(0)
        obs = np.concatenate((
            controller.process_lidar_ranges(scan.numpy()),
            controller.encode_goal_vector(waypoint, angle, contract.waypoint_obs_max_dist),
            controller.encode_goal_vector(goal, -angle, contract.goal_obs_max_dist),
            commands.numpy()[0], previous_proposal,
        ))
        history.update(obs)

        # 独立按每个观测项的时间轴展开，重置时首帧重复三次。
        terms = [
            min_pool_resample_torch(torch.roll(scan, -108).view(1, -1), 72)[0] / 12,
            torch.tensor([min(waypoint, 1), np.sin(angle), np.cos(angle)], dtype=torch.float32),
            torch.tensor([min(goal / 8, 1), -np.sin(angle), np.cos(angle)], dtype=torch.float32),
            commands[0, :1].clone(), commands[0, 1:].clone(),
            torch.tensor(proposals[t - 1] if frames else [0, 0], dtype=torch.float32),
        ]
        frames = (frames + [terms])[-3:] if frames else [terms] * 3
        expected = torch.cat([torch.stack(term).flatten() for term in zip(*frames)])
        assert expected.shape == (contract.obs_dim,)
        torch.testing.assert_close(torch.from_numpy(history.stacked()), expected, rtol=0, atol=1e-6)

        projected = project_cmd_vel_to_feasible_set(
            torch.tensor([proposal[0] * 0.3]), torch.tensor([float(proposal[1])]),
            limits=limits, previous_command=commands,
        )
        v = controller.scale_linear_speed_by_heading(
            float(projected.linear_velocity[0]), angle,
            slowdown_angle=np.deg2rad(45.0), turn_in_place_angle=np.deg2rad(95.0),
        )
        if t == 0:
            assert v == pytest.approx(0.05)
        elif t == 1:
            assert v == pytest.approx(0.0)  # 禁止倒车，下一帧仍保留 -1 的提议
        elif t == 2:
            assert 0 < v < float(projected.linear_velocity[0])  # 转向保护
        commands = torch.tensor([[v, float(projected.angular_velocity[0])]])
        previous_proposal = np.array(proposal, dtype=np.float32)
