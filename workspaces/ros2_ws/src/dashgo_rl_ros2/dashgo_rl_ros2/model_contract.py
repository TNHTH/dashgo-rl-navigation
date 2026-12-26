"""ROS2 和部署工具共用的 TorchScript 制品预检，不依赖 Isaac 或仓库安装。"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re


OBS_TERM_ORDER = [
    "lidar_history",
    "waypoint_vector_history",
    "goal_vector_history",
    "lin_vel_x_history",
    "yaw_rate_history",
    "last_action_history",
]
IO_CONTRACT = {
    "contract_id": "dashgo_front_180_history_v2",
    "obs_dim": 246,
    "action_dim": 2,
    "lidar_dim": 72,
    "lidar_history": 3,
    "max_lidar_range_m": 12.0,
    "goal_obs_max_dist": 8.0,
    "waypoint_obs_max_dist": 1.0,
    "obs_term_order": OBS_TERM_ORDER,
    "action_semantics": "bounded_tanh_gaussian",
    "last_action_semantics": "policy_proposal",
    "last_action_units": "normalized_linear_angular_[-1,1]",
    "last_action_timing": "previous_policy_step_before_projection",
    "last_action_reset": "zero",
    "history_initialization": "repeat_first",
}
SENSOR_CONTRACT = {
    "contract_id": "lakibeam_front_180_v1",
    "fov_deg": 180.0,
    "policy_lidar_dim": IO_CONTRACT["lidar_dim"],
    "max_range_m": IO_CONTRACT["max_lidar_range_m"],
}


def manifest_errors(manifest: dict, model_sha: str, *, allow_trace: bool = False) -> list[str]:
    """历史清单可归档，提升与加载要求完整合同、明确来源及归一化。"""
    errors = []
    if not isinstance(manifest, dict):
        return ["manifest 必须是 JSON 对象"]
    if manifest.get("export_mode") not in (("script", "trace") if allow_trace else ("script",)):
        errors.append("manifest.export_mode 不支持，正式部署只允许 script，trace 只允许 staging")
    for key in ("obs_dim", "action_dim", "obs_term_order", "action_semantics"):
        if allow_trace and key == "action_dim" and key not in manifest:
            continue
        if manifest.get(key) != IO_CONTRACT[key]:
            errors.append(f"manifest.{key} 与部署合同不一致")

    entries = manifest.get("torchscript")
    if not isinstance(entries, list) or not entries or any(
        not isinstance(entry, dict) or entry.get("sha256") != model_sha for entry in entries
    ):
        errors.append("manifest.torchscript 的各副本必须与模型 sha256 一致")

    if not allow_trace:
        if manifest.get("obs_history_len") != IO_CONTRACT["lidar_history"]:
            errors.append("manifest.obs_history_len 必须为 3")
        if manifest.get("normalizer_embedded") is not True:
            errors.append("manifest.normalizer_embedded 必须为 true")
        for key, length in (("git_commit", 40), ("checkpoint_sha256", 64)):
            value = manifest.get(key)
            if not isinstance(value, str) or not re.fullmatch(f"[0-9a-f]{{{length}}}", value):
                errors.append(f"manifest.{key} 缺失或格式错误")
        for key, expected in (("io_contract", IO_CONTRACT), ("sensor_contract", SENSOR_CONTRACT)):
            contract = manifest.get(key)
            if not isinstance(contract, dict):
                errors.append(f"manifest.{key} 缺失，需重新核查原 checkpoint 和导出环境")
                continue
            for field, value in expected.items():
                if contract.get(field) != value:
                    errors.append(f"manifest.{key}.{field} 与部署合同不一致")
    return errors


def load_verified_policy(
    model_path: str | Path,
    *,
    device,
    obs_dim: int = 246,
    history_len: int = 3,
    lidar_dim: int = 72,
    max_range: float = 12.0,
    goal_obs_max_dist: float = 8.0,
    waypoint_obs_max_dist: float = 1.0,
    manifest_path: str | Path | None = None,
):
    """只加载用户已信任的本地制品。摘要用于发现文件错配，不证明来源可信。"""
    import torch

    expected = IO_CONTRACT
    if (obs_dim, history_len, lidar_dim, max_range, goal_obs_max_dist, waypoint_obs_max_dist) != (
        expected["obs_dim"], expected["lidar_history"], expected["lidar_dim"], expected["max_lidar_range_m"],
        expected["goal_obs_max_dist"], expected["waypoint_obs_max_dist"],
    ):
        raise ValueError("ROS 观测维度、历史长度或归一化参数与模型合同不一致")
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"模型缺失，请提供经过验证的 TorchScript 及配套清单: {model_path}")
    path = Path(manifest_path) if manifest_path else model_path.with_suffix(".manifest.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    # 校验和反序列化使用同一份字节，避免校验后模型路径被切换。
    blob = model_path.read_bytes()
    errors = manifest_errors(manifest, hashlib.sha256(blob).hexdigest())
    if errors:
        raise ValueError("；".join(errors))
    if not callable(getattr(torch.jit, "load", None)):
        raise RuntimeError("当前 PyTorch 不支持 torch.jit.load，请使用带 TorchScript 的兼容版本")
    policy = torch.jit.load(io.BytesIO(blob), map_location=device).eval()
    with torch.inference_mode():
        action = policy(torch.zeros((1, obs_dim), dtype=torch.float32, device=device))
        if (
            not isinstance(action, torch.Tensor)
            or action.shape != (1, expected["action_dim"])
            or not action.is_floating_point()
            or not torch.isfinite(action).all()
            or (action.abs() > 1.0).any()
        ):
            raise ValueError("模型必须输出形状 (1, 2)、数值有限且在 [-1, 1] 的浮点动作")
    return policy
