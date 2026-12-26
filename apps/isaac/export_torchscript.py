#!/usr/bin/env python3
"""
导出 GeoNavPolicy 为带 normalizer 的 TorchScript。

优先解决两个问题：
1. 导出的模型必须包含训练时使用的观测归一化层。
2. 导出的模型接口必须与 ROS2/ROS1 直接兼容，只接收 Tensor 输入。
"""

from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for candidate in (PROJECT_ROOT, SRC_ROOT):
    candidate_str = str(candidate)
    if candidate_str not in sys.path:
        sys.path.insert(0, candidate_str)

ISAACLAB_SOURCE_ROOT = Path.home() / "IsaacLab" / "source"
for relative in ("isaaclab", "isaaclab_assets", "isaaclab_tasks", "isaaclab_rl"):
    candidate = ISAACLAB_SOURCE_ROOT / relative
    candidate_str = str(candidate)
    if candidate.exists() and candidate_str not in sys.path:
        sys.path.insert(0, candidate_str)

from dashgo_rl.project_paths import (
    PROJECT_ROOT as DASHGO_PROJECT_ROOT,
    TRAIN_LOGS_ROOT,
    TRAIN_SUCCESS_MODELS_ROOT,
)

from isaaclab.app import AppLauncher


def parse_export_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.environ.get("DASHGO_EXPORT_CHECKPOINT") or None,
        help="显式指定要导出的 checkpoint；也可通过环境变量 DASHGO_EXPORT_CHECKPOINT 传入。",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.environ.get("DASHGO_EXPORT_OUTPUT_DIR", ""),
        help="候选目录，默认 .artifacts/autopilot/exports/<时间戳>，不会直接部署。",
    )
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    return args


EXPORT_ARGS = parse_export_args()


# ==============================================================================
# 1. 启动仿真器（必须最先执行）
# ==============================================================================
app_launcher = AppLauncher(headless=True, enable_cameras=True)
simulation_app = app_launcher.app

import torch

print("\n" + "=" * 80)
print("🤖 [Isaac Sim] 引擎启动成功... 正在导出模型")
print("=" * 80)


# ==============================================================================
# 2. 延迟导入其他模块
# ==============================================================================
from isaaclab.envs import ManagerBasedRLEnv
from rsl_rl.modules import EmpiricalNormalization

from dashgo_rl.dashgo_env_v2 import DashgoNavEnvV2Cfg
from dashgo_rl.dashgo_config import DashGoLidarSpecs
from dashgo_rl.deployment.contracts import DashGoObservationContract
from dashgo_rl.deployment.torchscript import (
    ExportedGeoNavPolicy,
    candidate_model_path,
    compile_candidate,
    select_export_checkpoints,
)
from dashgo_rl.geo_nav_policy import GeoNavPolicy
from autopilot.runtime import default_autopilot_root


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(DASHGO_PROJECT_ROOT),
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def manifest_path_for_model(model_path: str | os.PathLike[str]) -> Path:
    model = Path(model_path)
    return model.with_name(f"{model.stem}.manifest.json")


def find_candidate_checkpoints() -> list[str]:
    def extract_iter(path: str) -> int:
        name = os.path.basename(path)
        if not name.startswith("model_") or not name.endswith(".pt"):
            return -1
        try:
            return int(name.split("_")[1].split(".")[0])
        except Exception:
            return -1

    def sorted_models(pattern: str) -> list[str]:
        models = glob.glob(pattern, recursive=True)
        models.sort(key=lambda path: (extract_iter(path), os.path.getmtime(path)), reverse=True)
        return models

    candidates: list[str] = []
    autopilot_root = default_autopilot_root(DASHGO_PROJECT_ROOT)
    if autopilot_root.exists():
        candidates.extend(sorted_models(str(autopilot_root / "runs" / "**" / "checkpoints" / "model_*.pt")))

    training_success = TRAIN_SUCCESS_MODELS_ROOT / "model_final.pt"
    if training_success.exists():
        candidates.append(str(training_success))

    candidates.extend(sorted_models(str(TRAIN_LOGS_ROOT / "**" / "model_*.pt")))

    unique_candidates: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        unique_candidates.append(candidate)
    return unique_candidates


def split_normalizer_from_state_dict(state_dict: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None]:
    """兼容两类 checkpoint：
    1. RSL-RL 外置 obs_norm_state_dict
    2. 旧模型把 actor_obs_normalizer.* 混在 model_state_dict 内
    """
    policy_state = dict(state_dict)
    legacy_norm_state = {}

    for key in list(policy_state.keys()):
        if key.startswith("actor_obs_normalizer."):
            legacy_norm_state[key.replace("actor_obs_normalizer.", "", 1)] = policy_state.pop(key)
        elif key.startswith("critic_obs_normalizer."):
            policy_state.pop(key)

    return policy_state, legacy_norm_state or None


def build_normalizer(obs_dim: int, checkpoint: dict, fallback_state: dict[str, torch.Tensor] | None) -> torch.nn.Module | None:
    norm_state = checkpoint.get("obs_norm_state_dict")
    if norm_state is None:
        norm_state = fallback_state
    if norm_state is None:
        return None

    normalizer = EmpiricalNormalization(shape=[obs_dim])
    normalizer.load_state_dict(norm_state, strict=True)
    normalizer.eval()
    return normalizer


def load_policy_and_normalizer(policy: GeoNavPolicy, checkpoint_path: str, device: torch.device) -> tuple[GeoNavPolicy, torch.nn.Module | None, dict | None]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    raw_state_dict = checkpoint.get("model_state_dict", checkpoint)
    policy_state, fallback_norm_state = split_normalizer_from_state_dict(raw_state_dict)

    policy.load_state_dict(policy_state, strict=True)
    normalizer = build_normalizer(policy.num_actor_obs, checkpoint, fallback_norm_state)
    infos = checkpoint.get("infos")
    contract = infos.get("dashgo_io_contract") if isinstance(infos, dict) else None
    return policy, normalizer, contract


def write_manifest(save_paths: list[str], payload: dict) -> None:
    manifest_text = json.dumps(payload, ensure_ascii=False, indent=2)
    for save_path in save_paths:
        manifest_path = manifest_path_for_model(save_path)
        manifest_path.write_text(manifest_text + "\n", encoding="utf-8")
        print(f"📝 已写入 manifest: {manifest_path}")


def build_sensor_contract_payload() -> dict[str, object]:
    """记录当前训练/部署共享的雷达合同，避免旧模型跨合同复用。"""
    lidar_specs = DashGoLidarSpecs()
    return {
        "contract_id": "lakibeam_front_180_v1",
        "fov_deg": float(lidar_specs.scan_fov),
        "policy_lidar_dim": int(lidar_specs.sim_num_sectors),
        "sim_raw_channels": int(lidar_specs.sim_channels_v6),
        "real_points_per_scan": int(lidar_specs.data_points_per_scan),
        "scan_range_start_deg": 90,
        "scan_range_stop_deg": 270,
        "max_range_m": float(lidar_specs.max_range_real),
    }


def main() -> None:
    target = candidate_model_path(EXPORT_ARGS.output_dir)
    candidate_models = select_export_checkpoints(EXPORT_ARGS.checkpoint, find_candidate_checkpoints)
    if not candidate_models:
        raise FileNotFoundError("未找到可导出的 checkpoint")
    print("\n[INFO] 初始化环境...")

    env_cfg = DashgoNavEnvV2Cfg()
    env_cfg.scene.num_envs = 1
    env = ManagerBasedRLEnv(cfg=env_cfg)
    device = env.unwrapped.device

    obs, _ = env.reset()

    print("\n[INFO] 创建 GeoNavPolicy 网络模板...")
    policy_template = GeoNavPolicy(
        obs=obs,
        obs_groups=None,
        num_actions=2,
        actor_hidden_dims=[128, 64],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        init_noise_std=1.0,
    ).to(device)

    selected_path = None
    selected_normalizer = None

    for model_path in candidate_models:
        try:
            print(f"[INFO] 尝试加载 checkpoint: {model_path}")
            policy = copy.deepcopy(policy_template).to(device)
            checkpoint_sha = file_sha256(model_path)
            policy, selected_normalizer, training_contract = load_policy_and_normalizer(policy, model_path, device)
            if file_sha256(model_path) != checkpoint_sha:
                raise RuntimeError("读取过程中 checkpoint 已变更")
            selected_path = model_path
            break
        except Exception as exc:
            print(f"[WARN] checkpoint 不兼容，跳过: {model_path} ({exc})")

    if selected_path is None:
        raise RuntimeError("所有候选 checkpoint 都无法加载")

    print(f"[INFO] 最终使用 checkpoint: {selected_path}")
    print(f"[INFO] normalizer: {'已加载' if selected_normalizer is not None else '未找到，将使用 Identity'}")
    print(f"[INFO] 输入维度: {policy.num_actor_obs}")

    dummy_tensor = obs["policy"] if hasattr(obs, "get") else obs

    exported_policy = ExportedGeoNavPolicy(policy, selected_normalizer)
    compiled, export_mode = compile_candidate(exported_policy, dummy_tensor)
    target.parent.mkdir(parents=True, exist_ok=True)
    compiled.save(str(target))

    expected = DashGoObservationContract()
    if training_contract != expected.to_manifest() or selected_normalizer is None or export_mode != "script":
        print("[WARN] 训练合同、归一化或导出模式未满足正式要求，本候选仅限 staging")
    manifest_payload = {
        "created_at": datetime.now().astimezone().isoformat(),
        "git_commit": current_git_commit(),
        "checkpoint_path": selected_path,
        "checkpoint_sha256": checkpoint_sha,
        "torchscript": [{"path": str(target), "sha256": file_sha256(target)}],
        "obs_dim": int(policy.num_actor_obs),
        "obs_history_len": expected.lidar_history,
        "obs_term_order": expected.obs_term_order,
        "action_dim": int(policy.num_actions),
        "action_semantics": expected.action_semantics,
        "normalizer_embedded": bool(selected_normalizer is not None),
        # 仅转录该 checkpoint 记录的合同，禁止用导出时的默认值替旧权重背书。
        "io_contract": training_contract,
        "export_script": str(Path(__file__).resolve()),
        "export_mode": export_mode,
        "sensor_contract": build_sensor_contract_payload(),
    }
    write_manifest([str(target)], manifest_payload)
    print(f"[INFO] 候选导出完成: {target} (mode={export_mode})，尚未部署")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
