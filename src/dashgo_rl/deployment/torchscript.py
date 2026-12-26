"""离线可测试的候选制品导出逻辑，不能直接写入 ROS 包。"""

from __future__ import annotations

import copy
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import torch

from dashgo_rl.project_paths import AUTOPILOT_ARTIFACTS_ROOT, ROS1_PACKAGE_ROOT, ROS2_PACKAGE_ROOT, ROS2_WS_ROOT


class ExportedGeoNavPolicy(torch.nn.Module):
    """将 normalizer 与策略合并成单一推理图。"""

    def __init__(self, policy: torch.nn.Module, normalizer: torch.nn.Module | None) -> None:
        super().__init__()
        self.policy = copy.deepcopy(policy).cpu().eval()
        self.normalizer = copy.deepcopy(normalizer).cpu().eval() if normalizer is not None else torch.nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.policy(self.normalizer(x))


def select_export_checkpoints(manual: str | None, discover: Callable[[], list[str]]) -> list[str]:
    """指定 checkpoint 时禁止回退至其他候选，包括显式路径不兼容的情况。"""
    if manual is None:
        return discover()
    selected = Path(manual).expanduser().resolve()
    if not selected.is_file():
        raise FileNotFoundError(f"显式指定的 checkpoint 不存在或不是文件: {selected}")
    return [str(selected)]


def candidate_model_path(output_dir: str) -> Path:
    default = AUTOPILOT_ARTIFACTS_ROOT / "exports" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory = Path(output_dir.strip()).expanduser() if output_dir.strip() else default
    target = directory.resolve() / "policy_torchscript.pt"
    protected = (
        ROS1_PACKAGE_ROOT / "models",
        ROS2_PACKAGE_ROOT / "models",
        ROS2_WS_ROOT / "install" / "dashgo_rl_ros2" / "share" / "dashgo_rl_ros2" / "models",
    )
    for path in (target, target.with_suffix(".manifest.json")):
        if path.is_symlink() or any(root.resolve() in path.resolve().parents for root in protected):
            raise ValueError("请导出到独立候选目录，通过 deploy_model.py 校验后再提升")
    return target


def compile_candidate(module: ExportedGeoNavPolicy, example_input: torch.Tensor):
    """用同一组 CPU 输入比对 eager 和 TorchScript。trace 仅用于归档。"""
    if not callable(getattr(torch.jit, "script", None)):
        raise RuntimeError("当前 PyTorch 不提供 torch.jit.script，请使用带 TorchScript 的兼容版本")
    module = module.cpu().eval()
    example = example_input.detach().cpu()
    try:
        compiled = torch.jit.script(module)
        mode = "script"
    except Exception as exc:
        print(f"[WARN] torch.jit.script 失败，仅生成可归档的 trace 候选: {exc}")
        compiled = torch.jit.trace(module, example)
        mode = "trace"
    probes = torch.cat((example, torch.zeros_like(example), torch.ones_like(example), -torch.ones_like(example)))
    with torch.inference_mode():
        actual = compiled(probes)
        torch.testing.assert_close(actual, module(probes), rtol=1e-5, atol=1e-6)
        if actual.shape != (len(probes), 2) or not torch.isfinite(actual).all() or (actual.abs() > 1).any():
            raise ValueError("候选策略未通过动作形状、有限值或范围检查")
    return compiled, mode
