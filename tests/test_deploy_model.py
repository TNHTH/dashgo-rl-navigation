from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tools.diagnostics import deploy_model
from dashgo_rl_ros2.model_contract import IO_CONTRACT, SENSOR_CONTRACT


def write_model(path: Path, content: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return deploy_model.file_sha256(path)


def write_manifest(path: Path, sha256: str, *, export_mode: str = "script") -> None:
    payload = {
        "git_commit": "a" * 40,
        "checkpoint_sha256": "b" * 64,
        "io_contract": IO_CONTRACT,
        "sensor_contract": SENSOR_CONTRACT,
        "obs_dim": 246,
        "obs_history_len": 3,
        "action_dim": 2,
        "normalizer_embedded": True,
        "obs_term_order": deploy_model.EXPECTED_OBS_TERM_ORDER,
        "action_semantics": "bounded_tanh_gaussian",
        "export_mode": export_mode,
        "torchscript": [{"path": str(path.with_suffix('.pt')), "sha256": sha256}],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_validate_manifest_rejects_trace_for_promote(tmp_path: Path) -> None:
    model_path = tmp_path / "policy_torchscript.pt"
    manifest_path = tmp_path / "policy_torchscript.manifest.json"
    sha = write_model(model_path, b"trace-model")
    write_manifest(manifest_path, sha, export_mode="trace")
    manifest = deploy_model.load_manifest(manifest_path)

    errors = deploy_model.validate_manifest(model_path, manifest, allow_trace=False)

    assert any("export_mode" in item for item in errors)
    assert deploy_model.validate_manifest(model_path, manifest, allow_trace=True) == []


def test_stage_only_dry_run_writes_deployment_metadata(monkeypatch, tmp_path: Path) -> None:
    target_model = tmp_path / "targets" / "ros2" / "policy_torchscript.pt"
    target_manifest = deploy_model.manifest_path_for_model(target_model)
    old_sha = write_model(target_model, b"old-model")
    write_manifest(target_manifest, old_sha)

    source_model = tmp_path / "candidate" / "policy_torchscript.pt"
    source_manifest = tmp_path / "candidate" / "policy_torchscript.manifest.json"
    source_sha = write_model(source_model, b"new-model")
    write_manifest(source_manifest, source_sha)

    monkeypatch.setattr(deploy_model, "default_target_model_paths", lambda: [target_model])

    args = deploy_model.build_parser().parse_args(
        [
            "--stage-only",
            "--source-model",
            str(source_model),
            "--source-manifest",
            str(source_manifest),
            "--project-root",
            str(tmp_path),
            "--dry-run",
        ]
    )
    payload = deploy_model.stage_or_promote(args)

    deployment_root = deploy_model.deployment_root_for(tmp_path, payload["deployment_id"])
    deployment_json = deployment_root / "deployment.json"
    deploy_model.write_json(deployment_json, payload)

    assert payload["status"] == "planned"
    assert json.loads(deployment_json.read_text(encoding="utf-8"))["dry_run"] is True
    assert target_model.read_bytes() == b"old-model"


def test_promote_then_rollback_restores_previous_model(monkeypatch, tmp_path: Path) -> None:
    target_model = tmp_path / "targets" / "ros2" / "policy_torchscript.pt"
    target_manifest = deploy_model.manifest_path_for_model(target_model)
    old_sha = write_model(target_model, b"old-model")
    write_manifest(target_manifest, old_sha)

    source_model = tmp_path / "candidate" / "policy_torchscript.pt"
    source_manifest = tmp_path / "candidate" / "policy_torchscript.manifest.json"
    source_model.parent.mkdir(parents=True)
    if not callable(getattr(torch.jit, "script", None)):
        pytest.skip("此 PyTorch 不提供 TorchScript，无法验证正式提升和回滚")
    module = torch.nn.Sequential(torch.nn.Linear(246, 2), torch.nn.Tanh())
    torch.jit.script(module.eval()).save(str(source_model))
    new_sha = deploy_model.file_sha256(source_model)
    write_manifest(source_manifest, new_sha)

    monkeypatch.setattr(deploy_model, "default_target_model_paths", lambda: [target_model])

    promote_args = deploy_model.build_parser().parse_args(
        [
            "--promote",
            "--source-model",
            str(source_model),
            "--source-manifest",
            str(source_manifest),
            "--project-root",
            str(tmp_path),
        ]
    )
    promoted = deploy_model.stage_or_promote(promote_args)
    deployment_root = deploy_model.deployment_root_for(tmp_path, promoted["deployment_id"])
    deploy_model.write_json(deployment_root / "deployment.json", promoted)

    assert target_model.read_bytes() == source_model.read_bytes()

    rollback_args = deploy_model.build_parser().parse_args(
        [
            "--rollback",
            promoted["deployment_id"],
            "--project-root",
            str(tmp_path),
        ]
    )
    rolled_back = deploy_model.rollback_deployment(rollback_args)

    assert rolled_back["status"] == "rolled_back"
    assert target_model.read_bytes() == b"old-model"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("obs_dim", 245),
        ("action_dim", 3),
        ("obs_history_len", 2),
        ("action_semantics", "wheel_velocity"),
        ("normalizer_embedded", False),
        ("obs_term_order", list(reversed(deploy_model.EXPECTED_OBS_TERM_ORDER))),
        ("io_contract", None),
        ("io_contract.contract_id", "dashgo_front_180_history_v1"),
        ("io_contract.last_action_semantics", "applied"),
        ("io_contract.history_initialization", "zero_pad"),
        ("sensor_contract.max_range_m", 10.0),
        ("git_commit", "unknown"),
        ("checkpoint_sha256", ""),
        ("export_mode", "trace"),
        ("export_mode", "unknown"),
        ("torchscript", [{"sha256": "0" * 64}]),
    ],
)
def test_bad_contract_rejected_before_deserialization(tmp_path, monkeypatch, field, value):
    model = tmp_path / "model.pt"
    manifest = deploy_model.manifest_path_for_model(model)
    write_manifest(manifest, write_model(model, b"must not be loaded"))
    payload = deploy_model.load_manifest(manifest)
    section, dot, key = field.partition(".")
    if dot:
        payload[section][key] = value
    else:
        payload[section] = value
    manifest.write_text(json.dumps(payload))
    monkeypatch.setattr(torch.jit, "load", lambda *a, **kw: pytest.fail("提前反序列化"), raising=False)
    with pytest.raises(ValueError, match=field):
        deploy_model.load_verified_policy(model, device="cpu")


def test_missing_files_and_runtime_mismatch(tmp_path):
    model = tmp_path / "missing.pt"
    with pytest.raises(FileNotFoundError):
        deploy_model.load_verified_policy(model, device="cpu")
    model.write_bytes(b"test")
    with pytest.raises(FileNotFoundError):
        deploy_model.load_verified_policy(model, device="cpu")
    for kwargs in (
        {"obs_dim": 250}, {"history_len": 4}, {"lidar_dim": 90}, {"max_range": 10.0},
        {"goal_obs_max_dist": 9.0}, {"waypoint_obs_max_dist": 1.5},
    ):
        with pytest.raises(ValueError, match="ROS"):
            deploy_model.load_verified_policy(model, device="cpu", **kwargs)


@pytest.mark.parametrize("bad_output", [torch.zeros(1, 3), torch.tensor([[float("nan"), 0.0]]), torch.ones(1, 2) * 2])
def test_bad_forward_cannot_replace_targets(tmp_path, monkeypatch, bad_output):
    source, target = tmp_path / "source.pt", tmp_path / "target.pt"
    manifest = deploy_model.manifest_path_for_model(source)
    write_manifest(manifest, write_model(source, b"candidate"))
    write_model(target, b"original")
    monkeypatch.setattr(deploy_model, "default_target_model_paths", lambda: [target])

    class Policy(torch.nn.Module):
        def forward(self, x):
            return bad_output

    monkeypatch.setattr(torch.jit, "load", lambda *a, **kw: Policy(), raising=False)
    args = deploy_model.build_parser().parse_args(
        ["--promote", "--source-model", str(source), "--source-manifest", str(manifest), "--project-root", str(tmp_path)]
    )
    with pytest.raises(ValueError, match="模型必须"):
        deploy_model.stage_or_promote(args)
    assert target.read_bytes() == b"original"
    assert not deploy_model.manifest_path_for_model(target).exists()


def test_staging_does_not_accept_arbitrary_export_mode(tmp_path):
    model = tmp_path / "model.pt"
    manifest = deploy_model.manifest_path_for_model(model)
    write_manifest(manifest, write_model(model, b"x"), export_mode="unknown")
    assert deploy_model.validate_manifest(model, deploy_model.load_manifest(manifest), allow_trace=True)


def test_candidate_paths_and_training_contract(tmp_path):
    from dashgo_rl.deployment.contracts import checkpoint_infos_with_contract
    from dashgo_rl.deployment.torchscript import candidate_model_path

    original = {"iteration": 42}
    with_contract = checkpoint_infos_with_contract(original, known_source=True)
    assert original == {"iteration": 42}
    assert with_contract["iteration"] == 42
    assert with_contract["dashgo_io_contract"] == IO_CONTRACT
    assert checkpoint_infos_with_contract(None, known_source=True)["dashgo_io_contract"] == IO_CONTRACT
    assert "exports" in candidate_model_path("").parts
    assert candidate_model_path(str(tmp_path)) == tmp_path.resolve() / "policy_torchscript.pt"
    for target in deploy_model.default_target_model_paths():
        with pytest.raises(ValueError, match="独立候选"):
            candidate_model_path(str(target.parent))


@pytest.mark.skipif(not callable(getattr(torch.jit, "script", None)), reason="此 PyTorch 不提供 TorchScript")
def test_geonav_eager_and_loaded_script_with_normalization(tmp_path):
    from dashgo_rl.deployment.torchscript import ExportedGeoNavPolicy, compile_candidate
    from dashgo_rl.geo_nav_policy import GeoNavPolicy

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        obs = torch.randn(8, 246)
        policy = GeoNavPolicy(obs=246, obs_groups=None, num_actions=2).eval()
        norm = torch.nn.BatchNorm1d(246).eval()
        norm.running_mean.copy_(torch.linspace(-0.3, 0.6, 246))
        norm.running_var.copy_(torch.linspace(0.8, 2.0, 246))
        compiled, mode = compile_candidate(ExportedGeoNavPolicy(policy, norm), obs[:1])
        assert mode == "script"
        model = tmp_path / "model.pt"
        compiled.save(str(model))
        write_manifest(deploy_model.manifest_path_for_model(model), deploy_model.file_sha256(model))
        loaded = deploy_model.load_verified_policy(model, device="cpu")
        with torch.inference_mode():
            torch.testing.assert_close(loaded(obs), policy.act_inference(norm(obs)), rtol=1e-5, atol=1e-6)

def test_unverified_resume_cannot_relabel_legacy_weights():
    from dashgo_rl.deployment.contracts import checkpoint_infos_with_contract, resume_contract_matches

    current = checkpoint_infos_with_contract(None, known_source=True)
    assert resume_contract_matches(current)
    for parent in (None, {}, {"dashgo_io_contract": {**IO_CONTRACT, "contract_id": "v1"}}):
        assert not resume_contract_matches(parent)
        child = checkpoint_infos_with_contract(current, known_source=resume_contract_matches(parent))
        assert child["dashgo_io_contract"] is None
        assert not resume_contract_matches(child)


def test_explicit_checkpoint_has_no_fallback(tmp_path):
    from dashgo_rl.deployment.torchscript import select_export_checkpoints

    def no_discovery():
        pytest.fail("已指定 checkpoint，不能自动搜索其他候选")

    selected = tmp_path / "model.pt"
    with pytest.raises(FileNotFoundError):
        select_export_checkpoints(str(selected), no_discovery)
    selected.write_bytes(b"incompatible")
    assert select_export_checkpoints(str(selected), no_discovery) == [str(selected.resolve())]
    assert select_export_checkpoints(None, lambda: ["a", "b"]) == ["a", "b"]
