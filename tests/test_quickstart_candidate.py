"""用隔离目录下的假导出器测试脚本，禁止连接仿真或底盘。"""
import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("mode", ["success", "no_manifest", "no_artifacts", "all"])
def test_export_does_not_report_old_model_as_new(tmp_path, mode):
    root = tmp_path / "project space"
    script = root / "tools/ops/quickstart_deploy.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / "tools/ops" / script.name, script)
    export = root / "apps/isaac/export_torchscript.py"
    export.parent.mkdir(parents=True)
    export.touch()
    stale = root / "workspaces/ros1_catkin_ws/src/dashgo_rl/models/policy_torchscript.pt"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    fake = tmp_path / "IsaacLab/isaaclab.sh"
    fake.parent.mkdir()
    fake.write_text("""#!/bin/bash
set -eu
if [ "$#" = 2 ]; then exit 0; fi
test "$3" = "--output-dir"
test "$MODE" = no_artifacts || echo candidate > "$4/policy_torchscript.pt"
test "$MODE" = no_artifacts || test "$MODE" = no_manifest || echo '{}' > "$4/policy_torchscript.manifest.json"
""")
    fake.chmod(0o700)
    result = subprocess.run(
        ["bash", str(script), "all" if mode == "all" else "export"],
        env={"PATH": os.environ["PATH"], "HOME": str(tmp_path), "MODE": mode},
        cwd=tmp_path, capture_output=True, text=True, timeout=5,
    )
    assert stale.read_bytes() == b"old"
    if mode == "success":
        assert result.returncode == 0 and "尚未部署" in result.stdout
    else:
        assert result.returncode != 0
        if mode == "all":
            assert "尚未提升" in result.stdout
