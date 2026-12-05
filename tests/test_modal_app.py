"""scripts/modal_app.py helpers: which files a remote run changed, where pulled files land, and
command parsing (no Modal account or network needed)."""

import importlib.util

import pytest

from icl_geometry import io

pytest.importorskip("modal")  # `uv sync --group remote`
spec = importlib.util.spec_from_file_location("modal_app",
                                              io.REPO_ROOT / "scripts" / "modal_app.py")
ma = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ma)


def test_changed_files_skip_volume_dirs(tmp_path):
    for rel in ["data/items/a.csv", "results/r/x.json", "data/cache/m/s.npy", "src/p.py"]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("0")
    skip = ("results", "data/cache")
    before = ma.snapshot(tmp_path, skip)
    assert set(before) == {"data/items/a.csv", "src/p.py"}
    (tmp_path / "data/items/knowledge.parquet").write_text("new")
    (tmp_path / "data/items/a.csv").write_text("edited")
    (tmp_path / "results/r/y.json").write_text("on the volume already")
    (tmp_path / "src/__pycache__").mkdir()
    (tmp_path / "src/__pycache__/p.pyc").write_text("")
    assert ma.changed(before, ma.snapshot(tmp_path, skip)) == [
        "data/items/a.csv", "data/items/knowledge.parquet"]


def test_local_path():
    assert ma.local_path("20261106-1200_exp1_x/summary.json") == (
        ma.REPO / "results" / "20261106-1200_exp1_x" / "summary.json")
    assert ma.local_path(f"{ma.TREE}/data/items/k.parquet") == ma.REPO / "data/items/k.parquet"


def test_parse_cmd_accepts_runbook_lines():
    want = ["scripts/run_behavior.py", "--config", "configs/runs/example.yaml"]
    for cmd in ["scripts/run_behavior.py --config configs/runs/example.yaml",
                "python scripts/run_behavior.py --config configs/runs/example.yaml",
                "uv run python scripts/run_behavior.py --config configs/runs/example.yaml"]:
        assert ma.parse_cmd(cmd) == want
    with pytest.raises(SystemExit):
        ma.parse_cmd("scripts/no_such_script.py")


def test_function_name():
    assert ma.function_name(cpu=False, large=False) == "run_gpu"
    assert ma.function_name(cpu=False, large=True) == "run_gpu_large"
    assert ma.function_name(cpu=True, large=False) == "run_cpu"
    assert ma.function_name(cpu=True, large=False, long=True) == "run_cpu_long"
    with pytest.raises(SystemExit):
        ma.function_name(cpu=True, large=True)
    with pytest.raises(SystemExit):  # --long is a CPU option
        ma.function_name(cpu=False, large=False, long=True)


def test_deploy_and_submit_guards():
    clean = {"ICL_GIT_COMMIT": "abc123", "ICL_GIT_DIRTY": "0"}
    assert ma.deploy_problems(clean, False) == []
    assert ma.deploy_problems({"ICL_GIT_COMMIT": "abc123", "ICL_GIT_DIRTY": "1"}, False)
    assert ma.deploy_problems({"ICL_GIT_COMMIT": "", "ICL_GIT_DIRTY": ""}, False)
    assert ma.deploy_problems({"ICL_GIT_COMMIT": "abc123", "ICL_GIT_DIRTY": "1"}, True) == []
    assert ma.submit_problems(clean, clean, False) == []
    assert ma.submit_problems(None, clean, False)
    assert "redeploy" in ma.submit_problems(clean, {"ICL_GIT_COMMIT": "def456"}, False)[0]
    assert ma.submit_problems(None, clean, True) == []
