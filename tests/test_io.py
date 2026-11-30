import json

import numpy as np
import pandas as pd
import pytest

from icl_geometry import io
from icl_geometry.utils.seed import seed_everything


def test_jsonl_roundtrip(tmp_path):
    recs = [{"prompt_id": "p0", "text": "dog -> foo"}, {"prompt_id": "p1", "demos": [1, 2]}]
    io.write_jsonl(recs, tmp_path / "x.jsonl")
    assert io.read_jsonl(tmp_path / "x.jsonl") == recs


def test_prompt_set_hash_stable_and_sensitive():
    a = [{"prompt_id": "p0", "text": "a", "m": 1}]
    b = [{"m": 1, "text": "a", "prompt_id": "p0"}]  # same content, different key order
    c = [{"prompt_id": "p0", "text": "b", "m": 1}]
    assert io.prompt_set_hash(a) == io.prompt_set_hash(b)
    assert io.prompt_set_hash(a) != io.prompt_set_hash(c)
    assert len(io.prompt_set_hash(a)) == 12


def test_parquet_roundtrip(tmp_path):
    df = pd.DataFrame({"prompt_id": ["a", "b"], "margin": [0.5, -1.0], "correct": [True, False]})
    io.write_parquet(df, tmp_path / "b.parquet")
    pd.testing.assert_frame_equal(io.read_parquet(tmp_path / "b.parquet"), df)


def test_activation_cache_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    ids = [f"p{i}" for i in range(5)]
    vals = rng.standard_normal((5, 3, 8)).astype(np.float32)
    out = tmp_path / "cache" / "abc"
    w = io.ActivationWriter(out, ids, ["query_item", "decision"], n_states=3, d_model=8)
    w.write([0, 1, 2], "query_item", vals[:3])
    w.write([3, 4], "query_item", vals[3:])
    w.write(np.arange(5), "decision", vals)
    assert not out.exists()  # only the .partial dir exists until close()
    w.close()
    acts, index = io.load_activations(out, "query_item")
    assert acts.dtype == np.float16 and acts.shape == (5, 3, 8)
    np.testing.assert_allclose(acts, vals, atol=1e-2)
    assert list(index.prompt_id) == ids


def test_activation_writer_refuses_incomplete(tmp_path):
    w = io.ActivationWriter(tmp_path / "c", ["a", "b"], ["decision"], n_states=1, d_model=2)
    w.write([0], "decision", np.zeros((1, 1, 2)))
    with pytest.raises(RuntimeError):
        w.close()
    assert not (tmp_path / "c").exists()


def test_run_dir(tmp_path):
    cfg = io.RunConfig(exp="exp1", model="Qwen/Qwen3.5-0.8B", prompt_set="x", desc="unit")
    with io.Run(cfg, root=tmp_path) as run:
        run.path("out.txt").write_text("hi")
    meta = json.loads((run.dir / "metadata.json").read_text())
    assert meta["status"] == "ok" and "start" in meta and "end" in meta
    assert run.run_id.endswith("_exp1_qwen3.5-0.8b_unit")
    assert io.RunConfig.from_yaml(run.dir / "config.yaml").model == "Qwen/Qwen3.5-0.8B"


def test_run_dir_takes_the_job_suffix(tmp_path, monkeypatch):
    """Concurrent Modal jobs can't see each other's run dirs, so each job's runs carry its
    unique ICL_RUN_SUFFIX (two same-named runs in one minute overwrote each other)."""
    cfg = io.RunConfig(exp="exp1", model="Qwen/Qwen3.5-0.8B", prompt_set="x", desc="unit")
    monkeypatch.setenv("ICL_RUN_SUFFIX", "a1b2c3")
    with io.Run(cfg, root=tmp_path) as a, io.Run(cfg, root=tmp_path) as b:
        pass
    assert a.run_id.endswith("_unit-a1b2c3") and b.dir != a.dir  # same job: the -2 rule still holds
    with io.Run(cfg, root=tmp_path, run_id="fixed") as c:
        pass
    assert c.run_id == "fixed"


def test_seed_everything_reproducible():
    a = seed_everything(3).standard_normal(4)
    b = seed_everything(3).standard_normal(4)
    np.testing.assert_array_equal(a, b)


def test_run_config_yaml_roundtrip(tmp_path):
    cfg = io.RunConfig(exp="e", model="m", prompt_set="p", extra={"a": 1, "b": [1, 2]})
    path = tmp_path / "config.yaml"
    path.write_text(__import__("yaml").safe_dump(cfg.to_dict()))
    back = io.RunConfig.from_yaml(path)
    assert back == cfg  # `extra` is merged, not nested under extra["extra"]


def test_git_state_from_launcher_env(monkeypatch):
    # Remote containers have no .git; scripts/modal_app.py passes the local state instead.
    monkeypatch.setenv("ICL_GIT_COMMIT", "abc123")
    monkeypatch.setenv("ICL_GIT_DIRTY", "1")
    assert io.git_state() == {"commit": "abc123", "dirty": True}
    monkeypatch.setenv("ICL_GIT_COMMIT", "")
    monkeypatch.setenv("ICL_GIT_DIRTY", "")
    assert io.git_state() == {"commit": None, "dirty": None}


def test_git_state_dirty_ignores_run_outputs(tmp_path, monkeypatch):
    import subprocess

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    monkeypatch.delenv("ICL_GIT_COMMIT", raising=False)
    monkeypatch.setattr(io, "REPO_ROOT", tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "code.py").write_text("x = 1\n")
    (tmp_path / "data" / "items").mkdir(parents=True)
    (tmp_path / "data" / "items" / "a.csv").write_text("item\n")
    git("init", "-q")
    git("add", "src", "data")
    git("commit", "-q", "-m", "init")
    assert io.git_state()["dirty"] is False
    (tmp_path / "results" / "run").mkdir(parents=True)
    (tmp_path / "results" / "run" / "REPORT.md").write_text("report\n")
    assert io.git_state()["dirty"] is False  # a new run report is not a code change
    (tmp_path / "tickets").mkdir()
    (tmp_path / "tickets" / "T-1.md").write_text("log\n")
    assert io.git_state()["dirty"] is False  # nor is a ticket edit
    (tmp_path / "data" / "items" / "knowledge_x.parquet").write_text("derived\n")
    assert io.git_state()["dirty"] is False  # nor an untracked derived table
    (tmp_path / "data" / "items" / "a.csv").write_text("item\ndog\n")
    assert io.git_state()["dirty"] is True  # an edited item bank is
    git("add", "data")
    git("commit", "-q", "-m", "items")
    (tmp_path / "src" / "new.py").write_text("y = 1\n")
    assert io.git_state()["dirty"] is True  # an untracked module is
    (tmp_path / "src" / "new.py").unlink()
    (tmp_path / "src" / "code.py").write_text("x = 2\n")
    assert io.git_state()["dirty"] is True


def test_model_revision_is_resolved_from_the_hub_cache_and_recorded(tmp_path, monkeypatch):
    """Second review 1a: transformers 5 drops config._commit_hash, so the sha is resolved from
    the hub cache before loading; a run then records it (not None)."""
    from icl_geometry.models import loading

    sha = "0123456789abcdef0123456789abcdef01234567"
    repo = tmp_path / "hub" / "models--org--tiny"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(sha)
    (repo / "snapshots" / sha).mkdir(parents=True)
    (repo / "snapshots" / sha / "config.json").write_text("{}")
    got = loading.resolve_revision("org/tiny", cache_dir=str(tmp_path / "hub"),
                                   local_files_only=True)
    assert got == sha
    assert loading.resolve_revision(str(tmp_path)) is None  # a local folder has no commit

    monkeypatch.setitem(loading.LOADED_REVISIONS, "org/tiny", got)
    cfg = io.RunConfig(exp="t", model="org/tiny", prompt_set="-")
    with io.Run(cfg, root=tmp_path / "results") as run:
        pass
    meta = json.loads((run.dir / "metadata.json").read_text())
    assert meta["model_revisions"]["org/tiny"] == sha


def test_reused_selections_must_come_from_a_val_run_of_the_same_model(tmp_path):
    """Second review (B7 sources): --layer-from / --state-from / --select-from runs."""
    import pytest
    import yaml

    def run(name, split=None, behavior=None, model="m", summary=None):
        d = tmp_path / name
        d.mkdir()
        pset = tmp_path / f"{name}.jsonl"
        io.write_jsonl([{"split": split or "val"}], pset)
        cfg = {"exp": "x", "model": model, "prompt_set": str(pset),
               "extra": {"behavior": behavior} if behavior else {}}
        (d / "config.yaml").write_text(yaml.safe_dump(cfg))
        if summary is not None:
            (d / "summary.json").write_text(json.dumps(summary))
        return str(d)

    val_b, test_b = run("vb", "val"), run("tb", "test")
    ok = run("ok", behavior=[val_b], summary={})
    assert io.run_splits(ok) == {"val"}
    io.require_val_source(ok, "m", "--layer-from")
    with pytest.raises(SystemExit, match="must be a val run"):
        io.require_val_source(run("bad", behavior=[test_b]), "m", "--layer-from")
    with pytest.raises(SystemExit, match="must be a val run"):
        io.require_val_source(ok, "other-model", "--layer-from")
    lens = run("lens", summary={"split": "test"})
    with pytest.raises(SystemExit):
        io.require_val_source(lens, "m", "--select-from")
