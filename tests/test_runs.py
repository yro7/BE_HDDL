"""runs: where a run writes, JSON I/O, git state, the job queue."""

import json
import math
import subprocess

import numpy as np
import pytest
import torch

from lejepa_kit import runs


# ---------- Run paths ----------

def test_run_paths(tmp_path, tmp_runs):
    exp = tmp_path / "experiments" / "exp_9_demo"
    r = runs.Run(exp, "p0.5_s1")
    assert r.name == "p0.5_s1"
    assert r.results == exp / "results"
    assert r.train_json == exp / "results" / "runs" / "p0.5_s1.train.json"
    assert r.log == exp / "results" / "runs" / "p0.5_s1.log.jsonl"
    assert r.eval_json == exp / "results" / "runs" / "p0.5_s1.eval.json"
    assert r.tsne_json == exp / "results" / "tsne" / "p0.5_s1.json"
    assert r.dir == tmp_runs / "exp_9_demo" / "p0.5_s1"
    assert r.ckpt == r.dir / "model.pt"
    assert r.ckpt_at(25) == r.dir / "model_e25.pt"
    assert repr(r) == "Run(p0.5_s1)"


def test_run_at_intermediate_checkpoint(tmp_path, tmp_runs):
    r = runs.Run(tmp_path / "exp_9_demo", "s1")
    e = r.at(25)
    assert e.name == "s1_e25"
    assert e.ckpt == r.ckpt_at(25)
    assert e.eval_json == r.results / "runs" / "s1_e25.eval.json"
    assert e.tsne_json == r.results / "tsne" / "s1_e25.json"
    assert (e.train_json, e.log, e.dir) == (r.train_json, r.log, r.dir)  # same training
    assert (r.name, r.ckpt) == ("s1", r.dir / "model.pt")  # the original is untouched


def test_run_accepts_str_exp_dir(tmp_path):
    a = runs.Run(str(tmp_path / "exp_x"), "a")
    b = runs.Run(tmp_path / "exp_x", "a")
    assert (a.results, a.dir, a.ckpt) == (b.results, b.dir, b.ckpt)


def test_run_reads_hddl_runs_when_built(tmp_path, monkeypatch):
    first = runs.Run(tmp_path / "exp_x", "a")
    monkeypatch.setenv("HDDL_RUNS", str(tmp_path / "elsewhere"))
    second = runs.Run(tmp_path / "exp_x", "a")
    assert second.dir == tmp_path / "elsewhere" / "exp_x" / "a"
    assert first.dir != second.dir


def test_run_default_dir_without_env(tmp_path, monkeypatch):
    monkeypatch.delenv("HDDL_RUNS")
    r = runs.Run(tmp_path / "exp_x", "a")
    assert r.dir == runs.ROOT / ".scratch" / "runs" / "exp_x" / "a"


def test_run_creates_nothing(tmp_path, tmp_runs):
    exp = tmp_path / "exp_x"
    r = runs.Run(exp, "a")
    r.ckpt_at(10)
    assert not exp.exists()
    assert not tmp_runs.exists()


# ---------- write_json / read_json ----------

def test_write_json_creates_parents(tmp_path):
    path = tmp_path / "a" / "b" / "c.json"
    runs.write_json(path, {"x": 1})
    assert runs.read_json(path) == {"x": 1}


def test_write_json_leaves_no_tmp(tmp_path):
    runs.write_json(tmp_path / "out.json", {"x": 1})
    runs.write_json(tmp_path / "out.json", {"x": 2})
    assert [p.name for p in tmp_path.iterdir()] == ["out.json"]


def test_write_json_overwrites(tmp_path):
    path = tmp_path / "out.json"
    runs.write_json(path, {"x": 1, "old": True})
    runs.write_json(path, {"x": 2})
    assert runs.read_json(path) == {"x": 2}


def test_write_json_converts_numpy_and_torch(tmp_path):
    obj = {
        "np_f32": np.float32(0.5), "np_i64": np.int64(3), "np_bool": np.bool_(True),
        "np_arr": np.arange(3), "np_2d": np.eye(2, dtype=np.float32),
        "t_float": torch.tensor(2.5), "t_int": torch.tensor(7), "t_bf16": torch.tensor(1.5, dtype=torch.bfloat16),
        "t_arr": torch.tensor([[1, 2], [3, 4]]), "t_cuda": torch.ones(2, device="cuda"),
        "nested": [np.float32(1.5), {"x": torch.tensor(0.25)}],
    }
    path = tmp_path / "out.json"
    runs.write_json(path, obj)
    back = runs.read_json(path)
    assert back == {
        "np_f32": 0.5, "np_i64": 3, "np_bool": True, "np_arr": [0, 1, 2], "np_2d": [[1.0, 0.0], [0.0, 1.0]],
        "t_float": 2.5, "t_int": 7, "t_bf16": 1.5, "t_arr": [[1, 2], [3, 4]], "t_cuda": [1.0, 1.0],
        "nested": [1.5, {"x": 0.25}],
    }
    assert type(back["np_i64"]) is int and type(back["t_int"]) is int
    assert type(back["np_bool"]) is bool


def test_write_json_falls_back_to_str(tmp_path):
    runs.write_json(tmp_path / "out.json", {"path": tmp_path})
    assert runs.read_json(tmp_path / "out.json") == {"path": str(tmp_path)}


def test_write_json_failure_keeps_previous_file(tmp_path):
    """A write that crashes mid-way must not replace the existing file."""
    class Boom:
        def __str__(self):
            raise RuntimeError("boom")

    path = tmp_path / "out.json"
    runs.write_json(path, {"ok": 1})
    with pytest.raises(RuntimeError):
        runs.write_json(path, {"a": list(range(1000)), "b": Boom()})
    assert runs.read_json(path) == {"ok": 1}


def test_write_json_failure_creates_no_target(tmp_path):
    class Boom:
        def __str__(self):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        runs.write_json(tmp_path / "out.json", {"b": Boom()})
    assert not (tmp_path / "out.json").exists()


def test_read_json_round_trip(tmp_path):
    obj = {"config": {"arch": "resnet18", "patch": None, "save_epochs": [25, 50]},
           "acc": 0.873, "ok": False, "per_class": [0.1, 0.2], "name": "é"}
    runs.write_json(tmp_path / "out.json", obj)
    assert runs.read_json(tmp_path / "out.json") == obj


def test_read_json_keeps_nan(tmp_path):
    # a diverged run logs NaN losses
    runs.write_json(tmp_path / "out.json", {"loss": float("nan"), "x": float("inf")})
    back = runs.read_json(tmp_path / "out.json")
    assert math.isnan(back["loss"]) and back["x"] == float("inf")


def test_write_json_is_plain_json(tmp_path):
    runs.write_json(tmp_path / "out.json", {"a": [1, 2]})
    assert json.loads((tmp_path / "out.json").read_text()) == {"a": [1, 2]}


# ---------- git_state ----------

def test_git_state_on_this_repo():
    g = runs.git_state()
    assert set(g) == {"commit", "dirty"}
    assert isinstance(g["dirty"], bool)
    head = subprocess.run(["git", "-C", str(runs.ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    assert isinstance(g["commit"], str) and len(g["commit"]) >= 4
    assert head.startswith(g["commit"])


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                   check=True, capture_output=True)


def test_git_state_dirty_only_for_kit_and_experiments(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "src" / "lejepa_kit").mkdir(parents=True)
    (repo / "experiments").mkdir()
    (repo / "src" / "lejepa_kit" / "a.py").write_text("x = 1\n")
    (repo / "experiments" / "b.py").write_text("y = 1\n")
    (repo / "notes.md").write_text("hi\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    monkeypatch.setattr(runs, "ROOT", repo)

    g = runs.git_state()
    assert g["dirty"] is False
    assert g["commit"] is not None

    (repo / "notes.md").write_text("changed\n")  # outside the kit and experiments: ignored
    assert runs.git_state()["dirty"] is False

    (repo / "src" / "lejepa_kit" / "a.py").write_text("x = 2\n")
    assert runs.git_state()["dirty"] is True
    _git(repo, "checkout", "--", "src")

    (repo / "experiments" / "exp_1" / "results" / "runs").mkdir(parents=True)  # what the runs write: not code
    (repo / "experiments" / "exp_1" / "results" / "runs" / "p0_s0.train.json").write_text("{}\n")
    assert runs.git_state()["dirty"] is False

    (repo / "experiments" / "new.py").write_text("z = 1\n")  # untracked counts too
    assert runs.git_state()["dirty"] is True


def test_git_state_without_git(monkeypatch):
    def no_git(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(runs.subprocess, "run", no_git)
    assert runs.git_state() == {"commit": None, "dirty": None}


def test_git_state_outside_a_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "ROOT", tmp_path)
    assert runs.git_state() == {"commit": None, "dirty": None}


# ---------- Queue ----------

def test_queue_nested_loops_in_order(capsys):
    calls, q = [], runs.Queue()
    for a in (0, 1):
        for b in (2, 3):
            with q.job(a, b):
                calls.append((a, b))
    q.finish()
    assert calls == [(0, 2), (0, 3), (1, 2), (1, 3)]
    out = capsys.readouterr().out
    assert "(0, 2)" in out and "(1, 3)" in out and "4/4 ok" in out


def test_queue_failure_does_not_stop_the_others(capsys):
    calls, q = [], runs.Queue()
    for i in (1, 2, 3):
        with q.job(i):
            calls.append(i)
            if i == 2:
                raise ValueError("bad job")
            calls.append(-i)  # the rest of a failed job is skipped
    assert calls == [1, -1, 2, 3, -3]
    with pytest.raises(SystemExit) as e:
        q.finish()
    assert e.value.code == 1
    out, err = capsys.readouterr()
    assert "2/3 ok" in out and "failed: [(2,)]" in out
    assert "ValueError: bad job" in err


def test_queue_all_ok_finishes_normally():
    q = runs.Queue()
    for _ in range(2):
        with q.job():
            pass
    assert q.finish() is None


def test_queue_empty(capsys):
    runs.Queue().finish()
    assert "0/0 ok" in capsys.readouterr().out


def test_queue_ctrl_c_stops_the_loop():
    calls, q = [], runs.Queue()
    with pytest.raises(KeyboardInterrupt):
        for i in (0, 1, 2):
            with q.job(i):
                calls.append(i)
                if i == 1:
                    raise KeyboardInterrupt
    assert calls == [0, 1]


def test_queue_frees_the_gpu_after_a_failure(monkeypatch):
    freed, q = [], runs.Queue()
    monkeypatch.setattr(runs.torch.cuda, "empty_cache", lambda: freed.append(True))
    with q.job():
        raise RuntimeError("CUDA out of memory")
    assert freed == [True] and q.failed == [()]
