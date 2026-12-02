"""Outputs of a run: JSON (config + metrics), per-epoch .jsonl log, git commit.

Plus skip-if-done: a run whose JSON already exists is not run again.
"""

import copy
import gc
import json
import os
import subprocess
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


class Run:
    """Where a run writes. results/ is committed, dir (on $HDDL_RUNS) is ephemeral."""

    def __init__(self, exp_dir, name):
        exp_dir = Path(exp_dir)
        self.name = name
        self.results = exp_dir / "results"
        self.train_json = self.results / "runs" / f"{name}.train.json"
        self.log = self.results / "runs" / f"{name}.log.jsonl"
        self.eval_json = self.results / "runs" / f"{name}.eval.json"
        self.tsne_json = self.results / "tsne" / f"{name}.json"
        self.dir = Path(os.environ.get("HDDL_RUNS", ROOT / ".scratch" / "runs")) / exp_dir.name / name
        self.ckpt = self.dir / "model.pt"

    def ckpt_at(self, epoch):
        return self.dir / f"model_e{epoch}.pt"

    def at(self, epoch):
        """The same run read at an intermediate checkpoint: own name, checkpoint and eval JSON, same training files."""
        r = copy.copy(self)
        r.name = f"{self.name}_e{epoch}"
        r.ckpt = self.ckpt_at(epoch)
        r.eval_json = self.results / "runs" / f"{r.name}.eval.json"
        r.tsne_json = self.results / "tsne" / f"{r.name}.json"
        return r

    def __repr__(self):
        return f"Run({self.name})"


def _plain(o):
    if hasattr(o, "tolist"):  # numpy / torch scalars and arrays
        return o.tolist()
    return str(o)


def write_json(path, obj):
    """Atomic: a crash mid-write never leaves a half file that would count as done."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_plain)
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def git_state():
    """Commit, and whether the kit or the experiments had uncommitted changes (then the hash alone lies)."""
    def git(*args):
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()
    try:
        commit = git("rev-parse", "--short", "HEAD") or None
    except OSError:
        return {"commit": None, "dirty": None}
    # results written by the runs themselves are not code. -uall: list untracked files one by one, else a new
    # experiment folder shows up as a single entry and the exclude cannot see its results inside
    code = ["src/lejepa_kit", "experiments", ":(exclude)experiments/*/results/*"]
    dirty = bool(git("status", "--porcelain", "-uall", "--", *code)) if commit else None
    return {"commit": commit, "dirty": dirty}


class Queue:
    """Jobs one after the other, written as plain loops:

        q = Queue()
        for a in A:
            with q.job(a):
                train(a)
        q.finish()

    A failing job is printed and the loop goes on. Ctrl-C still stops everything.
    """

    def __init__(self):
        self.ok, self.failed = 0, []

    @contextmanager
    def job(self, *name):
        print(f"=== {time.strftime('%F %T')} {name}", flush=True)
        try:
            yield
            self.ok += 1
        except Exception:
            traceback.print_exc()
            self.failed.append(name)
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def finish(self):
        """Summary line, then exit code 1 if a job failed."""
        print(f"=== {time.strftime('%F %T')} done, {self.ok}/{self.ok + len(self.failed)} ok", flush=True)
        if self.failed:
            print(f"failed: {self.failed}", flush=True)
            raise SystemExit(1)
