"""Tests for lejepa_kit.pretrain.

Fast: a ResNet-18 trained for a few steps on random images. Most of their time is cuDNN autotuning,
paid once per process by the first pretrain (torch.compile itself hits the on-disk cache).
Slow: Imagenette and the pilot (results/exp_0_pilote, the pilot checkpoint, src/train.py).
"""

import json
import math
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from lejepa_kit import models, runs
from lejepa_kit import pretrain as P

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "results" / "exp_0_pilote"
PILOT_RUN = "imagenette_resnet18_r128_e200_s0"
FLAGS = [(torch.backends.cudnn, "benchmark"), (torch.backends.cudnn, "allow_tf32"),
         (torch.backends.cuda.matmul, "allow_tf32")]

FAST = dict(res=64, bs=64, V=2)  # 128 views per step, 4 steps per epoch on the tiny set
CFG = P.Config(epochs=3, eval_every=2, save_epochs=(1, 3, 10), **FAST)
EXTRA = {"p": 0.5, "draw_seed": 0}


@contextmanager
def kept_flags():
    """pretrain sets cuDNN / TF32 flags for the whole process: put them back afterwards.

    (monkeypatch can't: matmul.allow_tf32 lives in a __getattr__.)
    """
    saved = [(obj, name, getattr(obj, name)) for obj, name in FLAGS]
    try:
        yield
    finally:
        for obj, name, value in saved:
            setattr(obj, name, value)


def records(run):
    return [json.loads(line) for line in open(run.log)]


@pytest.fixture(autouse=True)
def _restore_flags():
    with kept_flags():
        yield


@pytest.fixture
def no_autotune():
    """Eager-only tests: autotuning a new shape costs ~15 s and changes nothing they check."""
    torch.backends.cudnn.benchmark = False  # restored by _restore_flags


@pytest.fixture(scope="module")
def tiny():
    """256 random train images, 128 test images sorted by label (4 classes)."""
    g = torch.Generator(device="cuda").manual_seed(0)

    def imgs(n):
        return torch.randint(0, 256, (n, 3, 72, 72), dtype=torch.uint8, device="cuda", generator=g)

    return {"train_x": imgs(256), "train_y": torch.randint(0, 4, (256,), device="cuda", generator=g),
            "test_x": imgs(128), "test_y": torch.arange(4, device="cuda").repeat_interleave(32),
            "num_classes": 4}


@pytest.fixture(scope="module")
def eval_imgs():
    """512 random images: two test_loss batches of 256."""
    g = torch.Generator(device="cuda").manual_seed(1)
    return torch.randint(0, 256, (512, 3, 72, 72), dtype=torch.uint8, device="cuda", generator=g)


@pytest.fixture(scope="module")
def net64():
    torch.manual_seed(0)
    return models.Encoder("resnet18", 64).cuda()


@pytest.fixture(scope="module")
def trained(tiny, tmp_path_factory):
    """One 3-epoch run shared by the read-only tests, with the order of its writes recorded."""
    tmp, writes = tmp_path_factory.mktemp("trained"), []
    save, write_json = models.save, runs.write_json

    def spy_save(net, cfg, path):
        writes.append(Path(path).name)
        save(net, cfg, path)

    def spy_write_json(path, obj):
        writes.append(Path(path).name)
        write_json(path, obj)

    with kept_flags(), pytest.MonkeyPatch.context() as mp:
        mp.setenv("HDDL_RUNS", str(tmp / "runs"))
        mp.setattr(models, "save", spy_save)
        mp.setattr(runs, "write_json", spy_write_json)
        run = runs.Run(tmp, "fast")
        P.pretrain(CFG, tiny, run, extra=EXTRA)
    return run, writes


@pytest.fixture(scope="module")
def pilot_first_epoch():
    path = PILOT / f"{PILOT_RUN}.log.jsonl"
    if not path.exists():
        pytest.skip(f"{path} missing")
    return json.loads(path.open().readline())


@pytest.fixture(scope="module")
def melange():
    path = PILOT / "test_loss_melange.json"
    if not path.exists():
        pytest.skip(f"{path} missing")
    return runs.read_json(path)[PILOT_RUN]


class Brightness(nn.Module):
    """Stand-in encoder: every proj dim is the mean pixel of the view. Black views all land on one point."""

    def forward(self, views):
        m = views.mean((2, 3, 4)).T  # (V, N)
        return None, None, m.unsqueeze(-1).expand(-1, -1, 16)


# ---- Config, lr_factor


def test_config_defaults_are_the_pilot_recipe():
    assert asdict(P.Config()) == {
        "dataset": "imagenette", "arch": "resnet18", "patch": None, "res": 128, "epochs": 200, "bs": 256,
        "V": 4, "lr": 2e-3, "wd": 5e-4, "final_lr_ratio": 0.5, "lamb": 0.02, "proj_dim": 16, "seed": 0,
        "eval_every": 10, "save_epochs": (25, 50, 100)}


def test_config_matches_the_pilot_run():
    path = PILOT / f"{PILOT_RUN}.json"
    if not path.exists():
        pytest.skip(f"{path} missing")
    pilot, cfg = runs.read_json(path)["config"], asdict(P.Config())
    assert {k: pilot[k] for k in cfg if k != "save_epochs"} == {k: v for k, v in cfg.items() if k != "save_epochs"}


def test_config_asdict_round_trip():
    cfg = P.Config(dataset="cifar10", arch="vit_small", patch=4, res=32, seed=3, save_epochs=(5,))
    assert P.Config(**asdict(cfg)) == cfg


def test_lr_factor_warmup_then_cosine_to_final_ratio():
    w, total, r = 10, 110, 0.5
    assert P.lr_factor(0, w, total, r) == pytest.approx(0.01)
    assert P.lr_factor(5, w, total, r) == pytest.approx(0.01 + 0.99 * 0.5)
    assert P.lr_factor(w, w, total, r) == pytest.approx(1.0)
    assert P.lr_factor(60, w, total, r) == pytest.approx(0.75)  # halfway through the cosine
    assert P.lr_factor(total, w, total, r) == pytest.approx(r)
    f = [P.lr_factor(s, w, total, r) for s in range(total + 1)]
    assert f[:w + 1] == sorted(f[:w + 1])
    assert f[w:] == sorted(f[w:], reverse=True)


def test_first_epoch_schedule_ignores_the_run_length():
    """What makes epoch 1 of a short run comparable with the pilot's 200-epoch run."""
    short = [P.lr_factor(s, 36, 36 * 3, 0.5) for s in range(37)]
    assert short == [P.lr_factor(s, 36, 36 * 200, 0.5) for s in range(37)]


# ---- online_acc, test_loss


def test_online_acc_counts_partial_batches(tiny, net64, no_autotune):
    probe = nn.Linear(512, 4).cuda()
    nn.init.zeros_(probe.weight)
    with torch.no_grad():
        probe.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 1.0]))  # always class 3: the last 32 test images
    acc = P.online_acc(net64, probe, tiny["test_x"], tiny["test_y"], 64, bs=48)  # batches 48, 48, 32
    assert acc == 0.25
    assert not net64.training


def test_test_loss_same_for_dict_and_config_and_reproducible(net64, eval_imgs, no_autotune):
    cfg = P.Config(**FAST)
    torch.manual_seed(1)
    a = P.test_loss(net64, eval_imgs, cfg)
    assert set(a) == {"test_lejepa", "test_inv", "test_sigreg"}
    assert all(type(v) is float and math.isfinite(v) for v in a.values())
    assert a["test_lejepa"] == pytest.approx(0.98 * a["test_inv"] + 0.02 * a["test_sigreg"], rel=1e-2)
    torch.manual_seed(2)  # the caller's RNG state must not matter
    assert P.test_loss(net64, eval_imgs, asdict(cfg)) == a
    assert P.test_loss(net64, eval_imgs, {"res": 64, "V": 2, "lamb": 0.02}) == a
    assert not net64.training


def test_test_loss_leaves_the_caller_rng_alone(net64, eval_imgs, no_autotune):
    torch.manual_seed(123)
    cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
    P.test_loss(net64, eval_imgs, P.Config(**FAST))
    assert torch.equal(torch.get_rng_state(), cpu)
    assert torch.equal(torch.cuda.get_rng_state(), cuda)


def test_test_loss_shuffles_a_class_sorted_test_set():
    """Imagenette's test set is sorted by class: contiguous batches hold 1 or 2 classes and SIGReg explodes."""
    x = torch.zeros(512, 3, 72, 72, dtype=torch.uint8, device="cuda")
    x[256:] = 255  # class 0 black, class 1 white, sorted

    def sig(x):
        return P.test_loss(Brightness(), x, P.Config(**FAST))["test_sigreg"]

    def perm(seed):
        return torch.randperm(512, generator=torch.Generator().manual_seed(seed)).cuda()

    sorted_ = sig(x)
    for seed in (1, 2, 3):
        assert sig(x[perm(seed)]) == pytest.approx(sorted_, rel=0.05)
    # undo the internal shuffle (seed 0): one class per batch again, as in the pilot's bug
    assert sig(x[perm(0).argsort()]) > 1.3 * sorted_


# ---- pretrain


def test_pretrain_writes_checkpoints_then_train_json_last(trained):
    run, writes = trained
    assert writes == ["model_e1.pt", "model.pt", "fast.train.json"]  # save_epochs 3 = epochs and 10 > epochs
    assert sorted(p.name for p in run.dir.iterdir()) == ["model.pt", "model_e1.pt"]
    assert sorted(p.name for p in run.train_json.parent.iterdir()) == ["fast.log.jsonl", "fast.train.json"]


def test_train_json_content(trained):
    run, _ = trained
    tj = runs.read_json(run.train_json)
    assert set(tj) == {"config", "git", "gpu", "params_backbone", "params_total", "n_train", "train_min",
                       "epochs_done", "diverged", "peak_mem_GB", "final"}
    assert tj["config"] == json.loads(json.dumps(asdict(CFG) | EXTRA))  # tuples come back as lists
    assert set(tj["git"]) == {"commit", "dirty"}
    assert tj["gpu"] == torch.cuda.get_device_name(0)
    net, _ = models.load(run.ckpt)
    assert tj["params_backbone"] == models.count_params(net.backbone)
    assert tj["params_total"] == models.count_params(net)
    assert (tj["n_train"], tj["epochs_done"], tj["diverged"]) == (256, 3, False)
    assert tj["train_min"] >= 0 and tj["peak_mem_GB"] > 0
    assert tj["final"] == records(run)[-1]


def test_log_has_one_record_per_epoch(trained):
    run, _ = trained
    recs = records(run)
    assert [r["epoch"] for r in recs] == [1, 2, 3]
    for r in recs:
        assert {"epoch", "time_min", "lr", "loss", "inv", "sig", "probe"} <= set(r)
        assert "diverged" not in r and math.isfinite(r["loss"])
        assert r["loss"] == pytest.approx(0.98 * r["inv"] + 0.02 * r["sig"], rel=1e-2)
    assert ["online_acc" in r for r in recs] == [False, True, True]  # every 2 epochs, and the last one
    steps, total = 4, 12  # lr logged at the last step of each epoch
    expected = [CFG.lr * P.lr_factor(e * steps - 1, steps, total, CFG.final_lr_ratio) for e in (1, 2, 3)]
    assert [r["lr"] for r in recs] == pytest.approx(expected)


def test_checkpoints_are_plain_modules_that_load(trained):
    run, _ = trained
    final, e1 = (torch.load(p, map_location="cpu", weights_only=False) for p in (run.ckpt, run.ckpt_at(1)))
    for ck in (final, e1):
        assert not any(k.startswith("_orig_mod") for k in ck["net"])
        assert ck["config"] == asdict(CFG)
    assert P.Config(**final["config"]) == CFG
    assert any(not torch.equal(final["net"][k], e1["net"][k]) for k in final["net"])  # e1 is a real snapshot
    for p in (run.ckpt, run.ckpt_at(1)):
        net, cfg = models.load(p)
        assert not net.training and cfg == asdict(CFG)


def test_second_call_is_skipped(trained, tiny, capsys):
    run, _ = trained
    before = {p: p.stat().st_mtime_ns for p in (run.train_json, run.log, run.ckpt)}
    P.pretrain(CFG, tiny, run)
    assert "already done" in capsys.readouterr().out
    assert {p: p.stat().st_mtime_ns for p in before} == before


def test_same_seed_same_first_epoch(tiny, tmp_path):
    def first_epoch(name, seed):
        run = runs.Run(tmp_path, name)
        P.pretrain(P.Config(epochs=1, seed=seed, save_epochs=(), **FAST), tiny, run)
        return {k: v for k, v in records(run)[0].items() if k != "time_min"}

    a = first_epoch("a", 0)
    torch.rand(100), torch.rand(100, device="cuda")  # pretrain reseeds whatever the caller did
    assert first_epoch("b", 0) == pytest.approx(a, rel=1e-4)
    assert first_epoch("c", 1)["loss"] != pytest.approx(a["loss"], rel=1e-3)


def test_divergence_stops_without_final_checkpoint(tiny, tmp_path, monkeypatch):
    lejepa_loss, calls = P.lejepa_loss, []

    def nan_from_epoch_2(proj, sigreg, lamb):
        calls.append(1)
        loss, inv, sig = lejepa_loss(proj, sigreg, lamb)
        return (loss * float("nan") if len(calls) > 4 else loss), inv, sig

    monkeypatch.setattr(P, "lejepa_loss", nan_from_epoch_2)
    run, cfg = runs.Run(tmp_path, "div"), P.Config(epochs=4, eval_every=1, save_epochs=(1, 2), **FAST)
    P.pretrain(cfg, tiny, run)
    recs, tj = records(run), runs.read_json(run.train_json)
    assert [r.get("diverged", False) for r in recs] == [False, True]
    assert "online_acc" not in recs[-1]
    assert sorted(p.name for p in run.dir.iterdir()) == ["model_e1.pt"]  # no e2 (diverged), no model.pt
    assert (tj["diverged"], tj["epochs_done"]) == (True, 2)
    assert math.isnan(tj["final"]["loss"])
    assert tj["config"] == json.loads(json.dumps(asdict(cfg)))  # extra=None


def test_absurd_lr_diverges_in_the_first_epoch(tiny, tmp_path):
    run = runs.Run(tmp_path, "lr")
    P.pretrain(P.Config(epochs=2, lr=1e30, save_epochs=(), **FAST), tiny, run)
    tj = runs.read_json(run.train_json)
    assert (tj["diverged"], tj["epochs_done"]) == (True, 1)
    assert not run.ckpt.exists()


def test_crash_leaves_the_run_not_done(tiny, tmp_path, monkeypatch):
    """train.json is the done marker: a run that dies half way is redone from scratch next time."""
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    run, cfg = runs.Run(tmp_path, "crash"), P.Config(epochs=1, save_epochs=(), **FAST)
    with monkeypatch.context() as mp:
        mp.setattr(P, "online_acc", boom)
        with pytest.raises(RuntimeError, match="boom"):
            P.pretrain(cfg, tiny, run)
    assert not run.train_json.exists() and not run.ckpt.exists()
    P.pretrain(cfg, tiny, run)
    assert run.train_json.exists() and len(records(run)) == 1


# ---- slow: Imagenette and the pilot


@pytest.mark.slow
def test_epoch1_close_to_the_pilot_log(imagenette, pilot_first_epoch, tmp_path):
    """Epoch 1 is pure warmup, so a 1-epoch run must land on the pilot's first epoch.

    Not bit-exact across processes (cuDNN picks its kernels per process): 4 seed-0 pilot runs and
    3 kit runs spread by up to ~1 %. sig gets more room, the pilot summed it in bf16.
    """
    run = runs.Run(tmp_path, "e1")
    P.pretrain(P.Config(epochs=1, save_epochs=()), imagenette, run)
    rec = records(run)[0]
    assert rec["lr"] == pytest.approx(pilot_first_epoch["lr"])
    for k in ("loss", "inv", "probe"):
        assert rec[k] == pytest.approx(pilot_first_epoch[k], rel=0.02), k
    assert rec["sig"] == pytest.approx(pilot_first_epoch["sig"], rel=0.04)


@pytest.mark.slow
def test_epoch1_same_as_the_pilot_code(imagenette, tmp_path, monkeypatch):
    """src/train.py then pretrain in one process share their kernels: same numbers to the logged 5 decimals.

    Except sig, summed in bf16 by the pilot and in fp32 by the kit.
    """
    if not (ROOT / "src" / "train.py").exists():
        pytest.skip("src/train.py (pilot reference, gitignored) missing")
    import train as pilot
    monkeypatch.setattr(pilot, "full_eval", lambda *a, **k: {})
    monkeypatch.setattr(pilot, "test_loss", lambda *a, **k: {})
    # an absolute --exp wins over results/ and $HDDL_RUNS in os.path.join: everything lands in tmp_path
    monkeypatch.setattr(sys, "argv", ["train.py", "--dataset", "imagenette", "--arch", "resnet18", "--res", "128",
                                      "--epochs", "1", "--exp", str(tmp_path / "pilot")])
    pilot.main()
    ref = json.loads((tmp_path / "pilot" / "imagenette_resnet18_r128_e1_s0.log.jsonl").open().readline())
    run = runs.Run(tmp_path, "kit")
    P.pretrain(P.Config(epochs=1, save_epochs=()), imagenette, run)
    rec = records(run)[0]
    for k in ("lr", "loss", "inv", "probe", "online_acc"):
        assert rec[k] == ref[k], k
    assert rec["sig"] == pytest.approx(ref["sig"], rel=0.03)


@pytest.mark.slow
def test_test_loss_on_the_pilot_checkpoint(pilot_ckpt, imagenette, melange, no_autotune):
    """Values of test_loss_melange.json. Bit-exact when cuDNN picks the same kernels, else ~5e-4 off."""
    net, cfg = models.load(pilot_ckpt)
    out = P.test_loss(net, imagenette["test_x"], cfg)
    assert out == pytest.approx({k: melange[f"{k}_melange"] for k in out}, rel=2e-3)


@pytest.mark.slow
def test_test_loss_shuffle_on_the_sorted_imagenette_test(pilot_ckpt, imagenette, melange, no_autotune):
    """Contiguous batches give the pilot's wrong ~1.02 ("ordonne"), any shuffle ~0.168."""
    x = imagenette["test_x"]
    assert (imagenette["test_y"].diff() != 0).sum() == 9  # 10 contiguous class blocks, the reason for the shuffle
    net, cfg = models.load(pilot_ckpt)

    def perm(seed):
        return torch.randperm(len(x), generator=torch.Generator().manual_seed(seed)).cuda()

    for seed in (1, 2):  # other shuffles: within 2 % of each other
        assert P.test_loss(net, x[perm(seed)], cfg)["test_lejepa"] == pytest.approx(
            melange["test_lejepa_melange"], rel=0.03)
    assert P.test_loss(net, x[perm(0).argsort()], cfg)["test_lejepa"] == pytest.approx(melange["ordonne"], rel=2e-3)
