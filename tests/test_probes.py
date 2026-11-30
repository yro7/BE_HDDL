"""metrics/probes.py: linear probe and kNN. Fast tests on synthetic clusters, slow ones on the pilot features."""

import json
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from lejepa_kit.metrics import probes


def clusters(n, c=5, dim=32, spread=0.3, seed=0):
    """c well separated gaussian blobs, labels balanced."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    centers = torch.randn(c, dim, device="cuda", generator=torch.Generator(device="cuda").manual_seed(123)) * 3
    y = torch.arange(n, device="cuda") % c
    return centers[y] + spread * torch.randn(n, dim, device="cuda", generator=g), y


@pytest.fixture(scope="module")
def blobs():
    tr_f, tr_y = clusters(4000, seed=0)  # 4 batches per epoch: with fewer steps the recipe underfits
    te_f, te_y = clusters(500, seed=1)
    return tr_f, tr_y, te_f, te_y


def same_weights(a, b):
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


# RECIPE

def test_recipe_is_json_native():
    assert json.loads(json.dumps(probes.RECIPE)) == probes.RECIPE


def test_recipe_is_what_fit_linear_does(monkeypatch):
    """Spy on the optimizer, the scheduler and the loss: the hyperparameters used are the ones in RECIPE."""
    r = probes.RECIPE["linear"]
    seen = {"batches": []}
    adamw, cosine, ce = torch.optim.AdamW, torch.optim.lr_scheduler.CosineAnnealingLR, F.cross_entropy

    def spy_adamw(params, **kw):
        seen["opt"] = adamw(params, **kw)
        return seen["opt"]

    def spy_cosine(opt, T_max, **kw):
        seen["T_max"] = T_max
        return cosine(opt, T_max, **kw)

    def spy_ce(logits, y, **kw):
        seen["batches"].append(len(y))
        return ce(logits, y, **kw)

    monkeypatch.setattr(torch.optim, "AdamW", spy_adamw)
    monkeypatch.setattr(torch.optim.lr_scheduler, "CosineAnnealingLR", spy_cosine)
    monkeypatch.setattr(F, "cross_entropy", spy_ce)
    n = 2500  # 3 batches per epoch, the last one partial
    f, y = clusters(n)
    probe = probes.fit_linear(f, y)

    steps = r["epochs"] * math.ceil(n / r["batch_size"])
    group = seen["opt"].param_groups[0]
    assert group["initial_lr"] == r["lr"] and group["weight_decay"] == r["weight_decay"]
    assert seen["T_max"] == steps and len(seen["batches"]) == steps
    assert max(seen["batches"]) == r["batch_size"] and sum(seen["batches"]) == r["epochs"] * n
    assert group["lr"] == pytest.approx(0, abs=1e-9)  # cosine went all the way down
    assert [type(m) for m in probe] == [nn.LayerNorm, nn.Linear]
    assert probes.RECIPE["knn"]["k"] == 20 and probes.RECIPE["knn"]["T"] == 0.07  # = knn defaults


# fit_linear / accuracy

def test_fit_linear_returns_trained_probe_in_eval_mode(blobs):
    tr_f, tr_y, te_f, te_y = blobs
    probe = probes.fit_linear(tr_f, tr_y)
    assert not probe.training
    assert probe(te_f).shape == (len(te_f), 5)
    assert next(probe.parameters()).device == tr_f.device
    assert probes.accuracy(probe, te_f, te_y) == 1.0


def test_fit_linear_same_seed_same_probe(blobs):
    tr_f, tr_y = blobs[:2]
    assert same_weights(probes.fit_linear(tr_f, tr_y, seed=0), probes.fit_linear(tr_f, tr_y, seed=0))
    assert not same_weights(probes.fit_linear(tr_f, tr_y, seed=0), probes.fit_linear(tr_f, tr_y, seed=1))


def test_fit_linear_seed_fixes_the_init_too(blobs):
    """Whatever state the global RNG is in, the same seed gives the same probe."""
    tr_f, tr_y = blobs[:2]
    torch.manual_seed(1)
    a = probes.fit_linear(tr_f, tr_y)
    torch.manual_seed(2)
    torch.rand(10)
    b = probes.fit_linear(tr_f, tr_y)
    assert same_weights(a, b)


def test_fit_linear_leaves_global_rng_alone(blobs):
    tr_f, tr_y = blobs[:2]
    cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
    probes.fit_linear(tr_f, tr_y, seed=7)
    assert torch.equal(cpu, torch.get_rng_state()) and torch.equal(cuda, torch.cuda.get_rng_state())


def test_fit_linear_works_under_no_grad(blobs):
    tr_f, tr_y = blobs[:2]
    with torch.no_grad():
        a = probes.fit_linear(tr_f, tr_y)
    assert same_weights(a, probes.fit_linear(tr_f, tr_y))


def test_fit_linear_on_inference_tensors(blobs):
    """Features extracted under inference_mode must still be usable to train the probe."""
    tr_f, tr_y, te_f, te_y = blobs
    with torch.inference_mode():
        f, y = tr_f.clone(), tr_y.clone()
    assert probes.accuracy(probes.fit_linear(f, y), te_f, te_y) == 1.0


def test_accuracy_counts_argmax_hits():
    logits = torch.eye(4, device="cuda")
    y = torch.tensor([0, 1, 0, 0], device="cuda")
    assert probes.accuracy(nn.Identity(), logits, y) == 0.5


def test_accuracy_is_a_python_float_without_graph():
    probe = nn.Linear(4, 3).cuda()
    acc = probes.accuracy(probe, torch.randn(10, 4, device="cuda"), torch.zeros(10, dtype=torch.long, device="cuda"))
    assert type(acc) is float and 0 <= acc <= 1
    assert all(p.grad is None for p in probe.parameters())


# knn

def test_knn_perfect_on_separable_clusters(blobs):
    assert probes.knn(*blobs) == 1.0


def test_knn_chance_on_random_labels(blobs):
    tr_f, tr_y, te_f, te_y = blobs
    shuffled = tr_y[torch.randperm(len(tr_y), device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))]
    assert abs(probes.knn(tr_f, shuffled, te_f, te_y) - 0.2) < 0.1


def angles(deg):
    a = torch.tensor(deg, device="cuda").deg2rad()
    return torch.stack([a.cos(), a.sin()], 1)


def test_knn_k_and_temperature_matter():
    """One class-0 point right next to the query, four class-1 points further away.

    k=1 sees only class 0. With k=5, a low T lets the closest point win, a high T lets the majority win.
    """
    train_f = angles([0.0, 30.0, -30.0, 35.0, -35.0])
    train_y = torch.tensor([0, 1, 1, 1, 1], device="cuda")
    q, y0 = angles([1.0]), torch.tensor([0], device="cuda")
    assert probes.knn(train_f, train_y, q, y0, k=1) == 1.0
    assert probes.knn(train_f, train_y, q, y0, k=5, T=0.02) == 1.0
    assert probes.knn(train_f, train_y, q, y0, k=5) == 1.0  # default T = 0.07 still favours the close one
    assert probes.knn(train_f, train_y, q, y0, k=5, T=1.0) == 0.0


def test_knn_is_cosine_so_scale_free(blobs):
    tr_f, tr_y, te_f, te_y = blobs
    g = torch.Generator(device="cuda").manual_seed(0)
    scale = torch.rand(len(te_f), 1, device="cuda", generator=g) * 10 + 0.1
    noisy = te_f + 2 * torch.randn(te_f.shape, device="cuda", generator=g)  # not perfect anymore
    assert probes.knn(tr_f, tr_y, noisy * scale, te_y) == probes.knn(tr_f, tr_y, noisy, te_y)


def test_knn_batch_size_does_not_change_result(blobs):
    tr_f, tr_y, te_f, te_y = blobs
    noisy = te_f + 2 * torch.randn(te_f.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))
    assert probes.knn(tr_f, tr_y, noisy, te_y, bs=7) == probes.knn(tr_f, tr_y, noisy, te_y)


# regressions on the pilot (exp_0_pilote/imagenette_resnet18_r128_e200_s0.json)

@pytest.mark.slow
def test_pilot_linear_probe(pilot_feats):
    """Pilot linear_feat 0.8731. Probe seeds 0-2 give 0.8736-0.8754 (std 0.001): 0.005 is ~20 test images."""
    probe = probes.fit_linear(pilot_feats["train"], pilot_feats["train_y"])
    assert probes.accuracy(probe, pilot_feats["test"], pilot_feats["test_y"]) == pytest.approx(0.8731, abs=0.005)


@pytest.mark.slow
def test_pilot_knn(pilot_feats):
    """Pilot knn20_feat 0.8617, 0.8622 on re-extracted features (bf16 extraction is not bit-exact): 0.003 = 12 images."""
    acc = probes.knn(pilot_feats["train"], pilot_feats["train_y"], pilot_feats["test"], pilot_feats["test_y"])
    assert acc == pytest.approx(0.8617, abs=0.003)


@pytest.mark.slow
def test_pilot_probe_seed_variance_is_small(pilot_feats):
    """EVALUATION.md item 6: the probe seed must not move the clean accuracy by more than a few images."""
    accs = [probes.accuracy(probes.fit_linear(pilot_feats["train"], pilot_feats["train_y"], seed=s),
                            pilot_feats["test"], pilot_feats["test_y"]) for s in range(3)]
    assert max(accs) - min(accs) < 0.005
