"""loss: LeJEPA loss = invariance between views + SIGReg (Epps-Pulley on random 1D projections)."""

import math

import numpy as np
import pytest
import torch

from lejepa_kit import loss


def gen(seed=0):
    return torch.Generator(device="cuda").manual_seed(seed)


def slices(K, M, seed):
    """The unit directions SIGReg draws with a generator seeded with `seed`."""
    A = torch.randn(K, M, device="cuda", generator=gen(seed))
    return A / A.norm(dim=0)


def epps_pulley(x, A):
    """Reference, float64: N * integral over [-3, 3] of |ecf(t) - phi(t)|^2 phi(t) dt, mean over slices.

    phi(t) = exp(-t^2 / 2) is the characteristic function of N(0, 1) and also the weight.
    Trapezoid rule on 33 knots, i.e. the 17 knots of [0, 3] mirrored (the integrand is even).
    """
    x, A = x.double().cpu().numpy(), A.double().cpu().numpy()
    t = np.linspace(-3, 3, 33)
    phi = np.exp(-t**2 / 2)
    stats = []
    for m in range(A.shape[1]):
        s = x @ A[:, m]
        ecf = np.exp(1j * np.outer(t, s)).mean(1)
        stats.append(len(s) * np.trapezoid(np.abs(ecf - phi) ** 2 * phi, t))
    return float(np.mean(stats))


# Copied verbatim from MINIMAL.md (rbalestr-lab/lejepa, commit c293d29), as in
# experiments/exp_0_pilote/officiel/minimal.py. loss.SIGReg must stay equal to it.
class OfficialSIGReg(torch.nn.Module):
    def __init__(self, knots=17):
        super().__init__()
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        A = torch.randn(proj.size(-1), 256, device="cuda")
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


@pytest.fixture(scope="module")
def sigreg():
    return loss.SIGReg().cuda()


# ---------- SIGReg against references ----------

def test_sigreg_matches_hand_written_epps_pulley():
    x = torch.randn(64, 4, device="cuda") * 1.3 + 0.2
    got = loss.SIGReg(num_slices=8).cuda()(x, generator=gen(5)).item()
    assert got == pytest.approx(epps_pulley(x, slices(4, 8, seed=5)), rel=1e-4)


def test_sigreg_mean_over_leading_dims():
    """(V, N, K): one statistic per view (same slices), then the mean."""
    x = torch.randn(3, 32, 4, device="cuda")
    x[1] *= 2
    got = loss.SIGReg(num_slices=8).cuda()(x, generator=gen(1)).item()
    A = slices(4, 8, seed=1)
    assert got == pytest.approx(np.mean([epps_pulley(x[v], A) for v in range(3)]), rel=1e-4)


def test_sigreg_matches_official(sigreg):
    x = torch.randn(4, 128, 16, device="cuda")
    torch.manual_seed(3)
    ours = sigreg(x)
    torch.manual_seed(3)
    official = OfficialSIGReg().cuda()(x)
    torch.testing.assert_close(ours, official)


def test_lejepa_loss_matches_official(sigreg):
    proj = torch.randn(4, 128, 16, device="cuda")
    torch.manual_seed(7)
    total, inv, sig = loss.lejepa_loss(proj, sigreg, 0.02)
    torch.manual_seed(7)
    inv_off = (proj.mean(0) - proj).square().mean()
    total_off = OfficialSIGReg().cuda()(proj) * 0.02 + inv_off * (1 - 0.02)
    torch.testing.assert_close(total, total_off)
    torch.testing.assert_close(inv, inv_off)


def test_sigreg_collapsed_closed_form(sigreg):
    """All embeddings at 0: ecf = 1 on every slice, so the statistic is N * integral of (1 - phi)^2 phi."""
    N = 100
    got = sigreg(torch.zeros(N, 16, device="cuda"), generator=gen()).item()
    t = np.linspace(-3, 3, 33)
    phi = np.exp(-t**2 / 2)
    assert got == pytest.approx(N * np.trapezoid((1 - phi) ** 2 * phi, t), rel=1e-5)
    # the 17-knot quadrature on [-3, 3] stays within 3 % of the exact integral over R
    exact = math.sqrt(2 * math.pi) - 2 * math.sqrt(math.pi) + math.sqrt(2 * math.pi / 3)
    assert got / N == pytest.approx(exact, rel=0.03)


# ---------- SIGReg behaviour ----------

def test_sigreg_small_on_gaussian_large_otherwise(sigreg):
    x = torch.randn(512, 16, device="cuda", generator=gen(0))
    assert sigreg(x, generator=gen(1)).item() < 3  # about 1 under N(0, I), whatever N
    collapsed, rank1 = torch.zeros_like(x), x[:, :1].expand(-1, 16)
    for bad in (collapsed, rank1, x + 2, x * 0.3, x * 3):  # here 80 (rank 1) to 560 (shifted)
        assert sigreg(bad, generator=gen(1)).item() > 50


def test_sigreg_scales_with_n_on_collapse(sigreg):
    a = sigreg(torch.zeros(100, 16, device="cuda"), generator=gen()).item()
    b = sigreg(torch.zeros(200, 16, device="cuda"), generator=gen()).item()
    assert b == pytest.approx(2 * a, rel=1e-5)


def test_sigreg_ignores_sample_order(sigreg):
    x = torch.randn(256, 16, device="cuda")
    perm = torch.randperm(256, device="cuda")
    torch.testing.assert_close(sigreg(x, generator=gen(2)), sigreg(x[perm], generator=gen(2)))


def test_sigreg_generator_reproducible(sigreg):
    x = torch.randn(256, 16, device="cuda")
    a = sigreg(x, generator=gen(0))
    b = sigreg(x, generator=gen(0))
    c = sigreg(x, generator=gen(1))
    assert torch.equal(a, b)
    assert a.item() != c.item()


def test_sigreg_generator_leaves_global_rng_alone(sigreg):
    x = torch.randn(64, 16, device="cuda")
    state = torch.cuda.get_rng_state()
    sigreg(x, generator=gen(0))
    assert torch.equal(torch.cuda.get_rng_state(), state)


def test_sigreg_without_generator_follows_manual_seed(sigreg):
    x = torch.randn(64, 16, device="cuda")
    torch.manual_seed(0)
    a = sigreg(x)
    torch.manual_seed(0)
    b = sigreg(x)
    assert torch.equal(a, b)


def test_sigreg_num_slices():
    s = loss.SIGReg(knots=9, num_slices=32).cuda()
    assert s.t.shape == (9,) and s.num_slices == 32
    assert s(torch.randn(64, 4, device="cuda")).shape == ()


# ---------- lejepa_loss ----------

@pytest.mark.parametrize("lamb", [0.0, 0.02, 0.5, 1.0])
def test_lejepa_loss_formula(sigreg, lamb):
    proj = torch.randn(4, 64, 16, device="cuda")
    total, inv, sig = loss.lejepa_loss(proj, lambda p: sigreg(p, generator=gen(3)), lamb)
    torch.testing.assert_close(total, lamb * sig + (1 - lamb) * inv)
    torch.testing.assert_close(sig, sigreg(proj, generator=gen(3)))


def test_inv_written_out():
    """inv = mean over (v, n, k) of the squared distance to the mean of the views."""
    proj = torch.randn(3, 5, 2, device="cuda")
    p = proj.double().cpu().numpy()
    ref = np.mean([(p[v, n, k] - p[:, n, k].mean()) ** 2
                   for v in range(3) for n in range(5) for k in range(2)])
    _, inv, _ = loss.lejepa_loss(proj, lambda p: torch.zeros(()), 0.5)
    assert inv.item() == pytest.approx(ref, rel=1e-5)


def test_inv_two_views():
    a, b = torch.randn(2, 32, 8, device="cuda")
    _, inv, _ = loss.lejepa_loss(torch.stack([a, b]), lambda p: torch.zeros(()), 0.5)
    torch.testing.assert_close(inv, ((a - b) / 2).square().mean())


def test_inv_zero_when_views_equal():
    proj = torch.randn(1, 64, 16, device="cuda").expand(4, 64, 16)
    _, inv, _ = loss.lejepa_loss(proj, lambda p: torch.zeros(()), 0.02)
    assert inv.item() == 0


def test_lejepa_loss_backward(sigreg):
    proj = torch.randn(4, 64, 16, device="cuda", requires_grad=True)
    total, _, _ = loss.lejepa_loss(proj, sigreg, 0.02)
    total.backward()
    assert torch.isfinite(proj.grad).all() and proj.grad.abs().sum() > 0
