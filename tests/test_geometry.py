"""metrics/geometry.py: properties checked on synthetic gaussians, slow regressions on the pilot features."""

import math

import pytest
import torch
from sklearn.metrics import silhouette_score

from ssl_kit.metrics import geometry as G

N, D = 4000, 128


def randn(*shape, seed=0):
    return torch.randn(*shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed))


@pytest.fixture(scope="module")
def iso():
    return randn(N, D)


@pytest.fixture(scope="module")
def aniso():
    """Gaussian with variances 1/i^2: population participation ratio (sum 1/i^2)^2 / sum 1/i^4, about 2.5."""
    return randn(N, D, seed=1) / torch.arange(1, D + 1, device="cuda")


@pytest.fixture(scope="module")
def blobs():
    centers = randn(5, 32, seed=2) * 3
    y = torch.arange(1000, device="cuda") % 5
    return centers[y] + 0.3 * randn(1000, 32, seed=3), y


def rotation(d, seed=0):
    return torch.linalg.qr(randn(d, d, seed=seed))[0]


def pilot_rankme(f, eps=1e-7):
    """src/evaluate.py, the pilot's version: plain svdvals."""
    s = torch.linalg.svdvals(f.double())
    p = s / s.sum() + eps
    return math.exp(-(p * p.log()).sum().item())


def sklearn_silhouette(f, y):
    return silhouette_score(f.double().cpu().numpy(), y.cpu().numpy(), metric="cosine")


@pytest.mark.parametrize("fn", ["rankme", "participation_ratio", "sigreg_stat", "invariance", "cka", "silhouette"])
def test_returns_python_float(fn, blobs):
    f, y = blobs
    args = {"invariance": (f, f + 1), "cka": (f, f + 1), "silhouette": (f, y)}.get(fn, (f,))
    assert type(getattr(G, fn)(*args)) is float


# rankme

@pytest.mark.parametrize("data", ["iso", "aniso"])
def test_rankme_gram_trick_equals_svdvals(data, request):
    f = request.getfixturevalue(data)
    assert G.rankme(f) == pytest.approx(pilot_rankme(f), rel=1e-6)


def test_rankme_full_for_gaussian_low_for_low_rank(iso):
    assert G.rankme(iso) > 0.9 * D
    low = randn(N, 5, seed=4) @ randn(5, D, seed=5)
    assert 3 < G.rankme(low) < 5.1


# participation_ratio

def finite_n(pr, n):
    """Expected plug-in value at n samples, to first order: 1 / (1/PR + 1/n)."""
    return 1 / (1 / pr + 1 / n)


def test_participation_ratio_isotropic_matches_finite_n_theory(iso):
    assert G.participation_ratio(iso) == pytest.approx(finite_n(D, N), rel=0.02)


def test_participation_ratio_anisotropic_is_low(aniso):
    lam = 1 / torch.arange(1, D + 1, dtype=torch.float64).square()
    pr = (lam.sum().square() / lam.square().sum()).item()
    assert G.participation_ratio(aniso) == pytest.approx(finite_n(pr, N), rel=0.05)
    assert G.participation_ratio(aniso) < 3


def test_participation_ratio_rank_one_and_invariances(iso):
    line = randn(N, 1, seed=6) * randn(1, D, seed=7)
    assert G.participation_ratio(line) == pytest.approx(1, rel=1e-6)
    moved = 3.7 * iso @ rotation(D) + 5
    assert G.participation_ratio(moved) == pytest.approx(G.participation_ratio(iso), rel=1e-4)


# sigreg_stat

def test_sigreg_removes_mean_and_scale(iso, aniso):
    for f in (iso, aniso):
        assert G.sigreg_stat(5 + 3 * f) == pytest.approx(G.sigreg_stat(f), rel=1e-3)


@pytest.fixture(scope="module")
def heavy(iso):
    """Gaussian scale mixture: heavy tails in every direction."""
    # per-dim skew (iso.exp()) is mostly washed out by the random projections (CLT): only ~20x the gaussian value
    return iso * randn(N, 1, seed=13).exp()


def test_sigreg_small_on_gaussian_large_on_heavy_tails(iso, heavy):
    assert G.sigreg_stat(iso) < 1
    assert G.sigreg_stat(heavy) > 100 * G.sigreg_stat(iso)


def test_sigreg_keeps_the_anisotropy(iso, aniso):
    """One scalar for the whole matrix, not a per-dimension whitening."""
    assert G.sigreg_stat(aniso) > 100 * G.sigreg_stat(iso)


def test_sigreg_fixed_seed_fixed_slices(heavy):
    assert G.sigreg_stat(heavy) == G.sigreg_stat(heavy, seed=0)
    assert G.sigreg_stat(heavy, seed=1) != G.sigreg_stat(heavy, seed=0)
    assert G.sigreg_stat(heavy, seed=1) == pytest.approx(G.sigreg_stat(heavy, seed=0), rel=0.2)


def test_sigreg_grows_with_n_on_non_gaussian_data(iso, heavy):
    """Why values are only comparable at equal N."""
    assert G.sigreg_stat(heavy) > 2 * G.sigreg_stat(heavy[:1000])
    assert G.sigreg_stat(iso) == pytest.approx(G.sigreg_stat(iso[:1000]), abs=0.2)


def test_sigreg_leaves_global_rng_alone(iso):
    state = torch.cuda.get_rng_state()
    G.sigreg_stat(iso)
    assert torch.equal(state, torch.cuda.get_rng_state())


# invariance

def test_invariance_extremes(iso):
    assert G.invariance(iso, iso) == pytest.approx(1)
    assert G.invariance(iso, -iso) == pytest.approx(-1)
    scale = torch.rand(N, 1, device="cuda") + 0.1
    assert G.invariance(iso, iso * scale) == pytest.approx(1)  # per-row scale does not count


def test_invariance_near_zero_for_unrelated_centered_vectors(iso):
    assert abs(G.invariance(iso, randn(N, D, seed=8))) < 0.01


def test_centred_invariance_removes_the_shared_direction(iso):
    mu = 10 * randn(1, D, seed=9)  # a direction every embedding shares
    f, g = iso + mu, randn(N, D, seed=8) + mu
    assert G.invariance(f, g) > 0.9  # raw: two unrelated sets look alike
    assert abs(G.centred_invariance(f, g, mu[0])) < 0.01
    assert G.centred_invariance(f, f, mu[0]) == pytest.approx(1)


def test_centred_invariance_own_mean_removes_a_shift_of_the_whole_cloud(iso):
    g, zero = iso + 5 * randn(1, D, seed=10), torch.zeros(D, device="cuda")
    assert G.centred_invariance(iso, g, zero) < 0.5
    assert G.centred_invariance(iso, g, zero, g.mean(0)) == pytest.approx(1, abs=0.01)


def test_retrieval_top1(iso):
    zero = torch.zeros(D, device="cuda")
    assert G.retrieval_top1(iso, iso + 0.1 * randn(N, D, seed=11), zero) == 1.0
    assert G.retrieval_top1(iso, randn(N, D, seed=12), zero) < 0.01


def test_class_centres_and_centre_accuracy(blobs):
    f, y = blobs
    mu = f.mean(0)
    centres = G.class_centres(f, y, mu)
    assert centres.shape == (5, f.shape[1])
    assert torch.allclose(centres.norm(dim=1), torch.ones(5, device="cuda"))
    assert G.centre_accuracy(f, y, centres, mu) == 1.0
    shifted = f + 100  # the whole cloud moved: lost around the clean mean, found again around its own
    assert G.centre_accuracy(shifted, y, centres, mu) < 0.5
    assert G.centre_accuracy(shifted, y, centres, shifted.mean(0)) == 1.0


# cka

def test_cka_with_itself_is_one(iso, aniso):
    assert G.cka(iso, iso) == pytest.approx(1, abs=1e-12)
    assert G.cka(aniso, aniso) == pytest.approx(1, abs=1e-12)


def test_cka_invariant_to_rotation_isotropic_scaling_and_shift(iso):
    g = iso + randn(N, D, seed=12)  # half signal, half noise
    v = G.cka(iso, g)
    assert 0.3 < v < 0.7
    assert G.cka(iso, 3.7 * g @ rotation(D) - 2) == pytest.approx(v, rel=1e-6)


def test_cka_not_invariant_to_anisotropic_scaling(iso):
    """Linear CKA is invariant to orthogonal maps and isotropic scaling, not to any invertible map."""
    stretch = torch.linspace(0.1, 10, D, device="cuda")
    assert G.cka(iso, iso * stretch) < 0.9


def test_cka_symmetric_and_accepts_different_widths(iso, aniso):
    narrow = aniso @ randn(D, 32, seed=9)
    v = G.cka(aniso, narrow)
    assert 0.1 < v < 1 and v == pytest.approx(G.cka(narrow, aniso), rel=1e-9)
    assert G.cka(aniso, aniso[:, :8]) > 0.9  # the first dims carry almost all the variance


def test_cka_independent_matches_theory(iso):
    """Two independent isotropic gaussians: CKA is about D / (N + D), not 0, at finite N."""
    assert G.cka(iso, randn(N, D, seed=10)) == pytest.approx(D / (N + D), rel=0.15)


# silhouette

def test_silhouette_matches_sklearn_cosine(blobs, iso):
    f, y = blobs
    noisy = f + 3 * randn(*f.shape, seed=11)  # overlapping clusters, negative values appear
    for x in (f, noisy):
        assert G.silhouette(x, y) == pytest.approx(sklearn_silhouette(x, y), abs=1e-6)
    y_iso = torch.arange(500, device="cuda") % 3
    assert G.silhouette(iso[:500], y_iso) == pytest.approx(sklearn_silhouette(iso[:500], y_iso), abs=1e-6)


def test_silhouette_singleton_and_missing_classes_like_sklearn(blobs):
    """sklearn gives 0 to a point alone in its class and ignores label values that do not occur."""
    f, y = blobs
    f, y = f[:200], y[:200].clone()
    y[0] = 7  # class 7 has one point, classes 5 and 6 are empty
    assert G.silhouette(f, y) == pytest.approx(sklearn_silhouette(f, y), abs=1e-6)


def test_silhouette_range(blobs):
    f, y = blobs
    shuffled = y[torch.randperm(len(y), device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))]
    assert G.silhouette(f, y) > 0.9
    assert abs(G.silhouette(f, shuffled)) < 0.05  # slightly negative: b is a min over the other classes


def test_silhouette_is_cosine_so_scale_free(blobs):
    f, y = blobs
    scale = torch.rand(len(f), 1, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0)) + 0.1
    assert G.silhouette(f * scale, y) == pytest.approx(G.silhouette(f, y), abs=1e-9)


# regressions on the pilot (exp_0_pilote/imagenette_resnet18_r128_e200_s0.json)

@pytest.mark.slow
def test_pilot_rankme(pilot_feats):
    """Pilot rankme_feat 234.482; re-extracted features give 234.481 (bf16 extraction is not bit-exact)."""
    assert G.rankme(pilot_feats["test"]) == pytest.approx(234.482, abs=0.1)
    assert G.rankme(pilot_feats["test"]) == pytest.approx(pilot_rankme(pilot_feats["test"]), rel=1e-6)


@pytest.mark.slow
def test_pilot_silhouette(pilot_feats):
    """0.2016 measured on the kit features (no pilot value); 0.002 covers the extraction noise."""
    f, y = pilot_feats["test"], pilot_feats["test_y"]
    assert G.silhouette(f, y) == pytest.approx(0.2016, abs=0.002)
    idx = torch.randperm(len(f), generator=torch.Generator().manual_seed(0))[:2000].cuda()
    assert G.silhouette(f[idx], y[idx]) == pytest.approx(sklearn_silhouette(f[idx], y[idx]), abs=1e-6)


@pytest.mark.slow
def test_pilot_features_far_from_isotropic_gaussian(pilot_feats):
    """512 dims but participation ratio ~19 and a SIGReg statistic ~100x the gaussian one."""
    f = pilot_feats["test"]
    gauss = randn(*f.shape)
    assert G.participation_ratio(f) < 50 < 400 < G.participation_ratio(gauss)
    assert G.sigreg_stat(f) > 50 * G.sigreg_stat(gauss)
    perm = torch.randperm(len(f), generator=torch.Generator().manual_seed(0)).cuda()  # test set is sorted by class
    assert 0.3 < G.invariance(f, f[perm]) < 0.45  # non-negative ReLU features: unrelated images at cos ~0.37
