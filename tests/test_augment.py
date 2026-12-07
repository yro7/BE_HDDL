"""augment: the GPU LeJEPA augmentations and the eval preprocessing."""

import pytest
import torch

from ssl_kit import augment

# ImageNet statistics, typed out so a change in augment.py shows up here. Without CUDA they go to the CPU, so
# that importing this file works and conftest can skip its tests
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def unnormalize(x):
    return x * STD + MEAN


@pytest.fixture
def imgs():
    g = torch.Generator(device="cuda").manual_seed(0)
    return torch.randint(0, 256, (8, 3, 160, 160), device="cuda", dtype=torch.uint8, generator=g)


def _same_or_mirror(out, ref):
    """Per image: 0 if out == ref, 1 if out == mirrored ref, else fail.

    The tolerance covers affine_grid rounding (~1e-4 after normalization at 160 px); on noise images
    a wrong pixel is off by O(1).
    """
    kinds = []
    for o, r in zip(out, ref):
        if torch.allclose(o, r, atol=1e-3, rtol=0):
            kinds.append(0)
        else:
            torch.testing.assert_close(o, r.flip(-1), atol=1e-3, rtol=0)
            kinds.append(1)
    return kinds


# ---------- full pipeline ----------

def test_call_shape_dtype_values(imgs):
    out = augment.GPUAugment(128)(imgs)
    assert out.shape == (8, 3, 128, 128) and out.dtype == torch.float32 and out.is_cuda
    assert torch.isfinite(out).all()
    x = unnormalize(out)  # every step keeps pixels in [0, 1]
    assert x.min() >= -1e-5 and x.max() <= 1 + 1e-5


def test_call_does_not_touch_input(imgs):
    before = imgs.clone()
    augment.GPUAugment(128)(imgs)
    assert torch.equal(imgs, before)


def test_views_shape_and_all_different(imgs):
    v = augment.GPUAugment(128).views(imgs, 4)
    assert v.shape == (8, 4, 3, 128, 128)
    for i in range(4):
        for j in range(i + 1, 4):
            assert not torch.allclose(v[:, i], v[:, j])


def test_views_are_successive_calls(imgs):
    aug = augment.GPUAugment(128)
    torch.manual_seed(0)
    v = aug.views(imgs, 3)
    torch.manual_seed(0)
    for k in range(3):
        torch.testing.assert_close(v[:, k], aug(imgs))


def test_follows_torch_manual_seed(imgs):
    aug = augment.GPUAugment(128)
    torch.manual_seed(0)
    a = aug.views(imgs, 2)
    torch.manual_seed(0)
    b = aug.views(imgs, 2)
    torch.manual_seed(1)
    c = aug.views(imgs, 2)
    torch.testing.assert_close(a, b)
    assert not torch.allclose(a, c)


def test_everything_off_is_normalize_or_mirror(imgs):
    aug = augment.GPUAugment(160, scale=(1, 1), ratio=(1, 1), p_jitter=0, p_gray=0, p_blur=0, p_solarize=0)
    torch.manual_seed(0)
    out = aug(imgs)
    ref = (imgs.float() / 255 - MEAN) / STD
    _same_or_mirror(out, ref)


def test_gray_always(imgs):
    x = unnormalize(augment.GPUAugment(128, p_gray=1, p_solarize=0)(imgs))
    torch.testing.assert_close(x[:, 0], x[:, 1], atol=1e-5, rtol=0)
    torch.testing.assert_close(x[:, 0], x[:, 2], atol=1e-5, rtol=0)


def test_solarize_always(imgs):
    x = unnormalize(augment.GPUAugment(128, p_solarize=1)(imgs))
    assert x.max() <= 0.5 + 1e-5  # every pixel >= 0.5 was flipped


# ---------- to_eval ----------

def test_to_eval_constant_gray():
    x = torch.full((2, 3, 160, 160), 128, dtype=torch.uint8, device="cuda")
    out = augment.to_eval(x, 128)
    assert out.shape == (2, 3, 128, 128) and out.dtype == torch.float32
    expected = [(128 / 255 - m) / s for m, s in zip((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
    for c in range(3):
        torch.testing.assert_close(out[:, c], torch.full_like(out[:, c], expected[c]), atol=1e-5, rtol=0)
    assert expected == pytest.approx([0.07406, 0.20519, 0.42649], abs=1e-4)


def test_to_eval_same_size_only_normalizes(imgs):
    torch.testing.assert_close(augment.to_eval(imgs, 160), (imgs.float() / 255 - MEAN) / STD)


def test_to_eval_resize_is_antialiased():
    """Vertical stripes 1,0,0,0 at 160 px down to 40 px: the mean brightness (0.25) survives."""
    x = torch.zeros(1, 3, 160, 160, dtype=torch.uint8, device="cuda")
    x[..., ::4] = 255
    out = unnormalize(augment.to_eval(x, 40))
    assert out.shape == (1, 3, 40, 40)
    torch.testing.assert_close(out[..., 2:-2], torch.full_like(out[..., 2:-2], 0.25), atol=0.02, rtol=0)


def test_normalize_matches_imagenet_stats():
    x = torch.rand(2, 3, 4, 4, device="cuda")
    torch.testing.assert_close(augment.normalize(x), (x - MEAN) / STD)


# ---------- single steps ----------

def test_crop_flip_shape(imgs):
    aug = augment.GPUAugment(128)
    out = aug.crop_flip(imgs.float() / 255)
    assert out.shape == (8, 3, 128, 128)


def test_crop_flip_full_crop_is_identity_or_mirror():
    aug = augment.GPUAugment(64, scale=(1, 1), ratio=(1, 1))
    x = torch.rand(32, 3, 64, 64, device="cuda")
    kinds = _same_or_mirror(aug.crop_flip(x), x)
    assert 0 in kinds and 1 in kinds  # both happen in a batch of 32 (fails with prob 2^-31)


def test_crop_scale_sets_the_crop_size():
    """Area 0.25 with a square ratio: the crop spans half of the image width, wherever it lands."""
    aug = augment.GPUAugment(32, scale=(0.25, 0.25), ratio=(1, 1))
    # horizontal ramp over 128 px: the range of values in an output row measures the crop width
    x = torch.linspace(0, 1, 128, device="cuda").view(1, 1, 1, 128).expand(16, 3, 128, 128).contiguous()
    row = aug.crop_flip(x)[:, 0, 0]
    width = row.amax(1) - row.amin(1)
    # 32 output pixel centers spread over 31/32 of half the input, i.e. 62 input pixels of the ramp
    torch.testing.assert_close(width, torch.full_like(width, 62 / 127), atol=1e-4, rtol=0)


def test_color_shape_and_range(imgs):
    x = imgs.float() / 255
    out = augment.GPUAugment(160).color(x)
    assert out.shape == x.shape
    assert out.min() >= 0 and out.max() <= 1


def test_color_off_is_identity(imgs):
    x = imgs.float() / 255
    assert torch.equal(augment.GPUAugment(160, p_jitter=0).color(x), x)
    # zero-strength jitter applied to every image: identity up to float error
    torch.testing.assert_close(augment.GPUAugment(160, jitter=(0, 0, 0, 0), p_jitter=1).color(x), x,
                               atol=1e-5, rtol=0)


def test_blur_shape(imgs):
    x = imgs.float() / 255
    assert augment.GPUAugment(160).blur(x).shape == x.shape


def test_blur_kernel_scales_with_resolution():
    a = augment.GPUAugment(128)
    assert a.blur_k == 7 and a.blur_sigma == pytest.approx((0.1, 2.0))
    assert augment.GPUAugment(32).blur_k == 3
    assert augment.GPUAugment(256).blur_k == 13


def test_blur_keeps_constant_and_mass():
    aug = augment.GPUAugment(32, p_blur=1)
    aug.blur_sigma = (1.0, 2.0)  # wide enough to spread an impulse over a 3-tap kernel
    flat = torch.full((4, 3, 32, 32), 0.3, device="cuda")
    torch.testing.assert_close(aug.blur(flat), flat)

    imp = torch.zeros(4, 3, 32, 32, device="cuda")
    imp[..., 16, 16] = 1
    out = aug.blur(imp)
    torch.testing.assert_close(out.sum((2, 3)), torch.ones(4, 3, device="cuda"))
    assert (out[..., 16, 16] < 0.5).all()
    assert torch.equal(out[..., 16, 16], out.amax((2, 3)))


def test_blur_off_is_identity(imgs):
    x = imgs.float() / 255
    assert torch.equal(augment.GPUAugment(160, p_blur=0).blur(x), x)
