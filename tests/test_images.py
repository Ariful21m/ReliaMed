import numpy as np
import pytest

from reliamed import (CORRUPTIONS, corrupt, dice, hd95, iou, map_stability, rank_correlation,
                      relative_degradation, segmentation_metrics, ssim, stability_under_corruption, topk_overlap)
from reliamed.datasets import phantom, phantom_lesion_mask


@pytest.fixture(scope="module")
def img():
    return phantom(128)


@pytest.mark.parametrize("name", list(CORRUPTIONS))
def test_corruption_shape_range_and_determinism(img, name):
    out = corrupt(img, name, 3, seed=7)
    assert out.shape == img.shape
    assert out.min() >= 0 and out.max() <= 1
    np.testing.assert_array_equal(out, corrupt(img, name, 3, seed=7))


@pytest.mark.parametrize("name", list(CORRUPTIONS))
def test_severity_increases_damage(img, name):
    err = [np.mean((corrupt(img, name, s, seed=1) - img) ** 2) for s in (1, 5)]
    assert err[1] > err[0]


def test_rgb_images_supported(img):
    rgb = np.stack([img] * 3, axis=-1)
    for name in CORRUPTIONS:
        assert corrupt(rgb, name, 2).shape == rgb.shape


def test_corruption_input_validation(img):
    with pytest.raises(ValueError):
        corrupt(img * 255, "gaussian_noise")
    with pytest.raises(ValueError):
        corrupt(img, "gaussian_noise", severity=6)
    with pytest.raises(KeyError):
        corrupt(img, "not_a_corruption")


def square(size, top, left, side):
    m = np.zeros((size, size), bool)
    m[top:top + side, left:left + side] = True
    return m


def test_dice_iou_known_values():
    a = square(20, 0, 0, 10)          # 100 px
    b = square(20, 0, 5, 10)          # overlaps 50 px
    assert dice(a, b) == pytest.approx(2 * 50 / 200)
    assert iou(a, b) == pytest.approx(50 / 150)
    assert dice(a, a) == 1.0
    assert dice(np.zeros((5, 5)), np.zeros((5, 5))) == 1.0


def test_hd95_shift_and_spacing():
    a = square(40, 10, 10, 10)
    b = square(40, 10, 13, 10)        # shifted 3 px
    assert hd95(a, b) == pytest.approx(3.0, abs=0.01)
    assert hd95(a, b, spacing=(1.0, 0.5)) == pytest.approx(1.5, abs=0.01)
    assert hd95(a, a) == 0.0
    assert hd95(a, np.zeros_like(a)) == float("inf")


def test_multilabel_metrics():
    target = np.zeros((30, 30), int)
    target[5:15, 5:15] = 1
    target[18:25, 18:25] = 2
    m = segmentation_metrics(target, target)
    assert set(m) == {1, 2}
    assert all(v["dice"] == 1.0 for v in m.values())


def test_relative_degradation():
    assert relative_degradation(0.9, 0.72) == pytest.approx(0.2)
    assert relative_degradation(2.0, 3.0, higher_is_better=False) == pytest.approx(0.5)


def test_map_stability_identity_and_noise(img):
    s = img.copy()
    assert rank_correlation(s, s) == pytest.approx(1.0)
    assert topk_overlap(s + 1e-9 * np.arange(s.size).reshape(s.shape), s + 1e-9 * np.arange(s.size).reshape(s.shape)) == 1.0
    assert ssim(s, s) == pytest.approx(1.0)
    noisy = np.clip(s + np.random.default_rng(0).normal(0, 0.3, s.shape), 0, 1)
    m = map_stability(s, noisy)
    assert m["ssim"] < 0.9 and m["spearman"] < 1


def test_stability_under_corruption_pipeline(img):
    def explain(x):  # toy "saliency": gradient magnitude
        gy, gx = np.gradient(x)
        return np.hypot(gx, gy)
    rows = stability_under_corruption(explain, img, corruptions=["gaussian_noise"], severities=[1, 5])
    assert len(rows) == 2
    assert rows[0]["ssim"] > rows[1]["ssim"]  # more noise -> less stable explanation


def test_phantom_lesion_inside_head():
    m = phantom_lesion_mask(256)
    assert m.sum() > 100
    assert phantom(256)[m].mean() > 0.05
