"""CPU tests (CI): data layout helpers, segmentation model shapes and metrics, Label Studio RLE round trip, API guard."""

import numpy as np

from inspect_ml import seg


def test_unet_shapes_and_loss():
    m = seg.unet(64, base=4)
    x = np.random.rand(2, 64, 64, 3).astype(np.float32) * 255
    y = m(x)
    assert tuple(y.shape) == (2, 64, 64, 1)
    loss = seg.dice_bce(np.zeros((2, 64, 64, 1), np.float32), y)
    assert tuple(loss.shape) == (2,)


def test_pretrained_unet_builds_without_downloading():
    m = seg.pretrained_unet(64, weights=None)
    y = m(np.random.rand(1, 64, 64, 3).astype(np.float32) * 255)
    assert tuple(y.shape) == (1, 64, 64, 1)


def test_iou():
    a = np.zeros((8, 8)); a[2:6, 2:6] = 1
    b = np.zeros((8, 8)); b[4:8, 4:8] = 1
    assert seg.iou(a, a) == 1.0
    assert abs(seg.iou(a, b) - 4 / 28) < 1e-9
    assert seg.iou(np.zeros((4, 4)), np.zeros((4, 4))) == 1.0


def test_augment_keeps_image_and_mask_aligned():
    rng = np.random.default_rng(0)
    x = np.zeros((1, 16, 16, 3), np.float32); x[0, :4, :4] = 200
    y = np.zeros((1, 16, 16), np.float32); y[0, :4, :4] = 1
    xa, ya = seg.augment(x, y, rng, 20)
    for a, b in zip(xa, ya, strict=True):
        assert ((a[..., 0] > 100) == (b[..., 0] > 0.5)).all()


def test_mc_dropout_uncertainty_is_per_image():
    m = seg.unet(32, base=4)
    mean, unc = seg.predict_with_uncertainty(m, np.random.rand(3, 32, 32, 3).astype(np.float32) * 255, passes=3)
    assert mean.shape == (3, 32, 32) and unc.shape == (3,) and (unc >= 0).all()
