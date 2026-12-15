"""Defect segmentation with Keras 3 (backend-agnostic: TensorFlow or PyTorch). A small U-Net trained on few masks."""

import keras
import numpy as np
from keras import layers, ops


def pretrained_unet(size: int = 256, dropout: float = 0.3, weights: str | None = "imagenet") -> keras.Model:
    """U-Net decoder on an ImageNet MobileNetV2 encoder: with a handful of masks, a pretrained encoder is what makes it learn."""
    inp = keras.Input((size, size, 3))
    x = layers.Rescaling(1 / 127.5, offset=-1)(inp)                       # MobileNetV2 expects [-1, 1]
    enc = keras.applications.MobileNetV2(input_shape=(size, size, 3), include_top=False, weights=weights)
    names = ["block_1_expand_relu", "block_3_expand_relu", "block_6_expand_relu", "block_13_expand_relu", "block_16_project"]
    feats = keras.Model(enc.input, [enc.get_layer(n).output for n in names])
    feats.trainable = True
    s1, s2, s3, s4, bottom = feats(x)                                         # 1/2, 1/4, 1/8, 1/16, 1/32
    y = layers.Dropout(dropout)(bottom)
    for skip, f in ((s4, 128), (s3, 64), (s2, 48), (s1, 32)):
        y = layers.Conv2DTranspose(f, 3, strides=2, padding="same")(y)
        y = layers.Concatenate()([y, skip])
        y = layers.Conv2D(f, 3, padding="same", activation="relu")(y)
    y = layers.Conv2DTranspose(16, 3, strides=2, padding="same")(y)
    out = layers.Conv2D(1, 1, activation="sigmoid")(y)
    return keras.Model(inp, out, name="defect_unet_mnv2")


def unet(size: int = 256, base: int = 16, dropout: float = 0.2) -> keras.Model:
    inp = keras.Input((size, size, 3))
    x = layers.Rescaling(1 / 255.0)(inp)
    skips = []
    for f in (base, base * 2, base * 4, base * 8):
        x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
        x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
        skips.append(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(base * 16, 3, padding="same", activation="relu")(x)
    x = layers.Dropout(dropout)(x)                         # also used for MC-dropout uncertainty
    for f, s in zip((base * 8, base * 4, base * 2, base), reversed(skips), strict=True):
        x = layers.Conv2DTranspose(f, 2, strides=2, padding="same")(x)
        x = layers.Concatenate()([x, s])
        x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
        x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
    out = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return keras.Model(inp, out, name="defect_unet")


def dice_bce(y_true, y_pred):
    y_true = ops.cast(y_true, y_pred.dtype)
    inter = ops.sum(y_true * y_pred, axis=(1, 2, 3))
    dice = 1 - (2 * inter + 1) / (ops.sum(y_true, axis=(1, 2, 3)) + ops.sum(y_pred, axis=(1, 2, 3)) + 1)
    return ops.mean(keras.losses.binary_crossentropy(y_true, y_pred), axis=(1, 2)) + dice


def augment(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Flips, 90-degree rotations and brightness jitter: enough variety for a handful of labelled defects."""
    xs, ys = [], []
    for _ in range(n):
        i = rng.integers(len(x))
        a, b = x[i], y[i]
        k = int(rng.integers(4))
        a, b = np.rot90(a, k), np.rot90(b, k)
        if rng.random() < 0.5:
            a, b = a[:, ::-1], b[:, ::-1]
        a = np.clip(a.astype(np.float32) * rng.uniform(0.85, 1.15), 0, 255)
        xs.append(a)
        ys.append(b)
    return np.stack(xs).astype(np.float32), np.stack(ys)[..., None].astype(np.float32)


def train(x: np.ndarray, y: np.ndarray, epochs: int = 40, seed: int = 0, size: int = 256, pretrained: bool = True) -> keras.Model:
    keras.utils.set_random_seed(seed)
    m = pretrained_unet(size) if pretrained else unet(size)
    m.compile(optimizer=keras.optimizers.Adam(3e-4 if pretrained else 1e-3), loss=dice_bce)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        xa, ya = augment(x, y, rng, n=max(64, 8 * len(x)))
        m.fit(xa, ya, batch_size=8, epochs=1, verbose=0)
    return m


def predict_with_uncertainty(m: keras.Model, x: np.ndarray, passes: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """MC dropout: mean mask and per-image uncertainty (mean predictive variance over pixels the model calls defect-ish)."""
    preds = np.stack([ops.convert_to_numpy(m(x.astype(np.float32), training=True))[..., 0] for _ in range(passes)])
    mean = preds.mean(0)
    var = preds.var(0)
    area = (mean > 0.2).astype(np.float32)
    unc = (var * np.maximum(area, 0.05)).sum(axis=(1, 2)) / np.maximum(area.sum(axis=(1, 2)), 1)
    return mean, unc


def iou(pred: np.ndarray, true: np.ndarray, thr: float = 0.5) -> float:
    p, t = pred > thr, true > 0.5
    union = np.logical_or(p, t).sum()
    return float(np.logical_and(p, t).sum() / union) if union else 1.0
