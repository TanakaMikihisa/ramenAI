"""2ビットの分類器。学習時にも同じ特徴抽出を使う。"""
import numpy as np
from PIL import Image, ImageOps

LABELS = ("jiro", "iekei", "tonkotsu")


def features(photo):
    image = ImageOps.exif_transpose(photo).convert("RGB")
    rgb = np.asarray(ImageOps.fit(image, (192, 192), Image.Resampling.LANCZOS), "f") / 255
    white = np.quantile(rgb, .97, axis=(0, 1)).astype("f").clip(.3)
    maps = []
    for a in (rgb, (rgb / white).clip(0, 1)):
        g = a.mean(2)
        maps.extend([(g - .5) * 3, (a[:, :, 0] - g) * 8,
                     (a[:, :, 2] - g) * 8, (a[:, :, 1] - g) * 14])

    gray = rgb.mean(2)
    maps.append(np.hypot(*np.gradient(gray)) * 10)
    for r in (1, 3):
        curves = []
        for step in ((0, r), (r, r), (r, 0), (r, -r)):
            left = np.roll(gray, step, (0, 1))
            right = np.roll(gray, tuple(-i for i in step), (0, 1))
            curves.append((left - gray) + (right - gray))
        c = np.stack(curves)
        maps.extend([abs(c).mean(0) * 6, c.std(0) * 7])

    cells = np.stack(maps, -1).reshape(32, 6, 32, 6, -1)
    v = np.concatenate([cells.mean((1, 3)), cells.std((1, 3))], 2).reshape(1024, -1)
    v[:, 8:13] -= .6
    v[:, 13:] -= .3
    rng = np.random.default_rng(44)
    w = rng.standard_normal((v.shape[1], 512)).astype("f") * .45
    b = rng.uniform(-2, .25, 512).astype("f")
    f = np.maximum(0, v @ w[:, :240] + b[:240])
    radius = np.hypot(*(np.indices((32, 32)) - 15.5)).ravel() / 16
    regions = (radius < .72, (.72 <= radius) & (radius < 1.1))
    return np.concatenate([np.sqrt(f[m].mean(0)) for m in regions]).astype(float)


def predict(photo, weights):
    bias = np.frombuffer(weights, "<f4", 2)
    packed = np.frombuffer(weights, "u1", offset=8)
    w = ((packed[:, None] >> [6, 4, 2, 0]) % 4 - 2).reshape(-1, 2)
    scores = np.r_[features(photo) @ w + bias, 0]
    return LABELS[scores.argmax()]


if __name__ == "__main__":
    import sys
    from pathlib import Path
    path = Path(__file__).with_name("model.bin")
    if not path.exists():
        sys.exit("先に python challenge/train.py を実行してください")
    with Image.open(sys.argv[1]) as photo:
        print(predict(photo, path.read_bytes()))
