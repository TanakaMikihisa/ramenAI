"""学習画像だけを渡して、推論用のバイト列を返す。"""
import numpy as np
from model import features, LABELS


def fit(samples):
    x = np.stack([features(image) for image, _ in samples])
    y = np.eye(3)[[LABELS.index(label) for _, label in samples]]
    target = y[:, :2] - y[:, 2:]
    a = x - x.mean(0)
    alpha = .3
    w = a.T @ np.linalg.solve(a @ a.T + alpha * np.eye(len(x)), target - target.mean(0))

    # 2ビットに丸めた後、残差を見ながら係数を1個ずつ調整する。
    scale = max(w.std() * .99, 1e-10)
    z = w / scale
    q = np.round(z).clip(-2, 1)
    gram = a.T @ a + alpha * np.eye(x.shape[1])
    residual = gram @ (z - q)
    for epoch in range(10):
        for k in range(2):
            for i in np.random.default_rng(epoch).permutation(len(w)):
                delta = round(residual[i, k] / gram[i, i])
                if delta:
                    step = max(-2, min(1, q[i, k] + delta)) - q[i, k]
                    q[i, k] += step
                    residual[:, k] -= gram[i] * step
    bias = target.mean(0) / scale - x.mean(0) @ q
    digits = (q + 2).astype("u1").reshape(-1, 4)
    packed = digits @ np.array([64, 16, 4, 1], "u1")
    return bias.astype("<f4").tobytes() + packed.tobytes()


if __name__ == "__main__":
    from dataset import ROOT, load, samples, options
    rows = load(options())
    weights = fit(samples(rows))
    (ROOT / "model.bin").write_bytes(weights)
    print(f"学習完了 → challenge/model.bin ({len(weights)} bytes)")
