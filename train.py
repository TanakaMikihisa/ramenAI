"""学習画像だけを渡して、推論用のバイト列を返す。"""
import numpy as np
from compact import decode, features, LABELS


def compress(a, weights):
    # 4特徴×2得点の係数を、256候補から1つ選んで置き換える。
    book = decode(np.arange(256)).reshape(256, 4, 2)
    gram = a.T @ a
    gram += np.eye(len(gram)) * max(.08 * gram.diagonal().mean(), 1e-8)
    inverse = np.linalg.inv(gram)
    upper = np.linalg.cholesky(inverse[::-1, ::-1])[::-1, ::-1]
    q = weights.copy()
    seeds = np.zeros(len(q) // 4, dtype="u1")
    penalties = []
    for i in range(len(seeds)):
        s = slice(4*i, 4*i+4)
        # 量子化の誤差を、まだ確定していない係数に配分する。
        transform = np.linalg.inv(upper[s, s]).T
        loss = ((transform @ (book - q[s]))**2).sum((1, 2))
        seeds[i] = loss.argmin()
        chosen = book[seeds[i]]
        q[4*i:] -= upper[s, 4*i:].T @ (transform @ (q[s] - chosen))
        q[s] = chosen
        penalties.append(.5 * ((gram[s, s] @ book) * book).sum((1, 2)))

    # 他のブロックを固定して選び直す。
    residual = gram @ (weights - q)
    for epoch in range(6):
        for i in np.random.default_rng(epoch).permutation(len(seeds)):
            s = slice(4*i, 4*i+4)
            target = residual[s] + gram[s, s] @ q[s]
            best = (book.reshape(256, -1) @ target.ravel() - penalties[i]).argmax()
            if best != seeds[i]:
                residual -= gram[:, s] @ (book[best] - q[s])
                seeds[i] = best
                q[s] = book[best]
    return seeds, q


def fit(samples):
    x = np.stack([features(image) for image, _ in samples])
    ids = [LABELS.index(label) for _, label in samples]
    counts = np.bincount(ids, minlength=3)
    if not counts.all():
        raise ValueError("3種類すべての学習画像が必要です")
    y = np.eye(3)[ids]
    target = y[:, :2] - y[:, 2:]
    a = x - x.mean(0)
    std = a.std(0) + .03
    z = a / std
    alpha = max(.5 * (z*z).sum() / len(x), 1e-8)
    gram = z.T @ z + alpha * np.eye(z.shape[1])
    w = np.linalg.solve(gram, z.T @ (target - target.mean(0))) / std[:, None]
    scale = max(2 * w.std(), 1e-10)
    seeds, q = compress(a, w / scale)
    prior = np.log(counts[:2] / counts[2])
    bias = (target.mean(0) - .15 * prior) / scale - x.mean(0) @ q
    return np.rint(bias * 6).clip(-128, 127).astype("i1").tobytes() + seeds.tobytes()


if __name__ == "__main__":
    from dataset import ROOT, load, samples, options
    rows = load(options())
    weights = fit(samples(rows))
    (ROOT / "model.bin").write_bytes(weights)
    print(f"学習完了 → challenge/model.bin ({len(weights)} bytes)")
