"""同じ店をまとめたまま分割を変え、正解率のばらつきを確認する。"""
import numpy as np
from dataset import load, samples
from compact import LABELS, predict
from train import fit


def splits(rows, repeats=20):
    groups = {}
    for r in rows:
        if groups.setdefault(r["group"], r["label"]) != r["label"]:
            raise ValueError("この再分割は店舗ごとに正解が1種類の場合に対応しています")
    rng = np.random.default_rng(2026)
    for _ in range(repeats):
        folds = {}
        for label in LABELS:
            ids = sorted(k for k, v in groups.items() if v == label)
            for i, group in enumerate(rng.permutation(ids)):
                folds[group] = i % 5
        yield [folds[r["group"]] for r in rows]


if __name__ == "__main__":
    rows = load()
    photos = samples(rows)
    scores = []
    for folds in splits(rows):
        hits = 0
        for i in range(5):
            weights = fit([p for p, f in zip(photos, folds) if f != i])
            hits += sum(predict(im, weights) == label
                        for (im, label), f in zip(photos, folds) if f == i)
        scores.append(hits / len(rows))
    print(f"平均 {np.mean(scores):.2%}（{min(scores):.1%}〜{max(scores):.1%}）")
