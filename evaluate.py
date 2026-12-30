"""店舗グループ別5分割で、学習に含めなかった写真を採点する。"""
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import ImageOps
import compact
from dataset import load, options, photo, samples
from train import fit


def score(rows, weights, angles=(0,)):
    labels = compact.LABELS
    matrices = np.zeros((len(angles), 3, 3), dtype=int)
    times = []
    for row in rows:
        image = photo(row)
        for i, angle in enumerate(angles):
            view = ImageOps.exif_transpose(image).rotate(angle, expand=True) if angle else image
            start = perf_counter()
            predicted = compact.predict(view, weights)
            times.append(perf_counter() - start)
            matrices[i, labels.index(row["label"]), labels.index(predicted)] += 1
    return matrices, times


def report(matrices, sizes, angles, times=None):
    print("正解クラスごとの予測割合（%）", *compact.LABELS)
    cm = matrices[0]
    print(np.round(100 * cm / cm.sum(axis=1, keepdims=True), 1))
    for angle, cm in zip(angles, matrices):
        print(f"{angle}° 正解率 {cm.trace()/cm.sum():.1%}")
    size = Path(compact.__file__).stat().st_size
    print(f"推論コード {size} + 最大の重み {max(sizes)} = {size + max(sizes)} bytes")
    if times:
        print(f"推論時間の中央値 {1000*np.median(times):.2f} ms/枚（全角度）")


def evaluate(rows, angles=(0,)):
    total = np.zeros((len(angles), 3, 3), dtype=int)
    sizes, times = [], []
    for fold in range(1, 6):
        train = [r for r in rows if r["fold"] != fold]
        test = [r for r in rows if r["fold"] == fold]
        weights = fit(samples(train))
        sizes.append(len(weights))
        matrices, elapsed = score(test, weights, angles)
        total += matrices
        times.extend(elapsed)
        print(f"fold {fold}  {matrices[0].trace()/len(test):.1%}")
    report(total, sizes, angles, times if len(angles) > 1 else None)


if __name__ == "__main__":
    evaluate(load(options()))
