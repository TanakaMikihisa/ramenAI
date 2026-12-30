"""固定の店舗別5分割で、未学習の写真だけを採点する。"""
import numpy as np
import model
from dataset import ROOT, load, options, photo, samples
from train import fit


def evaluate(rows):
    labels = model.LABELS
    cm = np.zeros((3, 3), dtype=int)
    sizes = []
    for fold in range(1, 6):
        train = [r for r in rows if r["fold"] != fold]
        test = [r for r in rows if r["fold"] == fold]
        weights = fit(samples(train))
        sizes.append(len(weights))
        before = cm.trace()
        for row in test:
            predicted = model.predict(photo(row), weights)
            cm[labels.index(row["label"]), labels.index(predicted)] += 1
        print(f"fold {fold}  {(cm.trace()-before)/len(test):.1%}")
    print("行は正解、列は予測（%）", *labels)
    print(np.round(100 * cm / cm.sum(axis=1, keepdims=True), 1))
    print(f"正解率 {cm.trace()/cm.sum():.1%}")
    size = (ROOT / "model.py").stat().st_size
    print(f"推論コード {size} + 最大の重み {max(sizes)} = {size + max(sizes)} bytes")


if __name__ == "__main__":
    evaluate(load(options()))
