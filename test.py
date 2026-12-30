"""手元の別の写真で評価する。保存済みの重みを読まず、上書きもしない。"""
from hashlib import sha256

from dataset import load, options, samples
from evaluate import report, score
from compact import LABELS
from train import fit


def holdout(directory, training):
    seen = {row["sha256"] for row in training}
    rows = []
    for label in LABELS:
        folder = directory / label
        before = len(rows)
        for path in sorted(folder.glob("*")):
            if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            digest = sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                raise ValueError(f"学習用または他のテスト写真と重複しています {path.name}")
            seen.add(digest)
            rows.append({"label": label, "path": path})
        if len(rows) == before:
            raise ValueError(f"{folder} にテスト写真が必要です")
    return rows


if __name__ == "__main__":
    args = options(test=True)
    training = load(args.full)
    testing = holdout(args.directory, training)
    weights = fit(samples(training))
    matrices, _ = score(testing, weights)
    report(matrices, [len(weights)], (0,))
