"""写真を固定した店舗グループ単位で読み込む。"""
import argparse
import hashlib
import json
from pathlib import Path
from PIL import Image
from compact import LABELS

ROOT = Path(__file__).resolve().parent / "challenge"


def options(*, test=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", type=Path, metavar="DIR",
                        help="ローカル台帳とDIR内の写真を照合する")
    if test:
        parser.add_argument('directory', type=Path, help='jiro, iekei, tonkotsu を含むテスト用フォルダ')
        return parser.parse_args()
    return parser.parse_args().full


def load(full=None):
    data = ROOT / "data"
    rows = json.loads((data / "photos.json").read_text(encoding="utf-8"))
    for r in rows:
        r["path"] = data / "photos" / r["file"]
    if {r["path"] for r in rows} != set((data / "photos").glob("*.jpg")):
        raise ValueError("同梱写真と台帳が一致しません")
    if full is not None:
        manifest = ROOT / "local" / "sources.json"
        if not manifest.is_file():
            raise SystemExit("--full には challenge/local/sources.json が必要です")
        sources = json.loads(manifest.read_text(encoding="utf-8"))
        wanted = {s["sha256"] for s in sources}
        found = {}
        for path in full.rglob("*"):
            if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and path.is_file():
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest in wanted:
                    found[digest] = path
        if not wanted or found.keys() != wanted:
            raise SystemExit("ローカル台帳と一致する写真が不足しています")
        rows.extend(dict(s, path=found[s["sha256"]]) for s in sources)
        for r in rows:
            r["fold"] = r["normal_fold"]

    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("写真が重複しています")
    groups = {}
    for r in rows:
        if hashlib.sha256(r["path"].read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"写真が変更されています {r['path'].name}")
        if r["fold"] not in range(1, 6) or groups.setdefault(r["group"], r["fold"]) != r["fold"]:
            raise ValueError("店舗グループの分割が不正です")
    for fold in range(1, 6):
        if {r["label"] for r in rows if r["fold"] == fold} != set(LABELS):
            raise ValueError("各分割に3種類の写真が必要です")
    return rows


def photo(row):
    with Image.open(row["path"]) as im:
        return im.copy()


def samples(rows):
    return [(photo(r), r["label"]) for r in rows]
