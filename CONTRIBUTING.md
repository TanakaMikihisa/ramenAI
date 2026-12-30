# ramenAI に参加する 🍜

自分で撮ったラーメンの写真が1枚あれば、コードを書かずに参加できます。分類器の改良や、動かなかった手順の報告も歓迎です。

| やってみたいこと | 最初の一歩 |
|---|---|
| 写真で応援する | [写真を投稿する](#写真を投稿する) |
| もっと当てたい、もっと小さくしたい | [記録に挑戦する](#記録に挑戦する) |
| 質問・不具合・アイデアを共有する | [Issueを開く](https://github.com/TanakaMikihisa/ramenAI/issues/new) |

## 写真を投稿する

### 1. とっておきの1杯を選ぶ

自分で撮影した、丼の中身がよく見える写真を選んでください。お店やメニューの情報から種類が分かると助かります。

| ラベル | 種類 |
|---|---|
| `jiro` | 二郎系 |
| `iekei` | 家系 |
| `tonkotsu` | 豚骨 |

家系の豚骨醤油は `iekei` です。迷ったら写真を上げる前に、お店とメニュー名をIssueで教えてください。同じ一杯を何枚も撮った場合は、いちばん分かりやすい1枚をお願いします。

### 2. 公開用のコピーを作る

顔・伝票・決済画面などが写り込んでいないか確認し、位置情報などの撮影データを削除してください。JPEG形式で、長辺800ピクセル以内、1枚300 KB以下が目安です。元画像は手元に残してください。

下の例はPillowで向きを補正し、撮影データを引き継がずに保存します。入力ファイル名と出力先の `your-id` を自分のものに置き換えてください。

```sh
python -m pip install Pillow
python - <<'PY'
from pathlib import Path
from PIL import Image, ImageOps

out = Path("contributions/photos/your-id/001.jpg")
out.parent.mkdir(parents=True, exist_ok=True)
with Image.open("IMG_001.JPG") as original:
    photo = ImageOps.exif_transpose(original).convert("RGB")
    photo.thumbnail((800, 800), Image.Resampling.LANCZOS)
    photo.info.clear()
    with out.open("xb") as f:
        photo.save(f, "JPEG", quality=85, optimize=True)
print(out, photo.size, out.stat().st_size, "bytes")
PY
```

### 3. 撮影者とお店を添えて投稿する

[このリポジトリをFork](https://github.com/TanakaMikihisa/ramenAI/fork)して、次の2ファイルを追加します。GitHubの画面からアップロードしてもOKです。写真が増えたら `002.jpg` と `002.json` のように番号を増やします。

```text
contributions/photos/your-id/
├── 001.jpg
└── 001.json
```

`001.json` の記入例です。撮影者名はGitHubのユーザー名で十分です。同じお店の写真を学習側と採点側に分けないため、分かる範囲で支店名まで書いてください。

```json
{
  "author": "your-id",
  "shop": "ラーメン〇〇 横浜店",
  "menu": "ラーメン 並",
  "label": "iekei"
}
```

写真はGitHubで公開されます。**自分が撮影し、このプロジェクトでの公開・学習・評価・改良に同意できる写真だけ**を投稿してください。第三者のSNS・ブログ・口コミサイトの写真は受け付けません。

[同梱写真の利用条件](LICENSE-PHOTOS.md) は投稿写真には適用されません。投稿写真をプロジェクト外で再利用する場合は、撮影者の許諾を確認してください。

投稿写真は次回のデータ更新候補です。採用時に重複や店舗グループを確認します。過去の記録と比較できるよう、現在の採点用写真や分割は変更しないでください。

## 記録に挑戦する

### 1. 手元で基準を測る

[Fork](https://github.com/TanakaMikihisa/ramenAI/fork)したリポジトリをクローンします。`your-id` は自分のGitHubユーザー名です。

```sh
git clone https://github.com/your-id/ramenAI.git
cd ramenAI
python -m pip install -r requirements.txt
python evaluate.py
```

[チャレンジガイド](challenge/README.md) に沿って、同梱写真で採点します。

### 2. ひとつ変えて、もう一度測る

- **精度を上げる**　[compact.py](compact.py) で、丼の中央と外側を分ける範囲を変えると、どの種類の間違いが減るでしょうか。
- **サイズを縮める**　[train.py](train.py) で重みの詰め方を変えたら、[compact.py](compact.py) の読み出しも合わせてください。

変更後に同じ採点コマンドを実行します。正解率と合計バイト数を両方報告してください。片方を改善した結果、もう片方がどう変わったかも貴重な情報です。

### 比較のルール

- 写真、ラベル、店舗グループ、5分割、採点処理を固定します。水増しは各回の学習画像だけに行い、回をまたいで学習結果を持ち越しません。
- 追加の写真、外部の学習済みモデル、評価画像の正解は学習に使いません。推論に使えるのは写真の画素とその回の重みだけです。ファイル名やハッシュから答えを引く方法は対象外です。
- 推論処理は `compact.py` にまとめ、学習した値は `fit` が返すバイト列に含めます。**推論コードの実バイト数 ＋ 5回で最大の重みのバイト数**で比べます。学習専用コードと汎用ライブラリは除きます。
- 採点方法やデータの誤りに気付いたら、記録への挑戦とは別のIssueやPRで相談してください。

## Pull Requestを送る

コードを変更したら `python -m unittest discover -s tests -v` を実行してください。モデル形式を変更する場合は、対応するテストも更新してください。投稿するPythonコードには [MIT License](LICENSE) が適用されます。写真の利用条件は上記の投稿手順を確認してください。

自分のForkから [TanakaMikihisa/ramenAI の main](https://github.com/TanakaMikihisa/ramenAI/compare) に向けて、変更ごとにPull Request（PR）を作ります。[テンプレート](.github/PULL_REQUEST_TEMPLATE.md)の該当する欄だけ記入してください。

| 投稿例 | 添えるもの |
|---|---|
| 写真追加「横浜の家系を1枚」 | 公開用JPEG、同名のJSON、撮影・公開の確認 |
| 精度改善「中央の範囲を調整」 | 変更前後の正解率とバイト数、採点出力、実行環境 |
| 手順修正「Windowsでの実行例を追加」 | 困った点と確認した手順 |

送信前に差分を見直し、生成した重み、手元のデータセット、個人情報を含むログが入っていないことを確認してください。

写真から参加できる仕組みは [Ramen API の Contribution](https://github.com/yusukebe/ramen-api#contribution) を参考にしています。
