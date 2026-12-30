# ramenAI 🍜

二郎系・家系・豚骨を分類する初期の軽量版です。重みは248バイトです。

```sh
python -m pip install -r requirements.txt
python challenge/train.py
python challenge/model.py challenge/data/photos/02.jpg
python challenge/evaluate.py
```

[仕組みと評価方法](challenge/README.md) · [コードの利用条件](LICENSE) · [写真の利用条件](LICENSE-PHOTOS.md)
