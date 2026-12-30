import numpy as np
from PIL import Image, ImageOps

LABELS = ("jiro", "iekei", "tonkotsu")


def decode(seeds):
    # int64 のオーバーフローを利用し、1バイトから8係数を復元する。
    w = np.asarray(seeds, "i8")[:, None] ** np.arange(11, 19, dtype="i8")
    return w.reshape(-1, 2) / 2.**63


def features(photo):
    im = ImageOps.exif_transpose(photo).convert("RGB")
    a = np.array(ImageOps.fit(im,(192,)*2,Image.Resampling.LANCZOS),'f')/255
    y = a.mean(2)

    def pool(x):
        return x.reshape(32,6,32,6).mean((1,3))

    def sig(x):
        return 1/(1+np.exp(-x.clip(-60,60)))

    t = (a/np.quantile(a,.97,(0,1)).astype('f').clip(.3)).clip(0,1)
    r,g,b = map(pool,t.transpose(2,0,1))
    dark = sig(80*(g-r+.05))*sig(90*(g-b+.03))*sig(30*(.45-(r+g+b)/3))
    green = sig(100*(g-r-.01))*sig(60*(g-b-.06))
    v = np.stack([pool(np.hypot(*np.gradient(y)))*10,
                  y.reshape(32,6,32,6).std((1,3))*3,dark,green],2)
    d = np.hypot(*(np.indices((32,32))-15.5))/16
    out = []
    for lo,hi in [(0,.6),(.6,1),(0,1)]:
        u = v[(d>=lo)&(d<hi)]
        out.extend([u.mean(0),u.std(0)])
    for n in (4,8):
        u = v.reshape(32//n,n,32//n,n,4).mean((1,3))
        out.extend([u.max((0,1)),u.std((0,1))])
    # 同じ特徴に2組の係数を割り当て、量子化の誤差を抑える。
    return np.tile(np.concatenate(out),2)


def predict(photo, weights):
    if len(weights) != 22:
        raise ValueError("python train.py で22バイトの重みを作成してください")
    bias = np.frombuffer(weights, "i1", 2)/6
    w = decode(np.frombuffer(weights, "u1", offset=2))
    return LABELS[np.r_[features(photo) @ w + bias, 0].argmax()]


if __name__ == "__main__":
    import sys
    from pathlib import Path
    if len(sys.argv) not in (2,3):
        sys.exit("python compact.py IMAGE [WEIGHTS]")
    path = Path(sys.argv[2]) if len(sys.argv)==3 else Path(__file__).with_name("challenge") / "model.bin"
    with Image.open(sys.argv[1]) as photo:
        print(predict(photo, path.read_bytes()))
