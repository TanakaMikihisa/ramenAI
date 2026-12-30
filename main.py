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
    m = []
    for t in a,(a/np.quantile(a,.97,(0,1)).astype('f').clip(.3)).clip(0,1):
        g = t.mean(2)
        m += [(g-.5)*3]+[(t[:,:,i]-g)*v for i,v in zip([0,2,1],[8,8,14])]
    m += [np.hypot(*np.gradient(y))*10]
    for r in 1,3:
        c = np.array([np.roll(y,p,(0,1))+np.roll(y,-p,(0,1))-2*y for p in r*np.array([[0,1],[1,1],[1,0],[1,-1]])])
        m += [abs(c).mean(0)*6,c.std(0)*7]
    z = np.stack(m,-1).reshape(32,6,32,6,-1)
    v = np.concatenate([z.mean((1,3)),z.std((1,3))],2).reshape(1024,-1)
    v[:,8:13]-=.6
    v[:,13:]-=.3

    h = np.random.default_rng(44)
    f = np.exp(-.5*(v/(v.std(0)+.15)@h.normal(0,.45,(26,135))+h.uniform(-2,.25,135))**2)
    d = np.hypot(*(np.indices((32,32))-15.5)).ravel()/16

    def sigmoid(x):
        return 1/(1+np.exp(-x.clip(-80,80)))

    Y,R,B,G = v[:,:8].reshape(-1,2,4).T
    g = G/14
    p = sigmoid(80*(g-R/8+.025))*sigmoid(90*(g-B/8+.01))
    q = p[:,None]*sigmoid(30*(np.array([.18,.32,.46],'f')[:,None]-(Y/3+.5)[:,None]))
    u = q.reshape(6,8,4,8,4).mean((2,4)).max((1,2))*.4
    return np.r_[f[d<.7].mean(0),f[(d>=.7)&(d<1.1)].mean(0),f[d<1.1].std(0)[:72],u[3:],u[:3]]


def predict(photo, weights):
    if len(weights) != 89:
        raise ValueError("研究版v3には89バイトの重みが必要です")
    bias = np.frombuffer(weights, "i1", 2)/14
    w = decode(np.frombuffer(weights, "u1", offset=2))
    return LABELS[np.r_[features(photo) @ w + bias, 0].argmax()]


if __name__ == "__main__":
    import sys
    from pathlib import Path
    if len(sys.argv) != 2:
        sys.exit("python main.py IMAGE")
    path = Path(__file__).with_name("research-v3.bin")
    with Image.open(sys.argv[1]) as photo:
        print(predict(photo, path.read_bytes()))
