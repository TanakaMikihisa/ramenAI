"""5分割で角度別正解率、推論サイズ、推論時間を測る。"""
from dataset import load, options
from evaluate import evaluate

if __name__ == "__main__":
    evaluate(load(options()), (0, 90, 180, 270))
