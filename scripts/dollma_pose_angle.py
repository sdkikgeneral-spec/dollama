"""2 枚の絵の間で前腕が何度回ったかを測る (src/prompts/06-pose-by-numbers.md)。

基準の絵の前腕まわりを切り出し、肘を中心に回しながら、もう 1 枚と最もよく重なる角度を探す。
使用例: python scripts/dollma_pose_angle.py --points points.json base.png other.png ...
"""
import argparse
import json

import numpy as np
from PIL import Image, ImageFilter


def load(path):
    return np.asarray(Image.open(path).convert("L").filter(ImageFilter.GaussianBlur(3)), float)


def sample(img, x, y):
    """双一次補間。外は端の値。"""
    x, y = x.clip(0, img.shape[1] - 1.001), y.clip(0, img.shape[0] - 1.001)
    i, j = x.astype(int), y.astype(int)
    a, b = x - i, y - j
    return ((1 - a) * (1 - b) * img[j, i] + a * (1 - b) * img[j, i + 1]
            + (1 - a) * b * img[j + 1, i] + a * b * img[j + 1, i + 1])


def forearm_turn(base, other, elbow, wrist, lo=-10.0, hi=30.0, shift=16):
    """(回った角度・肘を曲げる向きが正, 重なりの良さ 0〜1)。図は左腕を正面から見たもの (曲げる = 反時計回り)。"""
    e, w = np.asarray(elbow, float), np.asarray(wrist, float)
    d = w - e
    n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    u, v = np.meshgrid(np.linspace(0.3, 1.2, 60), np.linspace(-60, 60, 41))
    rel = u.ravel()[:, None] * d + v.ravel()[:, None] * n
    ref = sample(base, *(e + rel).T)
    ref = (ref - ref.mean()) / (ref.std() + 1e-9)

    def score(deg, sx, sy):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        t = sample(other, e[0] + sx + c * rel[:, 0] + s * rel[:, 1], e[1] + sy - s * rel[:, 0] + c * rel[:, 1])
        return float(((t - t.mean()) / (t.std() + 1e-9) * ref).mean())

    best = max((score(a, x, y), a, x, y) for a in np.arange(lo, hi + 0.1, 1.0)
               for x in range(-shift, shift + 1, 8) for y in range(-shift, shift + 1, 8))
    for sa, sp in ((0.5, 4), (0.5, 2), (0.25, 1), (0.1, 0.5)):
        for _ in range(12):  # 角度とずれは打ち消し合うので、動かなくなるまで両方を動かす
            _, a, x, y = old = best
            best = max((score(a + i * sa, x + j * sp, y + k * sp), a + i * sa, x + j * sp, y + k * sp)
                       for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1))
            if best == old:
                break
    return best[1], best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", required=True)
    ap.add_argument("base")
    ap.add_argument("others", nargs="+")
    a = ap.parse_args()
    with open(a.points) as f:
        p = json.load(f)
    base = load(a.base)
    for o in a.others:
        deg, s = forearm_turn(base, load(o), p["lowerarm01.L"], p["wrist.L"])
        print(f"{o}\t{deg:.1f}\t{s:.3f}")


if __name__ == "__main__":
    main()
