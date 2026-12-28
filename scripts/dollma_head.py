"""人形の頭の形 (src/prompts/11-head-shape.md)。

顔立ちの言葉 → MakeHuman の部品 (CC0・data/pose_doll/targets/・git 管理外) と強さ。
部品が無い機械では `python scripts/dollma_head.py` で取り寄せる。
"""
import json
import os
import sys
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHAPES = os.path.join(ROOT, "src", "prompts", "data", "head_shapes.json")
FOLDER = os.path.join(ROOT, "data", "pose_doll", "targets")
URL = "https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/targets/"
AGES = {"幼い顔", "少年の顔", "少女の顔", "老人の顔", "おじいさん", "おばあさん", "いかつい顔"}
PAIRS = ("cheek-",)  # 左右 1 組の部品。言葉の表では左右を書かない


def load_shapes(path=SHAPES):
    """{言葉: {部品: 強さ}}"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def files(part):
    """部品の名前 → ファイル名 (左右のあるものは 2 つ)。"""
    return [f"{side}-{part}" for side in "lr"] if part.startswith(PAIRS) else [part]


def parts_of(names, shapes):
    """顔立ちの名前の並び → 部品と強さ。同じ部品は強いほうだけを使う (足し合わせて崩さない)。

    逆向きの部品 (頬を足す / 減らす など) は、輪郭の言葉を年齢などの言葉より優先し、片方だけを残す。
    """
    out = {}
    for n in sorted((n for n in names if n in shapes), key=lambda n: n in AGES):
        for part, x in shapes[n].items():
            other = part[:-4] + ("decr" if part.endswith("incr") else "incr") if part[-4:] in ("incr", "decr") else ""
            if other not in out:
                out[part] = max(out.get(part, 0), x)
    return out


class Head:
    """人形の頭の形を変える。base = 元の頂点。"""

    def __init__(self, base):
        self.base, self.cache = base.copy(), {}

    def _target(self, name):
        if name not in self.cache:
            path = os.path.join(FOLDER, name + ".target")
            if not os.path.exists(path):
                raise ValueError("頭の形の部品が無い。python scripts/dollma_head.py で取り寄せる: " + name)
            with open(path) as f:
                rows = [[float(x) for x in line.split()] for line in f if line.strip() and not line.startswith("#")]
            a = np.array(rows)
            self.cache[name] = a[:, 0].astype(int), a[:, 1:]
        return self.cache[name]

    def shape(self, parts):
        """形を変えた頂点。parts が空なら元の頂点そのもの。"""
        if not parts:
            return self.base
        v = self.base.copy()
        for part, x in parts.items():
            for name in files(part):
                i, d = self._target(name)
                v[i] += x * d
        return v


def fetch():
    """言葉の表が使う部品のうち、手元に無いものを取り寄せる。"""
    os.makedirs(FOLDER, exist_ok=True)
    for part in sorted({p for d in load_shapes().values() for p in d}):
        for name in files(part):
            path = os.path.join(FOLDER, name + ".target")
            if not os.path.exists(path):
                group = "cheek" if part.startswith("cheek-") else part.split("-")[0]
                with urllib.request.urlopen(f"{URL}{group}/{name}.target", timeout=30) as r:
                    data = r.read()
                if b"CC0" not in data:
                    raise RuntimeError("CC0 の記載が無い: " + name)
                with open(path, "wb") as f:
                    f.write(data)
                print("取り寄せた:", name)


if __name__ == "__main__":
    sys.exit(fetch())
