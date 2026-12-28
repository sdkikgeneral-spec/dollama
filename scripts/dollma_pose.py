"""3D 人形のポーズを数値で動かし、画像モデルに渡す図を描く (src/prompts/06-pose-by-numbers.md)。

人形とポーズ集は MakeHuman 配布の CC0 素材 (data/pose_doll/・git 管理外)。
座標は x = キャラクターの左、y = 上、z = 前。長さの単位は dm。

使用例:
  python scripts/dollma_pose.py --base callharvey3d_curious --edit "左肘を10°曲げる" --out a.png
  python scripts/dollma_pose.py --list
"""
import argparse
import glob
import json
import os
import re
import zipfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOLL = os.path.join(ROOT, "data", "pose_doll")


def unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


def rot(axis, deg):
    """axis まわりに deg 度回す行列 (右ねじ)。"""
    x, y, z = unit(np.asarray(axis, float))
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a = np.radians(deg)
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * (k @ k)


def angle(a, b):
    """2 本の向きの角度 (度)。"""
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))))


class Doll:
    """骨つきの人形。local[骨] = 親に対する回転 (立ち姿からの差)。"""

    def __init__(self, folder=DOLL):
        verts, quads, group = [], [], None
        with open(os.path.join(folder, "base.obj")) as f:
            for line in f:
                p = line.split()
                if not p:
                    continue
                if p[0] == "v":
                    verts.append([float(x) for x in p[1:4]])
                elif p[0] == "g":
                    group = p[1]
                elif p[0] == "f" and group in ("body", "helper-l-eye", "helper-r-eye"):
                    i = [int(x.split("/")[0]) - 1 for x in p[1:]]
                    quads += [i[:3]] + ([[i[0], i[2], i[3]]] if len(i) == 4 else [])
        self.rest = np.array(verts)
        self.tris = np.array(quads)
        with open(os.path.join(folder, "default.mhskel")) as f:
            sk = json.load(f)
        joint = {k: self.rest[v].mean(0) for k, v in sk["joints"].items()}
        self.parent = {b: d["parent"] for b, d in sk["bones"].items()}
        self.head = {b: joint[d["head"]] for b, d in sk["bones"].items()}
        self.tail = {b: joint[d["tail"]] for b, d in sk["bones"].items()}
        self.order = []
        while len(self.order) < len(self.parent):  # 親が先に来る順
            self.order += [b for b, p in self.parent.items() if b not in self.order and (p is None or p in self.order)]
        with open(os.path.join(folder, "default_weights.mhw")) as f:
            w = json.load(f)["weights"]
        self.weight = np.zeros((len(self.rest), len(self.order)))
        for j, b in enumerate(self.order):
            for v, x in w.get(b, []):
                self.weight[v, j] = x
        s = self.weight.sum(1, keepdims=True)
        self.weight[s[:, 0] == 0, 0] = 1
        self.weight /= np.where(s == 0, 1, s)
        self.reset()

    def reset(self):
        self.local = {b: np.eye(3) for b in self.order}

    def load_bvh(self, text):
        """MakeHuman の BVH (z が上) の 1 コマ目を読む。"""
        head, motion = text.split("MOTION")
        names, chans = [], []
        for line in head.splitlines():
            p = line.split()
            if p and p[0] in ("ROOT", "JOINT"):
                names.append(p[1])
            elif p and p[0] == "CHANNELS":
                chans.append(p[2:])
        val = [float(x) for x in motion.split("Frame Time:")[1].split("\n", 1)[1].split()]
        # BVH の (x, y, z上) → 人形の (x, z, -y)
        c = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
        self.reset()
        k = 0
        for n, ch in zip(names, chans):
            r = np.eye(3)
            for name in ch:
                if name.endswith("rotation"):
                    r = r @ rot([name[0] == a for a in "XYZ"], val[k])
                k += 1
            if n in self.local:
                self.local[n] = c @ r @ c.T

    def solve(self):
        """各骨の (全体での回転, 頭の位置)。"""
        out = {}
        for b in self.order:
            p = self.parent[b]
            if p is None:
                out[b] = (self.local[b], self.head[b])
            else:
                g, o = out[p]
                out[b] = (g @ self.local[b], o + g @ (self.head[b] - self.head[p]))
        return out

    def bone(self, b):
        """骨 1 本の (全体での回転, 頭の位置)。根元までの骨だけを計算する。"""
        chain = []
        while b is not None:
            chain.append(b)
            b = self.parent[b]
        g, o = self.local[chain[-1]], self.head[chain[-1]]
        for p, c in zip(chain[::-1], chain[-2::-1]):
            o = o + g @ (self.head[c] - self.head[p])
            g = g @ self.local[c]
        return g, o

    def vertices(self):
        g = self.solve()
        r = np.stack([g[b][0] for b in self.order])
        t = np.stack([g[b][1] - g[b][0] @ self.head[b] for b in self.order])
        return np.einsum("vj,jab,vb->va", self.weight, r, self.rest) + self.weight @ t

    def point(self, bone, end="head"):
        g, o = self.bone(bone)
        return o if end == "head" else o + g @ (self.tail[bone] - self.head[bone])

    def rotate_world(self, bone, axis, deg):
        """骨を、全体座標の axis まわりに deg 度回す。先の骨もついてくる。"""
        p = self.parent[bone]
        g = self.bone(p)[0] if p else np.eye(3)
        self.local[bone] = g.T @ rot(axis, deg) @ g @ self.local[bone]

    def reach(self, side, target, pole):
        """手首を target へ持っていく (届かなければ伸ばしきる)。肘は pole の側へ出す。"""
        s, e, w = f"upperarm01.{side}", f"lowerarm01.{side}", f"wrist.{side}"
        self._two_bone(s, e, w, np.asarray(target, float), np.asarray(pole, float))

    def step(self, side, target, pole):
        """足首を target へ持っていく。膝は pole の側へ出す。"""
        self._two_bone(f"upperleg01.{side}", f"lowerleg01.{side}", f"foot.{side}",
                       np.asarray(target, float), np.asarray(pole, float))

    def _two_bone(self, a, b, c, target, pole):
        pa, pb, pc = self.point(a), self.point(b), self.point(c)
        l1, l2 = np.linalg.norm(pb - pa), np.linalg.norm(pc - pb)
        d = target - pa
        n = np.clip(np.linalg.norm(d), abs(l1 - l2) + 1e-6, l1 + l2 - 1e-6)
        d = unit(d)
        side = unit(pole - d * np.dot(pole, d))
        x = (n * n + l1 * l1 - l2 * l2) / (2 * n)
        elbow = pa + d * x + side * np.sqrt(max(l1 * l1 - x * x, 0))
        self._aim(a, self.point(b) - pa, elbow - pa)
        self._aim(b, self.point(c) - self.point(b), pa + d * n - self.point(b))

    def _aim(self, bone, cur, want):
        ax = np.cross(cur, want)
        if np.linalg.norm(ax) > 1e-9:
            self.rotate_world(bone, ax, angle(cur, want))


# 曲げる関節: 日本語 → (手前の骨, 曲がる骨, 先の骨, 可動範囲)。0° = まっすぐ
HINGE = {"肘": ("upperarm01", "lowerarm01", "wrist", (0, 150)),
         "膝": ("upperleg01", "lowerleg01", "foot", (0, 155))}
FINGERS = {"親指": 1, "人差し指": 2, "中指": 3, "薬指": 4, "小指": 5}
KNUCKLE = {"付け根": 1, "第一関節": 3, "第二関節": 2}
RULE = re.compile(r"^(左|右)?の?(.+?)を?(?:約)?([+＋\-−]?\d+(?:\.\d+)?)(?:°|度)(曲げる|伸ばす|上げる|下げる|開く|閉じる|ひねる|にする)$")


def parse(text):
    """「左肘を1°曲げる」→ (側 L/R/None, 部位, 角度, 動詞)。読めなければ ValueError。"""
    m = RULE.match(re.sub(r"\s", "", text))
    if not m:
        raise ValueError(f"読めない指定: {text}")
    side, part, num, verb = m.groups()
    part = part.rstrip("をの")
    num = float(num.replace("＋", "+").replace("−", "-"))
    finger = re.match(r"^(親指|人差し指|中指|薬指|小指)の?(付け根|第一関節|第二関節)?$", part)
    if part not in ("肘", "膝", "腕", "手首", "太もも", "頭", "首") and not finger:
        raise ValueError(f"知らない部位: {part}")
    if side is None and part not in ("頭", "首"):
        raise ValueError(f"左右が書かれていない: {text}")
    return {"左": "L", "右": "R", None: None}[side], part, num, verb


def hinge_angle(doll, part, side):
    a, b, c, _ = HINGE[part]
    pa, pb, pc = (doll.point(f"{x}.{side}") for x in (a, b, c))
    return angle(pb - pa, pc - pb)


def apply(doll, text):
    """数値の指定を 1 つ人形に反映する。左右はキャラクターから見た向き。"""
    side, part, num, verb = parse(text)
    if part in HINGE and verb in ("曲げる", "伸ばす", "にする"):
        a, b, c, (lo, hi) = HINGE[part]
        now = hinge_angle(doll, part, side)
        want = {"曲げる": now + num, "伸ばす": now - num, "にする": num}[verb]
        if not lo <= want <= hi:
            raise ValueError(f"{part}の可動範囲 {lo}〜{hi}° を超える: {want:.1f}°")
        pa, pb, pc = (doll.point(f"{x}.{side}") for x in (a, b, c))
        axis = np.cross(pb - pa, pc - pb)
        if np.linalg.norm(axis) < 1e-3:  # まっすぐで向きが決まらないときは骨の曲がる軸を使う
            g = doll.bone(f"{a}.{side}")[0]
            axis = g @ np.cross(doll.head[f"{b}.{side}"] - doll.head[f"{a}.{side}"],
                                doll.head[f"{c}.{side}"] - doll.head[f"{b}.{side}"])
        doll.rotate_world(f"{b}.{side}", axis, want - now)
    elif part in ("肘", "腕", "膝", "太もも") and verb in ("上げる", "下げる"):
        # 肘・膝の位置を上げる = 肩・股の回転。上 = 胴の上向き
        a, b = ("upperarm01", "lowerarm01") if part in ("肘", "腕") else ("upperleg01", "lowerleg01")
        up = unit(doll.point("neck01") - doll.point("root"))
        d = unit(doll.point(f"{b}.{side}") - doll.point(f"{a}.{side}"))
        deg = num if verb == "上げる" else -num
        now = 90 - angle(d, up)
        if not -90 <= now + deg <= 90:
            raise ValueError(f"{part}を上げられる範囲を超える: {now + deg:.1f}°")
        doll.rotate_world(f"{a}.{side}", np.cross(d, up), deg)
    elif part == "手首" and verb in ("曲げる", "伸ばす"):  # 手のひら側へ曲げる / 甲側へ反らす
        axis = np.cross(doll.point(f"finger3-1.{side}") - doll.point(f"wrist.{side}"), palm_normal(doll, side))
        doll.rotate_world(f"wrist.{side}", axis, num if verb == "曲げる" else -num)
    elif part == "手首" and verb == "ひねる":
        b = f"lowerarm02.{side}"
        doll.rotate_world(b, doll.point(f"wrist.{side}") - doll.point(b), num)
    elif part in ("頭", "首") and verb in ("上げる", "下げる"):
        g = doll.bone("neck01")[0]
        doll.rotate_world("head" if part == "頭" else "neck01", g @ [1, 0, 0], -num if verb == "上げる" else num)
    elif part.startswith(tuple(FINGERS)) and verb in ("曲げる", "伸ばす"):
        f = FINGERS[re.match("|".join(FINGERS), part).group(0)]
        ks = [v for k, v in KNUCKLE.items() if part.endswith(k)] or [1, 2, 3]
        for k in ks:
            curl(doll, side, f, k, num if verb == "曲げる" else -num)
    else:
        raise ValueError(f"{part}に「{verb}」は使えない")


def palm_normal(doll, side):
    """手のひらが向いている方向。"""
    w = doll.point(f"wrist.{side}")
    n = unit(np.cross(doll.point(f"finger2-1.{side}") - w, doll.point(f"finger5-1.{side}") - w))
    return n if side == "R" else -n


def curl(doll, side, finger, knuckle, deg):
    """指の関節を手のひら側へ曲げる。"""
    b = f"finger{finger}-{knuckle}.{side}"
    d = doll.point(b, "tail") - doll.point(b)
    if finger == 1:  # 親指は小指の付け根へ向けて曲げる
        axis = np.cross(d, doll.point(f"finger5-1.{side}") + palm_normal(doll, side) * 0.3 - doll.point(b))
    else:  # その指自身の向きに直角な軸。付け根の骨は 90° 近くまでしか曲げないので向きが裏返らない
        n = palm_normal(doll, side)
        base = f"finger{finger}-1.{side}"
        d = unit(doll.point(base, "tail") - doll.point(base))
        axis = np.cross(d - n * np.dot(d, n), n)
        if np.linalg.norm(axis) < 0.05:
            axis = np.cross(doll.point(f"finger3-1.{side}") - doll.point(f"wrist.{side}"), n)
    doll.rotate_world(b, axis, deg)


def hand_shapes(path=os.path.join(ROOT, "src", "prompts", "data", "hand_shapes.json")):
    """手の形の語彙 {名前: 設定}。"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def set_hand(doll, side, shape):
    """手の形を作る。手首から先の指だけを動かし、手の向きは変えない。

    shape: thumb / index / middle / ring / little = 付け根から順の曲げ角度 3 つ (マイナスは反らす)、
    spread = 人差し指・中指・薬指・小指を親指側へ開く角度、oppose = 親指を手のひらの前へ回す角度、en = 英文。
    """
    for f in range(1, 6):
        for k in range(1, 4):
            doll.local[f"finger{f}-{k}.{side}"] = np.eye(3)
    n = palm_normal(doll, side)
    mid = unit(doll.point(f"finger3-1.{side}") - doll.point(f"wrist.{side}"))
    toward_thumb = unit(doll.point(f"finger2-1.{side}") - doll.point(f"finger5-1.{side}"))
    s = 1 if np.dot(np.cross(n, mid), toward_thumb) > 0 else -1
    for f, deg in zip(range(2, 6), shape.get("spread", [0, 0, 0, 0])):
        doll.rotate_world(f"finger{f}-1.{side}", n * s, deg)
    s = 1 if np.dot(np.cross(mid, toward_thumb), n) > 0 else -1
    doll.rotate_world(f"finger1-1.{side}", mid * s, shape.get("oppose", 0))
    for f, name in enumerate(("thumb", "index", "middle", "ring", "little"), 1):
        for k, deg in enumerate(shape.get(name, [0, 0, 0]), 1):
            curl(doll, side, f, k, deg)


def render(verts, tris, size=(1024, 1024), yaw=0.0, pitch=0.0, fov=35.0, zoom=1.0, look=None, roll=0.0,
           color=(118, 92, 190), dist=None, depth_map=False, ss=2, fit=None):
    """黒背景に陰影つきで描く。yaw 正 = 右から見る、pitch 正 = 上から見る。look と dist で寄せられる。

    depth_map=True なら奥行き図 (近いほど白) を返す。ss = 縁を滑らかにするための拡大率 (1 = なし・速い)。
    fit = 写す範囲を決めるための頂点 (頭の形を変えても、体の位置を動かさないため)。
    """
    w, h = size[0] * ss, size[1] * ss
    used = np.unique(tris)
    v = (verts if fit is None else fit)[used]
    mid = (v.min(0) + v.max(0)) / 2 if look is None else np.asarray(look, float)
    cam = rot([0, 0, 1], roll) @ rot([1, 0, 0], pitch) @ rot([0, 1, 0], yaw)
    p = (verts - mid) @ cam.T
    half = np.tan(np.radians(fov / 2))  # 縦の画角
    if dist is None:  # 全身が 90% に収まる距離
        q = (v - mid) @ cam.T
        dist = max((q[:, 2] + np.abs(q[:, 1]) / (0.9 * half)).max(),
                   (q[:, 2] + np.abs(q[:, 0]) / (0.9 * half * w / h)).max()) / zoom
    depth = dist - p[:, 2]
    f = h / 2 / half
    sx, sy = w / 2 + p[:, 0] * f / depth, h / 2 - p[:, 1] * f / depth
    fn = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])
    vn = np.zeros_like(p)
    for i in range(3):
        np.add.at(vn, tris[:, i], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    zbuf = np.full(w * h, np.inf)
    nbuf = np.zeros((w * h, 3))
    t = tris[(depth[tris] > 0.1).all(1)]
    x, y = sx[t], sy[t]
    x0, x1 = np.floor(x.min(1)).clip(0, w), np.ceil(x.max(1)).clip(0, w)
    y0, y1 = np.floor(y.min(1)).clip(0, h), np.ceil(y.max(1)).clip(0, h)
    span = np.maximum(x1 - x0, y1 - y0)
    keep = (x1 > x0) & (y1 > y0)
    lo = 0
    for hi in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096):  # 大きさの近い三角形をまとめて塗る
        ids = np.nonzero(keep & (span > lo) & (span <= hi))[0]
        lo = hi
        for chunk in np.array_split(ids, max(1, len(ids) * hi * hi // 4_000_000)):
            if not len(chunk):
                continue
            gy, gx = np.mgrid[0:hi, 0:hi]
            px = x0[chunk, None] + gx.ravel()
            py = y0[chunk, None] + gy.ravel()
            X, Y = x[chunk][:, :, None], y[chunk][:, :, None]
            area = (X[:, 1] - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (Y[:, 1] - Y[:, 0])
            area = np.where(np.abs(area) < 1e-12, 1e-12, area)
            cx, cy = px + 0.5, py + 0.5
            b1 = ((cx - X[:, 0]) * (Y[:, 2] - Y[:, 0]) - (X[:, 2] - X[:, 0]) * (cy - Y[:, 0])) / area
            b2 = ((X[:, 1] - X[:, 0]) * (cy - Y[:, 0]) - (cx - X[:, 0]) * (Y[:, 1] - Y[:, 0])) / area
            b0 = 1 - b1 - b2
            ok = (b0 >= 0) & (b1 >= 0) & (b2 >= 0) & (px < w) & (py < h)
            r, c = np.nonzero(ok)
            tv = t[chunk[r]]
            bc = np.stack([b0[r, c], b1[r, c], b2[r, c]], 1) / depth[tv]  # 遠近補正
            z = 1 / bc.sum(1)
            idx = (py[r, c] * w + px[r, c]).astype(np.int64)
            o = np.lexsort((z, idx))
            idx, z, bc, tv = idx[o], z[o], bc[o], tv[o]
            first = np.r_[True, idx[1:] != idx[:-1]] if len(idx) else np.zeros(0, bool)
            idx, z, bc, tv = idx[first], z[first], bc[first], tv[first]
            near = z < zbuf[idx]
            zbuf[idx[near]] = z[near]
            nbuf[idx[near]] = ((bc * z[:, None])[:, :, None] * vn[tv]).sum(1)[near]
    hit = np.isfinite(zbuf)
    if depth_map:
        inv = np.zeros(w * h)
        near, far = 1 / zbuf[hit].min(), 1 / zbuf[hit].max()
        inv[hit] = 50 + 205 * (1 / zbuf[hit] - far) / max(near - far, 1e-9)
        return Image.fromarray(inv.reshape(h, w).astype(np.uint8)).resize(size, Image.LANCZOS).convert("RGB")
    n = nbuf[hit]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    light = unit(np.array([0.35, 0.55, 0.75]))
    diff = np.clip(n @ light, 0, 1)
    spec = np.clip(n @ unit(light + [0, 0, 1]), 0, 1) ** 30
    img = np.zeros((w * h, 3))
    img[hit] = np.asarray(color) * (0.30 + 0.75 * diff)[:, None] + 90 * spec[:, None]
    im = Image.fromarray(img.reshape(h, w, 3).clip(0, 255).astype(np.uint8))
    return im.resize(size, Image.LANCZOS)


def library(folder=DOLL):
    """ポーズ集の {名前: (zip, 中のパス)}。"""
    out = {}
    for z in sorted(glob.glob(os.path.join(folder, "poses*.zip"))):
        with zipfile.ZipFile(z) as a:
            out.update({os.path.basename(n)[:-4]: (z, n) for n in a.namelist() if n.endswith(".bvh")})
    return out


def load_pose(doll, name, folder=DOLL):
    z, n = library(folder)[name]
    with zipfile.ZipFile(z) as a:
        doll.load_bvh(a.read(n).decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="ポーズ集の名前を出す")
    ap.add_argument("--base", help="土台にするポーズ")
    ap.add_argument("--edit", action="append", default=[], help="「左肘を1°曲げる」など。何回でも書ける")
    ap.add_argument("--yaw", type=float, default=0)
    ap.add_argument("--pitch", type=float, default=0)
    ap.add_argument("--fov", type=float, default=35)
    ap.add_argument("--size", default="1024x1024")
    ap.add_argument("--out", default="pose.png")
    a = ap.parse_args()
    if a.list:
        print("\n".join(library()))
        return
    d = Doll()
    if a.base:
        load_pose(d, a.base)
    for e in a.edit:
        apply(d, e)
    size = tuple(int(x) for x in a.size.split("x"))
    render(d.vertices(), d.tris, size, a.yaw, a.pitch, a.fov).save(a.out)


if __name__ == "__main__":
    main()
