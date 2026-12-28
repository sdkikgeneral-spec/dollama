"""比較用 8 ポーズの元図を 3D 人形で作る (src/prompts/01-image-model-bakeoff.md)。

使用例: python scripts/dollma_bakeoff_refs.py --out src/prompts/result/01/refs
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import dollma_pose as dp


def straighten(d, side):
    """指を伸ばした手にする。"""
    for f in range(1, 6):
        for k in range(1, 4):
            d.local[f"finger{f}-{k}.{side}"] = np.eye(3)
    for f in range(2, 6):
        dp.curl(d, side, f, 2, -12)


def fist(d, side, skip=()):
    """握りこぶし。skip の指は伸ばしたまま。"""
    straighten(d, side)
    for f in range(2, 6):
        if f not in skip:
            for k, deg in ((1, 70), (2, 95), (3, 50)):
                dp.curl(d, side, f, k, deg)
    for k, deg in ((1, 25), (2, 30), (3, 45)):
        dp.curl(d, side, 1, k, deg)


def hand(d, side, fingers, palm):
    """手首を回し、指先の向きと手のひらの向きを決める。"""
    def frame(a, n):
        a = dp.unit(np.asarray(a, float))
        n = dp.unit(np.asarray(n, float) - a * np.dot(n, a))
        return np.stack([a, n, np.cross(a, n)], 1)
    w = f"wrist.{side}"
    r = frame(fingers, palm) @ frame(d.point(f"finger3-1.{side}") - d.point(w), dp.palm_normal(d, side)).T
    p = d.solve()[d.parent[w]][0]
    d.local[w] = p.T @ r @ p @ d.local[w]


def together(d, side, curl):
    """指をそろえて、軽く曲げる。"""
    straighten(d, side)
    want = d.point(f"finger3-1.{side}", "tail") - d.point(f"finger3-1.{side}")
    for f in (2, 4, 5):
        b = f"finger{f}-1.{side}"
        cur = d.point(b, "tail") - d.point(b)
        d.rotate_world(b, np.cross(cur, want), dp.angle(cur, want) * 0.85)
    for f in range(2, 6):
        for k in range(1, 4):
            dp.curl(d, side, f, k, curl)


def flat_foot(d, side):
    """足の裏を床と平行にする。"""
    b = f"foot.{side}"
    d.local[b] = d.solve()[d.parent[b]][0].T


def bend(d, bones, axis, deg):
    """背骨などを均等に曲げる。"""
    for b in bones:
        d.rotate_world(b, axis, deg / len(bones))


SPINE = ("spine04", "spine03", "spine02", "spine01")
NECK = ("neck01", "neck02", "head")


def p1(d):
    dp.load_pose(d, "callharvey3d_standingnatural")
    s = d.point("upperarm01.R")
    d.reach("R", s + [-0.9, 0.6, 1.9], [-1, -1, 0])
    straighten(d, "R")
    hand(d, "R", [-0.05, 1, 0], [0, 0, 1])
    return dict(look=s + [0.9, 0.9, 0], dist=16, fov=35)


def p2(d):
    dp.load_pose(d, "callharvey3d_standingnatural")
    s = d.point("upperarm01.R")
    d.reach("R", s + [0.9, 0.1, 4.6], [-1, -1, 0])
    fist(d, "R", skip=(2,))
    dp.curl(d, "R", 2, 2, 12)
    hand(d, "R", [-0.22, 0.0, 1], [0.5, -1, 0])
    return dict(look=s + [1.2, 0.3, 0], dist=8.6, fov=66)


def p3(d):
    dp.load_pose(d, "elvs_super_him_standing_pose_1")
    c = (d.point("upperarm01.L") + d.point("upperarm01.R")) / 2
    for side, x, y in (("R", -0.8, 3.6), ("L", 0.7, 3.0)):
        d.reach(side, c + [x, y, 0.6 if side == "R" else 1.3], [np.sign(x), 0, 0.6])
        fist(d, side)
        hand(d, side, [-np.sign(x), 0.45, 0.35], [0, 0.6, -0.9])
    return dict(yaw=-25)


def p4(d):
    dp.load_pose(d, "callharvey3d_standingnatural")
    r = d.point("root")
    for side, x in (("L", 1.1), ("R", -1.1)):
        d.step(side, r + [x, -2.3, 1.6], [x * 0.4, 0.6, 1])
        flat_foot(d, side)
    bend(d, SPINE, [1, 0, 0], 78)
    bend(d, SPINE, [0, 1, 0], -12)
    bend(d, NECK, [1, 0, 0], -20)
    t = d.point("foot.R") + [0, -0.35, 1.3]
    for side, x in (("L", 0.55), ("R", -0.45)):
        d.reach(side, t + [x, 0.55, 0.1], [np.sign(x), 0.3, 0])
        fist(d, side)
        hand(d, side, [-0.6 * np.sign(x), -0.7, 0.4], [-0.5 * np.sign(x), -0.4, -0.6])
    return dict(yaw=40, pitch=-8)


def p5(d):
    dp.load_pose(d, "callharvey3d_standingnatural")
    r = d.point("root")
    d.step("R", r + [-0.8, -4.6, 3.2], [0, 0.5, 1])
    d.step("L", r + [0.8, -5.2, -5.0], [0, -0.6, 1])
    bend(d, SPINE, [1, 0, 0], 14)
    bend(d, SPINE, [0, 1, 0], 45)
    for side, v in (("L", [0.6, -1.6, 2.6]), ("R", [-1.0, -1.7, -1.6])):
        s = d.point(f"upperarm01.{side}")
        d.reach(side, s + v, [0.4 if side == "L" else -0.6, -0.6, -1])
        fist(d, side)
    bend(d, NECK, [0, 1, 0], 85)
    return dict(yaw=-115)


def p6(d):
    dp.load_pose(d, "callharvey3d_sittingfloor2")
    r = d.point("root")
    knee = d.point("lowerleg01.R")
    d.step("L", [r[0] + 1.3, d.point("foot.R")[1], r[2] + 8.6], [0, 1, 0.1])
    for side, x in (("L", 0.35), ("R", -0.35)):
        d.reach(side, knee + [x, -1.3, 1.15], [np.sign(x), 0, 0])
        together(d, side, 14)
        hand(d, side, [-np.sign(x), -0.15, 0.1], [0, 0, -1])
    return dict(yaw=35, pitch=8)


def p7(d):
    dp.load_pose(d, "callharvey3d_standingnatural")
    r = d.point("root")
    d.step("L", r + [1.6, -7.2, 0.9], [0.6, 0, 1])
    for side, x in (("L", -0.35), ("R", 0.2)):
        s = d.point(f"upperarm01.{side}")
        d.reach(side, s + [x, -0.9 if side == "L" else -0.3, 4.4], [-np.sign(x), -1, 0])
        straighten(d, side)
        hand(d, side, [-0.1 * np.sign(x), 0.8, 0.6], [0, -0.6, 1])
    return dict(look=d.point("spine02") + [0, 0.3, 0], dist=10.5, fov=70)


def p8(d):
    dp.load_pose(d, "gpedroso_hadouken")
    d.reset()
    r = d.point("root")
    d.step("L", r + [1.4, -7.0, 2.6], [0.3, 0, 1])
    d.step("R", r + [-1.3, -6.7, -3.6], [-0.3, 0, 1])
    bend(d, SPINE, [0, 1, 0], 30)
    bend(d, SPINE, [1, 0, 0], 12)
    bend(d, NECK, [0, 1, 0], -28)
    s = d.point("upperarm01.R")
    d.reach("R", s + [0.9, -3.0, 3.7], [-1, -0.4, 0])
    fist(d, "R")
    hand(d, "R", [0, -0.5, 1], [0.1, -1, -0.5])
    s = d.point("upperarm01.L")
    d.reach("L", s + [0.4, -1.2, 1.4], [0.8, -1, -0.6])
    fist(d, "L")
    return dict(pitch=-24, fov=70, look=d.point("spine03") + [-0.3, 0.2, 0], dist=9.2)


POSES = [p1, p2, p3, p4, p5, p6, p7, p8]
SIZES = [(896, 1152), (1024, 1024), (832, 1216), (1024, 1024), (1024, 1024), (1024, 1024), (832, 1216), (896, 1152)]


def make(job):
    i, out = job
    d = dp.Doll()
    kw = POSES[i](d)
    dp.render(d.vertices(), d.tris, SIZES[i], **kw).save(os.path.join(out, f"pose{i + 1}.png"))
    dp.render(d.vertices(), d.tris, SIZES[i], depth_map=True, **kw).save(os.path.join(out, f"pose{i + 1}_depth.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", type=int, nargs="*")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(make, [(i - 1, a.out) for i in (a.only or range(1, 9))]))


if __name__ == "__main__":
    main()
