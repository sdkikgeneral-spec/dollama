"""ポーズ集に無いポーズを数値で組んだもの (src/prompts/07-pose-tool.md)。名前は poses.tsv の ex1〜。

床の高さは人形ごとに違ってよい (図は体だけを写す)。関数は人形を動かすだけで、カメラは決めない。
"""
import numpy as np

import dollma_pose as dp
from dollma_bakeoff_refs import NECK, SPINE, bend, flat_foot, hand

S = dp.hand_shapes()


def stand(d):
    dp.load_pose(d, "callharvey3d_standingnatural")
    return d.point("root")


def cross_arms(d):
    """胸の前で腕を組む。"""
    f = dp.unit(np.cross(d.point("upperarm01.L") - d.point("upperarm01.R"), d.point("neck01") - d.point("root")))
    up = dp.unit(d.point("neck01") - d.point("root"))
    x = dp.unit(d.point("upperarm01.L") - d.point("upperarm01.R"))
    c = (d.point("upperarm01.L") + d.point("upperarm01.R")) / 2 - up * 1.75
    for side, sx, front, h in (("R", -1, 1.75, 0.0), ("L", 1, 1.35, 0.25)):
        d.reach(side, c - x * sx * 0.55 + f * front + up * h, x * sx - up * 0.9 + f * 0.3)
        hand(d, side, -x * sx + up * 0.25 - f * 0.25, -f)
        dp.set_hand(d, side, S["頬に添える"])


def ex1(d):
    """壁にもたれて腕を組む。"""
    r = stand(d)
    d.rotate_world("root", [1, 0, 0], -10)
    r = d.point("root")
    d.step("L", r + [0.7, -7.6, 2.0], [0, 0, 1])
    d.step("R", r + [-0.8, -7.3, 2.6], [0, 0, 1])
    for side in "LR":
        flat_foot(d, side)
    cross_arms(d)
    bend(d, NECK, [1, 0, 0], 14)


def ex2(d):
    """床にうつ伏せで寝転び、肘をついて手元の本を見る。"""
    stand(d)
    d.rotate_world("root", [1, 0, 0], 90)
    bend(d, SPINE, [1, 0, 0], -48)
    bend(d, NECK, [1, 0, 0], -18)
    r = d.point("root")
    for side, x in (("L", 0.45), ("R", -0.45)):
        s = d.point(f"upperarm01.{side}")
        d.reach(side, [x * 1.2, r[1] + 0.1, s[2] + 2.3], [x, -1, -0.2])
        hand(d, side, [-x * 0.6, 0.2, 1], [0, 1, -0.3])
        dp.set_hand(d, side, S["筒をつかむ"])
    d.step("L", d.point("upperleg01.L") + [0.3, 3.6, -4.4], [0, -1, -0.3])
    d.step("R", d.point("upperleg01.R") + [-0.2, 2.2, -6.2], [0, -1, -0.3])


def ex3(d):
    """尻もちをつく。両手を後ろの床につき、膝を立てる。"""
    r = stand(d)
    d.rotate_world("root", [1, 0, 0], -38)
    r = d.point("root")
    d.step("L", r + [1.6, -0.5, 5.2], [0.4, 1, 0])
    d.step("R", r + [-1.4, -0.3, 6.6], [-0.3, 1, 0])
    for side, x in (("L", 1.0), ("R", -1.0)):
        flat_foot(d, side)
        s = d.point(f"upperarm01.{side}")
        d.reach(side, [s[0] + x * 0.9, r[1] - 0.5, s[2] - 0.9], [x * 0.4, 0, -1])
        hand(d, side, [x * 0.7, -0.05, -0.7], [0, -1, 0])
        dp.set_hand(d, side, S["床に手をつく"])
    bend(d, NECK, [1, 0, 0], 30)


def ex4(d):
    """椅子に座り、机に肘をついて頬杖をつく。"""
    dp.load_pose(d, "callharvey3d_sittingdefault")
    bend(d, SPINE, [1, 0, 0], 22)
    h = d.point("head") + [0, -0.2, 0.55]
    d.reach("R", h + [-0.72, -0.95, 0.3], [-0.5, -1, 0.5])
    hand(d, "R", [-0.05, 1, -0.25], [1, 0.1, -0.35])
    dp.set_hand(d, "R", S["頬に添える"])
    s = d.point("upperarm01.L")
    d.reach("L", s + [-1.6, -2.3, 2.7], [1, -0.6, 0.2])
    hand(d, "L", [-1, 0, 0.2], [0, -1, 0])
    dp.set_hand(d, "L", S["力を抜く"])
    bend(d, NECK, [0, 0, 1], 10)


def ex5(d):
    """歩きながら右後ろへ振り向き、右手を上げて手を振る。"""
    r = stand(d)
    d.step("L", r + [0.5, -7.6, 2.0], [0, 0, 1])
    d.step("R", r + [-0.5, -7.3, -2.6], [0, 0, 1])
    bend(d, SPINE, [0, 1, 0], -42)
    bend(d, NECK, [0, 1, 0], -75)
    s = d.point("upperarm01.R")
    d.reach("R", s + [-1.9, 1.9, -0.6], [-0.7, -1, 0])
    hand(d, "R", [-0.15, 1, 0], [-0.2, 0, -1])
    dp.set_hand(d, "R", S["開く"])


def ex6(d):
    """ふつうに歩く。"""
    r = stand(d)
    d.step("L", r + [0.45, -7.7, 2.3], [0, 0, 1])
    d.step("R", r + [-0.45, -7.4, -2.2], [0, 0, 1])
    flat_foot(d, "L")
    for side, z in (("R", 1.5), ("L", -1.2)):
        s = d.point(f"upperarm01.{side}")
        d.reach(side, s + [-0.5 if side == "R" else 0.5, -4.3, z], [0, 0, -1])
        dp.set_hand(d, side, S["力を抜く"])


def ex7(d):
    """四つん這い。両手と両膝を床につく。"""
    stand(d)
    d.rotate_world("root", [1, 0, 0], 82)
    for side, x in (("L", 1), ("R", -1)):
        h = d.point(f"upperleg01.{side}")
        d.step(side, h + [x * 0.1, -4.0, -3.9], [0, -1, 0.2])
        s = d.point(f"upperarm01.{side}")
        d.reach(side, [s[0] + x * 0.2, h[1] - 4.0, s[2] + 0.3], [x * 0.3, 0, -1])
        hand(d, side, [x * 0.1, 0, 1], [0, -1, 0])
        dp.set_hand(d, side, S["床に手をつく"])
    bend(d, NECK, [1, 0, 0], -25)


def ex8(d):
    """正座。両手を太ももに置く。"""
    r = stand(d)
    for side, x in (("L", 1), ("R", -1)):
        h = d.point(f"upperleg01.{side}")
        d.step(side, h + [-x * 0.1, -1.15, -0.5], [x * 0.12, -0.12, 1])
        d.reach(side, r + [x * 0.75, 0.55, 2.3], [x, -0.4, -0.6])
        hand(d, side, [-x * 0.35, -0.25, 1], [0, -1, -0.2])
        dp.set_hand(d, side, S["そろえて伸ばす"])


def ex9(d):
    """片膝をついてひざまずく。右手を胸に当てる。"""
    r = stand(d)
    d.step("L", r + [0.9, -4.1, 3.6], [0.1, 0.6, 1])
    flat_foot(d, "L")
    d.step("R", d.point("upperleg01.R") + [-0.1, -3.9, -3.8], [0, -1, 0.2])
    s = d.point("upperarm01.R")
    d.reach("R", s + [1.0, -1.5, 1.9], [-1, -0.6, 0.2])
    hand(d, "R", [1, 0.25, -0.1], [0, 0, -1])
    dp.set_hand(d, "R", S["そろえて伸ばす"])
    d.reach("L", d.point("lowerleg01.L") + [0.1, 0.75, -0.5], [1, 0, -0.5])
    hand(d, "L", [-0.1, -0.3, 1], [0, -1, -0.3])
    dp.set_hand(d, "L", S["力を抜く"])
    bend(d, NECK, [1, 0, 0], 22)


def ex10(d):
    """仰向けに寝る。片手を頭の横、片手をお腹に置く。"""
    stand(d)
    d.rotate_world("root", [1, 0, 0], -90)
    s = d.point("upperarm01.R")
    d.reach("R", s + [-1.9, -0.1, -1.7], [-1, 0, 0.6])
    hand(d, "R", [0.2, 0.1, -1], [0, 1, 0])
    dp.set_hand(d, "R", S["力を抜く"])
    d.reach("L", d.point("spine03") + [0.5, 1.25, 0.6], [1, -0.3, 0.4])
    hand(d, "L", [-1, 0, 0.1], [0, -1, 0])
    dp.set_hand(d, "L", S["力を抜く"])
    h = d.point("upperleg01.L")
    d.step("L", h + [0.6, 0.1, 6.0], [0.3, 1, 0])


def ex11(d):
    """椅子や段差に座り、右手の手元のスマホを見下ろす。"""
    dp.load_pose(d, "callharvey3d_sittingdefault")
    bend(d, SPINE, [1, 0, 0], 16)
    c = (d.point("upperarm01.L") + d.point("upperarm01.R")) / 2
    d.reach("R", c + [-0.55, -1.7, 2.5], [-0.7, -1, 0])
    hand(d, "R", [0.35, 0.9, 0.35], [0.2, 0.3, -1])
    dp.set_hand(d, "R", S["筒をつかむ"])
    d.reach("L", d.point("lowerleg01.L") + [-0.1, 0.8, -1.2], [1, 0, -0.5])
    hand(d, "L", [-0.4, -0.2, 1], [0, -1, -0.2])
    dp.set_hand(d, "L", S["力を抜く"])
    bend(d, NECK, [1, 0, 0], 28)


def ex12(d):
    """両膝を曲げて跳び上がり、両手を上げる。"""
    stand(d)
    for side, x in (("L", 1), ("R", -1)):
        h = d.point(f"upperleg01.{side}")
        d.step(side, h + [x * 0.4, -3.6, -2.9 if side == "L" else -3.8], [x * 0.3, -0.3, 1])
        s = d.point(f"upperarm01.{side}")
        d.reach(side, s + [x * 2.2, 3.4, 0.3], [x, -1, 0])
        hand(d, side, [x * 0.3, 1, 0], [0, 0, 1])
        dp.set_hand(d, side, S["開く"])
    bend(d, SPINE, [1, 0, 0], -12)


POSES = [ex1, ex2, ex3, ex4, ex5, ex6, ex7, ex8, ex9, ex10, ex11, ex12]
