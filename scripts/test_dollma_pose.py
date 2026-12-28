"""dollma_pose の検査。素材 (data/pose_doll) が無い機械では人形を使う検査を飛ばす。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dollma_pose as dp  # noqa: E402

need = pytest.mark.skipif(not os.path.exists(os.path.join(dp.DOLL, "base.obj")), reason="人形の素材が無い")


@pytest.fixture(scope="module")
def shared():
    return dp.Doll()


@pytest.fixture
def doll(shared):
    shared.reset()
    return shared


CASES = [
    ("左肘を1°曲げる", ("L", "肘", 1, "曲げる")), ("右肘を1度伸ばす", ("R", "肘", 1, "伸ばす")),
    ("左肘を+1°上げる", ("L", "肘", 1, "上げる")), ("左肘を1°下げる", ("L", "肘", 1, "下げる")),
    ("右肘を90°にする", ("R", "肘", 90, "にする")), ("左膝を30.5°曲げる", ("L", "膝", 30.5, "曲げる")),
    ("右膝を10°上げる", ("R", "膝", 10, "上げる")), ("左腕を15°上げる", ("L", "腕", 15, "上げる")),
    ("右太ももを20°上げる", ("R", "太もも", 20, "上げる")), ("右手首を10°ひねる", ("R", "手首", 10, "ひねる")),
    ("右手首を−10°ひねる", ("R", "手首", -10, "ひねる")), ("頭を5°下げる", (None, "頭", 5, "下げる")),
    ("首を5°上げる", (None, "首", 5, "上げる")),
    ("右の人差し指の第二関節を30°曲げる", ("R", "人差し指の第二関節", 30, "曲げる")),
    ("左小指を20°伸ばす", ("L", "小指", 20, "伸ばす")), ("左 肘 を 1° 曲げる", ("L", "肘", 1, "曲げる")),
]


@pytest.mark.parametrize("text,want", CASES)
def test_parse(text, want):
    assert dp.parse(text) == want


@pytest.mark.parametrize("text", ["肘を1°曲げる", "左肘を曲げる", "左耳を1°曲げる", "左肘を少し曲げる"])
def test_parse_rejects(text):
    with pytest.raises(ValueError):
        dp.parse(text)


@need
@pytest.mark.parametrize("part", ["肘", "膝"])
@pytest.mark.parametrize("side,ja", [("L", "左"), ("R", "右")])
def test_hinge_exact(doll, part, side, ja):
    other = "R" if side == "L" else "L"
    a, b = dp.hinge_angle(doll, part, side), dp.hinge_angle(doll, part, other)
    dp.apply(doll, f"{ja}{part}を1°曲げる")
    assert abs(dp.hinge_angle(doll, part, side) - a - 1) < 0.01
    assert abs(dp.hinge_angle(doll, part, other) - b) < 1e-6
    dp.apply(doll, f"{ja}{part}を90°にする")
    assert abs(dp.hinge_angle(doll, part, side) - 90) < 0.01


@need
def test_raise_elbow_is_shoulder(doll):
    def elev():
        up = dp.unit(doll.point("neck01") - doll.point("root"))
        return 90 - dp.angle(doll.point("lowerarm01.L") - doll.point("upperarm01.L"), up)
    before, bend = elev(), dp.hinge_angle(doll, "肘", "L")
    dp.apply(doll, "左肘を1°上げる")
    assert abs(elev() - before - 1) < 0.01
    assert abs(dp.hinge_angle(doll, "肘", "L") - bend) < 0.01


# (言い方, 回るはずの骨)。人形は肘・膝を少し曲げた姿勢から始める
MOVES = [
    ("左肘を1°曲げる", "lowerarm01.L"), ("右肘を1°曲げる", "lowerarm01.R"), ("左肘を1度伸ばす", "lowerarm01.L"),
    ("右肘を90°にする", "lowerarm01.R"), ("左の肘を45°にする", "lowerarm01.L"),
    ("左肘を1°上げる", "upperarm01.L"), ("右肘を5°下げる", "upperarm01.R"), ("左腕を10°上げる", "upperarm01.L"),
    ("右腕を10°下げる", "upperarm01.R"), ("左膝を20°曲げる", "lowerleg01.L"), ("右膝を5°伸ばす", "lowerleg01.R"),
    ("右膝を90°にする", "lowerleg01.R"), ("左膝を30°上げる", "upperleg01.L"), ("右太ももを20°上げる", "upperleg01.R"),
    ("左太ももを3°下げる", "upperleg01.L"), ("左手首を10°ひねる", "lowerarm02.L"), ("右手首を-10°ひねる", "lowerarm02.R"),
    ("頭を5°下げる", "head"), ("頭を5°上げる", "head"), ("首を5°上げる", "neck01"), ("首を5°下げる", "neck01"),
    ("右の人差し指の第二関節を30°曲げる", "finger2-2.R"), ("左の人差し指の第一関節を30°曲げる", "finger2-3.L"),
    ("左の人差し指の付け根を30°曲げる", "finger2-1.L"), ("右の中指の第二関節を30°曲げる", "finger3-2.R"),
    ("左の薬指の付け根を20°曲げる", "finger4-1.L"), ("右の小指の第一関節を20°曲げる", "finger5-3.R"),
    ("左の小指の第二関節を10°伸ばす", "finger5-2.L"), ("右の親指の付け根を15°曲げる", "finger1-1.R"),
    ("左の親指の第一関節を15°曲げる", "finger1-3.L"),
]


@need
@pytest.mark.parametrize("text,bone", MOVES)
def test_only_that_joint_moves(doll, text, bone):
    for t in ("左肘を60°にする", "右肘を60°にする", "左膝を40°にする", "右膝を40°にする"):
        dp.apply(doll, t)
    before = {b: m.copy() for b, m in doll.local.items()}
    dp.apply(doll, text)
    assert [b for b in doll.order if np.abs(doll.local[b] - before[b]).max() > 1e-6] == [bone]


@need
def test_limit(doll):
    with pytest.raises(ValueError):
        dp.apply(doll, "左肘を200°にする")


@need
@pytest.mark.parametrize("side,ja", [("L", "左"), ("R", "右")])
def test_finger_curls_to_palm(doll, side, ja):
    n = dp.palm_normal(doll, side)
    tip = doll.point(f"finger2-3.{side}", "tail")
    dp.apply(doll, f"{ja}人差し指を30°曲げる")
    assert np.dot(doll.point(f"finger2-3.{side}", "tail") - tip, n) > 0.1


@need
def test_bone_matches_solve(doll):
    dp.apply(doll, "左肘を40°曲げる")
    dp.set_hand(doll, "L", dp.hand_shapes()["握る"])
    for b, (g, o) in doll.solve().items():
        g2, o2 = doll.bone(b)
        assert np.abs(g - g2).max() < 1e-12 and np.abs(o - o2).max() < 1e-12


def test_hand_shapes_format():
    h = dp.hand_shapes()
    assert len(h) >= 16
    for n, s in h.items():
        assert s["en"] and len(s["spread"]) == 4, n
        assert all(len(s[f]) == 3 for f in ("thumb", "index", "middle", "ring", "little")), n


@need
@pytest.mark.parametrize("side", ["L", "R"])
def test_set_hand(doll, side):
    """握ると指先が手のひら側に来る。左右で鏡写しになる。手首より上は動かない。"""
    w = doll.local[f"wrist.{side}"].copy()
    h = dp.hand_shapes()
    n = dp.palm_normal(doll, side)
    dp.set_hand(doll, side, h["握る"])
    for f in range(2, 6):
        base, tip = doll.point(f"finger{f}-1.{side}"), doll.point(f"finger{f}-3.{side}", "tail")
        assert np.dot(tip - base, n) > 0 and np.linalg.norm(tip - base) < 0.6
    assert (doll.local[f"wrist.{side}"] == w).all()
    for name in ("つまむ", "OK の輪"):
        dp.set_hand(doll, side, h[name])
        assert np.linalg.norm(doll.point(f"finger1-3.{side}", "tail") - doll.point(f"finger2-3.{side}", "tail")) < 0.25


@need
def test_reach(doll):
    t = doll.point("upperarm01.L") + np.array([1.0, 1.5, 2.0])
    doll.reach("L", t, [0, -1, 0])
    assert np.linalg.norm(doll.point("wrist.L") - t) < 1e-6


@need
def test_rest_skin_and_render(doll):
    v = doll.vertices()
    assert np.abs(v - doll.rest).max() < 1e-9  # 何もしなければ元の形のまま
    im = np.asarray(dp.render(v, doll.tris, (128, 192)))
    assert im.shape == (192, 128, 3) and im[0, 0].sum() == 0 and im.max() > 100
