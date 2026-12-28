"""dollma_head (人形の頭の形) の検査。人形の素材が無い機械では図の検査を飛ばす。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dollma_face as df  # noqa: E402
import dollma_head as dh  # noqa: E402
import dollma_pose_tool as t  # noqa: E402

SHAPES = dh.load_shapes()
need = pytest.mark.skipif(not os.path.isdir(dh.FOLDER), reason="頭の形の部品が無い")
VIEW = {"base": "callharvey3d_standingnatural", "frame": "顔", "fov": 35, "yaw": 15, "pitch": 0}


def test_words_exist():
    looks = {e["ja"][0]: e["group"] for e in df.load() if e["cat"] == "顔立ち"}
    assert set(SHAPES) <= set(looks)
    assert {w for w, g in looks.items() if g == "輪郭"} <= set(SHAPES)  # 輪郭の言葉はすべて形を持つ
    assert all(0 < x <= 1 for d in SHAPES.values() for x in d.values())


def test_parts_of():
    shapes = {"a": {"x": .5, "y": 1}, "b": {"x": .8}}
    assert dh.parts_of(["a", "b", "無い"], shapes) == {"x": .8, "y": 1}
    shapes = {"丸顔": {"fat-incr": .7}, "老人の顔": {"fat-decr": .8, "z": 1}}
    assert dh.parts_of(["老人の顔", "丸顔"], shapes) == {"fat-incr": .7, "z": 1}
    assert dh.files("cheek-bones-incr") == ["l-cheek-bones-incr", "r-cheek-bones-incr"]


@pytest.fixture(scope="module")
def stage():
    return t.Stage()


@need
def test_plain_head_is_untouched(stage):
    base = stage.doll.rest.copy()
    plain = np.asarray(stage.draw(VIEW, (256, 256)))
    assert not np.array_equal(plain, np.asarray(stage.draw(VIEW, (256, 256), head=SHAPES["丸顔"])))
    assert np.array_equal(plain, np.asarray(stage.draw(VIEW, (256, 256)))) and np.array_equal(base, stage.doll.rest)


@need
def test_only_head_and_neck_move(stage):
    """体の頂点は動かさない (手とポーズを崩さない)。"""
    neck = stage.doll.head["neck01"][1]
    for w, parts in SHAPES.items():
        v = stage.head.shape(parts)
        moved = np.abs(v - stage.head.base).max(1) > 5e-3  # 配布データの端数 (最大 0.003・1 頂点) は数えない
        assert stage.head.base[moved][:, 1].min() > neck - 1.5, w
        assert np.abs(v - stage.head.base).max() < 1.2, w


@need
def test_full_body_stays_in_place(stage):
    """全身では、頭の形を変えても手足の位置が動かない。"""
    s = {**VIEW, "frame": "全身"}
    a, b = (np.asarray(stage.draw(s, (208, 304), head=h)) for h in (None, SHAPES["面長"]))
    assert np.array_equal(a[120:], b[120:]) and not np.array_equal(a, b)


@need
def test_outlines_differ(stage):
    """輪郭の言葉どうしで、図の輪郭 (影絵) が違う。"""
    groups = {e["ja"][0]: e["group"] for e in df.load()}
    sil = {w: np.asarray(stage.draw(VIEW, (256, 256), ss=1, head=p)).max(2) > 8 for w, p in SHAPES.items() if groups[w] == "輪郭"}
    sil["元の頭"] = np.asarray(stage.draw(VIEW, (256, 256), ss=1)).max(2) > 8
    ws = list(sil)
    near = [(a, b, int((sil[a] ^ sil[b]).sum())) for i, a in enumerate(ws) for b in ws[i + 1:]]
    assert [x for x in near if x[2] < 40] == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
