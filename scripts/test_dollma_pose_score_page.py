"""dollma_pose_score_page の並べ替えと集計の検査。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dollma_pose_score_page as sp  # noqa: E402

NAMES = [f"m_{m}_{h}_{p}_{s}_00001_.png" for m in "AS" for h in ("P2", "W") for p in range(1, 9) for s in (1001, 1002)]


def test_build_hides_and_keeps_all():
    items, key = sp.build(NAMES + ["other.png"])
    assert len(items) == len(key) == 64 and sorted(k["file"] for k in key.values()) == sorted(NAMES)
    assert all(set(x) == {"id", "title", "ref"} for x in items)  # 一覧にモデル名を出さない
    assert [k["pose"] for k in key.values()] == sorted(k["pose"] for k in key.values())
    assert len({key[f"{i:03d}"]["model"] for i in range(1, 5)}) == 2


def test_tally():
    _, key = sp.build(NAMES)
    ans = {i: {"pose": 1, "hand": int(k["model"] == "A")} for i, k in key.items()}
    ans["001"] = {"pose": 1}  # 途中の採点は数えない
    t = sp.tally(key, ans)
    assert sum(v[2] for v in t.values()) == 63
    assert t["A_P2"][1] == t["A_P2"][2] and t["S_P2"][1] == 0
