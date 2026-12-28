"""dollma_face と face_vocab.tsv の検査 (研究機と LLM は使わない)。"""
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dollma_face as df  # noqa: E402
import dollma_prompt_compiler as pc  # noqa: E402


def item(cat, group, ja, en="x", tags=(), sex=""):
    return {"cat": cat, "group": group, "ja": ja.split("/"), "en": en, "tags": list(tags), "level": 0, "sex": sex}


SMALL = [item("顔立ち", "目", "つり目", "upturned eyes", ["tsurime"]), item("顔立ち", "目", "たれ目", "drooping eyes"),
         item("顔立ち", "髪型", "長い髪", "long hair", ["long_hair"]), item("顔立ち", "髪型", "三つ編み", "braids"),
         item("顔立ち", "ひげ", "あごひげ", "beard", sex="男"),
         item("感情", "怒る", "怒る/怒っている", "lowered brows, bared teeth", ["angry"]),
         item("感情", "笑う", "苦笑い", "wry smile, raised brows")]


def names(items):
    return [e["ja"][0] for e in items]


def test_strength_only_right_before():
    assert [(e["ja"][0], w) for e, w in df.find("少し怒っている", SMALL)] == [("怒る", "少し")]
    assert df.find("ものすごく怒る", SMALL)[0][1] == "ものすごく"
    assert df.find("少し下から、怒る", SMALL)[0][1] == ""


def test_resolve_priority():
    hits = df.find("長い髪のたれ目の子が怒る", SMALL)
    auto = [SMALL[0], SMALL[3]]
    looks, exprs = df.resolve({"face": "つり目"}, hits, SMALL, auto)
    assert names(looks) == ["つり目", "長い髪"] and names(e for e, _ in exprs) == ["怒る"]
    exprs = df.resolve({"expr": "苦笑い", "expr_level": "かなり"}, hits, SMALL)[1]
    assert [(e["ja"][0], w) for e, w in exprs] == [("苦笑い", "かなり")]


def test_describe_and_hair():
    d = df.describe([SMALL[0], SMALL[2]], [(SMALL[5], "少し")])
    assert d["look"] == "upturned eyes, long hair" and d["tags"] == ["tsurime", "long_hair", "angry"] and d["hair"]
    assert d["expr"] == "Facial expression, faint and subtle: lowered brows, bared teeth."
    assert df.drop_hair("short hair, white t-shirt, black pants") == "white t-shirt, black pants"
    assert df.drop_hair("mohawk, girl with long hair in a white dress") == "girl in a white dress"


# ---- 語彙ファイル ----
FACES, VOCAB = df.load(), pc.load_vocab()
PARTS = [r"\b(eye|eyes|gaze|pupils?|eyelids?|lids?|irises|stare|glance|squint\w*)\b", r"\b(brows?|eyebrows?)\b",
         r"\b(mouth|lips?|teeth|jaw|smile|grin|tongue|smirk|pout|frown|fangs?)\b"]


def test_counts():
    n = {c: sum(e["cat"] == c for e in FACES) for c in ("顔立ち", "感情", "場面")}
    assert n["顔立ち"] >= 200 and n["感情"] >= 150 and n["場面"] >= 230 and sum(n.values()) == len(FACES)
    assert sum(e["group"].startswith("ギャグ") for e in FACES) >= 50
    assert set(df.ALWAYS) | set(df.SOMETIMES) == {e["group"] for e in FACES if e["cat"] == "顔立ち"}


def test_unique_and_valid():
    ja = [j for e in [*FACES, *VOCAB] for j in e["ja"]]
    assert sorted(j for j in set(ja) if ja.count(j) > 1) == [] and all(ja)
    en = [e["en"] for e in FACES]
    assert len(en) == len(set(en)) and all(en)
    assert all(e["level"] in range(4) and e["sex"] in ("", "男", "女") for e in FACES)
    assert all(re.fullmatch(r"[ -~]+", x) for x in en)


@pytest.mark.skipif(not os.path.exists(pc.TAGS), reason="selected_tags.csv が無い")
def test_tags_exist():
    known = pc.load_tags()
    assert [t for e in FACES for t in e["tags"] if t not in known] == []


def test_expressions_use_two_parts():
    bad = [e["ja"][0] for e in FACES if e["cat"] in df.EXPRS and sum(bool(re.search(p, e["en"], re.I)) for p in PARTS) < 2]
    assert bad == []


def test_expressions_leave_hands_to_doll():
    bad = [e["ja"][0] for e in FACES if e["cat"] in df.EXPRS and re.search(r"\b(hands?|fingers?|fists?|arms?)\b", e["en"], re.I)]
    assert bad == []


@pytest.mark.parametrize("text,want", [
    ("少し怒った顔のつり目の少女", [("怒る", "少し"), ("つり目", "")]),
    ("ぎくりとして目が泳ぐ", [("ぎくりとする", ""), ("目が泳ぐ", "")]),
    ("しゃがんで泣いている、少し下から", [("泣く", "")]),
    ("笑いながら手を振る", [("笑う", "")]), ("お腹が減って力が出ない少年", [("腹ぺこ", "")]),
    ("悲しそうにうつむく", [("悲しい", "")]), ("左の男は笑い、右を見る", [("笑う", "")]), ("少しだけ微笑む", [("優しく微笑む", "少しだけ")]),
    ("怒っていない少年が立っている", []), ("泣くな、と励ます", []), ("笑顔ではなく真剣な顔", [("真剣", "")]),
    ("サングラスを外す", []), ("老人を助ける", []), ("真剣で斬りかかる", []), ("怒り肩の男", [])])
def test_natural_sentences(text, want):
    assert [(e["ja"][0], w) for e, w in df.find(text, FACES, VOCAB)] == want


def test_scenes():
    rows, names_ = df.load_scenes(), {e["ja"][0] for e in FACES if e["cat"] in df.EXPRS}
    assert {r["ja"] for r in rows} == names_  # 一覧に無い語も、載せ忘れも無い
    keys = [(r["head"], r["group"], r["ja"]) for r in rows]
    assert len(keys) == len(set(keys))
    size = {}
    for h, g, _ in keys:
        size[h, g] = size.get((h, g), 0) + 1
    assert len(size) >= 70 and {k: n for k, n in size.items() if not 5 <= n <= 12} == {}


def test_field_check_and_strip():
    df.check_field({"face": "つり目、あごひげ", "who": "男性"}, FACES)
    for bad in ({"face": "つり目、虹色のうろこ"}, {"face": "あごひげ", "who": "女性"}):
        with pytest.raises(ValueError):
            df.check_field(bad, FACES)
    assert df.without_expr("ものすごく怒って指をさす", FACES, VOCAB) == "指をさす"
    assert df.resolve({"who": "女性"}, df.find("あごひげの人", FACES), FACES)[0] == []


def test_no_weight_syntax():
    """丸括弧と角括弧は ComfyUI が強調の記号として読む。"""
    assert [e["ja"][0] for e in FACES if re.search(r"[()\[\]{}]", e["en"])] == []


def test_random_faces():
    a = df.random_faces(7, "女", FACES)
    assert a == df.random_faces(7, "女", FACES) != df.random_faces(8, "女", FACES)
    for g in df.ALWAYS:  # 4 枚とも、目・眉・輪郭・年齢・髪型が違う
        assert len({next(e["ja"][0] for e in f if e["group"] == g) for f in a}) == 4
    for seed in range(50):
        for sex, other in (("女", "男"), ("男", "女")):
            assert all(e["sex"] != other for f in df.random_faces(seed, sex, FACES) for e in f)


def test_every_word_is_found():
    """どの言い方も、そのまま書けば自分の項目に当たる。"""
    miss = [j for e in FACES for j in e["ja"] if all(h is not e for h, _ in df.find(j, FACES, VOCAB))]
    assert miss == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
