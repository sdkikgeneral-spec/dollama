"""dollma_prompt_compiler の純関数と語彙集の検査 (LLM は呼ばない)。"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dollma_prompt_compiler as pc  # noqa: E402

VOCAB = pc.load_vocab()


def names(text):
    return [e["ja"][0] for e in pc.lookup(text, VOCAB)]


def test_vocab_size_and_unique():
    assert len(VOCAB) >= 330  # 表情は face_vocab.tsv へ移した
    ja = [j for e in VOCAB for j in e["ja"]]
    assert len(ja) == len(set(ja)) and all(ja)
    assert all(e["en"] for e in VOCAB)


@pytest.mark.skipif(not os.path.exists(pc.TAGS), reason="selected_tags.csv が無い")
def test_vocab_tags_exist():
    known = pc.load_tags()
    assert [t for e in VOCAB for t in e["tags"] if t not in known] == []


def test_lookup_prefers_longest():
    # 「走りながら振り返る」は 1 語として引き、「振り返る」を二重に引かない
    assert names("走りながら振り返る") == ["走りながら振り返る"]


def test_lookup_order_and_multiple():
    assert names("しゃがんで靴ひもを結ぶ、少し下から") == ["しゃがむ", "靴ひもを結ぶ", "少し下から"]


def test_lookup_conjugated():
    assert names("壁にもたれて腕を組み、横目で見る") == ["壁にもたれる", "腕を組む", "横目で見る"]
    assert names("片膝をついて") == ["片膝をつく"]
    assert names("机に突っ伏して寝ている") == ["机に突っ伏す", "眠る"]


def test_variants_short_and_suru():
    assert pc.variants("怒る") == ["怒る", "怒りながら", "怒り、", "怒って", "怒った"] and pc.variants("悩む")[3:] == ["悩んで", "悩んだ"]
    assert "ぎくりとして" in pc.variants("ぎくりとする") and pc.variants("する") == ["する"]


def test_lookup_none():
    assert names("xyz") == []


def test_parse_json():
    assert pc.parse_json('x {"caption":"a","tags":["b"]} y') == {"caption": "a", "tags": ["b"]}
    for bad in ("", "{", '{"caption":"","tags":[]}', '{"caption":"a"}', '{"caption":"a","tags":"b"}'):
        assert pc.parse_json(bad) is None


def test_merge_tags():
    hits = pc.lookup("しゃがむ", VOCAB)
    kept, dropped = pc.merge_tags(["From Below", "squatting", "no_such_tag"], hits, {"from_below", "squatting"})
    assert kept == ["squatting", "from_below"]
    assert dropped == ["no_such_tag"]


def test_build_user_lists_hits():
    s = pc.build_user("しゃがむ", pc.lookup("しゃがむ", VOCAB))
    assert "must express" in s and "squatting low" in s
    assert "must express" not in pc.build_user("しゃがむ", [])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
