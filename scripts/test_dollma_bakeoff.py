"""dollma_bakeoff のグラフ組み立ての検査 (ComfyUI は呼ばない)。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dollma_bakeoff as b  # noqa: E402

JOB = {"name": "n", "ref": None, "prompt": "p", "negative": "q", "seed": 7}


def links_ok(g):
    return all(v[0] in g for n in g.values() for v in n["inputs"].values() if isinstance(v, list))


def test_words_only():
    g = b.anima_graph(JOB)
    assert "8" not in g and g["9"]["inputs"]["model"] == ["1", 0] and links_ok(g)


def test_with_reference():
    g = b.anima_graph({**JOB, "ref": "r.png", "lllite": "x.safetensors", "strength": 2.0, "w": 1232, "h": 848})
    assert g["9"]["inputs"]["model"] == ["8", 0] and links_ok(g)
    assert g["8"]["inputs"]["strength"] == 2.0 and g["8"]["inputs"]["end_percent"] == 1.0
    assert (g["6"]["inputs"]["width"], g["6"]["inputs"]["height"]) == (1232, 848)


def test_sdxl():
    g = b.sdxl_graph(JOB)
    assert links_ok(g) and g["9"]["inputs"]["positive"] == ["4", 0]
    g = b.sdxl_graph({**JOB, "ref": "r.png", "strength": 0.8})
    assert links_ok(g) and g["9"]["inputs"]["negative"] == ["8", 1] and g["8"]["inputs"]["strength"] == 0.8
