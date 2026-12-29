"""dollma_yonkoma の検査 (LLM と研究機は使わない)。"""
import copy
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dollma_pose_tool as t  # noqa: E402
import dollma_yonkoma as y  # noqa: E402

CAST = [{"name": "先輩", "kind": "男性", "look": "短髪", "look_en": "short hair"}, {"name": "猫", "kind": "動物", "look": ""}]


def panel(k, line="どうも"):
    return {"place": "学校の廊下", "shot": "全身", "people": [{"who": "先輩", "action": f"動作{k}", "expression": "笑う"}],
            "lines": [{"who": "先輩", "kind": "セリフ", "text": line}]}


def koma(**kw):
    return {"neta": "ネタ", "cast": copy.deepcopy(CAST), "ochi": "オチ", "title": "題", "panels": [panel(k) for k in range(4)], **kw}


def fields(k):
    return {(x["panel"], x["field"]) for x in y.normalize(k)["issues"]}


def test_clean_has_no_issue():
    assert fields(koma()) == set()


def test_check_finds_each_problem():
    k = koma()
    k["panels"][0]["place"] = "1"
    k["panels"][1]["people"].append(dict(k["panels"][1]["people"][0], action="別"))
    k["panels"][2]["people"][0]["action"] = "動作1"
    k["panels"][3]["people"][0]["action"] = " "
    k["panels"][3]["lines"] = [{"who": "猫", "kind": "セリフ", "text": "あ" * 21}, {"who": "猫", "kind": "心の声", "text": "（にゃ）"}]
    assert fields(k) == {(0, "place"), (1, "people"), (2, "people.0.action"), (3, "people.0.action"), (3, "lines.0.text"),
                         (3, "lines.1.text")}


def test_check_punchline_cast():
    assert fields(koma(ochi="猫が寝ていた")) == {(3, "people")}
    assert fields(koma(ochi="先輩が寝ていた")) == set()


@pytest.mark.parametrize("change", [
    lambda k: k["panels"].pop(), lambda k: k["panels"][0]["people"][0].update(who="知らない人"),
    lambda k: k["panels"][0].update(shot="遠く"), lambda k: k["panels"][0].update(place=3), lambda k: k.update(neta=" "),
    lambda k: k["cast"].append(dict(CAST[0])), lambda k: k.update(cast=[]), lambda k: k.update(id="../x")])
def test_normalize_rejects(change):
    k = koma()
    change(k)
    with pytest.raises(ValueError):
        y.normalize(k)


def test_compose_keeps_punchline_and_retries_once():
    calls = []

    def ask(system, user, fmt, seed=1, **kw):
        calls.append(user)
        ps = [panel(k) for k in range(4)]
        if len(calls) == 1:
            ps[0]["place"] = "1"
        return {"title": "題", "panels": ps}
    k = y.compose("ネタ", y.clean_cast(CAST), "先輩が迷子だった", ask=ask)
    assert len(calls) == 2 and "場所が書かれていない" in calls[1] and all("先輩が迷子だった" in c for c in calls)
    assert k["ochi"] == "先輩が迷子だった" and not k["issues"] and k["retried"] == 1


def test_compose_shortens_only_the_line():
    def ask(system, user, fmt, seed=1, **kw):
        if "texts" in fmt["properties"]:
            return {"texts": ["1: 短い"]}
        return {"title": "題", "panels": [panel(k, "あ" * 25 if k == 2 else "そのまま") for k in range(4)]}
    k = y.compose("ネタ", y.clean_cast(CAST), "オチ", ask=ask)
    assert [p["lines"][0]["text"] for p in k["panels"]] == ["そのまま", "そのまま", "短い", "そのまま"] and not k["issues"]


def test_compose_shows_what_is_left():
    k = y.compose("ネタ", y.clean_cast(CAST), "オチ",
                  ask=lambda *a, **kw: {"title": "題", "panels": [dict(panel(k), place="1") for k in range(4)]})
    assert len(k["issues"]) == 4


def test_redo_keeps_edited_fields_and_other_panels():
    k = koma()
    k["panels"][1]["locks"] = ["people.0.action", "lines.0.text"]
    k["panels"][1]["people"][0]["action"] = "手で直した"
    k["panels"][1]["lines"][0]["text"] = "これは残す"
    new = {"place": "屋上", "shot": "顔", "people": [{"who": "猫", "action": "寝る", "expression": "眠い"}], "lines": []}
    r = y.redo(k, 1, ask=lambda *a, **kw: copy.deepcopy(new))
    p = r["panels"][1]
    assert (p["place"], p["shot"]) == ("屋上", "顔") and p["lines"] == k["panels"][1]["lines"]
    assert {x["who"]: x["action"] for x in p["people"]} == {"先輩": "手で直した", "猫": "寝る"}
    assert p["locks"] == ["people.0.action", "lines.0.text"]
    before = y.normalize(k)
    assert all(r["panels"][i] == before["panels"][i] for i in (0, 2, 3))


def test_redo_matches_people_by_name():
    k = koma()
    k["panels"][1]["people"].append({"who": "猫", "action": "手で直した", "expression": "眠い"})
    k["panels"][1]["locks"] = ["people.1.action"]
    rows = [{"who": "猫", "action": "走る", "expression": "怒る"}, {"who": "先輩", "action": "跳ぶ", "expression": "笑う"}]
    p = y.redo(k, 1, ask=lambda *a, **kw: dict(panel(9), people=copy.deepcopy(rows)))["panels"][1]
    assert p["people"] == [rows[1], dict(rows[0], action="手で直した")] and p["locks"] == ["people.1.action"]


def test_failed_fix_keeps_first_draft():
    def ask(*a, n=[0], **kw):
        n[0] += 1
        if n[0] > 1:
            raise ValueError("時間切れ")
        return {"title": "題", "panels": [dict(panel(k), place="1") for k in range(4)]}
    assert len(y.compose("ネタ", y.clean_cast(CAST), "オチ", ask=ask)["issues"]) == 4


def test_broken_reply_is_explained(monkeypatch):
    monkeypatch.setattr(y, "ideas", lambda *a, **kw: {}["ideas"])
    with pytest.raises(ValueError, match="形が崩れ"):
        y.api("ideas", {"neta": "ネタ", "cast": CAST})


def test_place_and_dots():
    for bad in ("場所1", "コマ1", "1コマ目", "起"):
        k = koma()
        k["panels"][0]["place"] = bad
        assert (0, "place") in fields(k), bad
    assert y.text("え...と") == "え…と"


def test_translate_only_missing():
    c = y.translate(y.clean_cast(CAST), ask=lambda *a, **kw: pytest.fail("英訳は要らない"))
    assert c[0]["look_en"] == "short hair"
    c = y.translate(y.clean_cast([{"name": "A", "kind": "女性", "look": "着物"}]), ask=lambda *a, **kw: {"looks": ["1: kimono"]})
    assert c[0]["look_en"] == "kimono"


def test_ollama_down(monkeypatch):
    monkeypatch.setattr(y, "URL", "http://127.0.0.1:9/api/chat")
    with pytest.raises(ValueError, match="Ollama"):
        y.ask("a", "b", {})


def test_cells_and_columns():
    assert y.cells("え！？12時と345") == ["え", "！？", "12", "時", "と", "3", "4", "5"]
    s = "これは、とても長いセリフなので、きっと折り返す。"
    cols = y.columns(s, 6)
    assert "".join("".join(c) for c in cols) == s and all(c[0][0] not in y.NO_HEAD for c in cols)


def ink(c):
    """文字を置いたときの、黒の重心と縦横の広がり (1 マス = 1)。"""
    img = y.Image.new("L", (300, 300), 255)
    y.glyph(img, c, 100, 100, 100)
    ys, xs = np.nonzero(np.asarray(img) < 128)
    return (xs.mean() - 100) / 100, (ys.mean() - 100) / 100, np.ptp(xs) / 100, np.ptp(ys) / 100


def test_vertical_glyphs():
    for c in "ー〜…—":
        assert ink(c)[3] > 2 * ink(c)[2], c  # 縦に長い
    for c in "、。":
        assert ink(c)[0] > 0.5 and ink(c)[1] < 0.5, c  # 右上
    assert ink("っ")[0] > 0.5
    for c in ("！？", "12"):
        assert ink(c)[2] <= 1.05, c  # 1 マスに入る


@pytest.mark.parametrize("a,b", [("あ", "い"), ("あ" * 20, "い" * 20), ("ー！？12っ、。…〜" * 2, "「う」" * 6), ("あ" * 60, "い" * 60)])
def test_balloons_stay_inside(monkeypatch, a, b):
    boxes, real = [], y.balloon
    monkeypatch.setattr(y, "balloon", lambda *x: boxes.append(real(*x)) or boxes[-1])
    p = panel(0)
    p["people"].append({"who": "猫", "action": "長い動作の説明" * 8, "expression": "眠い"})
    p["lines"] = [{"who": "先輩", "kind": "セリフ", "text": a}, {"who": "猫", "kind": "心の声", "text": b}]
    y.draw_panel(p, 900, 600)
    first, second = boxes
    assert second[2] < first[0]  # 先のセリフが右で、重ならない
    for x in boxes:
        assert x[0] >= 10 and x[2] <= 890 and x[1] >= 40 and x[3] <= 372 and x[3] > x[1]


@pytest.mark.parametrize("kind", y.VOICES)
@pytest.mark.parametrize("n", [1, 6, 15, 17, 20, 40])
def test_text_does_not_touch_outline(monkeypatch, kind, n):
    def ink_of(skip):  # skip = 文字を置かず輪郭だけ
        img = y.Image.new("L", (900, 600), 255)
        with monkeypatch.context() as m:
            if skip:
                m.setattr(y, "glyph", lambda *a: None)
            y.balloon(img, {"who": "先輩", "kind": kind, "text": "国" * n}, 800, 60, 400, 290)
        return np.asarray(img) < 128
    shape, both = ink_of(True), ink_of(False)
    ys, xs = np.nonzero(both & ~shape)
    grown = np.zeros_like(shape)
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            grown |= np.roll(np.roll(shape, dy, 0), dx, 1)
    assert len(ys) and not grown[ys, xs].any()


def test_save_load(tmp_path):
    a, b = y.save(koma(), str(tmp_path)), y.save(koma(), str(tmp_path))
    assert a["id"] != b["id"] and y.load(a["id"], str(tmp_path)) == a
    assert os.path.exists(tmp_path / a["id"] / "name.png")
    a["title"] = "変えた"
    assert y.save(a, str(tmp_path))["id"] == a["id"] and y.load(a["id"], str(tmp_path))["title"] == "変えた"
    assert [x["id"] for x in y.saved(str(tmp_path))] == [b["id"], a["id"]]


def test_neta_sets():
    for name in ("判定", "予備"):
        rows = y.load_neta(name)
        assert len(rows) == 10 and sum(bool(r["ochi"]) for r in rows) == 5
        assert any(c["kind"] == "動物" for r in rows for c in r["cast"])
    assert len(y.load_neta("調整")) == 6


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(y, "OUT", str(tmp_path))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), t.handler(SimpleNamespace()))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def call(url, body=None, **head):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data, {"Content-Type": "application/json", **head})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_http(server):
    assert call(server + "/koma")[0] == 200
    code, body = call(server + "/api/koma/save", {"koma": koma()})
    name = json.loads(body)["id"]
    assert code == 200 and call(f"{server}/koma_out/{name}/name.png")[1][:4] == b"\x89PNG"
    assert json.loads(call(server + "/api/koma/load", {"id": name})[1])["title"] == "題"
    assert call(f"{server}/koma_out/{name}/koma.json")[0] == 404 and call(server + "/koma_out/../name.png")[0] == 404
    assert call(server + "/api/koma/load", {"id": "../../x"})[0] == 400 and call(server + "/api/koma/none", {})[0] == 404
    assert call(server + "/api/koma/save", {"koma": koma()}, Origin="http://evil.example")[0] == 403


def test_http_tells_llm_is_down(server, monkeypatch):
    monkeypatch.setattr(y, "URL", "http://127.0.0.1:9/api/chat")
    code, body = call(server + "/api/koma/ideas", {"neta": "ネタ", "cast": CAST})
    assert code == 400 and "Ollama" in json.loads(body)["error"]


@pytest.mark.parametrize("extra,started", [([], 1), (["--no-start"], 0)])
def test_no_start(monkeypatch, extra, started):
    n = []

    class Srv:
        def __init__(self, *a):
            pass

        def serve_forever(self):
            raise KeyboardInterrupt
    monkeypatch.setattr(t, "ThreadingHTTPServer", Srv)
    monkeypatch.setattr(t, "App", lambda host: SimpleNamespace(painter=SimpleNamespace(start=lambda: n.append(1), stop=lambda: None)))
    monkeypatch.setattr(sys, "argv", ["x", "--no-browser", *extra])
    t.main()
    assert len(n) == started
