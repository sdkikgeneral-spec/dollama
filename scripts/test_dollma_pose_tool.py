"""dollma_pose_tool の検査 (研究機と LLM は使わない)。"""
import json
import os
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dollma_pose as dp  # noqa: E402
import dollma_pose_tool as t  # noqa: E402

need = pytest.mark.skipif(not os.path.exists(os.path.join(dp.DOLL, "base.obj")), reason="人形の素材が無い")
POSES, VOCAB = t.load_poses(), t.pc.load_vocab()


@need
def test_poses_cover_library():
    names = [n for n, _ in POSES]
    assert len(names) == len(set(names))
    assert set(names) == set(dp.library()) | {f"ref{i}" for i in range(1, 9)} | {f"ex{i + 1}" for i in range(len(t.extra.POSES))}


@pytest.mark.parametrize("text,want", [
    ("真上から見た寝姿", {"pitch": 80}), ("少し下から", {"pitch": -12}), ("後ろ姿、あおり", {"yaw": 180, "pitch": -28}),
    ("横から、上半身", {"yaw": 90, "frame": "上半身"}), ("立つ", {})])
def test_camera_from(text, want):
    assert t.camera_from(text) == want


def test_choose_uses_llm_then_fills():
    order = t.rank("立つ", POSES, VOCAB)
    assert t.choose("立つ", POSES, VOCAB, lambda *_: [5, 5, 999])[0] == order[4]
    out = t.choose("土下座して謝る", POSES, VOCAB, lambda *_: 1 / 0)
    assert len(set(out)) == 6 and "drednicolson_prostrate" in out


def test_build_prompt():
    s = {"who": "男性", "yaw": 180, "pitch": -28, "frame": "全身", "hand_r": "握る", "hand_look": "骨ばった手", "look": "armor"}
    p = t.build_prompt(s, "A man stands.", ["1girl", "standing", "from_above"], dp.hand_shapes(), "from behind")
    assert "1boy, solo, armor" in p and "1girl" not in p and "from above" not in p
    assert "from behind, from below" in p and "His right hand: clenched fist." in p and "bony" in p and "safe" in p


@pytest.fixture(scope="module")
def server():
    app = t.App("使わない")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), t.handler(app))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def post(url, body, kind="application/json"):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": kind})) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


@need
def test_http(server):
    s = {"base": "callharvey3d_standingnatural", "edits": "左肘を30°曲げる", "hand_r": "ピース"}
    code, png = post(server + "/api/doll", s)
    assert code == 200 and png[:4] == b"\x89PNG"
    code, body = post(server + "/api/doll", {**s, "edits": "左耳を3°曲げる"})
    assert code == 400 and "耳" in json.loads(body)["error"]
    assert post(server + "/api/doll", s, "text/plain")[0] == 415
    assert post(server + "/api/paint", s)[0] == 400  # 研究機が止まっている
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(server + "/out/..%2f..%2fx/1.png")


@need
def test_rejects_other_sites(server):
    def code(path, body=None, **h):
        try:
            return urllib.request.urlopen(urllib.request.Request(server + path, body, h)).status
        except urllib.error.HTTPError as e:
            return e.code
    port = server.rsplit(":", 1)[1]
    js = {"Content-Type": "application/json"}
    assert code("/api/status") == code("/api/status", Host=f"localhost:{port}") == 200
    assert code("/api/status", Host=f"evil.example:{port}") == code("/", Host="127.0.0.1") == 403
    assert code("/api/stop", b"{}", Host=f"evil.example:{port}", **js) == 403
    assert code("/api/stop", b"{}", Origin="http://evil.example", **js) == code("/api/stop", b"{}", Origin="null", **js) == 403
    assert code("/api/stop", b"{}", Origin=server, **js) == 200


@need
def test_paint_accepts_only_one(monkeypatch):
    """同時に 2 件押されても 1 件だけ通す (2026-12-27 に元図が混ざった)。"""
    app = t.App("使わない")
    app.painter.state = "準備完了"
    hold = threading.Event()
    monkeypatch.setattr(app, "_run", lambda *a: hold.wait(10))
    res = []

    def push():
        try:
            res.append(app.paint({"base": "callharvey3d_standingnatural"})["id"])
        except ValueError:
            res.append(None)
    ts = [threading.Thread(target=push) for _ in range(3)]
    [x.start() for x in ts]
    [x.join() for x in ts]
    hold.set()
    assert sum(r is not None for r in res) == 1


def test_build_prompt_face():
    face = {"look": "upturned eyes, long hair", "tags": ["long_hair", ":3"], "expr": "Facial expression: wide eyes, open mouth.",
            "hair": True}
    p = t.build_prompt({"look": "short hair, armor"}, "A woman stands.", ["standing"], {}, "facing viewer", face)
    assert "1girl, solo, upturned eyes, long hair, armor," in p and "short hair" not in p
    assert "long hair, :3, standing" in p and p.endswith("Facial expression: wide eyes, open mouth. A woman stands.")


@need
def test_prompts_faces(monkeypatch):
    app = t.App("使わない")
    monkeypatch.setattr(t.pc, "ask", lambda *a: ('{"caption":"A person stands.","tags":["standing","angry"]}',))
    s = {"base": "callharvey3d_standingnatural", "text": "立って怒る", "face_auto": True}
    out = app.prompts(s, 5, 4)
    assert len({p for p, _, _ in out}) == len({f for _, f, _ in out}) == 4 and out == app.prompts(s, 5, 4)
    assert all("Facial expression" in p for p, _, _ in out)
    # 出てきた顔の名前をそのまま欄に入れると、同じ顔立ちの文面になる
    again = app.prompts({**s, "face_auto": False, "face": out[2][1]}, 5, 1)[0]
    assert again == out[2]
    # 表情を選んだら、LLM が足した別の表情のタグは残さない
    p = app.prompts({**s, "face_auto": False, "expr": "苦笑い"}, 5, 1)[0][0]
    assert "angry" not in p.split(". ")[0]
    # 語彙に当たらない感情は、LLM のタグを残す。打ち消した感情は残さない
    assert "angry" in app.prompts({"base": s["base"], "text": "腕を組む"}, 5, 1)[0][0]
    assert "angry" not in app.prompts({"base": s["base"], "text": "怒っていない少年が立つ"}, 5, 1)[0][0]


@need
@pytest.mark.skipif(not os.path.isdir(t.dh.FOLDER), reason="頭の形の部品が無い")
def test_run_uses_head_per_image(monkeypatch, tmp_path):
    """頭の形が違う絵には、それぞれの元図を別の名前で送る。"""
    app = t.App("使わない")
    monkeypatch.setattr(t, "OUT", str(tmp_path))
    monkeypatch.setitem(t.SIZES, "正方形", (256, 256))
    app.painter.state, sent, used = "準備完了", {}, []
    monkeypatch.setattr(app.painter, "upload", lambda name, png: sent.setdefault(name, png) and name)
    monkeypatch.setattr(app.painter, "paint", lambda job: used.append(job["ref"]) or b"png")
    s = {"base": "callharvey3d_standingnatural", "frame": "顔", "size": "正方形", "seed": 5, "n": 4, "face_auto": True}
    job = app.paint(s)
    for _ in range(300):
        if job["done"]:
            break
        t.time.sleep(.1)
    assert job["done"] and not job["error"] and len(used) == 4
    assert len(set(used)) == 4 == len(set(sent.values()))
    # 頭の形を使った後でも、指定なしの図は元と同じ
    assert app.png(s, (256, 256)) == t.App("使わない").png(s, (256, 256))


def test_esc():
    assert t.esc("gloom (expression)") == r"gloom \(expression\)" == t.esc(t.esc("gloom (expression)"))


@need
def test_paint_limits():
    app = t.App("使わない")
    for bad in ({"n": 5}, {"n": -1}, {"expr": "無い表情"}):
        with pytest.raises(ValueError):
            app.paint({"base": "callharvey3d_standingnatural", **bad})


@need
def test_facing():
    st, s = t.Stage(), {"base": "callharvey3d_standingnatural"}
    assert [st.facing({**s, "yaw": y}) for y in (0, 90, 180, -90)] == [
        "facing viewer", "from side", "from behind", "from side"]


@need
def test_frames_and_size():
    st = t.Stage()
    for f in t.FRAMES:
        assert np.asarray(st.draw({"base": "callharvey3d_standingnatural", "frame": f}, (96, 96))).max() > 60
    assert st.auto_size({"base": "callharvey3d_standingnatural"}) == "縦"
    assert st.auto_size({"base": "punkduck_freestyle01", "yaw": -20}) == "横"
