"""dollma_manga の検査。書いたものを失わないことを、壊しにいって確かめる。"""
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dollma_manga as m  # noqa: E402
import dollma_pose_tool as t  # noqa: E402
from test_dollma_yonkoma import call  # noqa: E402


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "DIR", str(tmp_path / "manga"))


@pytest.fixture
def pid():
    return m.new_project("題")["id"]


def edit(pid, kind, doc, why="", **kw):
    r = m.save(pid, kind, {**doc, **kw}, why)
    assert "conflict" not in r
    return m.read(pid, kind, doc["id"])[0]


def test_round_trip(pid):
    c = m.add(pid, "character")
    c = edit(pid, "character", c, name="ハル", age="17", design={"hair": "黒髪\n短い", "clothes": [{"when": "学校", "what": "学生服"}]})
    e = edit(pid, "episode", m.add(pid, "episode"), title="第1話", cast=[c["id"]], pages=[{"memo": "出会う"}, {"memo": ""}])
    p = edit(pid, "project", m.read(pid, "project", pid)[0], relations=[{"from": c["id"], "to": c["id"], "kind": "本人"}])
    o = m.open_project(pid)
    assert (o["project"], o["characters"], o["episodes"]) == (p, [c], [e])
    assert c["design"]["hair"] == "黒髪\n短い" and m.ID.fullmatch(c["design"]["clothes"][0]["id"]) and len({x["id"] for x in e["pages"]}) == 2


@pytest.mark.parametrize("change", [
    {"name": 3}, {"name": "あ" * 101}, {"kind": "知らない"}, {"design": []}, {"design": {"clothes": {}}},
    {"design": {"clothes": [{"id": "../../aa"}]}}, {"design": {"clothes": [{"id": "aaaaaaaa"}] * 2}}, {"format": 2}, {"rev": "1"}])
def test_bad_shape_is_refused_and_nothing_changes(pid, change):
    c = edit(pid, "character", m.add(pid, "character"), name="ハル")
    with pytest.raises(ValueError):
        m.save(pid, "character", {**c, **change})
    assert m.read(pid, "character", c["id"])[0] == c


def test_crash_while_writing(pid, monkeypatch):
    """本体か控えの差し替えで落ちても、最後に保存した内容が残る。"""
    c = edit(pid, "character", m.add(pid, "character"), name="保存済み")
    real = os.replace
    for stop in (".json.bak", ".json"):
        def boom(a, b, stop=stop):
            if str(b).endswith(stop) and "characters" in str(b):
                raise KeyboardInterrupt
            return real(a, b)
        monkeypatch.setattr(os, "replace", boom)
        with pytest.raises(KeyboardInterrupt):
            m.save(pid, "character", {**c, "name": "書きかけ"})
        monkeypatch.setattr(os, "replace", real)
        assert m.read(pid, "character", c["id"])[0] == c
    assert edit(pid, "character", c, name="続き")["name"] == "続き"  # 落ちた後も保存できる


@pytest.mark.parametrize("junk", [b"", b"{\"rev\": 1", b"\xff\xfe\x00", b"[]"])
@pytest.mark.parametrize("which", ["", ".bak"])
def test_one_broken_file_loses_nothing(pid, junk, which):
    c = m.add(pid, "character")
    for n in range(5):
        c = edit(pid, "character", c, name=f"{n} 回目")
    with open(m.path_of(pid, "character", c["id"]) + which, "wb") as f:
        f.write(junk)
    o = m.open_project(pid)
    assert o["characters"] == [c] and bool(o["notes"]) == (which == "")
    assert edit(pid, "character", c, name="直した")["name"] == "直した"
    assert not m.open_project(pid)["notes"]


def test_both_broken_can_be_restored(pid):
    c = m.add(pid, "character")
    c = edit(pid, "character", c, name="一")
    edit(pid, "character", c, "first", name="二")
    p = m.path_of(pid, "character", c["id"])
    for x in (p, p + ".bak"):
        with open(x, "wb") as f:
            f.write(b"x")
    o = m.open_project(pid)
    assert o["characters"] == [] and o["broken"][0]["id"] == c["id"]
    v = m.versions(pid, "character", c["id"])
    assert m.restore_version(pid, "character", c["id"], v[0]["name"])["name"] == "一"
    assert m.open_project(pid)["characters"][0]["name"] == "一"


def test_two_windows(pid):
    """後からの保存は断り、どちらの文章も残る。"""
    c = m.add(pid, "character")
    edit(pid, "character", c, name="窓 1")
    r = m.save(pid, "character", {**c, "name": "窓 2"})
    assert r["conflict"] and r["current"]["name"] == "窓 1" and m.read(pid, "character", c["id"])[0]["name"] == "窓 1"
    assert "窓 2" in [v["doc"]["name"] for v in m.versions(pid, "character", c["id"])]
    edit(pid, "character", r["current"], "conflict", name="窓 2")  # 自分の版を使う
    assert "窓 1" in [v["doc"]["name"] for v in m.versions(pid, "character", c["id"])]


def test_two_programs_at_once(pid):
    """別々のプログラムが同時に同じ版へ書いても、通るのは 1 つだけ。"""
    c = m.add(pid, "character")
    code = ("import sys,json;sys.path.insert(0,sys.argv[1]);import dollma_manga as m;m.DIR=sys.argv[2];"
            "d=json.loads(sys.stdin.read());print(int('conflict' in m.save(sys.argv[3],'character',d)))")
    ps = [subprocess.Popen([sys.executable, "-c", code, os.path.dirname(m.__file__), m.DIR, pid], stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE) for _ in range(4)]
    for n, p in enumerate(ps):
        p.stdin.write(json.dumps({**c, "name": f"窓 {n}"}).encode())
        p.stdin.close()
    assert sorted(int(p.stdout.read()) for p in ps) == [0, 1, 1, 1]
    [p.wait() for p in ps]
    seen = {v["doc"]["name"] for v in m.versions(pid, "character", c["id"])} | {m.read(pid, "character", c["id"])[0]["name"]}
    assert {f"窓 {n}" for n in range(4)} <= seen


def test_hundred_saves_keep_the_start(pid):
    c = edit(pid, "character", m.add(pid, "character"), name="直す前")
    for n in range(100):
        c = edit(pid, "character", c, "first" if not n else "", name=f"{n}")
    v = [x for x in m.versions(pid, "character", c["id"]) if x["doc"]["name"] == "直す前"]
    back = m.restore_version(pid, "character", c["id"], v[0]["name"])
    assert back["name"] == "直す前" and back["rev"] > c["rev"]
    assert "99" in [x["doc"]["name"] for x in m.versions(pid, "character", c["id"])]  # 戻す前の内容にも戻れる


def test_start_survives_many_cuts(pid):
    c = edit(pid, "character", m.add(pid, "character"), name="直す前")
    c = edit(pid, "character", c, "first", name="0")
    for n in range(m.KEEP + 10):
        c = edit(pid, "character", c, "pages", name=f"{n + 1}")
    assert "直す前" in [v["doc"]["name"] for v in m.versions(pid, "character", c["id"])]


def test_clock_goes_back(pid, monkeypatch):
    c = m.add(pid, "character")
    monkeypatch.setattr(m, "EVERY", 0)
    for n in range(m.KEEP + 2):
        c = edit(pid, "character", c, name=f"{n}")
    monkeypatch.setattr(m, "stamp", lambda: "20200101000000000")
    m.reject(pid, "character", {**c, "name": "断られた"})
    edit(pid, "character", c, name="次")
    v = [x["doc"]["name"] for x in m.versions(pid, "character", c["id"])]
    assert v[:2] == [c["name"], "断られた"]


def test_deleted_elsewhere_keeps_text(pid):
    c, e = m.add(pid, "character"), m.add(pid, "episode")
    m.delete(pid, "character", c["id"])
    assert m.save(pid, "character", {**c, "name": "書いていた"}) == {"gone": "character"}
    m.undelete(pid, "character", c["id"])
    assert "書いていた" in [v["doc"]["name"] for v in m.versions(pid, "character", c["id"])]
    m.delete(pid, "project", pid)
    assert m.save(pid, "episode", {**e, "title": "書いていた話"}) == {"gone": "project"}
    assert not os.path.exists(m.folder(pid))
    m.undelete(pid, "project", pid)
    assert "書いていた話" in [v["doc"]["title"] for v in m.versions(pid, "episode", e["id"])]


def test_restore_version_of_deleted_is_refused(pid):
    c = edit(pid, "character", m.add(pid, "character"), "first", name="最新")
    v, pv = m.versions(pid, "character", c["id"])[0]["name"], m.read(pid, "project", pid)[0]
    m.delete(pid, "character", c["id"])
    with pytest.raises(ValueError, match="ゴミ箱"):
        m.restore_version(pid, "character", c["id"], v)
    assert m.undelete(pid, "character", c["id"])["doc"] == c == m.undelete(pid, "character", c["id"])["doc"]  # 2 度目も成功
    edit(pid, "project", pv, "first", title="改")
    v = m.versions(pid, "project", pid)[0]["name"]
    m.delete(pid, "project", pid)
    with pytest.raises(ValueError, match="ゴミ箱"):
        m.restore_version(pid, "project", pid, v)
    assert m.undelete(pid, "project", pid) == {} == m.undelete(pid, "project", pid)
    assert m.open_project(pid)["project"]["title"] == "改"


def test_order_does_not_change_by_editing(pid):
    es = [edit(pid, "episode", m.add(pid, "episode"), title=f"第{n}話") for n in range(1, 4)]
    os.remove(m.path_of(pid, "episode", es[0]["id"]))  # 作成日時が変わっても
    m.store(m.path_of(pid, "episode", es[0]["id"]), es[0])
    edit(pid, "episode", es[0], title="第1話 改")
    assert [e["title"] for e in m.open_project(pid)["episodes"]] == ["第1話 改", "第2話", "第3話"]


def test_same_content_again_is_not_a_conflict(pid):
    c = m.add(pid, "character")
    r = m.save(pid, "character", {**c, "name": "返事が届かなかった"})
    assert m.save(pid, "character", {**c, "name": "返事が届かなかった"})["rev"] == r["rev"]


def test_half_moved(pid, monkeypatch):
    c = edit(pid, "character", m.add(pid, "character"), name="甲")
    real, p = os.replace, m.path_of(pid, "character", c["id"])

    def stop(error):
        def f(a, b):
            if str(a) == p + ".bak":
                raise error
            return real(a, b)
        return f
    monkeypatch.setattr(os, "replace", stop(OSError("失敗")))
    with pytest.raises(OSError):
        m.delete(pid, "character", c["id"])
    assert os.path.exists(p) and m.trash(pid) == []  # 失敗したら元のまま
    monkeypatch.setattr(os, "replace", stop(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        m.delete(pid, "character", c["id"])
    monkeypatch.setattr(os, "replace", real)
    o = m.open_project(pid)  # 途中で落ちても、どちらか片方にだけ出る
    assert o["characters"] == [] and [x["title"] for x in o["trash"]] == ["甲"]
    assert m.undelete(pid, "character", c["id"])["doc"] == c


BROWSER = next((p for p in ("C:/Program Files/Google/Chrome/Application/chrome.exe",
                            "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe") if os.path.exists(p)), None)


@pytest.mark.skipif(not (BROWSER and shutil.which("node")), reason="ブラウザか node が無い")
def test_screen(tmp_path):
    """実際のブラウザで画面を操作する (dollma_manga_ui.mjs)。"""
    srv = ThreadingHTTPServer(("127.0.0.1", 0), t.handler(SimpleNamespace(painter=SimpleNamespace(state="停止中"))))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        r = subprocess.run(["node", os.path.join(os.path.dirname(m.__file__), "dollma_manga_ui.mjs"), BROWSER,
                            f"http://127.0.0.1:{srv.server_port}", str(tmp_path)], capture_output=True, timeout=100)
    finally:
        srv.shutdown()
    out = r.stdout.decode("utf-8", "replace")
    print(out, r.stderr.decode("utf-8", "replace"))
    assert r.returncode == 0 and "NG の数 0" in out


def test_versions_by_time(pid, monkeypatch):
    c = m.add(pid, "character")
    monkeypatch.setattr(m, "EVERY", 0)
    for n in range(m.KEEP + 5):
        c = edit(pid, "character", c, name=f"{n}")
    assert len(m.versions(pid, "character", c["id"])) == m.KEEP


def test_delete_and_undelete_keep_links(pid):
    a, b = (edit(pid, "character", m.add(pid, "character"), name=n) for n in ("甲", "乙"))
    e = edit(pid, "episode", m.add(pid, "episode"), title="話", cast=[a["id"], b["id"]])
    p = edit(pid, "project", m.read(pid, "project", pid)[0], relations=[{"from": a["id"], "to": b["id"], "kind": "友達"}],
             characters=[b["id"], a["id"]])
    edit(pid, "character", b, name="改名")
    assert [x["name"] for x in m.open_project(pid)["characters"]] == ["改名", "甲"]
    m.delete(pid, "character", b["id"])
    m.delete(pid, "episode", e["id"])
    o = m.open_project(pid)
    assert [x["name"] for x in o["characters"]] == ["甲"] and o["episodes"] == [] and o["project"] == p
    assert {(x["kind"], x["title"]) for x in o["trash"]} == {("character", "改名"), ("episode", "話")}
    m.undelete(pid, "character", b["id"])
    m.undelete(pid, "episode", e["id"])
    o = m.open_project(pid)
    assert [x["name"] for x in o["characters"]] == ["改名", "甲"] and o["episodes"] == [e] and o["trash"] == []


def test_old_project_file_does_not_hide_new_episode(pid):
    p = m.read(pid, "project", pid)[0]
    a = m.add(pid, "episode")
    edit(pid, "project", p, "first", episodes=[a["id"]], title="後")
    b = m.add(pid, "episode")
    old = m.versions(pid, "project", pid)[0]
    m.restore_version(pid, "project", pid, old["name"])
    o = m.open_project(pid)
    assert o["project"]["title"] == "題" and {x["id"] for x in o["episodes"]} == {a["id"], b["id"]}


def test_copy_and_delete_project(pid):
    c = edit(pid, "character", m.add(pid, "character"), name="甲")
    d = m.copy_project(pid)
    assert d["id"] != pid and m.open_project(d["id"])["characters"] == [c]
    edit(d["id"], "character", c, name="写しだけ")
    assert m.open_project(pid)["characters"] == [c]
    x = m.add(pid, "character", c["id"])
    assert x["name"] == "甲 の写し" and x["id"] != c["id"]
    m.delete(pid, "project", pid)
    assert [r["id"] for r in m.projects()["projects"]] == [d["id"]] and [r["id"] for r in m.projects()["trash"]] == [pid]
    m.undelete(pid, "project", pid)
    assert len(m.open_project(pid)["characters"]) == 2


def test_images(pid):
    def b64(img, kind="PNG"):
        f = io.BytesIO()
        img.save(f, kind)
        return base64.b64encode(f.getvalue()).decode()
    i = m.api("image", {"project": pid, "data": b64(m.Image.new("RGB", (3000, 1500), "red"), "JPEG")})["id"]
    assert m.Image.open(m.image_path(pid, i)).size == (2400, 1200)
    c = edit(pid, "character", m.add(pid, "character"), art={"face": i})
    assert m.projects()["projects"][0]["cover"] == i  # 表紙を決めていなければ最初のキャラの顔
    d = m.copy_project(pid)
    assert os.path.exists(m.image_path(d["id"], c["art"]["face"]))
    gray = m.api("image", {"project": pid, "data": b64(m.Image.new("I;16", (8, 8), 128 * 256))})["id"]
    assert m.Image.open(m.image_path(pid, gray)).getpixel((0, 0)) == (128, 128, 128)
    for bad in ("", "あ", base64.b64encode(b"<svg/>").decode(), None):
        with pytest.raises(ValueError):
            m.api("image", {"project": pid, "data": bad})


@pytest.mark.parametrize("bad", ["", "../../aa", "AAAAAAAA", "aaaaaaaa/", None, 3, "aaaaaaa"])
def test_ids_cannot_leave_the_folder(pid, bad):
    for name, s in (("open", {"project": bad}), ("delete", {"project": pid, "kind": "character", "id": bad}),
                    ("versions", {"project": pid, "kind": "episode", "id": bad}),
                    ("restore", {"project": pid, "kind": "project", "id": pid, "name": bad}),
                    ("undelete", {"project": bad, "kind": "project", "id": bad})):
        with pytest.raises(ValueError):
            m.api(name, s)


def test_http(pid):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), t.handler(SimpleNamespace()))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    try:
        assert call(base + "/manga")[0] == 200
        assert json.loads(call(base + "/api/manga/open", {"project": pid})[1])["project"]["title"] == "題"
        assert call(base + "/api/manga/save", {"project": pid, "kind": "character"})[0] == 400
        assert call(base + "/api/manga/none", {})[0] == 404
        assert call(base + "/api/manga/list", {}, Origin="http://evil.example")[0] == 403
    finally:
        srv.shutdown()
