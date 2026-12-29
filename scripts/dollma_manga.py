"""漫画のプロジェクト (キャラ・背景・相関・話) の保存と読み込み (src/prompts/15-manga-project.md)。

画面: python scripts/dollma_pose_tool.py --no-start  → http://127.0.0.1:8765/manga
データの形は docs/manga-mode-design.md「データの置き方」。書いたものを失わないことを最優先にする。
"""
import base64
import contextlib
import copy
import io
import json
import msvcrt
import os
import re
import secrets
import shutil
import threading
import time

from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "data", "manga")
FORMAT = 1
ID = re.compile(r"[0-9a-z]{8}")
KEEP = 30        # ファイルごと・理由ごとに残す前の版の数 (理由で分けないと「直し始める前」が押し出される)
EVERY = 600      # 直し続けているとき、前の版を残す間隔 (秒)
FOLDER = {"character": "characters", "episode": "episodes"}
KINDS = ("女性", "男性", "動物・その他")
FORMS = ("ページ漫画", "4 コマ")
SIDES = ("左", "右")
REASONS = {"first": "直し始める前", "timer": "途中", "pages": "行・ページを減らす前、絵を替える前", "restore": "前の版に戻す前",
           "conflict": "別の窓の内容を上書きする前", "rejected": "保存できなかった内容", "broken": "壊れたファイル"}


def new_id():
    return "".join(secrets.choice("0123456789abcdefghijklmnopqrstuvwxyz") for _ in range(8))


# ---- 形 ----
# 数 = その字数までの文字 / tuple = 選択肢 / dict = 入れ子 / [dict] = id 付きの行 / "ids" = id の並び / "any" = そのまま持つ行

SPEC = {
    "project": {
        "title": 100, "genre": 100, "cover": "id", "world": {"view": 20000, "era": 5000, "rules": 20000},
        "relations": [{"from": "id", "to": "id", "kind": 200, "call": 100, "note": 2000}],
        "characters": "ids", "episodes": "ids"},
    "character": {
        "name": 100, "yomi": 100, "aliases": 300, "kind": KINDS, "age": 50,
        "art": {"face": "id", "front": "id", "side": "id", "back": "id"},
        "design": {"hair": 500, "eyes": 500, "face": 500, "body": 500, "clothes": [{"when": 100, "what": 1000}],
                   "items": 500, "en": 2000},
        "traits": {"personality": 5000, "good": 2000, "bad": 2000, "habit": 2000},
        "speech": {"first": 100, "ending": 300, "phrase": 500, "examples": 5000},
        "story": {"past": 20000, "goal": 5000, "secret": 5000}, "other": 20000},
    "episode": {
        "title": 100, "kind": FORMS, "first_side": SIDES, "cast": "ids", "story": 50000, "reveal": "ids",
        "pages": [{"memo": 5000, "panels": "any"}]},
}


def shape(spec, x, where=""):
    """決まった形にそろえる。欠けた欄は空で補い、長すぎ・種類違いは黙って削らず断る。"""
    if isinstance(spec, dict):
        x = {} if x is None else x
        if not isinstance(x, dict):
            raise ValueError(f"形が違う: {where}")
        return {k: shape(v, x.get(k), f"{where}.{k}" if where else k) for k, v in spec.items()}
    if isinstance(spec, tuple):
        if x is not None and x not in spec:
            raise ValueError(f"選べない値: {where}")
        return spec[0] if x is None else x
    if spec == "id":
        return "" if x in (None, "") else check_id(x)
    if isinstance(spec, int):
        if x is None:
            return ""
        if not isinstance(x, str):
            raise ValueError(f"文字でない: {where}")
        if len(x) > spec:
            raise ValueError(f"長すぎる ({len(x)} 字・{spec} 字まで): {where}")
        return x
    x = [] if x is None else x
    if not isinstance(x, list) or len(x) > 1000:
        raise ValueError(f"形が違う: {where}")
    if spec == "ids":
        return list(dict.fromkeys(check_id(i) for i in x))
    if spec == "any":
        if not all(isinstance(i, dict) for i in x):
            raise ValueError(f"形が違う: {where}")
        return x
    rows = []
    for n, r in enumerate(x):
        if not isinstance(r, dict):
            raise ValueError(f"形が違う: {where}")
        rows.append({"id": check_id(r["id"]) if r.get("id") else new_id(), **shape(spec[0], r, f"{where}[{n}]")})
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"同じ番号の行がある: {where}")
    return rows


def check_id(x):
    if not isinstance(x, str) or not ID.fullmatch(x):
        raise ValueError("番号の形が正しくない")
    return x


def tidy(kind, doc):
    if not isinstance(doc, dict):
        raise ValueError("形が違う")
    if doc.get("format", FORMAT) != FORMAT:
        raise ValueError("新しい版の dollama で作られたファイルなので開けない")
    rev = doc.get("rev", 0)
    if not isinstance(rev, int) or isinstance(rev, bool):
        raise ValueError("形が違う: rev")
    made = doc.get("made", 0)
    if not isinstance(made, int) or isinstance(made, bool):
        raise ValueError("形が違う: made")
    return {"format": FORMAT, "rev": rev, "id": check_id(doc["id"]), "made": made, **shape(SPEC[kind], doc)}


# ---- ファイル ----

_threads = threading.RLock()


@contextlib.contextmanager
def locked():
    """この PC の中で 1 つずつ書く (サーバーが 2 つ動いていても)。"""
    with _threads:
        if getattr(locked, "depth", 0):
            yield
            return
        os.makedirs(DIR, exist_ok=True)
        with open(os.path.join(DIR, ".lock"), "a+b") as f:
            for _ in range(200):
                try:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)
            else:
                raise ValueError("ほかのプログラムが保存中で待ちきれなかった")
            locked.depth = 1
            try:
                yield
            finally:
                locked.depth = 0
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def folder(pid):
    return os.path.join(DIR, check_id(pid))


def path_of(pid, kind, did):
    if kind == "project":
        return os.path.join(folder(pid), "project.json")
    if kind not in FOLDER:
        raise ValueError("種類が正しくない")
    return os.path.join(folder(pid), FOLDER[kind], check_id(did) + ".json")


def put(path, data):
    """別名で書いてから差し替える。途中で落ちても前の内容が残る。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    swap(tmp, path)


def swap(src, dst):
    for n in range(20):  # ウイルス対策などが一瞬つかんでいることがある
        try:
            return os.replace(src, dst)
        except PermissionError:
            if n == 19:
                raise
            time.sleep(0.05)


def store(path, doc):
    """控え (.bak) → 本体の順に書く。保存済みの内容は、どちらか一方が壊れても残る。"""
    data = json.dumps(doc, ensure_ascii=False, indent=1).encode()
    put(path + ".bak", data)
    put(path, data)


def parse(path, kind):
    with open(path, "rb") as f:
        return tidy(kind, json.loads(f.read().decode()))


def read(pid, kind, did):
    """(内容, 知らせ)。本体が壊れていれば控えを使う。"""
    path = path_of(pid, kind, did)
    if not os.path.exists(path) and not os.path.exists(path + ".bak"):
        raise ValueError("見つからない (消されたか、別の窓で移された)")
    try:
        return parse(path, kind), ""
    except (OSError, ValueError, KeyError, TypeError) as e:
        first = e
    with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
        return parse(path + ".bak", kind), "ファイルが壊れていたので、最後に保存した控えから開いた"
    raise ValueError(f"ファイルが壊れている: {first}")


# ---- 前の版 ----

VERSION = re.compile(r"(\d{17})-(\d+)-([a-z]+)\.json")


def past(pid, kind, did):
    home = folder(pid)
    if not os.path.isdir(home):  # プロジェクトごと消された後に届いた文章は、ゴミ箱の中の前の版に残す
        home = os.path.join(DIR, "_trash", pid)
        if not os.path.isdir(home):
            raise ValueError("プロジェクトが見つからない")
    return os.path.join(home, "history", "project" if kind == "project" else f"{kind}-{check_id(did)}")


def names(pid, kind, did):
    d = past(pid, kind, did)
    return sorted((x for x in os.listdir(d) if VERSION.fullmatch(x)), reverse=True) if os.path.isdir(d) else []


def stamp():
    t = time.time_ns() // 1_000_000
    return time.strftime("%Y%m%d%H%M%S", time.localtime(t // 1000)) + f"{t % 1000:03d}"


def keep(pid, kind, did, data, rev, why):
    """前の版として残す。data = bytes か dict。"""
    if isinstance(data, dict):
        data = json.dumps(data, ensure_ascii=False, indent=1).encode()
    d, have = past(pid, kind, did), names(pid, kind, did)
    t = int(stamp())
    if have:  # 時計が戻っても、今のものが一番新しくなるようにする
        t = max(t, int(have[0].split("-")[0]) + 1)
    name = f"{t}-{rev}-{why}.json"
    put(os.path.join(d, name), data)
    for old in [x for x in names(pid, kind, did) if VERSION.fullmatch(x)[3] == why][KEEP:]:
        os.remove(os.path.join(d, old))
    return name


def due(pid, kind, did):
    """最後に残してから EVERY 秒たったか。"""
    d, have = past(pid, kind, did), names(pid, kind, did)
    return not have or not 0 <= time.time() - os.path.getmtime(os.path.join(d, have[0])) < EVERY


def versions(pid, kind, did):
    out = []
    for n in names(pid, kind, did):
        t, rev, why = VERSION.fullmatch(n).groups()
        try:
            doc = parse(os.path.join(past(pid, kind, did), n), kind)
        except (OSError, ValueError, KeyError, TypeError):
            continue  # 壊れたファイルの控えは戻す先にできない
        out.append({"name": n, "when": f"{t[:4]}-{t[4:6]}-{t[6:8]} {t[8:10]}:{t[10:12]}:{t[12:14]}",
                    "why": REASONS.get(why, why), "doc": doc})
    return out


# ---- 操作 ----

def save(pid, kind, doc, why=""):
    """保存する。読んだ後に別の窓で直されていたら上書きせず、断った内容も前の版に残す。"""
    doc = tidy(kind, doc)
    if why not in ("", "first", "pages", "restore", "conflict"):
        raise ValueError("理由が正しくない")
    with locked():
        did, path = doc["id"], path_of(pid, kind, doc["id"])
        if kind == "project" and did != pid:
            raise ValueError("番号が合わない")
        if not os.path.exists(path) and not os.path.exists(path + ".bak"):  # 別の窓で消された
            keep(pid, kind, did, doc, doc["rev"], "rejected")
            return {"gone": kind if os.path.isdir(folder(pid)) else "project"}
        now, note = read(pid, kind, did)
        doc["made"] = now["made"]
        if {**doc, "rev": 0} == {**now, "rev": 0} and not note:  # 同じ内容 (返事だけが届かなかった送り直しを含む)
            return {"rev": now["rev"], "when": time.strftime("%H:%M:%S")}
        if now["rev"] != doc["rev"]:
            keep(pid, kind, did, doc, doc["rev"], "rejected")
            return {"conflict": True, "current": now}
        if note and os.path.exists(path):
            with open(path, "rb") as f:
                keep(pid, kind, did, f.read(), now["rev"], "broken")
        if why or due(pid, kind, did):
            keep(pid, kind, did, now, now["rev"], why or "timer")
        doc["rev"] += 1
        store(path, doc)
        return {"rev": doc["rev"], "when": time.strftime("%H:%M:%S")}


def reject(pid, kind, doc):
    """使わないと決めた内容を、前の版に残す。"""
    doc = tidy(kind, doc)
    with locked():
        keep(pid, kind, doc["id"], doc, doc["rev"], "rejected")
    return {}


def restore_version(pid, kind, did, name):
    if not isinstance(name, str) or not VERSION.fullmatch(name):
        raise ValueError("版の名前が正しくない")
    with locked():
        path = path_of(pid, kind, did)
        if not os.path.exists(path) and not os.path.exists(path + ".bak"):  # 壊れているのではなく、消されている
            raise ValueError("消されているので戻せない。先にゴミ箱から戻す")
        old = parse(os.path.join(past(pid, kind, did), name), kind)
        rev = 0
        with contextlib.suppress(ValueError):  # 今のファイルが両方壊れていても戻せる
            now, _ = read(pid, kind, did)
            rev = now["rev"]
            keep(pid, kind, did, now, rev, "restore")
        old["rev"] = max(rev, old["rev"]) + 1
        store(path, old)
        return old


def new_project(title):
    with locked():
        doc = tidy("project", {"id": new_id(), "title": title})
        store(path_of(doc["id"], "project", doc["id"]), doc)
        return doc


def add(pid, kind, base=None):
    """キャラか話を足す。base = 写す元の id。"""
    if kind not in FOLDER:
        raise ValueError("種類が正しくない")
    with locked():
        read(pid, "project", pid)
        doc = read(pid, kind, base)[0] if base else {}
        doc.update(id=new_id(), rev=0, made=time.time_ns() // 1000)
        key = "name" if kind == "character" else "title"
        if base:
            doc[key] = doc[key][:90] + " の写し"
            for r in doc["design"]["clothes"] if kind == "character" else doc["pages"]:
                r["id"] = new_id()
        doc = tidy(kind, doc)
        store(path_of(pid, kind, doc["id"]), doc)
        return doc


def ids_in(d):
    out = {x.split(".")[0] for x in os.listdir(d) if x.endswith((".json", ".json.bak"))} if os.path.isdir(d) else set()
    return {x for x in out if ID.fullmatch(x)}


def open_project(pid):
    """全部読む。並び順に無いファイルは末尾に足し、壊れたものは理由と前の版を付けて返す。"""
    with locked():
        out = {"id": pid, "notes": [], "broken": []}
        try:
            out["project"], note = read(pid, "project", pid)
        except ValueError as e:
            if not os.path.isdir(folder(pid)):
                raise
            out["broken"].append({"kind": "project", "id": pid, "msg": str(e)})
            out["project"], note = tidy("project", {"id": pid, "title": "(壊れている)"}), ""
        if note:
            out["notes"].append("プロジェクト: " + note)
        heal(pid)
        for kind, d in FOLDER.items():
            have, docs = ids_in(os.path.join(folder(pid), d)), []
            order = [i for i in out["project"][d] if i in have]
            for i in order + sorted(have - set(order), key=lambda i: made(pid, kind, i)):
                try:
                    doc, note = read(pid, kind, i)
                    docs.append(doc)
                    if note:
                        out["notes"].append((doc.get("name") or doc.get("title") or "名前なし") + ": " + note)
                except ValueError as e:
                    out["broken"].append({"kind": kind, "id": i, "msg": str(e)})
            out[d] = docs
        out["trash"] = trash(pid)
        return out


def made(pid, kind, i):
    """並び順に無いものは、作った順。"""
    with contextlib.suppress(ValueError):
        return read(pid, kind, i)[0]["made"], i
    return float("inf"), i


def heal(pid):
    """移す途中で落ちて本体と控えが分かれていたら、本体のある側にそろえる。"""
    for kind, d in FOLDER.items():
        for i in ids_in(os.path.join(folder(pid), d)) & ids_in(os.path.join(folder(pid), "trash", d)):
            here, there = path_of(pid, kind, i), trash_path(pid, kind, i)
            if os.path.exists(here) != os.path.exists(there):
                a, b = (there, here) if os.path.exists(here) else (here, there)
                swap(a + ".bak", b + ".bak")


def move(src, dst):
    """本体と控えを移す。"""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst) or os.path.exists(dst + ".bak"):
        raise ValueError("同じ番号のものが既にある")
    done = []
    try:
        for end in ("", ".bak"):
            if os.path.exists(src + end):
                swap(src + end, dst + end)
                done.append(end)
    except OSError:
        for end in done:
            swap(dst + end, src + end)
        raise


def trash_path(pid, kind, did):
    if kind not in FOLDER:
        raise ValueError("種類が正しくない")
    return os.path.join(folder(pid), "trash", FOLDER[kind], check_id(did) + ".json")


def trash(pid):
    out = []
    for kind, d in FOLDER.items():
        for i in sorted(ids_in(os.path.join(folder(pid), "trash", d))):
            p, title = trash_path(pid, kind, i), "(壊れている)"
            for q in (p, p + ".bak"):
                with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                    doc = parse(q, kind)
                    title = doc["name"] if kind == "character" else doc["title"]
                    break
            out.append({"kind": kind, "id": i, "title": title})
    return out


def delete(pid, kind, did):
    with locked():
        heal(pid)
        read_any = path_of(pid, kind, did)
        if kind == "project":
            os.makedirs(os.path.join(DIR, "_trash"), exist_ok=True)
            swap(folder(pid), os.path.join(DIR, "_trash", pid))
            return {}
        if not os.path.exists(read_any) and not os.path.exists(read_any + ".bak"):
            raise ValueError("もう消されている")
        move(read_any, trash_path(pid, kind, did))
        return {"trash": trash(pid)}


def undelete(pid, kind, did):
    with locked():
        if kind == "project":
            src, dst = os.path.join(DIR, "_trash", check_id(pid)), folder(pid)
            if os.path.isdir(dst) and not os.path.isdir(src):  # 別の窓で先に戻された
                return {}
            if not os.path.isdir(src) or os.path.exists(dst):
                raise ValueError("戻せるものが無い")
            swap(src, dst)
            return {}
        heal(pid)
        src = trash_path(pid, kind, did)
        if os.path.exists(src) or os.path.exists(src + ".bak"):
            move(src, path_of(pid, kind, did))  # 無ければ、別の窓で先に戻されたか見る
        return {"doc": read(pid, kind, did)[0], "trash": trash(pid)}


def copy_project(pid):
    """設定と絵だけを写す (前の版とゴミ箱は写さない)。"""
    with locked():
        doc = copy.deepcopy(read(pid, "project", pid)[0])
        doc.update(id=new_id(), rev=0, title=doc["title"][:90] + " の写し")
        dst = folder(doc["id"])
        for d in (*FOLDER.values(), "images"):
            if os.path.isdir(os.path.join(folder(pid), d)):
                shutil.copytree(os.path.join(folder(pid), d), os.path.join(dst, d))
        store(path_of(doc["id"], "project", doc["id"]), doc)  # 一覧に出るのは全部写し終えてから
        return doc


def image_path(pid, i):
    return os.path.join(folder(pid), "images", check_id(i) + ".png")


def add_image(pid, data):
    """貼られた絵を PNG にそろえて置く。絵は上書きも削除もしない (前の版に戻したときに要る)。"""
    try:
        img = Image.open(io.BytesIO(base64.b64decode(data, validate=True)))
        if img.width * img.height > 60_000_000:
            raise ValueError("絵が大きすぎる")
        img = ImageOps.exif_transpose(img)
        if img.mode.startswith("I"):  # 16 ビットの白黒。そのまま変換すると真っ白になる
            img = img.convert("I").point(lambda v: v * (1 / 256)).convert("L")
        img = img.convert("RGBA" if "A" in img.getbands() or "transparency" in img.info else "RGB")
    except (OSError, ValueError, TypeError, Image.DecompressionBombError) as e:
        raise ValueError(f"絵として読めない: {e}") from e
    img.thumbnail((2400, 2400))
    out = io.BytesIO()
    img.save(out, "PNG")
    with locked():
        read(pid, "project", pid)
        i = new_id()
        put(image_path(pid, i), out.getvalue())
    return {"id": i}


def cover_of(d, doc):
    """本棚に出す絵。決めていなければ、最初のキャラの顔。"""
    if doc["cover"]:
        return doc["cover"]
    c = os.path.join(d, doc["id"], "characters")
    docs = []
    for i in ids_in(c):
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            docs.append(parse(os.path.join(c, i + ".json"), "character"))
    order = {i: n for n, i in enumerate(doc["characters"])}
    docs.sort(key=lambda x: (order.get(x["id"], 1e9), x["made"], x["id"]))
    return next((x["art"]["face"] or x["art"]["front"] for x in docs if x["art"]["face"] or x["art"]["front"]), "")


def projects():
    def rows(d):
        out = []
        for i in os.listdir(d) if os.path.isdir(d) else []:
            p = os.path.join(d, i, "project.json")
            files = [q for q in (p, p + ".bak") if os.path.exists(q)]
            if not ID.fullmatch(i) or not files:
                continue
            title, cover = "(壊れている)", ""
            for q in files:
                with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                    doc = parse(q, "project")
                    title, cover = doc["title"], cover_of(d, doc)
                    break
            newest = max(os.path.getmtime(os.path.join(a, f)) for a, _, fs in os.walk(os.path.join(d, i)) for f in fs)
            out.append((newest, {"id": i, "title": title, "cover": cover, "characters": len(ids_in(os.path.join(d, i, "characters"))),
                                 "episodes": len(ids_in(os.path.join(d, i, "episodes"))), "when": time.strftime("%Y-%m-%d %H:%M", time.localtime(newest))}))
        return [r for _, r in sorted(out, key=lambda x: -x[0])]
    return {"projects": rows(DIR), "trash": rows(os.path.join(DIR, "_trash"))}


def route(name, s):
    if name == "list":
        return projects()
    if name == "new":
        return new_project(s["title"])
    pid = check_id(s["project"])
    if name == "open":
        return open_project(pid)
    if name == "copy":
        return copy_project(pid)
    if name == "image":
        return add_image(pid, s["data"])
    kind = s["kind"]
    if name == "add":
        return add(pid, kind, s.get("base"))
    if name == "save":
        return save(pid, kind, s["doc"], s.get("why", ""))
    if name == "reject":
        return reject(pid, kind, s["doc"])
    if name == "delete":
        return delete(pid, kind, s["id"])
    if name == "undelete":
        return undelete(pid, kind, s["id"])
    if name == "versions":
        return {"versions": versions(pid, kind, s["id"])}
    if name == "restore":
        return restore_version(pid, kind, s["id"], s["name"])
    return None


def api(name, s):
    """画面からの要求 (/api/manga/…)。知らない名前なら None。"""
    if name not in ("list", "new", "open", "copy", "add", "save", "reject", "delete", "undelete", "versions", "restore", "image"):
        return None
    try:
        return route(name, s)
    except OSError as e:
        raise ValueError(f"ファイルを読み書きできなかった: {e}") from e
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"要求の形が違う: {e}") from e
