"""日本語の指示から、トレス用の下敷きの絵を出す画面 (src/prompts/07-pose-tool.md)。

開発機で動かす。人形は手元で描き、絵は研究機の ComfyUI (SSH 経由) で生成する。
使用例: python scripts/dollma_pose_tool.py   → ブラウザで http://127.0.0.1:8765 が開く
"""
import argparse
import base64
import io
import json
import os
import re
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import dollma_bakeoff as bakeoff
import dollma_bakeoff_refs as refs
import dollma_face as df
import dollma_head as dh
import dollma_pose as dp
import dollma_pose_extra as extra
import dollma_manga as manga
import dollma_prompt_compiler as pc
import dollma_yonkoma as koma

ROOT = dp.ROOT
POSES = os.path.join(ROOT, "src", "prompts", "data", "poses.tsv")
OUT = os.path.join(ROOT, "data", "pose_out")
PAGES = {p: os.path.join(os.path.dirname(os.path.abspath(__file__)), f) for p, f in (
    ("/", "dollma_pose_tool.html"), ("/koma", "dollma_yonkoma.html"), ("/manga", "dollma_manga.html"))}
MODEL = "qwen3:4b"
SIZES = {"縦": (832, 1216), "正方形": (1024, 1024), "横": (1216, 832)}
FRAMES = ("全身", "上半身", "顔", "右手", "左手")
HANDS = {"おまかせ": "", "骨ばった手": "bony hands with visible knuckles and tendons, thick fingers",
         "ぷに手": "soft rounded hands with smooth tapered fingers"}
HAND_NEAR = 1.9  # 指先がこれより頭の中心に近いポーズでは、頭の形を弱める
# 指示の言葉 → カメラ。長い言い方を先に見る
CAMERA = [("真上", dict(pitch=80)), ("真下", dict(pitch=-60)), ("真横", dict(yaw=90)), ("真後ろ", dict(yaw=180)),
          ("少し下から", dict(pitch=-12)), ("少し上から", dict(pitch=15)), ("地面すれすれ", dict(pitch=-20)),
          ("斜め後ろ", dict(yaw=145)), ("斜め前", dict(yaw=35)), ("後ろ姿", dict(yaw=180)), ("背後", dict(yaw=180)),
          ("後ろから", dict(yaw=180)), ("横から", dict(yaw=90)), ("横顔", dict(yaw=90)), ("あおり", dict(pitch=-28)),
          ("下から", dict(pitch=-28)), ("見上げる構図", dict(pitch=-28)), ("俯瞰", dict(pitch=40)), ("上から", dict(pitch=35))]


def load_poses(path=POSES):
    """[(名前, 日本語の説明)]"""
    with open(path, encoding="utf-8") as f:
        next(f)
        return [tuple(x.rstrip("\n").split("\t")) for x in f if x.strip()]


def camera_from(text):
    """指示の中の画角の言葉からカメラを決める。向きと高さはそれぞれ最初に当たったものだけ使う。"""
    cam, rest = {}, text
    for word, c in CAMERA:
        if word in rest and not set(c) & set(cam):
            cam.update(c)
            rest = rest.replace(word, " ")
    for word, f in (("上半身", "上半身"), ("バストアップ", "上半身"), ("顔のアップ", "顔"), ("顔アップ", "顔")):
        if word in text:
            cam["frame"] = f
    return cam


def rank(text, poses, vocab):
    """言葉の重なりだけで近い順に並べる (LLM が使えないときの控え)。"""
    def grams(s):
        s = "".join(c for c in s if c not in "、。・ 　")
        kanji = {c for c in s if "\u4e00" <= c <= "\u9fff"}  # 「銃」「剣」のような 1 字の語も拾う
        return {s[i:i + 2] for i in range(len(s) - 1)} | kanji
    for word, _ in CAMERA:  # 画角の言葉は体の形と関係ない
        text = text.replace(word, " ")
    bags = {p[0]: grams(p[1]) for p in poses}
    seen = {}
    for b in bags.values():
        for x in b:
            seen[x] = seen.get(x, 0) + 1
    want, g = {e["en"] for e in pc.lookup(text, vocab)}, grams(text)

    def score(p):
        return 3 * len(want & {e["en"] for e in pc.lookup(p[1], vocab)}) + sum(
            np.log(len(poses) / seen[x]) for x in g & bags[p[0]])  # 珍しい言葉の一致ほど重く見る
    return [p[0] for p in sorted(poses, key=score, reverse=True)]


def choose(text, poses, vocab, ask=None, n=6):
    """近いポーズを n 個選ぶ。LLM の 1 番と言葉の重なりの 1 番を先に出す。

    LLM は合うものが無いと 2 番目以降に適当な番号を並べるので、全部を LLM に任せない。
    """
    order = rank(text, poses, vocab)
    ids, short = [], []
    try:
        short = [p for n in order[:20] for p in poses if p[0] == n]  # 絞ってから選ばせる
        ids = (ask or ask_ids)(text, short)
    except Exception as e:  # LLM が止まっていても候補は出す
        print("LLM での候補選びに失敗:", e)
    out = []
    llm = [short[i - 1][0] for i in ids if isinstance(i, int) and 1 <= i <= len(short)]
    for name in llm[:1] + order[:1] + llm[1:2] + order:
        if name not in out:
            out.append(name)
    return out[:n]


def ask_ids(text, poses):
    body = {
        "model": MODEL, "stream": False, "think": False,
        "format": {"type": "object", "properties": {"ids": {"type": "array", "items": {"type": "integer"},
                                                            "minItems": 3, "maxItems": 3}}, "required": ["ids"]},
        "messages": [
            {"role": "system", "content": "漫画の下絵に使う人形のポーズを選ぶ。指示の体勢 (立つ・座る・寝る・しゃがむ・走る)、"
             "腕と手の位置、足の形が最も近いものを、近い順に 3 つ、番号で答える。気分より体の形を優先する。\n"
             + "\n".join(f"{i}: {d}" for i, (_, d) in enumerate(poses, 1))},
            {"role": "user", "content": "指示: " + text}],
        "options": {"temperature": 0, "seed": 1, "num_predict": 60, "num_ctx": 8192}}
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(json.load(r)["message"]["content"])["ids"]


class Stage:
    """人形 1 体。設定 (dict) から図を描く。"""

    def __init__(self):
        self.doll = dp.Doll()
        self.head = dh.Head(self.doll.rest)
        self.lock = threading.Lock()
        self.shapes = dp.hand_shapes()

    def pose(self, s):
        """土台 → 手の形 → 数値の順に反映し、描画の引数を返す。"""
        d, base = self.doll, s["base"]
        kw = {}
        if base.startswith("ref"):
            kw = refs.POSES[int(base[3:]) - 1](d)
        elif base.startswith("ex"):
            extra.POSES[int(base[2:]) - 1](d)
        else:
            dp.load_pose(d, base)
        for side, key in (("R", "hand_r"), ("L", "hand_l")):
            if s.get(key):
                dp.set_hand(d, side, self.shapes[s[key]])
        for line in s.get("edits", "").splitlines():
            if line.strip():
                dp.apply(d, line.strip())
        frame = s.get("frame", "全身")
        if s.get("own_camera") and kw:  # 01 の題が持つ専用のカメラ
            return kw
        kw = dict(yaw=float(s.get("yaw", 0)), pitch=float(s.get("pitch", 0)), fov=float(s.get("fov", 35)))
        target = {"上半身": ("spine01", 14.0), "顔": ("head", 7.5), "右手": ("finger3-1.R", 6.0),
                  "左手": ("finger3-1.L", 6.0)}.get(frame)
        if target:
            kw.update(look=d.point(target[0]) + ([0, 0.7, 0] if frame == "顔" else [0, 0, 0]),
                      dist=target[1] * np.tan(np.radians(17.5)) / np.tan(np.radians(kw["fov"] / 2)))
        return kw

    def draw(self, s, size, ss=2, head=None):
        """head = 頭の形 (dollma_head の部品と強さ)。人形は使い回すので、毎回元の形から作り直す。"""
        with self.lock:
            self.doll.rest = self.head.base
            kw = self.pose(s)
            verts, fit = self.doll.vertices(), None
            if head:
                if self.hand_gap() < HAND_NEAR:  # 頬や顎に触れる指が、ふくらんだ顔に埋まらないように
                    head = {k: x * 0.4 for k, x in head.items()}
                self.doll.rest, fit = self.head.shape(head), verts
                verts = self.doll.vertices()
                self.doll.rest = self.head.base
            return dp.render(verts, self.doll.tris, size, ss=ss, fit=fit, **kw)

    def hand_gap(self):
        """指先と頭の中心の、いちばん近い距離 (人形の単位 = 10cm)。"""
        d = self.doll
        mid = (d.point("head") + d.point("head", "tail")) / 2
        return min(np.linalg.norm(d.point(f"finger{f}-3.{side}", "tail") - mid) for f in range(1, 6) for side in "LR")

    def facing(self, s):
        """体の正面がカメラから見てどちらを向くか。文面と図の前後を食い違わせないために使う。"""
        with self.lock:
            kw, d = self.pose(s), self.doll
            up = d.point("neck01") - d.point("root")
            front = dp.unit(np.cross(d.point("upperarm01.L") - d.point("upperarm01.R"), up))
        cam = dp.rot([1, 0, 0], kw.get("pitch", 0)) @ dp.rot([0, 1, 0], kw.get("yaw", 0))
        z = (cam @ front)[2]
        return "facing viewer" if z > 0.5 else "from behind" if z < -0.5 else "from side"

    def auto_size(self, s):
        """体の縦横比から紙の向きを決める。"""
        a = np.asarray(self.draw(s, (128, 128))).max(2) > 8
        ys, xs = np.nonzero(a)
        if not len(ys):
            return "正方形"
        r = (np.ptp(xs) + 1) / (np.ptp(ys) + 1)
        return "縦" if r < 0.8 else "横" if r > 1.25 else "正方形"


def esc(text):
    """丸括弧を文字のまま渡す (ComfyUI は強調の記号として読む)。"""
    return re.sub(r"(?<!\\)([()])", r"\\\1", text)


def build_prompt(s, caption, tags, shapes, facing, face=None):
    """生成の文面。人数・写す範囲・画角・手の形を図と一致させる。face = dollma_face.describe の戻り値。"""
    face = face or {"look": "", "tags": [], "expr": "", "hair": False}
    who = "1boy" if s.get("who") == "男性" else "1girl"
    word = "his" if who == "1boy" else "her"
    pitch = float(s.get("pitch", 0))
    view = {"上半身": ["upper body"], "顔": ["portrait"], "右手": ["close-up", "hand focus"],
            "左手": ["close-up", "hand focus"]}.get(s.get("frame"), ["full body"])
    view.append(facing)
    view += ["from above"] if pitch >= 20 else ["from below"] if pitch <= -10 else []
    drop = {"1girl", "1boy", "solo", "full_body", "upper_body", "from_behind", "from_side", "from_above", "from_below",
            "facing_viewer", "facing_away"}
    tags = [esc(t if len(t) < 4 else t.replace("_", " ")) for t in dict.fromkeys([*face["tags"], *tags]) if t not in drop]
    text = [x for x in (face["expr"], esc(caption.strip())) if x]
    for key, ja in (("hand_r", "right"), ("hand_l", "left")):
        if s.get(key):
            text.append(f"{word.capitalize()} {ja} hand: {shapes[s[key]]['en']}.")
    if HANDS.get(s.get("hand_look", ""), ""):
        text.append(f"{word.capitalize()} hands are {HANDS[s['hand_look']]}.")
    look = s.get("look", "").strip() or "short hair, white t-shirt, black pants"
    look = ", ".join(x for x in (face["look"], df.drop_hair(look) if face["hair"] else look) if x)
    return ("masterpiece, best quality, score_7, safe, monochrome, greyscale, lineart, manga, "
            + ", ".join([who, "solo", look, "white background, simple background"] + view + tags) + ". " + " ".join(text))


NEGATIVE = ("worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, color, sepia, nsfw, nude, "
            "extra fingers, missing fingers, bad hands, text")

REMOTE = r"""
$b='E:\Develop\dollama-runs\bakeoff'; $f='E:\Develop\dollama-runs\GPU_BUSY.txt'
if (Test-Path $f) { 'BUSY ' + ((Get-Content $f) -join ' '); exit 2 }
"dollma_pose_tool / start $(Get-Date -Format o)" | Set-Content $f
$p=Start-Process "$b\ComfyUI\.venv\Scripts\python.exe" -ArgumentList 'main.py','--listen','127.0.0.1','--port','8188','--disable-auto-launch' -WorkingDirectory "$b\ComfyUI" -PassThru -WindowStyle Hidden -RedirectStandardOutput "$b\logs\tool.out" -RedirectStandardError "$b\logs\tool.err"
try {
  $ok=$false
  for($i=0;$i -lt 90;$i++){ try { Invoke-RestMethod http://127.0.0.1:8188/system_stats -TimeoutSec 2 | Out-Null; $ok=$true; break } catch { Start-Sleep 1 } }
  if ($ok) { [Console]::Out.WriteLine('READY'); [Console]::Out.Flush(); [void][Console]::In.ReadLine() } else { 'FAILED'; Get-Content "$b\logs\tool.err" -Tail 5 }
} finally { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; Remove-Item $f; 'STOPPED' }
"""


class Painter:
    """研究機の ComfyUI。SSH をつないでいる間だけ動かし、切れたら研究機側で止めて排他札も消す。"""

    def __init__(self, host, port=8189):
        self.host, self.port, self.proc, self.state = host, port, None, "停止中"
        self.lock = threading.Lock()

    def start(self):
        with self.lock:
            if self.proc and self.proc.poll() is None:
                return
            self.state = "起動中"
            enc = base64.b64encode(REMOTE.encode("utf-16-le")).decode()
            self.proc = subprocess.Popen(
                ["ssh", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15",
                 "-L", f"127.0.0.1:{self.port}:127.0.0.1:8188", self.host,
                 f"pwsh -NoProfile -EncodedCommand {enc}"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            threading.Thread(target=self._watch, args=(self.proc,), daemon=True).start()

    def _watch(self, proc):
        last = ""
        for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").strip()
            if line == "READY":
                self.state = "準備完了"
            elif line.startswith("BUSY"):
                last = "研究機の GPU は使用中: " + line[5:]
            elif line.startswith("FAILED"):
                last = "研究機で ComfyUI が起動しなかった"
        self.state = last or "停止中"

    def stop(self):
        p = self.proc
        if p and p.poll() is None:
            try:
                p.stdin.write(b"stop\n")
                p.stdin.flush()
                p.stdin.close()
                p.wait(30)
            except (OSError, subprocess.TimeoutExpired):
                p.kill()

    def _url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"

    def upload(self, name, png):
        b = uuid.uuid4().hex
        body = (f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
                f"Content-Type: image/png\r\n\r\n").encode() + png + (
                f'\r\n--{b}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{b}--\r\n').encode()
        req = urllib.request.Request(self._url("/upload/image"), body,
                                     {"Content-Type": f"multipart/form-data; boundary={b}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)["name"]

    def paint(self, job):
        """1 枚生成して PNG を返す。"""
        req = urllib.request.Request(self._url("/prompt"), json.dumps({"prompt": bakeoff.anima_graph(job)}).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            pid = json.load(r)["prompt_id"]
        end = time.time() + 300
        while time.time() < end:
            with urllib.request.urlopen(self._url(f"/history/{pid}"), timeout=30) as r:
                h = json.load(r)
            if pid in h:
                if h[pid]["status"]["status_str"] != "success":
                    raise RuntimeError("生成に失敗: " + json.dumps(h[pid]["status"]["messages"][-1])[:400])
                im = h[pid]["outputs"]["11"]["images"][0]
                q = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im["subfolder"], "type": im["type"]})
                with urllib.request.urlopen(self._url("/view?" + q), timeout=60) as r:
                    return r.read()
            time.sleep(0.4)
        raise RuntimeError("生成が 5 分で終わらなかった")


class App:
    def __init__(self, host):
        self.stage, self.painter = Stage(), Painter(host)
        self.poses, self.vocab, self.known = load_poses(), pc.load_vocab(), pc.load_tags()
        self.faces, self.scenes, self.heads = df.load(), df.load_scenes(), dh.load_shapes()
        self.expr_tags = {t for e in self.faces if e["cat"] in df.EXPRS for t in e["tags"]}
        self.job = {"id": "", "images": [], "faces": [], "n": 0, "error": "", "done": True, "sec": 0}
        self.gate = threading.Lock()  # 2 つの画面から同時に「描く」を押されても 1 件だけ通す

    def png(self, s, size, ss=2, head=None):
        b = io.BytesIO()
        self.stage.draw(s, size, ss, head).save(b, "PNG")
        return b.getvalue()

    def head_of(self, s):
        """画面の人形に使う頭の形。おまかせの分は 1 枚ごとに違うので含めない。"""
        looks, _ = df.resolve(s, df.find(s.get("text", ""), self.faces, self.vocab), self.faces)
        return self.gain(s, dh.parts_of([e["ja"][0] for e in looks], self.heads))

    @staticmethod
    def gain(s, head):
        """頭の形の誇張 (1 = 表のまま)。"""
        g = min(max(float(s.get("head_gain") or 1), 0), 2.5)
        return {k: x * g for k, x in head.items()}

    def suggest(self, text):
        cam = camera_from(text)
        names = dict(self.poses)
        out = []
        for n in choose(text, self.poses, self.vocab):
            s = {"base": n, "own_camera": n.startswith("ref") and not cam, **cam}
            out.append({"base": n, "ja": names[n], "own_camera": s["own_camera"],
                        "image": base64.b64encode(self.png(s, (220, 220))).decode()})
        return {"candidates": out, "camera": cam}

    def compile(self, text, own_expr=True):
        """指示文 → (英文, タグ)。own_expr = 表情は dollma_face が別に入れるので、LLM が足した表情のタグを捨てる。"""
        own = {id(e) for e in self.vocab}
        hits = [e for e in pc.lookup(text, [*self.vocab, *self.faces]) if id(e) in own]
        raw = pc.ask(MODEL, pc.build_user(text, hits))[0]
        d = pc.parse_json(raw) or {"caption": " ".join(e["en"] + "." for e in hits), "tags": []}
        keep = {t for e in hits for t in e["tags"]}
        return d["caption"], [t for t in pc.merge_tags(d["tags"], hits, self.known)[0]
                              if t in keep or not own_expr or t not in self.expr_tags]

    def prompts(self, s, seed, n):
        """n 枚分の [(文面, 顔立ちの名前, 頭の形)]。おまかせなら 1 枚ごとに違う顔にする。"""
        text = s.get("text", "").strip()
        hits, facing = df.find(text, self.faces, self.vocab), self.stage.facing(s)
        own = bool(s.get("expr")) or any(e["cat"] in df.EXPRS for _, e, _ in df.spans(text, self.faces, self.vocab, True))
        if s.get("expr"):
            text = df.without_expr(text, self.faces, self.vocab)
        caption, tags = self.compile(text, own) if text else ("", [])
        autos = df.random_faces(seed, s.get("who", "女性")[:1], self.faces, n) if s.get("face_auto") else [None] * n
        out = []
        for auto in autos:
            looks, exprs = df.resolve(s, hits, self.faces, auto)
            out.append((build_prompt(s, caption, tags, self.stage.shapes, facing, df.describe(looks, exprs)),
                        "、".join(e["ja"][0] for e in looks), self.gain(s, dh.parts_of([e["ja"][0] for e in looks], self.heads))))
        return out

    def paint(self, s):
        n = int(s.get("n") or 4)
        if not 1 <= n <= 4:
            raise ValueError("枚数は 1〜4")
        if s.get("expr") and not df.named(s["expr"], [e for e in self.faces if e["cat"] in df.EXPRS]):
            raise ValueError("表情の一覧に無い: " + s["expr"])
        df.check_field(s, self.faces)
        with self.gate:
            return self._paint(s, n)

    def _paint(self, s, n):
        if not self.job["done"]:
            raise ValueError("前の生成がまだ終わっていない")
        if self.painter.state != "準備完了":
            raise ValueError("研究機がまだ準備できていない: " + self.painter.state)
        size = SIZES[s["size"] if s.get("size") in SIZES else self.stage.auto_size(s)]
        ref = self.png(s, size)  # 角度の指定に誤りがあればここで止まる
        self.job = {"id": time.strftime("%Y%m%d-%H%M%S"), "images": [], "faces": [], "n": n, "error": "", "done": False,
                    "sec": 0}
        threading.Thread(target=self._run, args=(dict(s), size, ref, n, self.job), daemon=True).start()
        return self.job

    def _run(self, s, size, ref, n, job):
        t0 = time.time()
        try:
            folder = os.path.join(OUT, job["id"])
            os.makedirs(folder, exist_ok=True)
            seed = int(s.get("seed") or 0) or int(time.time()) % 1_000_000
            plan = self.prompts(s, seed, n)
            with open(os.path.join(folder, "settings.json"), "w", encoding="utf-8") as f:
                json.dump({**s, "prompt": plan[0][0], "prompts": [p for p, _, _ in plan], "faces": [x for _, x, _ in plan],
                           "heads": [h for _, _, h in plan],
                           "seed_first": seed, "size_px": size}, f, ensure_ascii=False, indent=1)
            last = None
            for k, (prompt, face, head) in enumerate(plan):
                if head != last:  # 頭の形が違えば、元図も描き直して別の名前で送る
                    png = self.png(s, size, head=head) if head else ref
                    with open(os.path.join(folder, f"ref{k + 1}.png" if k else "ref.png"), "wb") as f:
                        f.write(png)
                    name, last = self.painter.upload(f"tool_{job['id']}_{k + 1}.png", png), head
                png = self.painter.paint(dict(
                    name="tool", ref=name, lllite="anima_3dpose_6200.safetensors", strength=float(s.get("strength", 1.6)),
                    prompt=prompt, negative=NEGATIVE,
                    seed=seed if s.get("same_seed") else seed + k, w=size[0], h=size[1]))
                with open(os.path.join(folder, f"{k + 1}.png"), "wb") as f:
                    f.write(png)
                job["faces"].append(face)
                job["images"].append(f"/out/{job['id']}/{k + 1}.png")
                job["sec"] = round(time.time() - t0, 1)
        except Exception as e:
            job["error"] = str(e)
        job["done"] = True


def handler(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, kind="application/json; charset=utf-8"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def local(self):
            """この画面からの要求だけを通す。別サイトの名前や Origin で来たもの (DNS rebinding など) は断る。"""
            ok = [f"{h}:{self.server.server_port}" for h in ("127.0.0.1", "localhost")]
            origin = self.headers.get("Origin")
            if self.headers.get("Host") in ok and (origin is None or origin in ["http://" + h for h in ok]):
                return True
            self.close_connection = True
            self.send(403, {"error": "この画面以外からの要求は受け付けない"})
            return False

        def do_GET(self):
            if not self.local():
                return
            p = urllib.parse.urlparse(self.path).path
            if p in PAGES:
                with open(PAGES[p], "rb") as f:
                    return self.send(200, f.read(), "text/html; charset=utf-8")
            if p == "/api/info":
                return self.send(200, {"poses": app.poses, "hands": list(app.stage.shapes), "frames": FRAMES,
                                       "sizes": list(SIZES), "looks": list(HANDS),
                                       "faces": [{k: e[k] for k in ("cat", "group", "level")} | {"ja": e["ja"][0]}
                                                 for e in app.faces], "scenes": [r | {"alt": "/".join(df.named(r["ja"], app.faces)["ja"])}
                                                                   for r in app.scenes]})
            if p == "/api/status":
                return self.send(200, {"painter": app.painter.state, "job": app.job})
            parts = p.split("/")
            if len(parts) == 4 and parts[1] == "manga_img" and manga.ID.fullmatch(parts[2]) and re.fullmatch(r"[0-9a-z]{8}\.png", parts[3]):
                path = manga.image_path(parts[2], parts[3][:-4])
                if os.path.exists(path):
                    with open(path, "rb") as f:
                        return self.send(200, f.read(), "image/png")
            if len(parts) == 3 and parts[1] == "fonts" and re.fullmatch(r"[A-Za-z-]+\.ttf", parts[2]):
                path = os.path.join(ROOT, "data", "fonts", parts[2])
                if os.path.exists(path):
                    with open(path, "rb") as f:
                        return self.send(200, f.read(), "font/ttf")
            if len(parts) == 4 and parts[1] == "koma_out" and koma.ID.fullmatch(parts[2]) and parts[3] == "name.png":
                path = os.path.join(koma.OUT, parts[2], parts[3])
                if os.path.exists(path):
                    with open(path, "rb") as f:
                        return self.send(200, f.read(), "image/png")
            if len(parts) == 4 and parts[1] == "out" and parts[2].replace("-", "").isdigit() and parts[3] in (
                    "1.png", "2.png", "3.png", "4.png", "ref.png"):
                path = os.path.join(OUT, parts[2], parts[3])
                if os.path.exists(path):
                    with open(path, "rb") as f:
                        return self.send(200, f.read(), "image/png")
            self.send(404, {"error": "無い"})

        def do_POST(self):
            # 断るときも本文は読み切る (読まずに閉じると相手側で接続エラーになる)
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if not self.local():
                return
            # ほかのサイトのページから操作されないよう、JSON の要求だけを受ける
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self.send(415, {"error": "JSON だけを受け付ける"})
            s = json.loads(raw or b"{}")
            try:
                for top, mod in (("/api/koma/", koma), ("/api/manga/", manga)):
                    if not self.path.startswith(top):
                        continue
                    d = mod.api(self.path[len(top):], s)
                    return self.send(200, d) if d is not None else self.send(404, {"error": "無い"})
                if self.path == "/api/suggest":
                    return self.send(200, app.suggest(s["text"]))
                if self.path == "/api/doll":
                    w, h = SIZES[s["size"] if s.get("size") in SIZES else app.stage.auto_size(s)]
                    return self.send(200, app.png(s, (w * 5 // 8, h * 5 // 8), ss=1, head=app.head_of(s)), "image/png")
                if self.path == "/api/paint":
                    return self.send(200, app.paint(s))
                if self.path == "/api/start":
                    app.painter.start()
                    return self.send(200, {"painter": app.painter.state})
                if self.path == "/api/stop":
                    app.painter.stop()
                    return self.send(200, {"painter": app.painter.state})
                self.send(404, {"error": "無い"})
            except (ValueError, KeyError, TypeError) as e:
                self.send(400, {"error": str(e)})
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="KIK-WIN-RTX58", help="研究機の名前")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-start", action="store_true", help="研究機を動かさない (4 コマのネームだけ作るとき)")
    a = ap.parse_args()
    app = App(a.host)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler(app))
    if not a.no_start:
        app.painter.start()
    print(f"http://127.0.0.1:{a.port}  (終わるときは Ctrl+C)", flush=True)
    if not a.no_browser:
        webbrowser.open(f"http://127.0.0.1:{a.port}" + ("/manga" if a.no_start else ""))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.painter.stop()


if __name__ == "__main__":
    main()
