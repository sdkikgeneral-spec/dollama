"""ネタから 4 コマのネームを作る (src/prompts/14-yonkoma.md 段 1)。開発機の Ollama だけで動く。

画面: python scripts/dollma_pose_tool.py --no-start  → http://127.0.0.1:8765/koma
まとめて走らせる: python scripts/dollma_yonkoma.py --set 調整 --out data/koma_out/tune
"""
import argparse
import copy
import json
import os
import re
import threading
import time
import urllib.request

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "koma_out")
NETA = os.path.join(ROOT, "src", "prompts", "data", "koma_neta.txt")
FONT = "C:/Windows/Fonts/BIZ-UDGothicR.ttc"
MODEL = "gemma4:e4b"
URL = "http://127.0.0.1:11434/api/chat"
KINDS = ("女性", "男性", "動物")
SHOTS = ("全身", "上半身", "顔")
VOICES = ("セリフ", "心の声")
MAX_LINE = 20
ID = re.compile(r"\d{8}-\d{6}")
RATIO = 2 / 3  # 枠の縦 / 横 (仮の値)
ROLES = ("1 コマ目 = 状況の紹介", "2 コマ目 = 話を進める", "3 コマ目 = オチの直前まで盛り上げる", "4 コマ目 = オチを見せる")

# ---- LLM ----

BROKEN = (ValueError, KeyError, TypeError, IndexError, AttributeError)  # LLM の返事が無い・形が崩れている

STR = {"type": "string"}


def obj(**props):
    return {"type": "object", "properties": props, "required": list(props)}


def arr(item, lo, hi):
    return {"type": "array", "minItems": lo, "maxItems": hi, "items": item}


def ask(system, user, fmt, seed=1, temperature=0.7, limit=1500):
    """Ollama に 1 回聞いて JSON を返す。失敗は画面に出せるよう ValueError にそろえる。"""
    body = {"model": MODEL, "stream": False, "think": False, "format": fmt, "keep_alive": "15m",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": temperature, "seed": seed, "num_predict": limit, "num_ctx": 8192}}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(json.load(r)["message"]["content"])
    except OSError as e:  # 接続できない・時間切れ・HTTP エラー
        raise ValueError(f"Ollama から返事が無い ({MODEL}): {e}") from e
    except (ValueError, KeyError) as e:
        raise ValueError("LLM の返事を読めなかった。もう一度押してください") from e


SYS_IDEAS = (
    "あなたは4コマ漫画の編集者です。ネタに合うオチを5つ、笑いの種類 (勘違い・立場の逆転・やりすぎ・同じことの繰り返し・脱力など) を変えて出します。"
    "expect は、3コマ目までで読者が予想する展開です。punchline は、その予想を裏切る4コマ目の出来事を、誰が何をしたか分かる短い一文で書きます。"
    "身近で分かりやすい出来事にし、比喩や「まるで」は使いません。登場人物の一覧に無い人は出しません。\n"
    "ネタの状況や持ち物をオチでもう一度使い、3コマ目までの頑張りや期待が、4コマ目で台無しになるか、逆の意味になるようにします。\n"
    "例1: ネタ「目覚まし時計を5個かける」→ expect: 今度こそ起きられる / punchline: 5個とも止めて、さっきより深く寝ている。\n"
    "例2: ネタ「お母さんに内緒で部屋を片づける」→ expect: 褒めてもらえる / punchline: 「何か隠しているでしょ」とお母さんに疑われる。\n"
    "例3: ネタ「泥棒が家に入る」→ expect: 何か盗まれる / punchline: 部屋が散らかりすぎていて、泥棒が思わず掃除を始める。")

SYS_PANELS = (
    "あなたは4コマ漫画のネームを作る編集者です。" + "、".join(ROLES) + "。"
    "渡されたオチは変えません。オチに出てくる人や動物は、4コマ目の people に必ず入れます。3コマ目まででオチを明かさず、読者に逆のことを思わせます。\n"
    "place: その場面の場所を日本語の名詞で書きます (例: 学校の廊下、台所)。番号は書きません。\n"
    "people: 1人を1回だけ書きます。\n"
    "action: その人が1人でしている、絵に描ける体の動作を1つ書きます。セリフや気持ちは書きません。"
    "良い例: 机に突っ伏す、右手で前を指さす。悪い例: 葛藤する、説明を聞く。コマごとに動作を変えます。\n"
    "expression: 顔の表情だけを短い言葉で書きます (例: 得意げな顔、青ざめる)。\n"
    "lines: 口に出す言葉か心の声だけを、1つ15字くらい (長くても20字) の自然な話し言葉で書きます。括弧やト書きは書きません。"
    "会話で話が進むように、4コマのうち3コマ以上にセリフを入れます。2人いるコマは掛け合いにします。"
    "オチの鍵になる物や事情は、4コマ目までに必ず誰かが口にします (例: 確定申告がオチなら「確定申告」と言わせる)。"
    "動物は人の言葉を話さず、鳴き声だけにします。")


def cast_text(cast):
    return "、".join(f"{c['name']} ({c['kind']}・{c['look']})" if c["look"] else f"{c['name']} ({c['kind']})" for c in cast)


def panel_schema(cast):
    who = {"type": "string", "enum": [c["name"] for c in cast]}
    return obj(place=STR, people=arr(obj(who=who, action=STR, expression=STR), 0, 2),
               shot={"type": "string", "enum": list(SHOTS)},
               lines=arr(obj(who=who, kind={"type": "string", "enum": list(VOICES)}, text=STR), 0, 2))


def ideas(neta, cast, seed=1, ask=ask):
    d = ask(SYS_IDEAS, f"ネタ: {neta}\n登場人物: {cast_text(cast)}", obj(ideas=arr(obj(kind=STR, expect=STR, punchline=STR), 5, 5)), seed)
    return [{"kind": str(x["kind"]), "punchline": str(x["punchline"])} for x in d["ideas"]]


def translate(cast, ask=ask):
    """見た目の英訳 (07 の欄は英語)。既に英文があるものは変えない。"""
    todo = [c for c in cast if c["look"] and not c.get("look_en")]
    if todo:
        d = ask("人物の見た目を、画像生成用の短い英語 (カンマ区切り) に直します。書かれていないことは足しません。例: 短い黒髪、学生服 → short black hair, school uniform",
                "\n".join(f"{i}: {c['look']}" for i, c in enumerate(todo, 1)),
                obj(looks=arr(STR, len(todo), len(todo))), temperature=0.1, limit=300)
        for c, en in zip(todo, d["looks"]):
            c["look_en"] = re.sub(r"^\s*\d+\s*[:.]\s*", "", str(en)).strip()
    return cast


def shorten(koma, ask=ask):
    """長すぎる・括弧のあるセリフだけを言い直させる。"""
    bad = [(x["panel"], int(x["field"].split(".")[1])) for x in koma["issues"] if x["field"].startswith("lines.")]
    bad = [(i, n) for i, n in dict.fromkeys(bad) if f"lines.{n}.text" not in koma["panels"][i]["locks"]
           and "lines" not in koma["panels"][i]["locks"]]
    if not bad:
        return koma
    d = ask("漫画のセリフを、意味と口調を保ったまま15字以内に言い直します。括弧は使いません。番号の順に答えます。"
            "例: やめろ、その剣は大事な書類に傷をつけかねないぞ → 書類が傷つくだろう！",
            f"話の題: {koma['title']} / オチ: {koma['ochi']}\n"
            + "\n".join(f"{k}: {koma['panels'][i]['lines'][n]['text']}" for k, (i, n) in enumerate(bad, 1)),
            obj(texts=arr(STR, len(bad), len(bad))), temperature=0.3, limit=400)
    new = copy.deepcopy(koma)
    for (i, n), t in zip(bad, d["texts"]):
        new["panels"][i]["lines"][n]["text"] = re.sub(r"^\s*\d+\s*[:：.]\s*", "", text(t))
    new = normalize(new)
    return new if len(new["issues"]) < len(koma["issues"]) else koma


def compose(neta, cast, ochi, seed=1, ask=ask):
    """オチが決まったネタを 4 コマにする。検査に外れたら 1 回だけ作り直し、最後にセリフの字数と括弧だけを 1 回言い直させる。"""
    user = f"ネタ: {neta}\n登場人物: {cast_text(cast)}\nオチ (4コマ目で見せる): {ochi}"
    fmt = obj(title=STR, panels=arr(panel_schema(cast), 4, 4))

    def once(note="", seed=seed):
        d = ask(SYS_PANELS, user + note, fmt, seed)
        return normalize({"neta": neta, "cast": cast, "ochi": ochi, "title": d["title"], "panels": d["panels"]})
    koma, fixed = once(), 0
    if koma["issues"]:
        fixed = 1
        try:
            if not all(x["field"].startswith("lines.") for x in koma["issues"]):
                new = once("\n前の案の直す所:\n" + "\n".join("- " + x["msg"] for x in koma["issues"]), seed + 1)
                koma = min(koma, new, key=lambda k: len(k["issues"]))
            koma = shorten(koma, ask)
        except BROKEN as e:  # 直しに失敗しても、印の付いた今の案は使える
            print("直しに失敗:", e)
    koma["retried"] = fixed
    return koma


def redo(koma, i, seed=1, ask=ask):
    """i 番目のコマだけ作り直す。手で直した欄 (locks) は元のまま残す。"""
    koma = normalize(koma)
    if i not in range(4):
        raise ValueError("コマの番号は 0〜3")
    old = koma["panels"][i]
    plain = [{k: p[k] for k in ("place", "people", "shot", "lines")} for p in koma["panels"]]
    kept = [f"{path} = {json.dumps(get(old, path), ensure_ascii=False)}" for path in old["locks"]]
    base = (f"ネタ: {koma['neta']}\n登場人物: {cast_text(koma['cast'])}\nオチ: {koma['ochi']}\n今の4コマ:\n"
            + json.dumps(plain, ensure_ascii=False) + f"\n\n{i + 1}コマ目だけを別の案に作り直してください ({ROLES[i]})。前後のコマにつなげます。"
            + ("\n次の欄は決まっているので、これに合わせます: " + " / ".join(kept) if kept else ""))
    best, note = None, ""
    for k in range(2):
        try:
            new = keep_locks(old, ask(SYS_PANELS, base + note, panel_schema(koma["cast"]), seed + k))
            trial = normalize({**koma, "panels": [new if j == i else p for j, p in enumerate(koma["panels"])]})
        except BROKEN:
            if best is None:
                raise
            break
        bad = [x for x in trial["issues"] if x["panel"] == i]
        if best is None or len(bad) < best[0]:
            best = len(bad), trial
        if not bad:
            break
        note = "\n前の案の直す所:\n" + "\n".join("- " + x["msg"] for x in bad)
    return best[1]


def get(panel, path):
    x = panel
    for k in path.split("."):
        x = x[int(k)] if isinstance(x, list) else x[k]
    return x


def keep_locks(old, new):
    """locks の欄を old から new へ写す。path の例: place / lines / people.0.action

    直した欄が別の人に付かないよう、人物は名前で合わせ、セリフは話す人ごと残す。
    """
    new = {**copy.deepcopy(new), "locks": []}
    for k in ("place", "shot", "people", "lines"):
        if k in old["locks"]:
            new[k] = copy.deepcopy(old[k])
            new["locks"].append(k)
    for k in ("people", "lines"):
        if k in old["locks"]:
            continue
        mine = {}
        for path in old["locks"]:
            if path.startswith(k + "."):
                mine.setdefault(int(path.split(".")[1]), []).append(path.split(".")[2])
        names = [old[k][n]["who"] for n in mine] if k == "people" else []
        rows = [(x, []) for x in new[k] if x["who"] not in names][:2 - len(mine)]
        for n in sorted(mine):
            row = copy.deepcopy(old[k][n])
            if k == "people":
                same = next((x for x in new[k] if x["who"] == row["who"]), {})
                row.update({f: v for f, v in same.items() if f not in mine[n]})
            rows.insert(n, (row, mine[n]))
        new[k] = [x for x, _ in rows]
        new["locks"] += [f"{k}.{n}.{f}" for n, (_, fs) in enumerate(rows) for f in fs]
    return new


# ---- 形をそろえる・検査 ----

LOCK = re.compile(r"place|shot|people|lines|people\.[01]\.(who|action|expression)|lines\.[01]\.(who|kind|text)")


def text(x, n=200):
    if not isinstance(x, str):
        raise ValueError("文字でない欄がある")
    return re.sub(r"\.{2,}|・{3,}", "…", re.sub(r"\s+", " ", x)).strip()[:n]


def one_of(x, allowed, what):
    if x not in allowed:
        raise ValueError(f"{what}に無い値: {x}")
    return x


def clean_cast(cast):
    out = [{"name": text(c["name"], 20), "kind": one_of(c["kind"], KINDS, "種類"), "look": text(c.get("look", "")),
            "look_en": text(c.get("look_en", ""), 300)} for c in cast]
    names = [c["name"] for c in out]
    if not 1 <= len(out) <= 4 or not all(names) or len(set(names)) != len(names):
        raise ValueError("登場人物は 1〜4 人。名前は空にせず、重ならないようにする")
    return out


def normalize(koma):
    """画面や LLM から来たものを決まった形にし、検査の印 (issues) を付け直す。"""
    cast = clean_cast(koma["cast"])
    names = [c["name"] for c in cast]
    if len(koma["panels"]) != 4:
        raise ValueError("コマが 4 つでない")
    panels = []
    for p in koma["panels"]:
        q = {"place": text(p["place"]), "shot": one_of(p["shot"], SHOTS, "写す範囲"),
             "people": [{"who": one_of(x["who"], names, "登場人物"), "action": text(x["action"]),
                         "expression": text(x["expression"])} for x in p["people"][:2]],
             "lines": [{"who": one_of(x["who"], names, "登場人物"), "kind": one_of(x["kind"], VOICES, "声の種類"),
                        "text": text(x["text"])} for x in p["lines"][:2]]}
        q["locks"] = []
        for path in dict.fromkeys(p.get("locks", [])):
            if LOCK.fullmatch(path):
                try:
                    get(q, path)
                except IndexError:
                    continue
                q["locks"].append(path)
        panels.append(q)
    out = {"neta": text(koma["neta"], 500), "cast": cast, "ochi": text(koma["ochi"], 500), "title": text(koma.get("title", ""), 40),
           "panels": panels}
    if not out["neta"]:
        raise ValueError("ネタが空")
    if koma.get("id"):
        out["id"] = check_id(koma["id"])
    if "retried" in koma:
        out["retried"] = int(koma["retried"])
    out["issues"] = check(panels, [n for n in names if n in out["ochi"]])
    return out


def check(panels, last=()):
    """決まりに外れた所。[{panel, field, msg}]。last = オチに出てくる名前 (4 コマ目に要る)"""
    out = []

    def bad(i, field, msg):
        out.append({"panel": i, "field": field, "msg": f"{i + 1}コマ目: {msg}"})
    for i, p in enumerate(panels):
        if (not re.search(r"[ぁ-んァ-ヶ一-龠]", p["place"]) or p["place"] in "起承転結"
                or re.fullmatch(r"(場所|場面|コマ|シーン)?\s*[\d０-９一二三四]+\s*(コマ目?|番目?)?", p["place"])):
            bad(i, "place", "場所が書かれていない")
        whos = [x["who"] for x in p["people"]]
        if len(set(whos)) != len(whos):
            bad(i, "people", "同じ人が 2 回出ている")
        for n, x in enumerate(p["people"]):
            if not x["action"]:
                bad(i, f"people.{n}.action", f"{x['who']}の動作が空")
            if i and x["action"] and any(y["who"] == x["who"] and y["action"] == x["action"] for y in panels[i - 1]["people"]):
                bad(i, f"people.{n}.action", f"{x['who']}の動作が前のコマと同じ")
        for n, x in enumerate(p["lines"]):
            if not x["text"]:
                bad(i, f"lines.{n}.text", "セリフが空")
            if len(x["text"]) > MAX_LINE:
                bad(i, f"lines.{n}.text", f"セリフが {MAX_LINE} 字を超えている「{x['text']}」")
            if re.search(r"[()（）「」『』\[\]【】]", x["text"]):
                bad(i, f"lines.{n}.text", f"セリフに括弧がある「{x['text']}」")
    for name in last:
        there = [x["who"] for x in panels[3]["people"]]
        if name not in there and not (len(there) == 2 and set(there) <= set(last)):  # 3 人以上は入りきらない
            bad(3, "people", f"オチに出てくる{name}がいない")
    return out


# ---- 描く ----

TURN = set("ー〜～—―–‐…‥-~「」『』（）()【】[]→←")
SMALL = set("ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ")
PAIR = {"！": "!", "？": "?"}
NO_HEAD = set("、。，．・ー〜～…‥！？!?」』）)") | SMALL


def font(size):
    return ImageFont.truetype(FONT, size)


def cells(s):
    """縦書きの 1 マスずつに分ける。「！？」と 2 桁までの数字は 1 マスに入れる。"""
    return re.findall(r"[!?！？]{2}|(?<!\d)\d{2}(?!\d)|.", s)


def columns(s, n):
    """1 行 n マスで折る。行の頭に来てはいけない字は前の行の終わりに残す。"""
    cs, out = cells(s), []
    while cs:
        k = min(n, len(cs))
        while k < len(cs) and cs[k][0] in NO_HEAD and k < n + 2:
            k += 1
        out.append(cs[:k])
        cs = cs[k:]
    return out


def glyph(img, c, x, y, size):
    """(x, y) を左上とする 1 マスに 1 文字を縦書きで置く。"""
    f, d = font(size), ImageDraw.Draw(img)
    if len(c) == 2:
        c = "".join(PAIR.get(k, k) for k in c)
        d.text((x + (size - d.textlength(c, f)) / 2, y), c, 0, f)
    elif c in TURN:
        t = Image.new("L", (size * 2, size * 2), 0)
        ImageDraw.Draw(t).text((size, size), c, 255, f, anchor="mm")
        t = t.rotate(-90)
        img.paste(0, (round(x - size / 2), round(y - size / 2)), t)
    elif c in "、。，．":
        d.text((x + size * 0.6, y - size * 0.6), c, 0, f)
    elif c in SMALL:
        d.text((x + size * 0.12, y - size * 0.12), c, 0, f)
    else:
        d.text((x + (size - d.textlength(c, f)) / 2, y), c, 0, f)


def balloon(img, line, right, top, wmax, hmax):
    """右上の角を (right, top) に合わせて吹き出しを描き、その四角を返す。入るまで字を小さくする。"""
    for size in range(36, 11, -2):
        pad, step = round(size * 0.9), round(size * 1.3)
        cols = columns(line["text"], max(5, min(8, (hmax - 2 * pad) // size - 2)))
        w, h = 2 * pad + size + step * (len(cols) - 1), 2 * pad + size * max(map(len, cols), default=1)
        if w <= wmax and h <= hmax:
            break
    box = [right - w, top, right, top + h]
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(box, round(size * 1.5) if line["kind"] == "心の声" else round(size * 0.6), 255, 0, 3)
    if line["kind"] == "心の声":
        for k, r in enumerate((9, 6)):
            cx, cy = right - w / 2 - 8 * k, top + h + 12 + 20 * k
            d.ellipse([cx - r, cy - r, cx + r, cy + r], 255, 0, 3)
    else:
        cx = right - w / 2
        d.polygon([(cx - 10, top + h - 2), (cx + 10, top + h - 2), (cx, top + h + 22)], 255)
        d.line([(cx - 10, top + h - 1), (cx, top + h + 22), (cx + 10, top + h - 1)], 0, 3)
    for k, col in enumerate(cols):
        for n, c in enumerate(col):
            glyph(img, c, right - pad - size - step * k, top + pad + size * n, size)
    return box


def write(d, s, x, y, w, h, size=24):
    """横書きを幅 w・高さ h に収める。"""
    for size in range(size, 9, -2):
        f, rows = font(size), [""]
        for c in s:
            if d.textlength(rows[-1] + c, f) > w:
                rows.append("")
            rows[-1] += c
        if len(rows) * size * 1.25 <= h:
            break
    for k, r in enumerate(rows):
        d.text((x, y + k * size * 1.25), r, 0, f)


def draw_panel(p, w, h):
    img = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(img)
    # 先に話す人を右に置く。話さない人は残った側
    said = list(dict.fromkeys(x["who"] for x in p["lines"]))
    people = sorted(p["people"], key=lambda x: said.index(x["who"]) if x["who"] in said else len(said))
    top = 44
    write(d, f"{p['place']}　[{p['shot']}]", 14, 10, w - 28, 28, 22)
    slot, low = w // max(len(people), 1), round(h * 0.62)
    for k, x in enumerate(people):
        left = w - slot * (k + 1)
        r = {"全身": 24, "上半身": 34, "顔": 46}[p["shot"]]
        cx, cy = left + 66, low + 62
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=110, width=3)
        if p["shot"] != "顔":
            d.arc([cx - r * 1.6, cy + r, cx + r * 1.6, cy + r * 3.4], 180, 360, 110, 3)
        write(d, x["who"], left + 126, low, slot - 140, 32, 26)
        write(d, x["action"], left + 126, low + 36, slot - 140, 108, 24)
        write(d, "顔: " + x["expression"] if x["expression"] else "", left + 126, low + 150, slot - 140, h - low - 156, 20)
    right, room = w - 18, (w - 54) // max(len(p["lines"]), 1)
    for x in p["lines"]:
        if x["text"]:
            balloon(img, x, right, top + 20, room, low - top - 64)
            if len(said) > 1 or x["who"] not in [y["who"] for y in people]:  # 誰の声か分かるように
                write(d, x["who"], max(right - room, right - d.textlength(x["who"], font(16))), top, room, 20, 16)
        right -= room + 18
    d.rectangle([0, 0, w - 1, h - 1], outline=0, width=5)
    return img


def draw(koma, w=900, ratio=RATIO):
    """縦 4 段のネーム。"""
    h, gap, head, m = round(w * ratio), 26, 90, 40
    img = Image.new("L", (w + 2 * m, head + 4 * h + 3 * gap + m), 255)
    write(ImageDraw.Draw(img), koma["title"], m, 28, w, 50, 38)
    for i, p in enumerate(koma["panels"]):
        img.paste(draw_panel(p, w, h), (m, head + i * (h + gap)))
    return img


# ---- 保存 ----

saving = threading.Lock()


def check_id(x):
    if not isinstance(x, str) or not ID.fullmatch(x):
        raise ValueError("保存の名前が正しくない")
    return x


def save(koma, out=None):
    """koma.json と name.png を書く。id が無ければ新しく作る。"""
    out = out or OUT
    koma = normalize(koma)
    with saving:
        t = time.time()
        while "id" not in koma:
            name = time.strftime("%Y%m%d-%H%M%S", time.localtime(t))
            if not os.path.exists(os.path.join(out, name)):
                koma["id"] = name
            t += 1
        folder = os.path.join(out, koma["id"])
        os.makedirs(folder, exist_ok=True)
        draw(koma).save(os.path.join(folder, "name.png"))
        tmp = os.path.join(folder, "koma.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(koma, f, ensure_ascii=False, indent=1)
        os.replace(tmp, os.path.join(folder, "koma.json"))  # 途中で落ちても前の内容を壊さない
    return koma


def load(name, out=None):
    path = os.path.join(out or OUT, check_id(name), "koma.json")
    if not os.path.exists(path):
        raise ValueError("保存した 4 コマが無い: " + name)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def saved(out=None, n=50):
    """新しい順の [{id, title}]"""
    out, rows = out or OUT, []
    for name in sorted(os.listdir(out) if os.path.isdir(out) else [], reverse=True):
        if ID.fullmatch(name) and len(rows) < n:
            try:
                rows.append({"id": name, "title": load(name, out)["title"]})
            except (ValueError, KeyError):
                continue
    return rows


def api(path, s):
    """画面からの要求 (/api/koma/…)。知らない名前なら None。"""
    try:
        return route(path, s)
    except ValueError:
        raise
    except BROKEN as e:
        raise ValueError("中身の形が崩れている。もう一度押してください") from e


def route(path, s):
    if path == "ideas":
        return {"ideas": ideas(need(s, "neta"), clean_cast(s["cast"]), int(s.get("seed") or 1))}
    if path == "make":
        neta, ochi = need(s, "neta"), need(s, "ochi")
        return save(compose(neta, translate(clean_cast(s["cast"])), ochi, int(s.get("seed") or 1)))
    if path == "redo":
        translate(s["koma"]["cast"])
        return save(redo(s["koma"], int(s["panel"]), int(s.get("seed") or 1)))
    if path == "save":
        return save(s["koma"])
    if path == "load":
        return normalize(load(s["id"]))
    if path == "list":
        return {"saved": saved()}
    return None


def need(s, key):
    v = text(s.get(key, ""), 500)
    if not v:
        raise ValueError({"neta": "ネタ", "ochi": "オチ"}[key] + "が空")
    return v


# ---- まとめて走らせる ----

def load_neta(which, path=NETA):
    with open(path, encoding="utf-8") as f:
        next(f)
        rows = [x.rstrip("\n").split("\t") for x in f if x.strip()]
    return [{"neta": r[1], "cast": clean_cast([dict(zip(("name", "kind", "look"), c.split(":"))) for c in r[2].split("|")]),
             "ochi": r[3]} for r in rows if r[0] == which]


def run(a, n, r, known, picks, ipath):
    k = str(n)
    if not r["ochi"]:
        if k not in known:
            t = time.time()
            known[k] = {"neta": r["neta"], "ideas": ideas(r["neta"], r["cast"]), "sec": round(time.time() - t, 1)}
            with open(ipath, "w", encoding="utf-8") as f:
                json.dump(known, f, ensure_ascii=False, indent=1)
        print(f"オチ案 {known[k]['sec']} 秒")
        for x in known[k]["ideas"]:
            print("  -", x["kind"], ":", x["punchline"])
        if picks.get(k, 0) is None:
            print("使えるオチが無い (不合格)")
            return
        r["ochi"] = known[k]["ideas"][picks.get(k, 0)]["punchline"]
    if a.ideas_only:
        return
    t = time.time()
    koma = compose(r["neta"], r["cast"], r["ochi"])
    koma["sec"] = round(time.time() - t, 1)
    draw(koma).save(os.path.join(a.out, f"{n}.png"))
    with open(os.path.join(a.out, f"{n}.json"), "w", encoding="utf-8") as f:
        json.dump(koma, f, ensure_ascii=False, indent=1)
    print(f"4 コマ {koma['sec']} 秒・作り直し {koma['retried']} 回・題: {koma['title']}・オチ: {koma['ochi']}")
    for i, p in enumerate(koma["panels"], 1):
        print(f" {i} [{p['shot']}] {p['place']} | " + " ; ".join(f"{x['who']}: {x['action']} ({x['expression']})" for x in p["people"])
              + " | " + " / ".join(f"{x['who']}<{x['kind']}>「{x['text']}」" for x in p["lines"]))
    for x in koma["issues"]:
        print("  ! " + x["msg"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="調整", choices=("調整", "判定", "予備"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--ideas-only", action="store_true", help="オチの案だけを出して ideas.json に書く")
    ap.add_argument("--only", type=int, nargs="*", help="この番号 (1 始まり) だけ")
    ap.add_argument("--picks", help="オチの番号の JSON {ネタの番号: 0〜4、使えるものが無ければ null}")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ipath = os.path.join(a.out, "ideas.json")
    known = json.load(open(ipath, encoding="utf-8")) if os.path.exists(ipath) else {}
    picks = json.load(open(a.picks, encoding="utf-8")) if a.picks else {}
    for n, r in enumerate(load_neta(a.set), 1):
        k = str(n)
        if a.only and n not in a.only:
            continue
        print(f"\n## {n} {r['neta']}", flush=True)
        try:
            run(a, n, r, known, picks, ipath)
        except BROKEN as e:
            print("  失敗:", repr(e))


if __name__ == "__main__":
    main()
