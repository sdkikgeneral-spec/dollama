"""顔立ちと表情の言葉 (src/prompts/08-face-words.md)。

小型 LLM は目・眉・口の細かな差を落とすので、ここの英文は LLM を通さず文面へそのまま入れる。
"""
import os
import random
import re

import dollma_prompt_compiler as pc

FACES = os.path.join(pc.ROOT, "src", "prompts", "data", "face_vocab.tsv")
SCENES = os.path.join(pc.ROOT, "src", "prompts", "data", "face_scenes.tsv")
LOOKS, EXPRS = ("顔立ち",), ("感情", "場面")
# 表情の言葉の直前にあるときだけ効く。長い言い方を先に見る
STRENGTH = {"ものすごく": "extremely exaggerated and intense", "とても": "strong and obvious", "かなり": "strong and obvious",
            "すごく": "strong and obvious", "ちょっと": "faint and subtle", "わずかに": "faint and subtle",
            "少し": "faint and subtle", "少しだけ": "faint and subtle", "すこし": "faint and subtle", "軽く": "faint and subtle",
            "とっても": "strong and obvious", "激しく": "extremely exaggerated and intense",
            "めちゃくちゃ": "extremely exaggerated and intense"}
# 当たった語の直後がこれなら、その顔ではない (怒っていない・泣くな・笑顔ではなく・サングラスを外す・怒り肩・真剣で斬る)
NOT = re.compile(r"い?ない|い?ません|では?な[いく]|じゃな[いく]|できな[いく]|な(?=$|[、。!！と])|を(外|取|脱|はず|と)|肩|で(斬|切|打)")
YOUNG = {"幼い顔", "少年の顔", "十代の顔"}
# おまかせで必ず選ぶ仲間と、ときどき足す仲間 (確率)
ALWAYS = ("目", "眉", "輪郭", "年齢と肌", "髪型")
SOMETIMES = {"鼻": 0.5, "口": 0.5, "ひげ": 0.35, "傷とほくろ": 0.2, "眼鏡": 0.25, "髪色": 0.4}
HAIR = re.compile(r"\b(hair|\w+-haired|bangs|ponytail|twintails|braids?|bald|bob cut|bun|mohawk|afro|pixie cut|updo)\b", re.I)
HAIR_PHRASE = re.compile(r"\s*\b(with )?((very|long|short|medium|straight|curly|wavy|messy|black|white|blonde|brown|silver) )*hair\b", re.I)


def load(path=FACES):
    """[{cat, group, ja: [言い方...], en, tags: [...], level, sex}]"""
    out = []
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            cat, group, ja, en, tags, level, sex = line.rstrip("\r\n").split("\t")
            out.append({"cat": cat, "group": group, "ja": ja.split("/"), "en": en,
                        "tags": [t for t in tags.split(",") if t], "level": int(level), "sex": sex})
    return out


def load_scenes(path=SCENES):
    """画面の見出し一覧 [{head, group, ja, note}]。1 つの表情を何か所に載せてもよい。"""
    with open(path, encoding="utf-8") as f:
        next(f)
        return [dict(zip(("head", "group", "ja", "note"), x.rstrip("\r\n").split("\t"))) for x in f if x.strip()]


def strength_before(text, i):
    """text の i 文字目の直前にある強さの言葉。無ければ空。"""
    head = text[:i].rstrip("、 　")
    return next((w for w in STRENGTH if head.endswith(w)), "")


def find(text, faces, vocab=()):
    """文中の顔の言葉を [(項目, 強さ)] で返す。vocab の長い言い方と重なる所では拾わない。"""
    return [(e, strength_before(text, i)) for i, e, _ in spans(text, faces, vocab)]


def spans(text, faces, vocab=(), negated=False):
    """find の [(始まり, 項目, 終わり)] 版。negated なら打ち消された言葉も含める。"""
    own = {id(e) for e in faces}
    return [(i, e, j) for i, e, j in pc.lookup_at(text, [*vocab, *faces]) if id(e) in own and (negated or not (
        NOT.match(text[j:]) or (e["group"] == "年齢と肌" and text[j:].startswith("を"))))]


def without_expr(text, faces, vocab=()):
    """文から表情の言葉 (直前の強さも) を抜く。画面で別の表情を選んだとき、LLM に元の感情を書かせないため。"""
    for i, e, j in reversed(spans(text, faces, vocab, True)):
        if e["cat"] in EXPRS:
            head, w = text[:i], strength_before(text, i)
            text = (head[:head.rfind(w)] if w else head) + text[j:]
    return text.strip("、。 　")


def check_field(s, faces):
    """顔立ち欄に、一覧に無い言葉や人物と合わない言葉があれば ValueError。"""
    for part in filter(None, (p.strip() for p in re.split(r"[、,，]", s.get("face") or ""))):
        hit = [e for e, _ in find(part, faces) if e["cat"] in LOOKS]
        if not hit:
            raise ValueError("顔立ちの一覧に無い: " + part)
        if any(not fits(e, s) for e in hit):
            raise ValueError("人物の性別と合わない顔立ち: " + part)


def fits(e, s):
    return e["sex"] in ("", (s.get("who") or "女性")[:1])


def named(name, faces):
    """画面で選んだ名前の項目。無ければ None。"""
    return next((e for e in faces if name and name in e["ja"]), None)


def random_faces(seed, sex, faces, n=4):
    """互いに違う顔を n 人分。[[項目...]...]。同じ seed・性別・人数なら同じ顔になる。"""
    rng = random.Random(f"{seed}-{sex}")
    pool = {}
    for e in faces:
        if e["cat"] in LOOKS and e["sex"] in ("", sex):
            pool.setdefault(e["group"], []).append(e)
    out = [[] for _ in range(n)]
    for g in (*ALWAYS, *SOMETIMES):
        items = pool.get(g, [])
        if not items:
            continue
        picks = rng.sample(items, min(n, len(items)))
        for k in range(n):
            use = rng.random() < SOMETIMES.get(g, 1.0)
            if use and not (g == "ひげ" and any(e["ja"][0] in YOUNG for e in out[k])):
                out[k].append(picks[k % len(picks)])
    return out


def resolve(s, text_hits, faces, auto=None):
    """1 枚分の顔を決める。画面で選んだものを優先し、足りない所を指示文とおまかせで埋める。

    同じ仲間 (目・髪型など) は先に決まった 1 つだけを使う。戻り値 (顔立ち [項目], 表情 [(項目, 強さ)])。
    """
    looks, groups = [], set()
    chosen = [e for e, _ in find(s.get("face", ""), faces) if e["cat"] in LOOKS]
    said = [e for e, _ in text_hits if e["cat"] in LOOKS]
    for src in (chosen, said, auto or []):
        new = [e for e in src if e["group"] not in groups and fits(e, s)]
        looks += [e for e in new if e not in looks]
        groups |= {e["group"] for e in new}
    e = named(s.get("expr", ""), [x for x in faces if x["cat"] in EXPRS])
    exprs = [(e, s.get("expr_level", ""))] if e else [h for h in text_hits if h[0]["cat"] in EXPRS]
    return looks, exprs


def describe(looks, exprs):
    """文面の部品 {look: 顔立ちの英文, tags: タグ, expr: 表情の文, hair: 髪型を含むか}。"""
    tags = list(dict.fromkeys(t for e in [*looks, *(x for x, _ in exprs)] for t in e["tags"]))
    text = " ".join("Facial expression" + (f", {STRENGTH[w]}" if w in STRENGTH else "") + f": {e['en']}." for e, w in exprs)
    return {"look": ", ".join(e["en"] for e in looks), "tags": tags, "expr": text,
            "hair": any(e["group"] == "髪型" for e in looks)}


def drop_hair(look):
    """見た目欄から髪の指定を外す (顔立ちで髪型を選んだとき用)。"""
    parts = [p.strip() for p in look.split(",")]
    parts = [HAIR_PHRASE.sub("", p).strip() if len(p.split()) > 4 else "" if HAIR.search(p) else p for p in parts]
    return ", ".join(p for p in parts if p)
