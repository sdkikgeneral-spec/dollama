"""日本語の指示を画像モデル向けの英文 + danbooru タグへ直す (src/prompts/02-words-llm.md)。

語彙集で確実に拾う → 小型 LLM で文にする → 実在しないタグを落とす、の 3 段。
LLM は Ollama (127.0.0.1) を使う。

使用例:
  python scripts/dollma_prompt_compiler.py --model qwen3:4b --out src/prompts/result/02/qwen3-4b_vocab.jsonl
  python scripts/dollma_prompt_compiler.py --model qwen3:4b --no-vocab --out ...
"""
import argparse
import csv
import json
import os
import re
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOCAB = os.path.join(ROOT, "src", "prompts", "data", "manga_vocab.tsv")
TAGS = os.path.join(ROOT, "data", "bitnet", "cache", "selected_tags.csv")
CASES = os.path.join(ROOT, "src", "prompts", "data", "instructions30.txt")

SCHEMA = {
    "type": "object",
    "properties": {
        "caption": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 20},
    },
    "required": ["caption", "tags"],
}

SYSTEM = (
    "You convert a Japanese drawing instruction for a manga panel into an English image prompt.\n"
    "Return JSON with two fields.\n"
    "caption: 1 to 3 plain English sentences that translate the instruction completely: pose, hands, objects, "
    "emotion, camera. Do not drop anything.\n"
    "tags: danbooru tags in lowercase with underscores.\n"
    "Never invent. If the instruction does not say what a hand does, where the camera is, or what someone wears, "
    "do not mention it. Do not write that something is absent.\n"
    "Example instruction: 右手で傘をさし、左手で犬を抱えて歩く\n"
    'Example output: {"caption": "A person walks while holding an umbrella overhead in the right hand and '
    'carrying a dog in the left arm.", "tags": ["walking", "holding_umbrella", "dog"]}'
)


def load_vocab(path=VOCAB):
    """語彙集を読む。[{cat, ja: [言い方...], en, tags: [...]}]"""
    out = []
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            cat, ja, en, tags = line.rstrip("\n").split("\t")
            out.append({"cat": cat, "ja": ja.split("/"), "en": en, "tags": [t for t in tags.split(",") if t]})
    return out


def load_tags(path=TAGS):
    """danbooru の一般タグ (category 0) の集合。"""
    with open(path, encoding="utf-8") as f:
        return {r["name"] for r in csv.DictReader(f) if r["category"] == "0"}


# 五段動詞の語尾 → (連用形, て/た形の語幹)
GODAN = {"う": ("い", "っ"), "つ": ("ち", "っ"), "る": ("り", "っ"), "む": ("み", "ん"), "ぶ": ("び", "ん"),
         "ぬ": ("に", "ん"), "く": ("き", "い"), "ぐ": ("ぎ", "い"), "す": ("し", "し")}


def variants(ja):
    """辞書形の言い方から、文中に現れる活用形を作る (腕を組む → 腕を組み・腕を組んで・腕を組んだ)。

    一段と五段は字面で区別できないので「る」は両方作る。実在しない形は文に現れないだけで害は無い。
    """
    out = [ja]
    if ja.endswith("する") and len(ja) > 3:
        return out + [ja[:-2] + x for x in ("して", "した", "し、")]
    if len(ja) == 2 and "一" <= ja[0] <= "鿿" and ja[-1] in GODAN:  # 怒る → 怒って・怒った・怒りながら (怒り だけでは別の語に当たる)
        te = ja[0] + GODAN[ja[-1]][1]
        stem = ja[0] + GODAN[ja[-1]][0]
        return out + [stem + "ながら", stem + "、"] + ([te + "で", te + "だ"] if ja[-1] in "むぶぬぐ" else [te + "て", te + "た"])
    if ja[-1] == "い" and len(ja) > 1:  # 悲しい → 悲しそう・悲しくて
        return out + [ja[:-1] + "そう", ja[:-1] + "くて"]
    if len(ja) < 3 or ja[-1] not in GODAN:
        return out
    stem, (i, te) = ja[:-1], GODAN[ja[-1]]
    voiced = ja[-1] in "むぶぬぐ"
    out += [stem + i, stem + te + ("で" if voiced else "て"), stem + te + ("だ" if voiced else "た")]
    if ja[-1] == "る":
        out += [stem + "て", stem + "た", stem + "、"]
    return out


def lookup_at(text, vocab):
    """指示に含まれる語を語彙集から引く。長い言い方を優先し、使った文字は再利用しない。[(位置, 項目, 終わり)] を出現順で返す。"""
    pairs = sorted(((v, e) for e in vocab for j in e["ja"] for v in variants(j)), key=lambda p: -len(p[0]))
    used = [False] * len(text)
    hits = []
    for ja, e in pairs:
        start = 0
        while True:
            i = text.find(ja, start)
            if i < 0:
                break
            if not any(used[i:i + len(ja)]):
                used[i:i + len(ja)] = [True] * len(ja)
                if all(h[1] is not e for h in hits):
                    hits.append((i, e, i + len(ja)))
            start = i + 1
    return sorted(hits, key=lambda h: h[0])


def lookup(text, vocab):
    """lookup_at の項目だけ。"""
    return [e for _, e, _ in lookup_at(text, vocab)]


def parse_json(text):
    """LLM の出力から JSON を取り出す。形が違えば None。"""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(d.get("caption"), str) or not d["caption"].strip() or not isinstance(d.get("tags"), list):
        return None
    return d


def merge_tags(llm_tags, hits, known):
    """語彙集のタグを先頭に必ず入れ、LLM のタグは実在するものだけ足す。戻り値 (採用, 落としたもの)。"""
    kept = []
    for t in (t for e in hits for t in e["tags"]):
        if t not in kept:
            kept.append(t)
    dropped = []
    for raw in llm_tags:
        t = re.sub(r"\s+", "_", str(raw).strip().lower())
        if t in known:
            if t not in kept:
                kept.append(t)
        else:
            dropped.append(t)
    return kept, dropped


def build_user(text, hits):
    """LLM へ渡す本文。語彙集で当たった説明を必須項目として添える。"""
    s = f"Instruction: {text}"
    if hits:
        s += "\nThe caption must express every item below:\n" + "\n".join(f"- {'/'.join(e['ja'])}: {e['en']}" for e in hits)
    return s


def ask(model, user, url="http://127.0.0.1:11434/api/chat"):
    """Ollama に 1 回聞く。(本文, 秒, 生成 token 数, tok/s) を返す。"""
    body = {
        "model": model, "stream": False, "think": False, "format": SCHEMA,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
        "options": {"temperature": 0.1, "seed": 1, "num_predict": 400, "num_ctx": 4096},
    }
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    n = d.get("eval_count", 0)
    return d["message"]["content"], time.time() - t0, n, n / max(d.get("eval_duration", 0) / 1e9, 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--no-vocab", action="store_true", help="語彙集を使わない (比較用)")
    ap.add_argument("--cases", default=CASES)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    vocab, known = load_vocab(), load_tags()
    with open(a.cases, encoding="utf-8") as f:
        cases = [x.strip() for x in f if x.strip()]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    ask(a.model, "Instruction: 立つ")  # モデルの読み込みを計測から外す
    ok, secs, rates = 0, [], []
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for i, text in enumerate(cases, 1):
            hits = [] if a.no_vocab else lookup(text, vocab)
            raw, sec, n, rate = ask(a.model, build_user(text, hits))
            d = parse_json(raw)
            tags, dropped = merge_tags(d["tags"] if d else [], hits, known)
            ok += d is not None
            secs.append(sec)
            rates.append(rate)
            f.write(json.dumps({"id": i, "ja": text, "hits": [e["ja"][0] for e in hits], "ok": d is not None,
                                "caption": d["caption"] if d else raw, "tags": tags, "dropped": dropped,
                                "sec": round(sec, 2), "tokens": n}, ensure_ascii=False) + "\n")
    mid = len(secs) // 2
    print(f"{a.model} vocab={not a.no_vocab} json_ok={ok}/{len(cases)} "
          f"sec_median={sorted(secs)[mid]:.2f} tok/s_median={sorted(rates)[mid]:.1f}")


if __name__ == "__main__":
    main()
