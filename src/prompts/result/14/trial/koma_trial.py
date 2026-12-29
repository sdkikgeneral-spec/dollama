# 4コマの下読み (計画のための試し・本実装ではない)
import json, sys, time, urllib.request
P = {"type": "object", "properties": {
    "place": {"type": "string"}, "who": {"type": "array", "items": {"type": "string"}},
    "action": {"type": "string"}, "expression": {"type": "string"},
    "shot": {"type": "string", "enum": ["全身", "上半身", "顔"]},
    "lines": {"type": "array", "maxItems": 2, "items": {"type": "object", "properties": {
        "who": {"type": "string"}, "text": {"type": "string"}}, "required": ["who", "text"]}}},
    "required": ["place", "who", "action", "expression", "shot", "lines"]}
S = {"type": "object", "properties": {"title": {"type": "string"}, "punchline": {"type": "string"},
     "panels": {"type": "array", "minItems": 4, "maxItems": 4, "items": P}},
     "required": ["punchline", "title", "panels"]}
SYS = ("あなたは4コマ漫画のネームを作る編集者です。渡されたネタを4コマ (起・承・転・結) に割ってください。"
       "まず punchline にオチを一文で決め、4コマ目でそのオチを見せます。3コマ目まででオチを明かしてはいけません。"
       "ネタにオチが書いてあれば変えずに使います。ネタに無い人物は増やしません。"
       "action は1コマに1つの、絵に描ける動作を日本語で書きます。セリフは1つ20字以内、1コマ2つまで、無くても構いません。")
CASES = ["猫が会議に乱入する",
         "先輩が後輩にかっこよく道を教えるが、オチは先輩自身が迷子だった",
         "ダイエット中の女の子が、冷蔵庫のケーキを我慢しようとする",
         "魔王の城にたどり着いた勇者。魔王は確定申告に追われていて戦うどころではない。勇者が手伝う羽目になる"]
for m in sys.argv[1:]:
    for c in CASES:
        b = {"model": m, "stream": False, "think": False, "format": S,
             "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": "ネタ: " + c}],
             "options": {"temperature": 0.7, "seed": 1, "num_predict": 1500, "num_ctx": 8192}}
        t = time.time()
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/chat",
                json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=280))
            d = json.loads(r["message"]["content"])
        except Exception as e:
            print("==", m, c, "ERR", repr(e)[:200]); continue
        print(f"\n== {m} | {c} | {time.time()-t:.1f}s\n題: {d['title']} / オチ: {d['punchline']}")
        for i, p in enumerate(d["panels"], 1):
            print(f" {i} [{p['shot']}] {p['place']} | {'・'.join(p['who'])} | {p['action']} | {p['expression']} | " +
                  " / ".join(f"{l['who']}「{l['text']}」" for l in p["lines"]))
