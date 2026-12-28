"""08 段 2 の採点ページを作る。使い方: python page.py data/pose_out/run72.json"""
import html
import json
import os
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, "scripts"]
from run72 import EXPR48, PAIRS  # noqa: E402

OUT = os.path.join(HERE, "..", "score")
os.makedirs(OUT, exist_ok=True)
rows = json.load(open(sys.argv[1], encoding="utf-8"))
img = {}
for i, r in enumerate(rows, 1):
    p = os.path.join("data", "pose_out", r["job"], "1.png")
    if r["error"] or not os.path.exists(p):
        continue
    im = Image.open(p).convert("RGB")
    im.thumbnail((900, 900))
    im.save(os.path.join(OUT, f"{i:02}.jpg"), quality=88)
    img[r["kind"], r["name"]] = f"{i:02}.jpg"


def pic(kind, name):
    f = img.get((kind, name))
    return f'<a href="{f}" target="_blank"><img src="{f}" alt="{html.escape(name)}"></a>' if f else "<p>絵なし</p>"


def card(key, title, pics, yes, no):
    return (f'<section data-k="{key}"><h3>{html.escape(title)}</h3><div class="p">{pics}</div>'
            f'<p><button data-v="1">{yes}</button> <button data-v="0">{no}</button></p></section>')


faces = [r for r in rows if r["kind"] == "顔"]
kind = {x: g for g, ws in EXPR48.items() for x in ws.split()}
a = "".join(card(f"f{i:02}", f"{i}. {r['who']}: {r['name']}", pic("顔", r["name"]), "ほかと違う顔", "似た顔がある")
            for i, r in enumerate(faces, 1))
b, n = "", 0
for g, ws in EXPR48.items():
    b += f"<h2 class='w'>{g}</h2>"
    for x in ws.split():
        n += 1
        b += card(f"e{n:02}", x, pic(g, x), "言葉どおり", "違う")
c = "".join(card(f"p{i}", f"{x} / {y}", pic(kind[x], x) + pic(kind[y], y), "見分けられる", "同じに見える")
            for i, (x, y) in enumerate(PAIRS, 1))
with open(os.path.join(OUT, "index.html"), "w", encoding="utf-8", newline="\n") as f:
    f.write('''<!DOCTYPE html><html lang="ja"><meta charset="utf-8"><title>08 段 2 の採点</title><style>
body{font-family:"Yu Gothic UI",Meiryo,sans-serif;margin:16px;background:#f2f2f0;color:#1a1a1a}h1{font-size:22px}h2{font-size:18px;margin:18px 0 6px}
.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px}.g.two{grid-template-columns:repeat(auto-fill,minmax(480px,1fr))}.w{grid-column:1/-1}
section{background:#fff;border:1px solid #bbb;padding:8px 12px}h3{font-size:14px;margin:2px 0 6px;min-height:2.6em}.p{display:flex;gap:8px}.p a{flex:1;min-width:0}img{width:100%;display:block}
button{font:inherit;padding:6px 12px;border:1px solid #666;border-radius:4px;background:#fff;cursor:pointer}button.on{background:#1a4f8b;color:#fff}
footer{position:sticky;bottom:0;background:#fff;border-top:2px solid #1a4f8b;padding:10px}</style><h1>08 段 2 の採点</h1>
<h2>A. 顔 24 人 (同じ構図・同じ seed・無表情)</h2><div class="g">''' + a + '''</div>
<h1>B. 表情 48 種 (同じ人物。5 段階は左から弱い順)</h1><div class="g">''' + b + '''</div>
<h1>C. 似た言葉の 8 組</h1><div class="g two">''' + c + '''</div>
<footer><span id="n"></span> <button id="save">answers.json を保存</button></footer>
<script>const K='dollama08',A=JSON.parse(localStorage.getItem(K)||'{}'),S=[...document.querySelectorAll('section')];
function show(){S.forEach(s=>s.querySelectorAll('button').forEach(b=>b.classList.toggle('on',A[s.dataset.k]===+b.dataset.v)));document.getElementById('n').textContent=Object.keys(A).length+' / '+S.length+' 件';}
S.forEach(s=>s.querySelectorAll('button').forEach(b=>b.onclick=()=>{A[s.dataset.k]=+b.dataset.v;localStorage.setItem(K,JSON.stringify(A));show();}));
document.getElementById('save').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(A)],{type:'application/json'}));a.download='answers.json';a.click();};show();</script></html>''')
print(len(img), "枚を載せた")
