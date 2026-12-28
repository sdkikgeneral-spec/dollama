"""11 段 2 の採点ページ。使い方: python page.py data/pose_out/run11.json"""
import html
import json
import os
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run24 import old_jobs  # noqa: E402

OUT = os.path.join(HERE, "..", "score")
os.makedirs(OUT, exist_ok=True)
rows, old = json.load(open(sys.argv[1], encoding="utf-8")), old_jobs()


def save(src, name):
    im = Image.open(os.path.join("data", "pose_out", src)).convert("RGB")
    im.thumbnail((900, 900))
    im.save(os.path.join(OUT, name), quality=88)
    return name


b = ""
for i, r in enumerate(rows, 1):
    if r["error"]:
        b += f"<section><h3>{i}. {html.escape(r['name'])}: 絵なし</h3></section>"
        continue
    pics = [("08 (前)", save(old[r["name"]] + "/1.png", f"{i:02}_old.jpg")), ("今回の人形", save(r["job"] + "/ref.png", f"{i:02}_ref.jpg")),
            ("今回の絵", save(r["job"] + "/1.png", f"{i:02}_new.jpg"))]
    fig = "".join(f'<figure><a href="{f}" target="_blank"><img src="{f}" alt="{t}"></a><figcaption>{t}</figcaption></figure>' for t, f in pics)
    add = f" ＋ {r['added']}" if r["added"] else ""
    b += (f'<section><h3>{i}. {r["who"]}: {html.escape(r["name"] + add)}</h3><div class="p">{fig}</div>'
          f'<p data-k="o{i:02}">輪郭もほかの人と <button data-v="1">違う</button> <button data-v="0">似ている</button></p>'
          f'<p data-k="n{i:02}">顔として <button data-v="1">自然</button> <button data-v="0">不自然</button></p></section>')
strip = "".join(f'<img src="{i:02}_new.jpg" alt="{i}">' for i, r in enumerate(rows, 1) if not r["error"])
with open(os.path.join(OUT, "index.html"), "w", encoding="utf-8", newline="\n") as f:
    f.write('''<!DOCTYPE html><html lang="ja"><meta charset="utf-8"><title>11 輪郭の採点</title><style>
body{font-family:"Yu Gothic UI",Meiryo,sans-serif;margin:16px;background:#f2f2f0;color:#1a1a1a}h1{font-size:22px}h3{font-size:15px;margin:2px 0 6px}
.all{display:grid;grid-template-columns:repeat(8,1fr);gap:4px}.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(520px,1fr));gap:10px;margin-top:14px}
section{background:#fff;border:1px solid #bbb;padding:8px 12px}.p{display:flex;gap:8px}figure{margin:0;flex:1;min-width:0}figcaption{font-size:13px}img{width:100%;display:block}
button{font:inherit;padding:5px 14px;border:1px solid #666;border-radius:4px;background:#fff;cursor:pointer}button.on{background:#1a4f8b;color:#fff}
footer{position:sticky;bottom:0;background:#fff;border-top:2px solid #1a4f8b;padding:10px}</style><h1>11 輪郭の採点</h1><p>まず 24 人の一覧で輪郭を見比べ、下で 1 人ずつ選んでください。</p>
<div class="all">''' + strip + '</div><div class="g">' + b + '''</div><footer><span id="n"></span> <button id="save">answers.json を保存</button></footer>
<script>const K='dollama11',A=JSON.parse(localStorage.getItem(K)||'{}'),S=[...document.querySelectorAll('[data-k]')];
function show(){S.forEach(s=>s.querySelectorAll('button').forEach(b=>b.classList.toggle('on',A[s.dataset.k]===+b.dataset.v)));document.getElementById('n').textContent=Object.keys(A).length+' / '+S.length+' 件';}
S.forEach(s=>s.querySelectorAll('button').forEach(b=>b.onclick=()=>{A[s.dataset.k]=+b.dataset.v;localStorage.setItem(K,JSON.stringify(A));show();}));
document.getElementById('save').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(A)],{type:'application/json'}));a.download='answers.json';a.click();};show();</script></html>''')
print(len(rows), "人を載せた")
