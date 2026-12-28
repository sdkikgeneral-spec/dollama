import json,sys,html
from PIL import Image
S=sys.argv[1]; D='src/prompts/result/07/score/'
R=json.load(open(S+'/e2e2.json'))[1:]
H=list(json.load(open('src/prompts/data/hand_shapes.json',encoding='utf-8')))
b=''
for i,(x,j) in enumerate(R,1):
    im=''
    for n in ('ref','1','2','3','4'):
        p=Image.open(f'data/pose_out/{j}/{n}.png').convert('RGB'); p.thumbnail((760,760)); p.save(f'{D}p{i:02}_{n}.jpg',quality=88)
        im+=f'<a href="p{i:02}_{n}.jpg" target="_blank"><img src="p{i:02}_{n}.jpg" alt="{html.escape(x)} {n}"></a>'
    b+=f'<section data-k="p{i:02}"><h2>{i}. {html.escape(x)}</h2><div class="r">{im}</div><p>下敷きに使える絵が 1 枚以上ありますか？ <button data-v="1">ある</button> <button data-v="0">ない</button></p></section>'
h=''.join(f'<section data-k="h{i:02}" class="h"><h2>{html.escape(n)}</h2><img src="hand{i:02}.png" alt="{html.escape(n)}"><p><button data-v="1">OK</button> <button data-v="0">直す</button></p></section>' for i,n in enumerate(H,1))
open(D+'index.html','w',encoding='utf-8',newline='\n').write('''<!DOCTYPE html><html lang="ja"><meta charset="utf-8"><title>07 段 1 の採点</title><style>
body{font-family:"Yu Gothic UI",Meiryo,sans-serif;margin:16px;background:#f2f2f0;color:#1a1a1a}section{background:#fff;border:1px solid #bbb;padding:8px 14px;margin:10px 0}
h2{font-size:16px;margin:4px 0}.r{display:flex;gap:8px}.r a{flex:1;min-width:0}.r img{width:100%;height:340px;object-fit:contain;background:#eee}
.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:10px}.h{margin:0}.h img{width:100%}
button{font:inherit;padding:6px 18px;border:1px solid #666;border-radius:4px;background:#fff;cursor:pointer}button.on{background:#1a4f8b;color:#fff}
footer{position:sticky;bottom:0;background:#fff;border-top:2px solid #1a4f8b;padding:10px}</style>
<h1>07 段 1 の採点</h1><h2>A. 新しい 10 文 (左端が人形の図、押すと拡大)</h2>'''+b+'<h2>B. 手の形 16 種 (正面と横)</h2><div class="g">'+h+'''</div>
<footer><span id="n"></span> <button id="save">answers.json を保存</button></footer>
<script>const K='dollma07',A=JSON.parse(localStorage.getItem(K)||'{}'),S=[...document.querySelectorAll('section')];
function show(){S.forEach(s=>s.querySelectorAll('button').forEach(b=>b.classList.toggle('on',A[s.dataset.k]===+b.dataset.v)));document.getElementById('n').textContent=Object.keys(A).length+' / '+S.length+' 件';}
S.forEach(s=>s.querySelectorAll('button').forEach(b=>b.onclick=()=>{A[s.dataset.k]=+b.dataset.v;localStorage.setItem(K,JSON.stringify(A));show();}));
document.getElementById('save').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(A)],{type:'application/json'}));a.download='answers.json';a.click();};show();</script></html>''')
