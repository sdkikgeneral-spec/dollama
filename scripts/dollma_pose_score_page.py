"""ポーズ比較の採点ページを作る (src/prompts/01-image-model-bakeoff.md)。

モデル名と指定方法を伏せて並びを混ぜる。答えは key.json に分けて置く。
使用例: python scripts/dollma_pose_score_page.py --images DIR --refs src/prompts/result/01/refs --out src/prompts/result/01/score
"""
import argparse
import glob
import json
import os
import random
import re

from PIL import Image

NAME = re.compile(r"^m_([A-Z])_(P1|P2|W)_(\d)_(\d+)_")
TITLES = ["手のひらを正面に開く", "こちらへ指をさす", "剣を両手で握って振りかぶる", "しゃがんで靴ひもを結ぶ",
          "走りながら振り返る", "床に座り、片膝を抱える", "真上から見た、仰向けで手を伸ばす", "下からあおりで殴りかかる"]

PAGE = """<!DOCTYPE html>
<html lang="ja"><meta charset="utf-8"><title>ポーズ採点</title>
<style>
body{font-family:sans-serif;margin:0;background:#eee;color:#111}
header{position:sticky;top:0;background:#fff;padding:8px 16px;border-bottom:1px solid #999}
main{display:flex;gap:12px;padding:12px;justify-content:center}
figure{margin:0;text-align:center}img{height:calc(100vh - 170px);max-width:48vw;object-fit:contain}
button{font-size:18px;padding:6px 14px;margin:2px}button.on{background:#06c;color:#fff}
</style>
<header><b id="t"></b><br>
ポーズ <button data-k="pose" data-v="1">OK (1)</button><button data-k="pose" data-v="0">NG (2)</button>
手 <button data-k="hand" data-v="1">OK (3)</button><button data-k="hand" data-v="0">NG (4)</button>
<button id="p">← 前</button><button id="n">次 →</button><button id="s">結果を保存</button> <span id="c"></span></header>
<main><figure><img id="r"><figcaption>元図</figcaption></figure><figure><img id="g"><figcaption>生成した絵</figcaption></figure></main>
<script>
const items=__ITEMS__,store='dollama-pose-01';let a=JSON.parse(localStorage.getItem(store)||'{}'),i=0;
const $=x=>document.getElementById(x);
function show(){const x=items[i],v=a[x.id]||{};$('t').textContent=(i+1)+' / '+items.length+'　'+x.title;
$('r').src='refs/'+x.ref;$('g').src=x.id+'.png';
document.querySelectorAll('[data-k]').forEach(b=>b.classList.toggle('on',v[b.dataset.k]===+b.dataset.v));
$('c').textContent='採点済み '+items.filter(x=>a[x.id]&&'pose' in a[x.id]&&'hand' in a[x.id]).length;}
function set(k,v){const id=items[i].id;a[id]={...a[id],[k]:v};localStorage.setItem(store,JSON.stringify(a));
if('pose' in a[id]&&'hand' in a[id]&&i<items.length-1)i++;show();}
function go(d){i=Math.min(items.length-1,Math.max(0,i+d));show();}
document.querySelectorAll('[data-k]').forEach(b=>b.onclick=()=>set(b.dataset.k,+b.dataset.v));
$('p').onclick=()=>go(-1);$('n').onclick=()=>go(1);
$('s').onclick=()=>{const l=document.createElement('a');l.href=URL.createObjectURL(new Blob([JSON.stringify(a,null,1)]));l.download='answers.json';l.click();};
onkeydown=e=>{({'1':()=>set('pose',1),'2':()=>set('pose',0),'3':()=>set('hand',1),'4':()=>set('hand',0),ArrowLeft:()=>go(-1),ArrowRight:()=>go(1)}[e.key]||(()=>{}))();};
show();
</script></html>
"""


def build(names, seed=7):
    """[(ファイル名)] → (ページ用の一覧, 答え)。題の順は保ち、題の中で混ぜる。"""
    rows = [(int(m.group(3)), n, m) for n in sorted(names) if (m := NAME.match(n))]
    random.Random(seed).shuffle(rows)
    rows.sort(key=lambda r: r[0])
    items, key = [], {}
    for k, (pose, n, m) in enumerate(rows, 1):
        i = f"{k:03d}"
        items.append({"id": i, "title": TITLES[pose - 1], "ref": f"pose{pose}.png"})
        key[i] = {"file": n, "model": m.group(1), "how": m.group(2), "pose": pose, "seed": int(m.group(4))}
    return items, key


def tally(key, answers):
    """{モデル_指定: [ポーズ OK, 手 OK, 採点済み]}"""
    out = {}
    for i, k in key.items():
        v = answers.get(i, {})
        if "pose" in v and "hand" in v:
            r = out.setdefault(f"{k['model']}_{k['how']}", [0, 0, 0])
            r[0] += v["pose"]
            r[1] += v["hand"]
            r[2] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images")
    ap.add_argument("--refs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--answers", help="保存した answers.json を集計する")
    a = ap.parse_args()
    if a.answers:
        with open(os.path.join(a.out, "key.json"), encoding="utf-8") as f, open(a.answers, encoding="utf-8") as g:
            for k, v in sorted(tally(json.load(f), json.load(g)).items()):
                print(f"{k}: ポーズ OK {v[0]}/{v[2]}  手 OK {v[1]}/{v[2]}")
        return
    items, key = build([os.path.basename(p) for p in glob.glob(os.path.join(a.images, "m_*.png"))])
    os.makedirs(os.path.join(a.out, "refs"), exist_ok=True)
    for i, k in key.items():  # 画像に埋まった生成条件を落として保存する
        Image.open(os.path.join(a.images, k["file"])).convert("RGB").save(os.path.join(a.out, i + ".png"))
    for r in {x["ref"] for x in items}:
        Image.open(os.path.join(a.refs, r)).save(os.path.join(a.out, "refs", r))
    with open(os.path.join(a.out, "key.json"), "w", encoding="utf-8") as f:
        json.dump(key, f, indent=1)
    with open(os.path.join(a.out, "index.html"), "w", encoding="utf-8", newline="\n") as f:
        f.write(PAGE.replace("__ITEMS__", json.dumps(items, ensure_ascii=False)))
    print(f"{len(items)} 枚")


if __name__ == "__main__":
    main()
