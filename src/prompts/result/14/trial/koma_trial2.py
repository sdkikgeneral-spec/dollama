# 2 段階 (オチを3つ → 選んだオチを4コマへ) の下読み
import json, time, urllib.request
T={"type":"string"}
def ob(p): return {"type":"object","properties":p,"required":list(p)}
def ask(sys_,user,fmt,seed=1):
    b={"model":"gemma4:e4b","stream":False,"think":False,"format":fmt,"messages":[{"role":"system","content":sys_},{"role":"user","content":user}],
       "options":{"temperature":0.7,"seed":seed,"num_predict":1200,"num_ctx":8192}}
    t=time.time()
    r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/chat",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=60))
    return json.loads(r["message"]["content"]),time.time()-t
A=ob({"ideas":{"type":"array","minItems":3,"maxItems":3,"items":ob({"kind":T,"punchline":T})}})
SA="4コマ漫画の編集者として、ネタに合うオチを3つ、笑いの種類 (勘違い・立場の逆転・やりすぎ・天丼・脱力など) を変えて出す。punchline は、4コマ目で誰が何をしているかが絵で分かる一文。"
def SB(names): 
    who={"type":"string","enum":names}
    return ob({"title":T,"panels":{"type":"array","minItems":4,"maxItems":4,"items":ob({"place":T,
     "people":{"type":"array","minItems":1,"maxItems":2,"items":ob({"who":who,"action":T,"expression":T})},
     "shot":{"type":"string","enum":["全身","上半身","顔"]},
     "lines":{"type":"array","maxItems":2,"items":ob({"who":who,"kind":{"type":"string","enum":["セリフ","心の声"]},"text":T})}})}})
SYS=("4コマ漫画のネームを作る。1=状況の紹介、2=話を進める、3=オチの直前まで盛り上げる、4=渡されたオチを見せる。3コマ目まででオチを明かさない。オチは変えない。"
 "action はその人が1人でしている、絵に描ける動作を1つ (セリフを書かない)。expression は顔の表情だけを短い言葉で。"
 "text は口に出す言葉だけで、20字以内。ト書きや括弧を書かない。要らないコマは lines を空にする。")
C=[("ダイエット中の女の子が、冷蔵庫のケーキを我慢しようとする",["女の子"],None),
   ("先輩が後輩にかっこよく道を教える",["先輩","後輩"],"先輩自身が迷子だった")]
for neta,names,ochi in C:
    print("\n##",neta)
    if not ochi:
        d,s=ask(SA,"ネタ: "+neta+"\n登場人物: "+"、".join(names),A); print(f"オチ案 {s:.1f}s")
        for x in d["ideas"]: print("  -",x["kind"],":",x["punchline"])
        ochi=d["ideas"][0]["punchline"]
    d,s=ask(SYS,f"ネタ: {neta}\n登場人物: {'、'.join(names)}\nオチ: {ochi}",SB(names)); print(f"4コマ {s:.1f}s 題: {d['title']}")
    for i,p in enumerate(d["panels"],1):
        print(f" {i} [{p['shot']}] {p['place']} | "+" ; ".join(f"{x['who']}: {x['action']} ({x['expression']})" for x in p["people"])+" | "+" / ".join(f"{l['who']}<{l['kind']}>「{l['text']}」{len(l['text'])}" for l in p["lines"]))
