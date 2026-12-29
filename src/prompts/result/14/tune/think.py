import sys,json,time,urllib.request
sys.path.insert(0,"E:/Projects/dollama/scripts")
import dollma_yonkoma as y
def go(think,fmt,r,n):
    u=f"ネタ: {r['neta']}\n登場人物: {y.cast_text(r['cast'])}"
    b={"model":y.MODEL,"stream":False,"think":think,"messages":[{"role":"system","content":y.SYS_IDEAS+f"\nideas を{n}個、JSON で答えます。"},{"role":"user","content":u}],"options":{"temperature":0.9,"seed":1,"num_predict":2500,"num_ctx":8192}}
    if fmt: b["format"]=y.obj(ideas=y.arr(y.obj(kind=y.STR,expect=y.STR,punchline=y.STR),n,n))
    t=time.time(); m=json.load(urllib.request.urlopen(urllib.request.Request(y.URL,json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=60))
    c=m["message"]["content"]; print(f"\n[think={think} n={n}] {r['neta']} {time.time()-t:.1f}s think文字={len(m['message'].get('thinking') or '')} tok={m['eval_count']}")
    try:
        for x in json.loads(c[c.index("{"):c.rindex("}")+1])["ideas"]: print("  -",x["kind"],"|",x["expect"],"→",x["punchline"])
    except Exception as e: print("  ERR",e,c[:200])
N=y.load_neta("調整")
for i in (0,2,5):
    go(True,True,N[i],3)
for i in (0,2,5): go(False,True,N[i],6)
