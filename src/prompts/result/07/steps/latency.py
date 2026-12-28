import json,time,sys,threading,urllib.request as u; sys.path.insert(0,'scripts')
from http.server import ThreadingHTTPServer
import dollma_pose_tool as t
app=t.App('none'); srv=ThreadingHTTPServer(('127.0.0.1',0),t.handler(app)); threading.Thread(target=srv.serve_forever,daemon=True).start()
U=f'http://127.0.0.1:{srv.server_port}/api/doll'; T=[]
for x,j in json.load(open('src/prompts/result/07/steps/judge10.json'))[1:]:
    s=json.load(open(f'data/pose_out/{j}/settings.json',encoding='utf-8'))
    for dy in (0,7,13):
        b=json.dumps({**s,'yaw':float(s.get('yaw',0))+dy}).encode(); a=time.perf_counter()
        u.urlopen(u.Request(U,b,{'Content-Type':'application/json'}),timeout=30).read(); T.append((time.perf_counter()-a,x))
T.sort(); print(len(T),'median %.2f'%T[15][0],'over2',sum(v>2 for v,_ in T),T[-3:])
