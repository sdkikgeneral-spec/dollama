import json,time,urllib.request,urllib.error,sys
U='http://127.0.0.1:8765'
def post(p,b):
    r=urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'})
    try: return json.load(urllib.request.urlopen(r,timeout=120))
    except urllib.error.HTTPError as e: return {'error':json.load(e)['error']}
st=lambda: json.load(urllib.request.urlopen(U+'/api/status'))
for _ in range(120):
    if st()['painter']=='準備完了': break
    time.sleep(1)
print(st()['painter'],flush=True)
user=json.load(open('data/pose_out/20261227-013033/settings.json',encoding='utf-8'))
user={k:v for k,v in user.items() if k not in('prompt','seed_first','size_px')}|{'seed':302633}
T=[("ユーザー設定の描き直し",user),
("拳を構えて身構える、上半身",dict(base='gpedroso_boxing',frame='上半身',yaw=20,who='男性',hand_look='骨ばった手')),
("本を胸に抱えて廊下を歩く",dict(base='callharvey3d_standingmodestembarrassed')),
("電話をしながら片手を腰に当てる",dict(base='punkduck_hand_on_shoulder_03',hand_r='筒をつかむ')),
("正座して頭を下げる",dict(base='ex8',edits='頭を30°下げる',yaw=35)),
("ベッドで横向きに眠る",dict(base='ex10',pitch=60,yaw=90)),
("バットを振る、斜め前から",dict(base='punkduck_tennis_two-handed_backhand',yaw=35,who='男性')),
("ドアを両手で押し開ける",dict(base='gpedroso_hadouken',yaw=60)),
("両手で顔を覆って泣く",dict(base='elvs_what_have_i_done',yaw=20)),
("ボールを投げる、横から",dict(base='punkduck_tennis_serve_wind-up',yaw=90,who='男性')),
("片膝をついて花を差し出す",dict(base='ex9',yaw=35,edits='右肘を60°伸ばす',hand_r='つまむ',who='男性'))]
R=[]
for i,(x,o) in enumerate(T):
    s=o if i==0 else {'text':x,'frame':'全身','fov':35,'pitch':0,'yaw':0,'size':'自動','who':'女性','look':'short hair, white t-shirt, black pants','seed':7000,**o}
    while True:
        j=post('/api/paint',s)
        if 'まだ終わっていない' in j.get('error',''): time.sleep(2); continue
        break
    if j.get('error'): print(x,j,flush=True); continue
    me=j['id']
    while True:
        j=st()['job']
        if j['id']!=me or j['done']: break
        time.sleep(.3)
    print(x,me,j['sec'] if j['id']==me else '?',j['error'],flush=True); R.append((x,me)); json.dump(R,open(sys.argv[1],'w'))
print(post('/api/stop',{}))
