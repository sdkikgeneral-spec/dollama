import sys; sys.path.insert(0,'scripts')
import numpy as np, dollma_pose_tool as t
from PIL import Image, ImageDraw, ImageFont
def tgt(n):
    out=[]
    for l in open(f'data/pose_doll/targets/{n}.target'):
        p=l.split()
        if len(p)==4 and not l.startswith('#'): out.append([float(x) for x in p])
    return np.array(out)
st=t.Stage(); doll=st.doll; rest0=doll.rest.copy()
ch=lambda k,x:{f'l-cheek-{k}':x,f'r-cheek-{k}':x}
V={'元の頭':{}, '丸顔':{'head-round':1,'head-fat-incr':.7,'chin-height-decr':.6,**ch('volume-incr',.8)}, '面長':{'head-rectangular':.6,'head-scale-vert-incr':.6,'chin-height-incr':.7},
'四角い顔':{'head-square':1,'chin-width-incr':1,'chin-bones-incr':1}, '逆三角形':{'head-invertedtriangular':1,'chin-triangle':1,'chin-width-decr':.8},
'ひし形':{'head-diamond':1,**ch('bones-incr',1),'chin-width-decr':.6}, '下ぶくれ':{'head-triangular':1,**ch('volume-incr',1),'head-fat-incr':.5},
'こけた頬':{'head-fat-decr':1,**ch('volume-decr',1),**ch('bones-incr',1),'head-age-incr':.5}, 'えら・太い首':{'head-square':.8,'chin-bones-incr':1,'neck-scale-horiz-incr':1,'chin-prominent-incr':.8},
'二重あご':{'head-fat-incr':1,'neck-double-incr':1,'head-round':.6,'neck-scale-horiz-incr':.6}, '子ども':{'head-age-decr':1,'head-round':.6,'neck-scale-horiz-decr':.8}, '老人':{'head-age-incr':1,'head-fat-decr':.5}}
F=ImageFont.truetype('C:/Windows/Fonts/meiryo.ttc',20); W=Image.new('RGB',(6*320,2*350),'white'); d=ImageDraw.Draw(W)
s={'base':'callharvey3d_standingnatural','frame':'顔','fov':35,'yaw':15,'pitch':0}
for k,(n,m) in enumerate(V.items()):
    r=rest0.copy()
    for a,x in m.items():
        T=tgt(a); r[T[:,0].astype(int)]+=x*T[:,1:]
    doll.rest=r; im=st.draw(s,(512,512)); im=im if isinstance(im,Image.Image) else im[0]
    im=im.convert('RGB').resize((316,316)); W.paste(im,(320*(k%6),350*(k//6))); d.text((320*(k%6)+6,350*(k//6)+320),n,fill='black',font=F)
W.save('data/pose_out/heads.png')
