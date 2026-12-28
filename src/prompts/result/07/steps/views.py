import sys; sys.path.insert(0,'scripts')
import dollma_pose as p, dollma_bakeoff_refs as R, numpy as np
from PIL import Image, ImageDraw, ImageFont
H=p.hand_shapes(); W=380; T=34; d=p.Doll(); f=ImageFont.truetype('C:/Windows/Fonts/YuGothB.ttc',20)
g=Image.new('RGB',(W*4,(W+T)*2),'white'); q=ImageDraw.Draw(g)
def put(im,r,c,t): q.text((c*W+8,r*(W+T)+5),t,font=f,fill='black'); g.paste(im,(c*W,r*(W+T)+T))
for r,(n,off,fd,pn) in enumerate((('指さす',[-2.2,-.2,1.5],[-1,0,.25],[.25,0,1]),('親指を立てる',[-.8,-.6,2.6],[.7,0,.7],[.7,0,-.7]))):
    p.load_pose(d,'callharvey3d_standingnatural'); sh=d.point('upperarm01.R'); d.reach('R',sh+np.array(off),[-1,-1,0]); R.hand(d,'R',fd,pn); p.set_hand(d,'R',H[n])
    put(p.render(d.vertices(),d.tris,(W,W),yaw=0,fov=30,look=(d.point('finger3-1.R')+d.point('neck01'))/2,dist=15),r,0,f'{n}: 体ごと正面から')
    p.load_pose(d,'callharvey3d_standingnatural'); d.reach('R',sh+[-1.5,1.5,3],[-1,-1,0]); R.hand(d,'R',[0,1,0],[0,0,1]); p.set_hand(d,'R',H[n])
    c=d.point('finger3-1.R'); v=d.vertices(); near=np.linalg.norm(v-c,axis=1)<1.45; tr=d.tris[near[d.tris].all(1)]
    for k,(yw,t) in enumerate(((0,'手のひら側から'),(-90,'親指側から'),(180,'手の甲側から')),1):
        im=p.render(v,tr,(W,W),yaw=yw,fov=25,look=c,dist=6)
        if r: im=im.rotate({0:90,180:-90}.get(yw,0))
        put(im,r,k,t+('(親指が上)' if r and yw!=-90 else ''))
g.save('src/prompts/result/07/score/hands_views.png')
