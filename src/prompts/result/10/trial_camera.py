import sys; sys.path.insert(0,'scripts')
import dollma_pose as p, dollma_bakeoff_refs as R, numpy as np
from PIL import Image, ImageDraw, ImageFont
H=p.hand_shapes(); W,HH=360,480; f=ImageFont.truetype('C:/Windows/Fonts/YuGothB.ttc',18); d=p.Doll()
p.load_pose(d,'gpedroso_boxing'); sh=d.point('upperarm01.R')
d.reach('R',sh+np.array([.6,.1,9]),[-1,-.4,0]); R.hand(d,'R',[0,0,1],[0,-1,0]); p.set_hand(d,'R',H['握る']); p.set_hand(d,'L',H['握る'])
v=d.vertices(); fist=d.point('finger3-1.R'); ch=d.point('spine01'); L=[]
def cam(name,near,yaw,pitch,fov,roll=0,aim=.5):
    # 拳から near だけ離れた所にカメラを置く
    look=ch+(fist-ch)*aim; c=p.rot([1,0,0],pitch)@p.rot([0,1,0],yaw); dist=(c@(fist-look))[2]+near
    L.append((name,p.render(v,d.tris,(W,HH),yaw=yaw,pitch=pitch,fov=fov,look=look,dist=dist,roll=roll)))
cam('今の標準: 画角35 遠い',22,15,0,35)
cam('広角 70 拳に寄る',5,15,0,70)
cam('超広角 100 拳の目の前',2.2,12,0,100)
cam('あおり: 広角 80',4,20,-30,80)
cam('俯瞰: 広角 80',4,20,35,80)
cam('傾き 20°: 広角 80',3.5,25,-15,80,20)
g=Image.new('RGB',(W*6,HH+28),'white'); q=ImageDraw.Draw(g)
for i,(n,im) in enumerate(L): q.text((i*W+6,3),n,font=f,fill='black'); g.paste(im,(i*W,28))
g.save(sys.argv[1]+'/persp.png')
