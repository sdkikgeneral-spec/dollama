import sys; sys.path.insert(0,'scripts')
import dollma_pose as p, dollma_bakeoff_refs as R
from PIL import Image
d=p.Doll(); W=300
for i,s in enumerate(p.hand_shapes().values(),1):
    p.load_pose(d,'callharvey3d_standingnatural'); sh=d.point('upperarm01.R'); d.reach('R',sh+[-1.5,1.5,3],[-1,-1,0]); R.hand(d,'R',[0,1,0],[0,0,1]); p.set_hand(d,'R',s)
    c=d.point('finger3-1.R'); v=d.vertices(); g=Image.new('RGB',(W*2,W))
    for k,yw in enumerate((0,-65)): g.paste(p.render(v,d.tris,(W,W),yaw=yw,fov=25,look=c+[0,.15,0],dist=6),(k*W,0))
    g.save(f'src/prompts/result/07/score/hand{i:02}.png')
