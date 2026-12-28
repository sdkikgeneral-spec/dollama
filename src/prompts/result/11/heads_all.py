"""言葉の表 (head_shapes.json) にある頭を全部並べる。"""
import sys
sys.path.insert(0, "scripts")
import dollma_head as dh
import dollma_pose_tool as t
from PIL import Image, ImageDraw, ImageFont
V = {"元の頭": {}, **dh.load_shapes()}
st, F = t.Stage(), ImageFont.truetype("C:/Windows/Fonts/meiryo.ttc", 17)
W = Image.new("RGB", (8 * 230, 4 * 258), "white")
d = ImageDraw.Draw(W)
for k, (n, p) in enumerate(V.items()):
    s = {"base": "callharvey3d_standingnatural", "frame": "顔", "fov": 35, "yaw": 15, "pitch": 0}
    im = st.draw(s, (226, 226), head=p).convert("RGB")
    W.paste(im, (230 * (k % 8), 258 * (k // 8)))
    d.text((230 * (k % 8) + 4, 258 * (k // 8) + 228), n, fill="black", font=F)
W.save("src/prompts/result/11/heads_all.png")
