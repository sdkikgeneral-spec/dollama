"""再走の絵を、条件ごとに並べる。使い方: python sheet_levers.py data/pose_out/levers.json 出力.jpg"""
import json
import sys

from PIL import Image, ImageDraw, ImageFont

R = json.load(open(sys.argv[1], encoding="utf-8"))
names = list(dict.fromkeys(r["name"] for r in R))
F = ImageFont.truetype("C:/Windows/Fonts/meiryo.ttc", 18)
W = Image.new("RGB", (60 + 330 * len(names), 40 + 330 * 4), "white")
d = ImageDraw.Draw(W)
for i, n in enumerate(names):
    d.text((66 + 330 * i, 8), "・".join(n.split("、")[:3]), fill="black", font=F)
for r in R:
    x, y = 60 + 330 * names.index(r["name"]), 40 + 330 * "ABCD".index(r["cond"])
    d.text((20, y + 150), r["cond"], fill="black", font=F)
    if not r["error"]:
        W.paste(Image.open(f"data/pose_out/{r['job']}/1.png").convert("RGB").resize((326, 326)), (x, y))
W.save(sys.argv[2], quality=88)
print(len(R), [r["name"] for r in R if r["error"]])
