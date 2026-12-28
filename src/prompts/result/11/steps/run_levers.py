"""11 再走: 同じ髪型の 6 人 × 4 条件。使い方: python run_levers.py 結果.json [--check]"""
import json
import os
import sys
import time
import urllib.request

sys.path[:0] = ["src/prompts/result/08/steps", "scripts"]
from run72 import BASE, U, post  # noqa: E402

PEOPLE = [("女性", "丸顔、たれ目、下がり眉、小さな鼻、小さな口、短髪"),
          ("女性", "面長、切れ長の目、細い眉、高い鼻、薄い唇、大人びた顔、短髪"),
          ("女性", "四角い顔、三白眼、太い眉、幅広の鼻、大きな口、厚い唇、短髪"),
          ("男性", "逆三角形の輪郭、つり目、細い眉、とがった鼻、薄い唇、短髪"),
          ("男性", "下ぶくれ、小さな目、短い眉、しし鼻、大きな口、短髪"),
          ("男性", "こけた頬、くぼんだ目、濃い眉、鷲鼻、への字口、短髪")]
COND = {"A": dict(head_gain=1, strength=1.6), "B": dict(head_gain=1.8, strength=1.6),
        "C": dict(head_gain=1.8, strength=0.8), "D": dict(head_gain=1, strength=0)}


def plan():
    return [{**BASE, "size": "正方形", "who": w, "face": x, "expr": "無表情", "name": x, "cond": c, **o}
            for c, o in COND.items() for w, x in PEOPLE]


def main():
    if "--check" in sys.argv:
        import dollma_pose_tool as t
        from PIL import Image
        app = t.App("使わない")
        sheet = Image.new("RGB", (6 * 256, 2 * 256))
        for i, s in enumerate(plan()[:12]):
            t.df.check_field(s, app.faces)
            prompt, names, head = app.prompts(s, s["seed"], 1)[0]
            sheet.paste(app.stage.draw(s, (256, 256), head=head).convert("RGB"), (256 * (i % 6), 256 * (i // 6)))
            if i < 6:
                print(names, "|", prompt[60:420])
        sheet.save(os.path.join("data", "pose_out", "levers_heads.png"))
        return
    status = lambda: json.load(urllib.request.urlopen(U + "/api/status"))  # noqa: E731
    for _ in range(180):
        if status()["painter"] == "準備完了":
            break
        time.sleep(1)
    else:
        sys.exit("研究機の準備が終わらない: " + status()["painter"])
    done = []
    for s in plan():
        j = post("/api/paint", {k: v for k, v in s.items() if k not in ("name", "cond")})
        if j.get("error"):
            print("NG", s["cond"], s["name"], j["error"], flush=True)
            continue
        while not (j := status()["job"])["done"]:
            time.sleep(.3)
        print(s["cond"], s["name"], j["id"], j["sec"], j["error"], flush=True)
        done.append({"cond": s["cond"], "name": s["name"], "who": s["who"], "job": j["id"], "error": j["error"]})
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(done, f, ensure_ascii=False, indent=1)


main()
