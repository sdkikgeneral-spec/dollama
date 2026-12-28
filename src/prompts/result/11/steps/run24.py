"""11 段 2: 08 と同じ 24 人を、人形の頭の形だけ変えて描く。先に画面サーバーを起動し直しておく。

使い方: python run24.py 結果.json [--check]
--check は研究機を使わず、文面・seed・大きさが 08 と同じかを照合する。
"""
import json
import os
import sys
import time

sys.path[:0] = ["src/prompts/result/08/steps", "scripts"]
import urllib.request  # noqa: E402

from run72 import BASE, FACES24, U, post  # noqa: E402

# 輪郭を持たない人に足す輪郭 (文面も 08 と変わるので、頭だけの効果とは分けて見る)
ADD = {"半月形の目、そばかす、おさげ、丸眼鏡": "小顔",
       "三白眼、つり眉、短髪、頬の傷": "ホームベース型の顔", "大人びた顔、泣きぼくろ、厚い唇、オールバック": "細面",
       "切れ長の目、片目隠れ、色白の肌、長髪": "とがった顎", "青年の顔、つり目、細い眉、ウルフカット": "ひし形の顔",
       "中性的な顔、切れ長の目、長髪": "高い頬骨"}


def plan():
    return [{**BASE, "size": "正方形", "who": w, "face": x + ("、" + ADD[x] if x in ADD else ""), "expr": "無表情",
             "name": x, "added": ADD.get(x, "")} for w, x in FACES24]


def old_jobs():
    """08 の絵。言葉を直した 3 人は再走の絵と比べる。"""
    out = {}
    for f in ("run72.json", "rerun08.json"):
        with open(os.path.join("data", "pose_out", f), encoding="utf-8") as h:
            out.update({r["name"]: r["job"] for r in json.load(h) if r["kind"] == "顔"})
    return out


def check():
    import dollma_pose_tool as t
    app, old, bad = t.App("使わない"), old_jobs(), 0
    for s in plan():
        with open(os.path.join("data", "pose_out", old[s["name"]], "settings.json"), encoding="utf-8") as f:
            o = json.load(f)
        prompt, _, head = app.prompts(s, s["seed"], 1)[0]
        same = prompt == o["prompt"]
        ok = head and s["seed"] == o["seed_first"] and list(t.SIZES[s["size"]]) == o["size_px"] and same == (not s["added"])
        bad += not ok
        print("OK" if ok else "NG", s["name"][:18], "| 足した輪郭:", s["added"] or "-", "| 文面は同じ" if same else "| 文面が違う", "| 部品", len(head))
    print("NG", bad)


def main():
    if "--check" in sys.argv:
        return check()
    status = lambda: json.load(urllib.request.urlopen(U + "/api/status"))  # noqa: E731
    for _ in range(180):
        if status()["painter"] == "準備完了":
            break
        time.sleep(1)
    else:
        sys.exit("研究機の準備が終わらない: " + status()["painter"])
    done = []
    for s in plan():
        j = post("/api/paint", {k: v for k, v in s.items() if k not in ("name", "added")})
        if j.get("error"):
            print("NG", s["name"], j["error"], flush=True)
            continue
        while not (j := status()["job"])["done"]:
            time.sleep(.3)
        print(s["name"], j["id"], j["sec"], j["error"], flush=True)
        with open(os.path.join("data", "pose_out", j["id"], "settings.json"), encoding="utf-8") as f:
            if not json.load(f).get("heads", [0])[0]:
                sys.exit("頭の形が使われていない。画面サーバーを起動し直す")
        done.append({"name": s["name"], "who": s["who"], "added": s["added"], "job": j["id"], "error": j["error"]})
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(done, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
