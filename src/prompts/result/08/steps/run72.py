"""08 段 2: 顔 24 人 + 48 表情を 1 枚ずつ描く。先に画面サーバーを起動しておく。

使い方: python run72.py 結果.json [--check] [--only 名前,名前]   (--check は研究機を使わず、題の過不足と文面だけを確かめる)
"""
import json
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, "scripts")
import dollma_face as df  # noqa: E402

U = "http://127.0.0.1:8765"
BASE = {"text": "", "base": "callharvey3d_standingnatural", "frame": "顔", "size": "自動", "fov": 35, "yaw": 15, "pitch": 0,
        "look": "short hair, white t-shirt", "n": 1, "same_seed": True, "seed": 8000}

FACES24 = [("女性", x) for x in (
    "ぱっちりした目、丸顔、少女の顔、ツインテール", "つり目、逆三角形の輪郭、十代の顔、ポニーテール、黒髪", "たれ目、下がり眉、卵形の顔、大人びた顔、ウェーブヘア",
    "細い目、細い眉、面長、青年の顔、姫カット", "半月形の目、そばかす、おさげ、丸眼鏡", "三白眼、つり眉、短髪、頬の傷",
    "大人びた顔、泣きぼくろ、厚い唇、オールバック", "中年、ふっくらした頬、目尻のしわ、お団子頭", "いかつい顔、太い眉、彫りの深い顔、ベリーショート",
    "おばあさん、しわ深い顔、まとめ髪、白髪", "幼い顔、団子鼻、八重歯、おかっぱ", "切れ長の目、片目隠れ、色白の肌、長髪")]
FACES24 += [("男性", x) for x in (
    "少年の顔、ぱっちりした目、ツンツン頭", "青年の顔、つり目、細い眉、ウルフカット", "たれ目、丸顔、くせ毛、丸眼鏡", "三白眼、つり眉、がっしりした顎、坊主頭",
    "細い目、面長、七三分け、四角い眼鏡", "中年、二重あご、口ひげ、角刈り", "壮年の顔、いかつい顔、あごひげ、目の上の傷", "おじいさん、しわ深い顔、長いひげ、スキンヘッド",
    "老人の顔、鷲鼻、太い眉、白髪、オールバック", "中性的な顔、切れ長の目、長髪", "太い眉、割れた顎、リーゼント", "こけた頬、目の下のくま、無精ひげ、ぼさぼさ髪")]
EXPR48 = {
    "怒りの 5 段階": "片眉がぴくりと動く 不機嫌 怒る 激怒 怒りに我を忘れる", "笑いの 5 段階": "口元がゆるむ 優しく微笑む 笑う 爆笑 笑いすぎて崩れる",
    "悲しみの 5 段階": "しんみりする 落ち込む 涙ぐむ 泣く 号泣", "驚きの 5 段階": "きょとん 息をのむ 驚く 仰天する 呆気にとられる",
    "負傷": "ちくりと痛む いてて 重傷を負う 瀕死 息を引き取る", "謎解き": "違和感を覚える 確信する 証言を疑う 図星 観念する",
    "微妙な気持ち": "まんざらでもない もやもやする 切なく微笑む 居たたまれない 気後れする 手持ち無沙汰",
    "似た言葉・ほか": "苦笑い 照れ笑い 作り笑い 不敵な笑み 睨む ジト目 詠唱する 覚悟を決める 歯を食いしばって耐える 見得を切る 頬張る 絶望する"}

# 似た言葉の 8 組 (描く前に決めた。採点の途中で入れ替えない)
PAIRS = [("苦笑い", "照れ笑い"), ("作り笑い", "優しく微笑む"), ("睨む", "ジト目"), ("涙ぐむ", "泣く"),
         ("不機嫌", "怒る"), ("きょとん", "息をのむ"), ("不敵な笑み", "まんざらでもない"), ("落ち込む", "絶望する")]


def plan():
    faces = df.load()
    out = [{**BASE, "who": w, "face": x, "expr": "無表情", "kind": "顔", "name": x} for w, x in FACES24]
    for group, words in EXPR48.items():
        for x in words.split():
            e = df.named(x, faces) or next((e for e in faces if e["cat"] in df.EXPRS and any(x in j for j in e["ja"])), None)
            out.append({**BASE, "who": "女性", "face": "十代の顔、卵形の顔", "expr": e["ja"][0] if e else x, "kind": group, "name": x})
    return out


def post(path, body):
    r = urllib.request.Request(U + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(r, timeout=120))
    except urllib.error.HTTPError as e:
        return {"error": json.load(e)["error"]}


def main():
    items = plan()
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1].split(",")
        items = [s for s in items if any(s["name"].startswith(o) for o in only)]
    if "--check" in sys.argv:
        faces = df.load()
        for s in items:
            try:
                df.check_field(s, faces)
                assert df.named(s["expr"], [e for e in faces if e["cat"] in df.EXPRS]), "表情に無い: " + s["expr"]
            except (ValueError, AssertionError) as e:
                print("NG", s["name"], e)
        print(len(items), "枚 / 表情", len({s["expr"] for s in items[24:]}), "種 / 顔", len({s["face"] for s in items[:24]}), "人")
        return
    status = lambda: json.load(urllib.request.urlopen(U + "/api/status"))  # noqa: E731
    for _ in range(180):
        if status()["painter"] == "準備完了":
            break
        time.sleep(1)
    else:
        sys.exit("研究機の準備が終わらない: " + status()["painter"])
    done = []
    for s in items:
        body = {k: v for k, v in s.items() if k not in ("kind", "name")}
        while "まだ終わっていない" in (j := post("/api/paint", body)).get("error", ""):
            time.sleep(.5)
        if j.get("error"):
            print("NG", s["name"], j["error"], flush=True)
            continue
        me = j["id"]
        while not (j := status()["job"])["done"]:
            time.sleep(.3)
        print(s["kind"], s["name"], me, j["sec"], j["error"], flush=True)
        done.append({"kind": s["kind"], "name": s["name"], "who": s["who"], "job": me, "error": j["error"]})
        with open(sys.argv[1], "w", encoding="utf-8") as f:
            json.dump(done, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
