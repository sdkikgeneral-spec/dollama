"""判定用 10 文で、画面の候補選び (6 つ) に、実際に使った土台のポーズが入るかを見る。"""
import json, sys, time
sys.path.insert(0, 'scripts')
import dollma_pose_tool as t
app = t.App('none'); n = 0
for x, j in json.load(open('src/prompts/result/07/steps/judge10.json'))[1:]:
    base = json.load(open(f'data/pose_out/{j}/settings.json', encoding='utf-8'))['base']
    a = time.perf_counter(); r = app.suggest(x); c = [k['base'] for k in r['candidates']]; n += base in c
    print('○' if base in c else '×', x, '| 使った:', base, '| %.1f 秒 |' % (time.perf_counter() - a), ' / '.join(k['ja'] for k in r['candidates']), '|', r['camera'], flush=True)
print(n, '/ 10')
