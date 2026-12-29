// 漫画作成の画面を実際のブラウザで操作する検査。test_dollma_manga.py の test_screen から呼ぶ
// 使い方: node dollma_manga_ui.mjs <ブラウザ> <画面の URL> <一時フォルダー>
import {spawn} from 'child_process';import fs from 'fs';
const [,,exe,base,dir]=process.argv,prof=dir+'/prof',sleep=ms=>new Promise(r=>setTimeout(r,ms));
const b=spawn(exe,['--headless=new','--no-first-run','--disable-extensions','--remote-debugging-port=0','--user-data-dir='+prof,'--window-size=1300,1000','about:blank']);
let port;for(let i=0;i<80;i++){try{port=fs.readFileSync(prof+'/DevToolsActivePort','utf8').split('\n')[0];await fetch(`http://127.0.0.1:${port}/json/version`);break;}catch{await sleep(250);}}
const errs=[];async function tab(url){const t=await(await fetch(`http://127.0.0.1:${port}/json/new?about:blank`,{method:'PUT'})).json(),ws=new WebSocket(t.webSocketDebuggerUrl);await new Promise(r=>ws.onopen=r);let id=0;const w=new Map(),o={dialogs:[],answer:true};
 const cmd=(method,params={})=>new Promise(r=>{w.set(++id,r);ws.send(JSON.stringify({id,method,params}));});
 ws.onmessage=m=>{const d=JSON.parse(m.data);if(d.id)return w.get(d.id)(d.result);if(d.method==='Runtime.exceptionThrown')errs.push(d.params.exceptionDetails.exception?.description);if(d.method==='Page.javascriptDialogOpening'){o.dialogs.push(d.params.message||d.params.type);cmd('Page.handleJavaScriptDialog',{accept:o.answer});}};
 await cmd('Runtime.enable');await cmd('Page.enable');await cmd('Page.bringToFront');Object.assign(o,{cmd,ev:async e=>{const r=await cmd('Runtime.evaluate',{expression:e,awaitPromise:true,returnByValue:true,userGesture:true});if(r.exceptionDetails)errs.push(e.slice(0,80)+' : '+r.exceptionDetails.exception?.description);return r.result?.value;},
 until:async(e,ms=5000)=>{const t=Date.now();while(Date.now()-t<ms){if((await cmd('Runtime.evaluate',{expression:e,awaitPromise:true,returnByValue:true})).result?.value)return true;await sleep(100);}return false;},
 shot:async(n,full)=>{const r=await cmd('Page.captureScreenshot',{format:'png',captureBeyondViewport:!!full});fs.writeFileSync(dir+'/'+n+'.png',Buffer.from(r.data,'base64'));},
 go:async u=>{await cmd('Page.navigate',{url:u});await sleep(500);},close:()=>cmd('Page.close')});if(url)await o.go(url);return o;}
let ng=0;const ok=(n,v)=>{if(!v)ng++;console.log(v?'OK ':'NG ',n,v===true||!v?'':JSON.stringify(v));};
const H=`window.set=(k,v,n=0)=>{const e=[...document.querySelectorAll('#body [data-k="'+k+'"]')][n];e.value=v;e.dispatchEvent(new Event(e.tagName==='SELECT'?'change':'input'));};window.press=(t,r='body',n=0)=>[...document.querySelectorAll(r+' button')].filter(b=>b.textContent===t)[n].click();`;
const saved="$('st').textContent.endsWith('に保存した')&&!all().some(d=>d.dirty||d.busy)";
try{
const a=await tab(base+'/manga');await a.ev(H);await a.until("document.querySelector('#body .new textarea')");
await a.ev("document.querySelector('#body .new textarea').value='試しの作品';press('作る')");ok('作品を作る',await a.until("pid&&view==='info'"));const pid=await a.ev('pid');
await a.ev("press('キャラ','#nav');press('＋ キャラを足す')");await a.until("order.character.length===1");await a.ev("set('name','ハル');set('hair','短い黒髪');press('＋ 一人称');set('first','俺');press('＋ 秘密');set('secret','実は猫');press('＋ 服を足す');set('when','学校');set('what','学生服')");
ok('自動で保存',await a.until(saved));await a.shot('chara',true);
// セリフは 1 行ずつ吹き出しになる。絵を貼ると相関図と本棚にも出る
await a.ev("set('examples','やあ\\nまたね')");ok('セリフが吹き出しに分かれる',await a.ev("document.querySelectorAll('.say').length===2&&get('character',order.character[0]).speech.examples==='やあ\\nまたね'"));
await a.ev("(async()=>{const c=new OffscreenCanvas(300,400),x=c.getContext('2d');x.fillStyle='#fff';x.fillRect(0,0,300,400);x.fillStyle='#111';x.arc(150,180,110,0,7);x.fill();const f=new File([await c.convertToBlob()],'a.png',{type:'image/png'});pasteTo(f);})()");
ok('絵を貼れる',await a.until("document.querySelector('.pic>img')?.naturalWidth===300&&get('character',order.character[0]).art.face"));await a.until(saved);await a.shot('chara',true);
// セリフの分け方・つなぎ方
await a.ev("window.says=()=>[...document.querySelectorAll('.say textarea')];window.at=()=>{const e=document.activeElement;return says().indexOf(e)+':'+e.selectionStart;};window.put=(n,p)=>{const e=says()[n];e.focus();e.setSelectionRange(p,p);};window.ex=()=>get('character',order.character[0]).speech.examples;set('examples','おはようさようなら');put(0,4)");
const hit=async(k,code,mod=0,text)=>{await a.cmd('Input.dispatchKeyEvent',{type:'keyDown',key:k,code:k,windowsVirtualKeyCode:code,modifiers:mod,text});await a.cmd('Input.dispatchKeyEvent',{type:'keyUp',key:k,code:k,windowsVirtualKeyCode:code,modifiers:mod});};
await a.ev("put(0,4)");await hit('Enter',13,0,'\r');ok('改行した所で分かれ、続きの頭に移る',await a.ev("ex()==='おはよう\\nさようなら\\nまたね'&&at()==='1:0'"));
await hit('z',90,2);ok('分けた直後は元に戻せる',await a.ev("ex()==='おはようさようなら\\nまたね'&&at()==='0:4'"));
await hit('Enter',13,0,'\r');await hit('Backspace',8);ok('先頭の Backspace でつながる',await a.ev("ex()==='おはようさようなら\\nまたね'&&at()==='0:4'"));
// 分けた後に別の吹き出しへ書いた分は、Ctrl+Z で消えない
await a.ev("press('相関図','#nav');get('character',order.character[0]).speech.examples='一つ目';go(key('character',order.character[0]));put(0,3)");await hit('Enter',13,0,'\r');await a.ev("set('examples','二つ目',1);press('＋ セリフ');set('examples','三つ目',2);press('＋ セリフ')");await hit('z',90,2);ok('書き足したセリフは Ctrl+Z で消えない',await a.ev("ex()==='一つ目\\n二つ目\\n三つ目\\n'"));
await a.ev("press('相関図','#nav');get('character',order.character[0]).speech.examples='甲乙';go(key('character',order.character[0]));put(0,1)");await hit('Enter',13,0,'\r');await a.ev("set('examples','甲に書き足し',0);put(1,0)");await hit('z',90,2);ok('ほかの吹き出しの書き足しも残る',await a.ev("ex()==='甲に書き足し\\n乙'"));
await a.ev("press('相関図','#nav');get('character',order.character[0]).speech.examples='\\nまたね';go(key('character',order.character[0]));put(0,0)");for(let i=0;i<4;i++)await hit('Backspace',8);ok('空の 1 行目を消しても次のセリフは減らない',await a.ev("ex()==='またね'"));
// 名前は 1 行・長すぎる理由は全部見せる
await a.ev("document.querySelector('[data-k=name]').focus()");await hit('Enter',13,0,'\r');await a.ev("set('name','ハ\\nル')");ok('名前に改行が入らない',await a.ev("get('character',order.character[0]).name==='ハ ル'"));await a.ev("set('name','ハル')");
await a.ev("set('hair','あ'.repeat(501))");ok('保存できない理由が分かる',await a.until("$('err').textContent.includes('「ハル」')&&$('err').textContent.includes('デザイン の 髪')"));await a.ev("set('hair','短い黒髪')");ok('直すと消える',await a.until(saved+"&&!$('err').textContent"));
// 絵: 送っている間も書け、替える前の絵に戻れる。表計算からの貼り付けは文字として入る
await a.ev("window.mk=async()=>new File([await new OffscreenCanvas(40,40).convertToBlob?.()||''],'b.png',{type:'image/png'});window.mk=async()=>{const c=new OffscreenCanvas(40,40);c.getContext('2d').fillRect(0,0,40,40);return new File([await c.convertToBlob()],'b.png',{type:'image/png'});};window.art=()=>get('character',order.character[0]).art.face;window.art1=art();window.real=fetch;window.slow=ms=>window.fetch=async(...x)=>{const r=await real(...x);if(String(x[0]).endsWith('/image'))await new Promise(r=>setTimeout(r,ms));return r;};");
await a.ev("(async()=>{const x=new DataTransfer();x.items.add(await mk());x.setData('text/plain','表の文字');document.querySelector('[data-k=personality]').dispatchEvent(new ClipboardEvent('paste',{clipboardData:x,bubbles:true,cancelable:true}));})()");await sleep(400);ok('文字も入った貼り付けで絵が替わらない',await a.ev("art()===art1"));
await a.ev("slow(700);mk().then(f=>pasteTo(f));window.hb=document.querySelector('[data-k=hair]');hb.focus();setTimeout(()=>set('hair','待つ間'),200)");await a.until("$('st').textContent.includes('絵を読み込')");
await a.ev("press('本棚','#nav')");await sleep(100);ok('送っている間は離れない',await a.ev("!!pid&&$('msg').textContent.includes('絵を送っている')"));
ok('絵が届いても入力欄はそのまま',await a.until("art()!==art1")&&await a.ev("window.fetch=real,hb.isConnected&&document.activeElement===hb&&hb.value==='待つ間'"));await a.until(saved);
await a.ev("press('前の版')");ok('替える前の絵が前の版にある',await a.until("[...document.querySelectorAll('.olds img')].some(i=>i.src.includes(art1))"));
ok('前の版を見ている間は貼り付けない',await a.ev("pasteTo===null"));await a.ev("press('← 編集に戻る');set('hair','短い黒髪')");await a.until(saved);
await a.ev("changeArt(key('character',order.character[0]),o=>o.art.face=art1)");await a.until(saved);
// 裏が止まっている時に本棚を押しても、続きが保存される
await a.ev("window.fetch=()=>Promise.reject(Error('停止'));press('本棚','#nav')");await sleep(200);await a.ev("window.fetch=real;set('eyes','本棚の後に書いた')");await a.until(saved);
ok('本棚に行けなかった後の文章も残る',await a.ev("post('open',{project:pid}).then(o=>JSON.stringify(o).includes('本棚の後に書いた'))"));await a.ev("set('examples','やあ')");
await a.ev("document.querySelector('.rail .plus').click()");await a.until("order.character.length===2");await a.ev("set('name','ナギ先輩')");
await a.ev("press('相関図','#nav')");await a.ev("press('＋ 関係を足す');set('from',order.character[0]);set('to',order.character[1]);set('kind','片思い');set('call','先輩')");await a.until(saved);
ok('相関図に線と呼び方',await a.ev("document.querySelectorAll('svg path[marker-end]').length===1&&document.querySelector('svg').textContent.includes('片思い 「先輩」')"));
await a.ev("press('話','#nav');press('＋ 話を足す')");await a.until("order.episode.length===1");
await a.ev("set('title','第1話');set('story','出会う');{const n=document.querySelector('input[type=number]');n.value=3;n.onchange();}set('memo','めくりの前',2);document.querySelectorAll('.ck input').forEach(x=>x.click())");await a.until(saved);
ok('ページと左右',await a.ev("document.querySelectorAll('.spread').length===2&&document.querySelectorAll('.spread')[0].textContent.includes('ここでめくる')&&document.querySelectorAll('.spread')[1].querySelectorAll('.page').length===2"));ok('話の札に題が出る',await a.ev("document.querySelector('.eps .on').textContent==='第1話'"));await a.shot('episode',true);
a.answer=false;await a.ev("{const n=document.querySelector('input[type=number]');n.value=1;n.onchange();}");ok('書いたページを減らす前に確かめ、やめると残る',a.dialogs.at(-1)?.includes('1 ページが消え')&&await a.ev("get('episode',order.episode[0]).pages.length===3"));
a.answer=true;await a.ev("{const n=document.querySelector('input[type=number]');n.value=1;n.onchange();}");await a.until(saved);
await a.ev("press('前の版')");ok('前の版から 3 ページに戻せる',await a.until("document.querySelectorAll('#body details').length>0"));
await a.ev("press('この版に戻す')");ok(' 戻った',await a.until("get('episode',order.episode[0])?.pages.length===3&&document.querySelectorAll('[data-k=memo]').length===3"));
await a.ev("go(key('character',order.character[0]))");await a.ev("press('消す','#body .bar')");await a.until("trash.length===1");ok('消す前に使っている所を示す',a.dialogs.at(-1)?.includes('相関: ハル → ナギ先輩')&&a.dialogs.at(-1)?.includes('話: 第1話'));
await a.ev("press('相関図','#nav')");ok('消しても相関は壊れない',await a.ev("document.querySelector('svg').textContent.includes('消したキャラ')&&proj().relations.length===1"));
await a.ev("go('trash');press('戻す')");ok('ゴミ箱から戻る',await a.until("order.character.length===2&&nameOf(proj().relations[0].from)==='ハル'"));
// 2 つの窓
const c=await tab(base+'/manga#'+pid+'/'+await a.ev("view"));await c.until("document.querySelector('[data-k=name]')");await c.ev(H);
await a.ev("set('hair','窓1の髪')");await a.until(saved);await c.ev("set('hair','窓2の髪')");
ok('食い違いを知らせる',await c.until("$('clash').textContent.includes('別の窓')&&$('st').className==='bad'"));await c.shot('conflict');
await c.ev("set('hair','食い違いの後に追加')");await c.ev("press('前の版')");await sleep(300);
ok('ほかの操作をしても選ぶボタンが残る',await c.ev("$('clash').querySelectorAll('button').length===2"));
await c.ev("press('別の窓の内容を使う','#clash')");ok('別の窓の内容になる',await c.until("document.querySelector('[data-k=hair]').value==='窓1の髪'"));
await c.ev("press('前の版')");ok('使わなかった方も残る',await c.until("$('body').textContent.includes('食い違いの後に追加')"));await c.close();
// 直した直後に閉じる
await a.cmd('Page.bringToFront');await a.ev("set('hair','閉じる直前')");await a.go('about:blank');await sleep(500);
await a.go(base+'/manga#'+pid);await a.until("typeof order!=='undefined'&&order.character.length===2");ok('直した直後に離れても残る',await a.ev("order.character.map(i=>get('character',i).design.hair).includes('閉じる直前')"));
// 指摘 4: 別の窓で消された
await a.ev(H);await a.ev("go(key('character',order.character[0]))");await a.ev("post('delete',{project:pid,kind:'character',id:order.character[0]})");await a.ev("set('hair','消された後に書いた')");
ok('消されたことを知らせる',await a.until("$('clash').textContent.includes('消されました')"));await a.ev("press('ゴミ箱から戻して続ける','#clash')");
ok('戻して続けられる',await a.until(saved+"&&!$('clash').children.length")&&await a.ev("post('open',{project:pid}).then(o=>o.characters.some(c=>c.design.hair==='消された後に書いた'))"));
// 指摘 3: 保存できない間はページを減らさない。つながれば、減らしても前の版に残る
await a.ev("go(key('episode',order.episode[0]));window.real=fetch;window.fetch=()=>Promise.reject(Error('停止'));set('memo','まだ保存できていない',2);window.cut=n=>{const e=document.querySelector('input[type=number]');e.value=n;e.onchange();};cut(2)");await sleep(400);
ok('保存できない間は減らさない',await a.ev("get('episode',order.episode[0]).pages.length===3&&document.querySelectorAll('[data-k=memo]').length===3"));
await a.ev("window.fetch=real;cut(2)");await a.until("get('episode',order.episode[0]).pages.length===2");await a.until(saved);
ok('減らしたページの文章が前の版に残る',await a.ev("post('versions',{project:pid,kind:'episode',id:order.episode[0]}).then(r=>JSON.stringify(r).includes('まだ保存できていない'))"));
// 別の窓で先に戻されていても続けられる
await a.ev("go(key('character',order.character[0]))");await a.ev("post('delete',{project:pid,kind:'character',id:order.character[0]})");await a.ev("set('hair','先に戻された')");await a.until("$('clash').children.length===1");
await a.ev("post('undelete',{project:pid,kind:'character',id:order.character[0]})");await a.ev("press('ゴミ箱から戻して続ける','#clash')");ok('先に戻されていても続けられる',await a.until(saved+"&&!$('clash').children.length")&&await a.ev("post('open',{project:pid}).then(o=>JSON.stringify(o).includes('先に戻された'))"));
// 返事を待つ間に書き足しても残る
await a.ev("(async()=>{const i=order.character[0],o=await post('open',{project:pid}),x=o.characters.find(c=>c.id===i);x.eyes='';x.design.eyes='別の窓の目';await post('save',{project:pid,kind:'character',doc:x});})()");
await a.ev("set('hair','食い違い2')");await a.until("$('clash').children.length===1");await a.ev("window.real=fetch;window.fetch=async(...x)=>{const r=await real(...x);await new Promise(r=>setTimeout(r,500));return r;};press('別の窓の内容を使う','#clash');setTimeout(()=>set('hair','待つ間に書いた'),150)");
ok('待つ間に書いた文も残る',await a.until("document.querySelector('[data-k=eyes]').value==='別の窓の目'")&&await a.ev("window.fetch=real,post('versions',{project:pid,kind:'character',id:order.character[0]}).then(r=>JSON.stringify(r).includes('待つ間に書いた'))"));
// プロジェクトごと消された: 押した 1 件だけでなく、全員分を残す
await a.ev("post('delete',{project:pid,kind:'project',id:pid})");await a.ev("set('hair','一人目の続き');go(key('character',order.character[1]));set('hair','二人目')");await a.until("$('clash').children.length===2");
await a.ev("set('hair','二人目の続き');window.ids=[...order.character];press('消したままにする','#clash')");await a.until("!pid");await a.ev(`post('undelete',{project:'${pid}',kind:'project',id:'${pid}'})`);
ok('全員分の続きが残る',await a.ev(`Promise.all(ids.map(i=>post('versions',{project:'${pid}',kind:'character',id:i}))).then(r=>{const t=JSON.stringify(r);return t.includes('一人目の続き')&&t.includes('二人目の続き');})`));
await a.go('about:blank');await a.go(base+'/manga#'+pid);await a.until("typeof order!=='undefined'&&order.character.length===2");
// 多人数の相関図
await a.ev(H);await a.ev(`(async()=>{const n=['水瀬 ハルカ','ナギ先輩','店長','猫のクロ','生徒会長','転校生リオ'];for(const x of n){const d=await post('add',{project:pid,kind:'character'});d.name=x;await post('save',{project:pid,kind:'character',doc:d});}
const o=await post('open',{project:pid}),i=o.characters.map(c=>c.id),K=['片思い','幼なじみ','ライバル','雇い主','姉弟','秘密を知っている'],C=['先輩','ハル','お前','店長','姉さん','会長'];
const E=[[0,1],[1,0],[2,3],[3,2],[4,0],[0,4],[5,6],[6,7],[7,1],[2,6],[5,3],[7,4]];o.project.relations=E.map(([a,b],k)=>({from:i[a],to:i[b],kind:K[k%6],call:C[(k*5)%6],note:''}));await post('save',{project:pid,kind:'project',doc:o.project});})()`);
await a.go(base+'/manga#'+pid+'/map');await a.cmd('Page.reload');await sleep(1200);ok('8 人・12 本',await a.ev("document.querySelectorAll('svg .n').length===8&&document.querySelectorAll('svg path[marker-end]').length===12"));
await a.ev("document.querySelector('svg').scrollIntoView()");await a.shot('map',true);await a.ev("document.querySelectorAll('svg .n')[0].onclick()");ok('選んだ人だけ濃い',await a.ev("document.querySelectorAll('svg path.dim').length===8"));
await a.ev(H);await a.ev("press('本棚','#nav')");ok('一覧に戻る',await a.until("!pid&&$('body').textContent.includes('試しの作品')&&document.querySelector('.book img')?.naturalWidth===300"));await a.shot('home');
ok('画面のエラーなし',errs.length?false:true);if(errs.length)console.log(errs);
}finally{b.kill();}console.log('NG の数',ng);process.exit(ng?1:0);
