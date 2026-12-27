"""Build an offline synchronized replay of same-state tactical branches.

Run with python -m strategy_v2.feint_view trace.json replay.html
"""
import argparse
import json
import math
from pathlib import Path


def _pair(x):
    return len(x) == 2 and all(math.isfinite(v) for v in x)


def _validate(data):
    if not data["cases"]:
        raise ValueError("At least one recorded case is required")
    for case in data["cases"]:
        if (case["side"] not in (0, 1) or not math.isfinite(case["start"])
                or not math.isfinite(case["dt"]) or case["dt"] <= 0 or not case["arms"]
                or len(case["colors"]) != 32 or len(case["values"]) != 32
                or any(c not in (0, 1) for c in case["colors"])
                or not all(map(math.isfinite, case["values"]))):
            raise ValueError("Invalid replay metadata or chess pieces")
        for arm in case["arms"]:
            if not arm["frames"] or arm["points"] not in (-1, 0, 0.5, 1):
                raise ValueError("Invalid match result or missing frames")
            for i, f in enumerate(arm["frames"]):
                if (len(f["xy"]) != 34 or not all(map(_pair, f["xy"]))
                        or not _pair(f["score"])
                        or not all(isinstance(f[k], (int, float)) and math.isfinite(f[k])
                                   and f[k] == int(f[k]) for k in ("stage", "intent", "hits"))):
                    raise ValueError(f"Invalid replay frame {arm['name']} #{i}")


def build(src: Path, dest: Path) -> Path:
    src, dest = Path(src), Path(dest)
    if src.resolve() == dest.resolve():
        raise ValueError("The replay needs a separate output file")
    data = json.loads(src.read_text(encoding="utf-8-sig"))
    # MJWarp's raw chess colors are red=1, white=2. Controllers and the
    # viewer index teams as 0/1. Preserve the original referee file.
    for c in data["cases"]:
        if set(c["colors"]) == {1,2}:
            c["colors"] = [x-1 for x in c["colors"]]
            # The observer's sustained movement labels differ from the live
            # policy's tighter trigger. Describe the recorded actions instead.
            arm = next((a for a in c["arms"] if a["name"]=="read"),None)
            if arm and arm["frames"]:
                fs = arm["frames"]
                phases = [f["stage"] for f in fs]
                title = {1:"侧翼诱离",3:"试探回防",5:"直接清棋"}.get(phases[0],"对照")
                if 4 in phases:
                    title += "后换边突入"
                elif 2 in phases:
                    title += "后回撤"
                if 6 in phases:
                    title += "，转向推分"
                c["title"] = title+" · #"+c["title"].split("#")[-1]
    data["cases"].sort(key=lambda c: -max((f["hits"] for a in c["arms"] for f in a["frames"]),default=0))
    _validate(data)
    # Never let a recorded string terminate the inert JSON element.
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(HTML.replace("__PAYLOAD__", payload), encoding="utf-8")
    return dest


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>推棋车 · 同局面战术分叉</title>
<style>
:root{color-scheme:dark;--bg:#0c1119;--panel:#141d29;--border:#283545;--soft:#9bafc3;--ink:#edf4fc;--mint:#73efd1;--gold:#ffc173;--blue:#85b5ff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(96%,1520px);margin:auto;padding:24px 0}
h1,h2,p{margin:0}h1{font-size:clamp(19px,1.8vw,26px);letter-spacing:.04em}h2{font-size:17px}
small,footer,.soft{color:var(--soft);font-size:12px}
header,.row,.spread,.legend{display:flex;flex-wrap:wrap;align-items:center;gap:10px}
header,.spread{justify-content:space-between}
header .row{gap:14px}header svg{width:42px;flex:none}
header small{letter-spacing:.08em}
button,select,input{font:inherit;cursor:pointer;color:inherit;accent-color:var(--mint)}
select,button{border:1px solid #354658;background:#1b2839;border-radius:7px;min-height:35px;padding:5px 11px}
select:hover,button:hover{border-color:var(--mint)}button:disabled{cursor:default;opacity:.37}
button:focus-visible,select:focus-visible,canvas:focus-visible,input:focus-visible{outline:2px solid var(--mint);outline-offset:3px}
#case{font-weight:600;max-width:min(84vw,520px)}
.legend{margin:18px 0 12px;gap:5px 16px;color:var(--soft);font-size:13px}
.legend span{display:flex;align-items:center;gap:6px}.legend i{display:inline-block;height:3px;width:18px;background:currentColor;border-radius:3px}
#who{color:var(--ink);font-weight:600;margin-right:auto}#who b{color:var(--soft);font-weight:500}
#branches{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(min(330px,100%),1fr));align-items:stretch}
.panel{border:1px solid var(--border);background:var(--panel);border-radius:13px;min-width:0;overflow:hidden}
.card{padding:14px;display:flex;flex-direction:column;gap:11px}
.card .letter{border:1px solid #425268;border-radius:6px;line-height:24px;text-align:center;width:25px;color:var(--soft);font:600 16px/24px Consolas,monospace}
.score{display:flex;align-items:center;gap:7px;font:700 25px/1.1 Consolas,monospace}
.score .sep{color:#6b8299;font-size:18px}
.field{display:block;width:100%;background:#0f1c28;aspect-ratio:3/2;border-radius:6px}
.info{display:grid;grid-template-columns:1fr 1fr auto;gap:6px;align-items:start}
.info b{display:block;font-size:15px;font-weight:600;margin-top:2px}.stage{color:var(--mint)}.hits{text-align:right}
.hits.active b,.event{color:var(--gold)}
.conclusion{border-top:1px solid var(--border);padding-top:10px;font-size:13px;margin-top:auto}
.final{background:#1f3042;border-radius:5px;line-height:23px;padding:0 8px;font-size:12px;font-weight:600}
[data-value="1"]{color:var(--mint);background:#143a37}[data-value="0"]{color:#ff9f9a;background:#412832}
.transport{padding:14px 16px;margin-top:14px}
#play{font-weight:700;min-width:78px;background:var(--mint);color:#10261f;border-color:var(--mint)}
#elapsed{font:600 23px/1 Consolas,monospace;min-width:86px;text-align:right}
.time{display:flex;align-items:baseline;gap:8px}#offset{min-width:64px;color:var(--mint)}
input[type=range]{display:block;width:100%;margin:10px 0 7px;height:20px}
#lanes{display:grid;gap:5px}.lane{display:block;width:100%;height:24px;cursor:crosshair}
#scale{display:flex;justify-content:space-between;font:12px/22px Consolas,monospace;color:var(--soft);margin:2px 0 0}
.key{border-top:1px solid var(--border);padding-top:10px;margin:8px 0 0;font-size:12px}
.key i{width:12px;height:8px;border-radius:2px}
footer{margin:14px 1px 0;line-height:1.9}
@media(max-width:1090px){#branches{gap:8px;grid-template-columns:repeat(auto-fit,minmax(min(272px,100%),1fr))}.card{padding:10px}.info b{font-size:13px}h2{font-size:15px}.score{font-size:20px}}
@media(max-width:860px){main{padding:14px 0}header{gap:12px}.row{gap:7px}.legend{font-size:12px}#who{width:100%}button,select{font-size:13px;min-height:32px;padding:4px 9px}.transport{padding:10px}#branches{grid-template-columns:1fr}.card{gap:8px}.field{max-height:47vh;object-fit:contain}.info{gap:10px}.info b{font-size:15px}.time{order:-1;width:100%}.key{gap:3px 14px}}
</style>
</head>
<body>
<main>
<header>
  <div class="row">
    <svg viewBox="0 0 44 44" aria-hidden="true"><rect width="44" height="44" rx="10" fill="#143a37"/><path d="M9 22H18Q24 22 24 16V15Q24 10 30 10H35M16 22H35M18 22Q24 22 24 28V29Q24 34 30 34H35" fill="none" stroke="#73efd1" stroke-width="2.6" stroke-linecap="round"/><circle cx="9" cy="22" r="4" fill="#73efd1"/></svg>
    <div><h1>同局面战术分叉</h1><small>双车推棋 · GPU 对抗复盘</small></div>
  </div>
  <label class="row">场景<select id="case"></select></label>
</header>
<div class="legend">
  <div id="who"></div>
  <span><i style="color:var(--mint)"></i>我方轨迹</span><span><i style="color:var(--gold)"></i>对手轨迹</span>
  <span>比分按我方、对手排列</span>
  <label><input id="numbers" type="checkbox" checked>棋子分值</label>
</div>
<div id="branches"></div>
<section class="panel transport">
  <div class="spread">
    <div class="row"><button id="play">播放</button><button id="prev">上一帧</button><button id="next">下一帧</button>
      <select id="rate" aria-label="播放速度"><option value=".25">0.25×</option><option value=".5">0.5×</option><option selected value="1">1×</option><option value="2">2×</option><option value="4">4×</option><option value="8">8×</option></select>
    </div>
    <div class="time"><small>比赛时间</small><span id="elapsed"></span><small>片段进度</small><b id="offset"></b></div>
    <div class="row"><button id="phase">下个阶段</button><button id="reaction">下次响应</button><button id="point">下次变分</button></div>
  </div>
  <input id="seek" type="range" min="0" value="0" step="1" aria-label="同步进度">
  <div id="lanes"></div>
  <div id="scale"></div>
  <div class="legend key">
    <span><i style="color:#4d6076"></i>基础与防守</span><span><i style="color:#48b8a4"></i>推棋与清棋</span>
    <span><i style="color:#a58ae4"></i>机动与试探</span><span><b class="event">◆</b>检测到响应</span><span>┃ 比分改变</span>
  </div>
</section>
<footer>点选时间带可同步定位，顺序与上方分支一致。空格控制播放，左右键逐帧查看。<br>
场地为裁判全景，棋子数字表示面值。响应次数来自车端策略检测，只说明运动符合触发条件。标签显示整场常规局赛果，未含金球。示例经过挑选，不能用来估计胜率。</footer>
</main>
<template id="card">
<article class="panel card">
  <div class="spread">
    <div class="row"><b class="letter"></b><h2></h2></div>
    <div class="score"><b class="ours"></b><span class="sep">∶</span><b class="theirs"></b></div>
  </div>
  <canvas class="field" width="1200" height="800"></canvas>
  <div class="info">
    <div><small>当前阶段</small><b class="stage"></b></div>
    <div><small>操作计划</small><b class="intent"></b></div>
    <div class="hits"><small>累计响应</small><b class="count"></b></div>
  </div>
  <div class="spread conclusion"><span class="signal soft"></span><span class="final"></span></div>
</article>
</template>
<script type="application/json" id="data">__PAYLOAD__</script>
<script>
"use strict";
const $=id=>document.getElementById(id), cases=JSON.parse($("data").textContent).cases;
const team=["#ff8279","#e1e8f4"], trail=["#73efd1","#ffc173"];

const names={bank:"原打法",direct:"直接进攻",read:"诱导变招",draw:"引蛇出洞",recall:"诱使回防",late:"后程反击",blind:"固定佯攻",press:"持续施压",chase:"追击",returner:"回防"};
const stages=["基础策略","边路佯攻","回撤诱追","诱使回防","换边突入","直接清棋","回收得分","回撤补位","守门保分","拦截"];
const plans=["自主选路","原地驻停","返回己门","前探观察","清对方棋","整片送棋","侧翼逼近","撤向中场","反侧突入","门前掩护"];
const fmt=t=>t.toFixed(2)+" s", letter=i=>String.fromCharCode(65+i);
const status={"1":"常规胜","0.5":"常规平","0":"常规负","-1":"无效"};
const colors=[[0,1,2,3,9,-1],[4,5],[6,7,8]], shades=["#4d6076","#48b8a4","#a58ae4"];
const colorOf=f=>shades[colors.findIndex(ids=>ids.includes(f.intent))]||shades[0];
const titleOf=a=>Object.hasOwn(names,a.name)?names[a.name]:a.name;
let game,cards,events,lengthFrames,idx=0,playing=false,elapsed=0,last=0,rafID=0;
function line(c,pts,col,w,dash=[]){
  c.strokeStyle=col;c.lineWidth=w;c.setLineDash(dash);c.beginPath();
  pts.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.stroke();c.setLineDash([]);
}
function label(c,text,x,y,size,color){
  c.font="600 "+size+'px "Microsoft YaHei",sans-serif';c.fillStyle=color;
  c.textAlign="center";c.textBaseline="middle";c.fillText(text,x,y);
}
function drawScene(canvas,frames,i,hit){
  const c=canvas.getContext("2d"),f=frames[i],us=game.side,them=1-us;
  c.setTransform(.4,0,0,.4,0,0);c.lineCap="round";
  c.fillStyle="#0b1724";c.fillRect(0,0,3000,2000);
  for(let a=250;a<3000;a+=250){
    if(a!==1500)line(c,[[a,0],[a,2000]],a%500?"#162536":"#203345",4);
    if(a<2000)line(c,[[0,a],[3000,a]],a%500?"#162536":"#203345",4);
  }
  line(c,[[1500,0],[1500,2000]],"#4b657d",6,[27,30]);
  for(let j=0;j<2;j++){
    const x=j*2600;c.fillStyle=team[j]+"17";c.fillRect(x,700,400,600);
    c.strokeStyle=team[j]+"aa";c.lineWidth=7;c.strokeRect(x,700,400,600);
    label(c,j===us?"己门":"对方门",x+200,608,81,team[j]);
  }
  c.strokeStyle="#3f536a";c.lineWidth=10;c.strokeRect(5,5,2990,1990);
  const from=Math.max(0,i-Math.round(3/game.dt));
  for(const j of [them,us]){
    const pts=frames.slice(from,i+1).map(frame=>frame.xy[j]);
    line(c,pts,trail[j===us?0:1]+"aa",19,j===us?[]:[38,32]);
  }
  game.values.forEach((v,k)=>{
    const [x,y]=f.xy[k+2];
    c.beginPath();c.arc(x,y,33.5,0,2*Math.PI);c.fillStyle=team[game.colors[k]];c.fill();
    if($("numbers").checked)label(c,v,x,y+1,v>=10?39:50,"#101a26");
  });
  for(const j of [them,us]){
    const [x,y]=f.xy[j],mine=j===us;
    c.fillStyle=team[j];c.fillRect(x-150,y-150,300,300);
    c.strokeStyle="#101a26";c.lineWidth=8;c.strokeRect(x-129,y-129,258,258);
    c.strokeStyle=trail[mine?0:1];c.lineWidth=13;c.strokeRect(x-154,y-154,308,308);
    if(!mine&&hit){c.beginPath();c.arc(x,y,245,0,2*Math.PI);c.stroke()}
    label(c,mine?"我方":"对手",x,y,94,"#101a26");
  }
}
function drawLane(card){
  const {lane,arm,changes,hits}=card,frames=arm.frames;
  const width=lane.width=Math.round((lane.clientWidth||650)*2),c=lane.getContext("2d");
  const x=i=>width*i/Math.max(1,lengthFrames-1);
  c.fillStyle="#0c1119";c.fillRect(0,0,width,48);
  frames.forEach((f,i)=>{c.fillStyle=colorOf(f);c.fillRect(x(i),8,Math.ceil(x(1)),32)});
  for(const i of changes)line(c,[[x(i),11],[x(i),37]],"#f0f8ff",4);
  for(const i of hits){
    const a=x(i);c.beginPath();c.moveTo(a,5);c.lineTo(a+16,24);c.lineTo(a,43);
    c.lineTo(a-16,24);c.closePath();c.strokeStyle="#142233";c.lineWidth=4;c.stroke();
    c.fillStyle=trail[1];c.fill();
  }
  line(c,[[x(idx),0],[x(idx),48]],"#07101c",10);
  line(c,[[x(idx),0],[x(idx),48]],trail[0],5);
}
function makeCard(arm,number){
  const root=$("card").content.firstElementChild.cloneNode(true);
  const get=key=>root.querySelector(key);
  $("branches").append(root);
  get(".letter").textContent=letter(number);
  get("h2").textContent=titleOf(arm);
  get(".field").setAttribute("aria-label",titleOf(arm)+"场地");
  get(".final").textContent=status[arm.points];
  get(".final").dataset.value=arm.points;
  const lane=document.createElement("canvas");
  lane.height=48;lane.className="lane";lane.title=letter(number)+" · "+titleOf(arm);
  lane.onclick=e=>{pause();show((lengthFrames-1)*e.offsetX/lane.clientWidth)};
  $("lanes").append(lane);
  const hits=[],changes=[];
  arm.frames.forEach((f,i)=>{
    const past=arm.frames[i-1];
    if(!past)return;
    if(f.hits>past.hits){hits.push(i);events.reaction.add(i)}
    if(f.score.some((s,k)=>s!==past.score[k])){changes.push(i);events.point.add(i)}
    if(f.stage!==past.stage)events.phase.add(i);
  });
  return {arm,get,lane,hits,changes};
}
function nextEvent(kind){
  return events[kind].find(i=>i>idx);
}
function show(index){
  idx=Math.max(0,Math.min(lengthFrames-1,Math.round(index)));
  $("seek").value=idx;$("elapsed").textContent=fmt(game.start+idx*game.dt);
  $("offset").textContent="+"+fmt(idx*game.dt);
  $("prev").disabled=idx===0;$("next").disabled=idx===lengthFrames-1;
  for(const key of Object.keys(events))$(key).disabled=nextEvent(key)===undefined;
  cards.forEach(card=>{
    const {arm,get,hits}=card,frames=arm.frames,i=Math.min(idx,frames.length-1);
    const f=frames[i],lastHit=hits.filter(j=>j<=i).at(-1),hit=(i-lastHit)*game.dt<=1.2;
    get(".ours").textContent=f.score[game.side];get(".theirs").textContent=f.score[1-game.side];
    get(".stage").textContent=stages[f.stage]??"阶段 "+f.stage;
    get(".intent").textContent=f.intent===-1?"原策略接管":(plans[f.intent]??"计划 "+f.intent);
    get(".count").textContent=f.hits+" 次";
    get(".hits").classList.toggle("active",hit);
    const signal=get(".signal"),before=frames[lastHit-1]?.stage;
    const kind=before===3?"回防信号":[1,2].includes(before)?"离门信号":"运动响应";
    signal.classList.toggle("event",hit);
    signal.textContent=idx!==i?"片段已结束":lastHit!==undefined?
        "◆ "+kind+"  "+fmt(game.start+lastHit*game.dt):
        f.hits>0?"已有响应记录":arm.name==="bank"?"原策略未启用诱导":"暂无响应记录";
    drawScene(get(".field"),frames,i,hit);drawLane(card);
  });
}
function loadCase(n){
  pause();game=cases[n];$("case").value=n;
  $("who").textContent="我方执"+(game.side?"白":"红")+"  ·  对手 "+(names[game.rival]??game.rival)+"  ·  首帧 "+fmt(game.start);
  $("branches").replaceChildren();$("lanes").replaceChildren();$("scale").replaceChildren();
  lengthFrames=Math.max(...game.arms.map(arm=>arm.frames.length));
  events={phase:new Set(),reaction:new Set(),point:new Set()};
  cards=game.arms.map(makeCard);
  for(const k of Object.keys(events))events[k]=[...events[k]].sort((a,b)=>a-b);
  $("seek").max=lengthFrames-1;
  const nTicks=lengthFrames===1?0:4;
  for(let i=0;i<=nTicks;i++){
    const tick=document.createElement("span");
    tick.textContent=fmt(game.start+(lengthFrames-1)*game.dt*i/(nTicks||1));$("scale").append(tick);
  }
  show(0);
}
function pause(){
  playing=false;$("play").textContent="播放";cancelAnimationFrame(rafID);
}
function advance(now){
  if(!playing)return;
  elapsed+=(now-last)*Number($("rate").value)/1000;last=now;
  const step=Math.floor(elapsed/game.dt);
  if(step){elapsed-=step*game.dt;show(idx+step)}
  if(idx===lengthFrames-1){pause();return}
  rafID=requestAnimationFrame(advance);
}
function toggle(){
  if(playing){pause();return}
  if(idx===lengthFrames-1)show(0);
  elapsed=0;playing=true;last=performance.now();$("play").textContent="暂停";
  rafID=requestAnimationFrame(advance);
}
cases.forEach((c,i)=>$("case").add(new Option((i+1)+"  "+c.title,i)));
$("case").onchange=e=>loadCase(e.target.value);
$("numbers").onchange=()=>show(idx);
$("play").onclick=toggle;
$("prev").onclick=()=>{pause();show(idx-1)};
$("next").onclick=()=>{pause();show(idx+1)};
$("seek").oninput=e=>{pause();show(Number(e.target.value))};
for(const k of ["phase","reaction","point"])$(k).onclick=()=>{pause();show(nextEvent(k)??idx)};
window.addEventListener("keydown",e=>{
  if(["INPUT","SELECT"].includes(e.target.tagName)||e.ctrlKey||e.altKey||e.metaKey)return;
  if(e.code==="Space"&&e.target.tagName!=="BUTTON"){e.preventDefault();toggle()}
  if(e.code==="ArrowLeft"||e.code==="ArrowRight"){e.preventDefault();pause();show(idx+(e.code==="ArrowLeft"?-1:1))}
});
window.addEventListener("resize",()=>cards.forEach(drawLane));
document.addEventListener("visibilitychange",()=>{if(document.hidden)pause()});
loadCase(0);
</script>
</body>
</html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(build(args.src, args.dest))
