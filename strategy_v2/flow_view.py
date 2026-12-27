"""Create an offline viewer for GPU match recordings, without external assets."""
import argparse
import json
import math
from pathlib import Path


def _check(data):
    games = data["games"]
    if not games:
        raise ValueError("No matches recorded")
    for game in games:
        if game["side"] not in (0, 1) or not game["frames"]:
            raise ValueError("Invalid side or empty replay")
        if any(len(p) != 2 or p[0] not in (0, 1) for p in game["pieces"]):
            raise ValueError("Expected piece team and value")
        for i, frame in enumerate(game["frames"]):
            if (len(frame["xy"]) != 2 + len(game["pieces"]) or
                    len(frame["values"]) != 6 or frame["plan"] not in range(6)):
                raise ValueError(f"Bad objects, utility vector, or plan in frame {i}")
            for p in (*frame["xy"], *frame["visible"], frame["cmd"], frame["score"], frame["estimate"]):
                if len(p) != 2 or not all(math.isfinite(v) for v in p):
                    raise ValueError(f"Bad coordinates or score in frame {i}")


def build(trace_path, output_path):
    src, out = Path(trace_path), Path(output_path)
    if src.resolve() == out.resolve():
        raise ValueError("The viewer and the input recording need different paths")
    data = json.loads(src.read_text(encoding="utf-8-sig"))
    _check(data)
    # A JSON data block is still parsed as HTML raw text. Escape even a literal
    # closing script tag. Runtime recording fields are rendered via textContent.
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(HTML.replace("__TRACE_DATA__", payload), encoding="utf-8")
    return out


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>推棋车 · 战术复盘</title>
<style>
:root{color-scheme:light;--ink:#132c32;--dim:#53717a;--line:#d8e3e1;--mint:#006e65;--plan:#225ec7;--paper:#fffefa}
*{box-sizing:border-box}
body{margin:0;background:#eff3f0;color:var(--ink);font:14px/1.5 "Microsoft YaHei","PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1340px,97%);margin:auto;padding:18px 10px}
button,select,input{font:inherit;color:inherit;cursor:pointer}
button,select{border:1px solid var(--line);border-radius:8px;background:var(--paper);padding:6px 12px;min-height:36px}
button:hover,select:hover{border-color:var(--mint);background:#e9f3f0}
button:disabled{opacity:.38;cursor:default}
button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #44c5b3;outline-offset:2px}
h1,h2,p{margin:0}
h1{font-size:24px;letter-spacing:.04em}
h2{font-size:16px;font-weight:700;letter-spacing:.03em}
small,.muted{font-size:12px;color:var(--dim)}
.row,.head,.actions,.legend,.title,.tabs,.status{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.head,.title,.status{justify-content:space-between}
.head{margin-bottom:14px}
.brand{display:flex;gap:13px;align-items:center}
.logo{width:40px;height:40px;flex:none;background:#113f41;border-radius:10px;padding:6px}
.brand small{font:600 10px/1.2 Consolas,monospace;letter-spacing:.17em}
#game{font-size:13px;max-width:min(90vw,440px);font-weight:600}
#result{display:flex;align-items:center;gap:10px;border-left:1px solid #c5d4ce;padding-left:15px}
#result strong{font-size:15px}
.badge{font-size:12px;background:#d6ebe4;color:#006254;border-radius:5px;font-weight:bold;padding:3px 8px}
.layout{display:grid;grid-template-columns:minmax(0,1.84fr) minmax(330px,1fr);gap:14px;align-items:stretch}
.panel{background:var(--paper);border:1px solid var(--line);box-shadow:0 3px 12px #22373306;border-radius:14px;overflow:hidden}
.field{background:#0c252b;color:#f9fcfc;display:flex;flex-direction:column;justify-content:center;border:0;--dim:#a1bac1}
.status{padding:13px 18px 5px;gap:5px}
.team{display:inline-flex;gap:6px;align-items:center;font-weight:600;font-size:13px}
.dot{display:inline-block;border-radius:50%;width:10px;height:10px;background:currentColor}
.num{font-family:Consolas,"Courier New",monospace;font-variant-numeric:tabular-nums}
#time{font-size:23px;color:white;letter-spacing:.01em;line-height:1.2}
.field .tabs{gap:5px}
.field button{min-height:26px;font-size:12px;border:1px solid #466169;color:#b5c9c9;background:transparent;padding:4px 10px;border-radius:6px}
.field button[aria-pressed=true]{background:#245052;color:#f4ffff;border-color:#458285}
#arena{display:block;width:100%;aspect-ratio:3/2}
.stage{position:relative;margin:7px 18px 4px}
.legend{padding:8px 18px 15px;font-size:12px;color:#b3c7c9;justify-content:space-between}
.legend span{display:flex;align-items:center;gap:5px}
.legend i{display:inline-block;line-height:1;font-style:normal;font-size:17px}
aside{display:flex;gap:12px;flex-direction:column;min-width:0}
aside .panel{padding:14px 17px}
.score{display:grid;grid-template-columns:1fr 1fr 1fr;align-items:baseline;gap:0 8px;text-align:right;margin:6px 0 0}
.score :nth-child(3n+1){text-align:left;font-size:13px;color:var(--dim)}
.score b{font-size:23px;line-height:1.3}
.score .num{font-size:17px}
#diff{font:600 13px Consolas,monospace;color:#1e6467}
#current{color:var(--plan);font-size:19px;font-weight:bold}
#skill{font-size:12px;color:var(--dim)}
.motion{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin:9px 0;padding:7px 11px;background:#eff4f3;border-radius:7px}
.motion b{font-size:13px;display:block}
#values{margin:8px 0 4px}
.option{display:grid;align-items:center;grid-template-columns:96px minmax(64px,1fr) 62px;padding:4px 5px;font-size:12px;gap:4px;line-height:1.55}
.option>span:first-child{display:flex;align-items:center;gap:8px}
.swatch{width:7px;height:7px;background:var(--c);border-radius:2px;flex:none}
.option.active{background:#eef3f2;border-radius:6px;font-weight:700}
.option.active .swatch{transform:rotate(45deg)}
.bar{position:relative;height:7px;background:#e8edeb;border-radius:2px}
.bar:after{content:"";position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:#a6b9b6}
.bar b{background:var(--c);display:block;height:100%;position:absolute;border-radius:2px}
.option .num{font-size:13px;text-align:right}
.log{flex:1;position:relative;min-height:155px}
.log .title{margin-bottom:8px}
#events{position:absolute;inset:45px 15px 11px;overflow:auto;scrollbar-width:thin;border-top:1px solid var(--line)}
.event{display:grid;grid-template-columns:72px 1fr 64px;align-items:center;width:100%;border:0;border-bottom:1px solid #e7edeb;background:none;border-radius:0;text-align:left;min-height:34px;font-size:12px;padding:4px 7px}
.event b{display:flex;align-items:center;gap:8px}
.event .num:last-child{text-align:right;color:var(--dim)}
.event.current{background:#e9f3ef;box-shadow:inset 3px 0 var(--c)}
.controls{margin-top:14px;padding:14px 19px}
.actions{justify-content:space-between}
#play{background:#056b62;color:white;border-color:#056b62;font-weight:bold;min-width:82px}
.actions .row{gap:6px}
#play:hover{background:#005b53}
#frame{font-size:12px;color:var(--dim)}
.seek{position:relative;height:28px;margin:12px 9px 0;cursor:pointer}
#ribbon{height:13px;display:block;width:100%;border-radius:4px;position:absolute;top:7px}
#seek{appearance:none;-webkit-appearance:none;position:absolute;left:-8px;top:0;background:transparent;margin:0;width:calc(100% + 16px);height:28px}
#seek::-webkit-slider-thumb{appearance:none;width:16px;height:27px;border:3px solid white;background:#173437;box-shadow:0 0 0 1px #153630,0 2px 6px #1536304d;border-radius:4px}
#seek::-moz-range-thumb{width:10px;height:21px;border:3px solid white;background:#173437;border-radius:4px;box-shadow:0 0 0 1px #153630}
#ticks{display:flex;justify-content:space-between;color:var(--dim);font-size:11px;margin:0 6px}
footer{color:var(--dim);font-size:12px;line-height:1.75;padding:12px 3px 6px}
@media(max-width:1020px){.layout{grid-template-columns:1fr}aside{display:grid;grid-template-columns:1fr 1fr;gap:12px}.decision{grid-row:1/3;grid-column:1}.events{min-height:160px}}
@media(max-width:710px){main{padding:10px 4px}.head{gap:12px}.head .row{gap:8px}#result{padding:0;border:0}h1{font-size:21px}.brand small{display:none}.status{padding:11px 11px 4px}.stage{margin:7px 9px 3px}.legend{padding:7px 10px 11px;gap:5px 10px;justify-content:flex-start}.legend span{font-size:11px}.controls{padding:11px 10px}.actions button,.actions select{font-size:12px;padding:5px 8px}aside{display:flex}.log{min-height:200px}#time{font-size:18px}.layout{gap:10px}.status .row{gap:7px}.team{font-size:12px}}
</style>
</head>
<body>
<main>
<header class="head">
  <div class="brand"><svg class="logo" viewBox="0 0 32 32" aria-hidden="true"><path d="M3 11V3h8m10 0h8v8m0 10v8h-8m-10 0H3v-8" fill="none" stroke="#6af3cf" stroke-width="2.5"/><rect x="10" y="10" width="12" height="12" rx="3" fill="#f9ffff"/></svg>
    <div><h1>推棋车 · 战术复盘</h1><small>GPU MATCH REPLAY &nbsp; / &nbsp; 3000 × 2000 mm</small></div>
  </div>
  <div class="row"><select id="game" aria-label="选择对局"></select><div id="result"><small>常规终盘</small><strong class="num" id="final"></strong><span id="verdict" class="badge"></span></div></div>
</header>
<div class="layout">
  <div class="panel field">
    <div class="status">
      <div class="row"><b id="time" class="num"></b><small id="left"></small></div>
      <div class="tabs"><button id="truth" aria-pressed="true">裁判全景</button><button id="sensor" aria-pressed="false">仅看检测棋点</button></div>
    </div>
    <div class="stage"><canvas id="arena" width="1500" height="1000" aria-label="两车运动、棋子和未来位置对照图"></canvas></div>
    <div class="legend"><span id="mine" class="team"></span><span id="rival" class="team"></span><span><i style="color:#68d7ff">○</i>检测棋心 <b id="seen" class="num"></b></span><span><i style="color:#90ffcb">➜</i>速度指令</span><span><i style="color:#ffcb5e">◇</i>预测 +1.2 s</span><span><i style="color:#fff">✛</i>实况 +1.2 s</span></div>
  </div>
  <aside>
    <section class="panel">
      <div class="title"><h2>盘面分数</h2><small>按我方、对手顺序</small></div>
      <div class="score"><span></span><small>我方</small><small>对手</small><span>裁判实分</span><b id="s0"></b><b id="s1"></b><span>车载估分</span><span id="e0" class="num"></span><span id="e1" class="num"></span></div>
    </section>
    <section class="panel decision">
      <div class="title"><div id="current"></div><div id="skill"></div></div>
      <div class="motion"><div><small>场地速度指令 · m/s</small><b id="cmd" class="num"></b></div><div><small>对车预测误差 · 1.2 s</small><b id="diff"></b></div></div>
      <div class="title"><h2>六种战术的效用</h2><small>◆ 当前采用</small></div>
      <div id="values"></div><small>横条以零为中心，整局共用刻度。破折号表示不可选。</small>
    </section>
    <section class="panel log">
      <div class="title"><h2>意图切换</h2><small id="count"></small></div>
      <div id="events" aria-label="点击跳转到意图切换时刻"></div>
    </section>
  </aside>
</div>
<nav class="panel controls" aria-label="回放控制">
  <div class="actions">
    <div class="row">
      <button id="back" title="上一次意图切换">上段</button><button id="prev" aria-label="上一帧">◀</button>
      <button id="play">▶ 播放</button><button id="next" aria-label="下一帧">▶</button><button id="ahead" title="下一次意图切换">下段</button>
      <select id="rate" aria-label="播放速度"><option>.5×</option><option selected>1×</option><option>2×</option><option>4×</option><option>8×</option></select>
    </div>
    <div class="row"><span id="frame" class="num"></span><small>色带对应战术，空格播放或暂停，← → 逐帧</small></div>
  </div>
  <div class="seek"><canvas id="ribbon" width="2000" height="18"></canvas><input type="range" id="seek" aria-label="比赛时间" min="0" value="0" step="1"></div>
  <div id="ticks" class="num"></div>
</nav>
<footer>每 0.30 秒采样一次，计时为常规赛已用时间。全景中的车、棋和裁判分数来自仿真真值，仅供复盘。检测视图中仅棋子切换为本车当帧检测点，两车仍显示真实位置。<br>菱形是当时的对车预测，十字为后续记录，连线表示误差。最后四帧缺少未来实况。终盘按停稳后分数统计，常规赛平分时胜负含加赛，画面仅展示常规赛。</footer>
</main>
<script type="application/json" id="data">__TRACE_DATA__</script>
<script>
"use strict";
const games=JSON.parse(document.getElementById("data").textContent).games;
const $=id=>document.getElementById(id);
const put=(id,value)=>{$(id).textContent=value};
const plans=["BR2 自由机动","守门","撤回防线","退开侦查","跨场清门","整带送分"];
const colors=["#426db9","#187a65","#7956b1","#b47712","#c64354","#07839e"];
const skills=["横向送门","贴墙送门","转角组合","推出对方门","高分棋推边","压哨暂存","预判拦截","防线移动","侦查移动","拆散棋群","金球抢分","金球阻止"];
const teams=["红方","白方"],fill=["#ff736a","#fbf8ed"],ink=["#471a1e","#13323a"];
const arena=$("arena").getContext("2d"),dt=.30;
const finitePair=p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite);
const available=v=>Number.isFinite(v)&&v>-998;
const clock=t=>String(Math.floor((t+.00001)/60)).padStart(2,"0")+":"+(t%60).toFixed(1).padStart(4,"0");
const fmt=v=>Number.isFinite(v)?v.toFixed(2):"—";
let game,frames,idx=0,segments=[],seg=-1,scale=1,playing=false,local=false,elapsed=0,last=0;
const bars=plans.map((name,i)=>{
  const row=document.createElement("div");
  row.className="option";row.style.setProperty("--c",colors[i]);
  row.innerHTML='<span><i class="swatch"></i>'+name+'</span><div class="bar"><b></b></div><span class="num"></span>';
  $("values").append(row);return row;
});
function line(points,color,width=5,dash=[]){
  const c=arena;c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.beginPath();
  points.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));c.stroke();c.setLineDash([]);
}
function circle(x,y,r,color,stroke,width=5){
  const c=arena;c.beginPath();c.arc(x,y,r,0,Math.PI*2);
  if(color){c.fillStyle=color;c.fill()}
  if(stroke){c.strokeStyle=stroke;c.lineWidth=width;c.stroke()}
}
function label(text,x,y,size,color){
  const c=arena;c.fillStyle=color;c.font="bold "+size+'px "Microsoft YaHei",sans-serif';
  c.textAlign="center";c.textBaseline="middle";c.fillText(text,x,y);
}
function board(){
  const c=arena;c.setTransform(.5,0,0,.5,0,0);c.lineCap="round";
  c.fillStyle="#13353c";c.fillRect(0,0,3000,2000);
  for(let i=0;i<=3000;i+=100)line([[i,0],[i,2000]],i%500?"#1a3e44":"#254b51",2);
  for(let i=0;i<=2000;i+=100)line([[0,i],[3000,i]],i%500?"#1a3e44":"#254b51",2);
  line([[1500,0],[1500,2000]],"#447077",4,[22,22]);
  for(let side=0;side<2;side++){
    const x=side*2600;c.fillStyle=side?"#d9efea17":"#ff736a20";c.fillRect(x,700,400,600);
    c.strokeStyle=side?"#cddad9":"#f3817b";c.lineWidth=6;c.strokeRect(x,700,400,600);
    label(side===game.side?"己门":"对方门",x+200,637,52,side?"#cddad9":"#f5948f");
  }
  c.strokeStyle="#568086";c.lineWidth=8;c.strokeRect(4,4,2992,1992);
}
function vehicle(side,xy){
  const c=arena,[x,y]=xy,ours=side===game.side;
  c.fillStyle="#061c22";c.fillRect(x-149,y-137,298,298);
  c.fillStyle=fill[side];c.fillRect(x-150,y-150,300,300);
  c.lineWidth=6;c.strokeStyle=ink[side];c.strokeRect(x-127,y-127,254,254);
  if(ours){c.lineWidth=10;c.strokeStyle="#88ffca";c.strokeRect(x-154,y-154,308,308)}
  label(ours?"我方":"对手",x,y,66,ink[side]);
}
function draw(f){
  const us=game.side,them=1-us,c=arena;
  board();
  for(const j of [them,us]){
    const points=frames.slice(Math.max(0,idx-10),idx+1).map(row=>row.xy[j]);
    if(points.length>1)line(points,j===us?"#8affc982":"#e8fcff6e",13,j===us?[]:[23,22]);
  }
  if(!local)game.pieces.forEach(([side,value],i)=>{
    const [x,y]=f.xy[i+2];circle(x,y,33.5,fill[side],"#0b2931",4);
    label(value,x,y+1,value>9?36:43,ink[side]);
  });
  for(const [x,y] of f.visible)circle(x,y,local?33.5:46,local?"#3bcafc54":null,"#67d8ff",6);
  vehicle(them,f.xy[them]);vehicle(us,f.xy[us]);
  const [vx,vy]=f.cmd,speed=Math.hypot(vx,vy);
  if(speed>.005){
    const [x,y]=f.xy[us],a=vx/speed,b=vy/speed;
    const r=150/Math.max(Math.abs(a),Math.abs(b)),d=r+60+speed*420;
    const tip=[x+d*a,y+d*b];
    const command=[[x+r*a,y+r*b],tip];
    const head=[[tip[0]-a*45+b*32,tip[1]-b*45-a*32],tip,[tip[0]-a*45-b*32,tip[1]-b*45+a*32]];
    for(const stroke of [command,head]){line(stroke,"#0a3131",22);line(stroke,"#88ffca",12)}
  }
  const pred=f.forecast,actual=frames[idx+4]?.xy[them];
  const ready=finitePair(pred)&&pred[0]>=0&&pred[1]>=0;
  if(ready&&actual){
    line([pred,actual],"#fff4d1",6,[15,13]);
    put("diff",Math.round(Math.hypot(pred[0]-actual[0],pred[1]-actual[1]))+" mm");
  }else put("diff","—");
  if(ready){
    const [x,y]=pred,diamond=[[x-66,y],[x,y-66],[x+66,y],[x,y+66],[x-66,y]];
    line([f.xy[them],pred],"#ffc857",6,[17,13]);
    line(diamond,"#312618",17);line(diamond,"#ffc857",10);
  }
  if(actual){
    const [x,y]=actual;
    for(const path of [[[x-40,y],[x+40,y]],[[x,y-40],[x,y+40]]]){
      line(path,"#12303a",20);line(path,"white",10)
    }
  }
}
function show(i){
  idx=Math.max(0,Math.min(frames.length-1,Math.round(i)));
  const f=frames[idx],t=idx*dt;
  $("seek").value=idx;put("time",clock(t));put("left","余 "+Math.max(0,(frames.length-idx)*dt).toFixed(1)+" s");
  put("seen",f.visible.length);put("frame","帧 "+(idx+1)+" / "+frames.length);
  for(let j=0;j<2;j++){put("s"+j,f.score[j]);put("e"+j,fmt(f.estimate[j]))}
  put("current",plans[f.plan]);$("current").style.color=colors[f.plan];
  put("skill",f.plan===1?"原地守门":skills[f.skill]??"基础巡航");
  put("cmd","X "+fmt(f.cmd[0])+"  Y "+fmt(f.cmd[1]));
  bars.forEach((row,j)=>{
    const v=f.values[j],frac=available(v)?50*v/scale:0;
    row.className="option"+(j===f.plan?" active":"");
    row.lastChild.textContent=available(v)?fmt(v):"—";
    const bar=row.querySelector("b");
    bar.style.width=Math.abs(frac)+"%";bar.style.left=(50+Math.min(frac,0))+"%";
  });
  let active=segments.length-1;
  while(active>0&&segments[active].start>idx)active--;
  if(active!==seg){
    if(seg>=0)segments[seg].el.classList.remove("current");
    seg=active;const el=segments[seg].el,box=$("events");el.classList.add("current");
    const y=el.getBoundingClientRect().top-box.getBoundingClientRect().top;
    if(y<0||y+el.offsetHeight>box.clientHeight)box.scrollTop+=y-box.clientHeight/2+el.offsetHeight/2;
  }
  $("prev").disabled=idx===0;$("next").disabled=idx===frames.length-1;
  $("back").disabled=seg===0&&idx===0;$("ahead").disabled=seg===segments.length-1;
  draw(f);
}
function pause(){playing=false;put("play","▶ 播放")}
function jump(i){pause();show(i)}
function toggle(){
  if(playing){pause();return}
  if(idx===frames.length-1)show(0);
  playing=true;last=performance.now();elapsed=idx*dt;put("play","Ⅱ 暂停");
}
function animate(now){
  if(playing){
    elapsed+=Math.max(0,now-last)*parseFloat($("rate").value)/1000;last=now;
    const i=Math.floor(elapsed/dt+1e-8);
    if(i!==idx)show(i);
    if(i>=frames.length-1)pause();
  }
  requestAnimationFrame(animate);
}
function load(k){
  pause();game=games[k];frames=game.frames;scale=.0001;segments=[];seg=-1;
  $("seek").max=frames.length-1;
  put("final",game.final.join(" ∶ "));
  const gold=game.final[0]===game.final[1],win=game.winner===1,loss=game.winner===0;
  put("verdict",(gold?"加赛":"")+(win?"胜":loss?"负":"待定"));
  $("verdict").style.background=loss?"#f6dedd":win?"#d6ebe4":"#e7e7de";
  $("verdict").style.color=loss?"#9c3542":win?"#006254":"#605e48";
  for(const [id,j] of [["mine",game.side],["rival",1-game.side]]){
    const dot=document.createElement("i");dot.className="dot";dot.style.color=fill[j];
    $(id).replaceChildren(dot,(id==="mine"?"我方 · ":"对手 · ")+teams[j]);
  }
  $("events").replaceChildren();
  frames.forEach((f,i)=>{
    for(const v of f.values)if(available(v))scale=Math.max(scale,Math.abs(v));
    if(i===0||f.plan!==frames[i-1].plan)segments.push({start:i,plan:f.plan});
  });
  const r=$("ribbon"),c=r.getContext("2d");c.clearRect(0,0,r.width,r.height);
  segments.forEach((s,i)=>{
    const end=segments[i+1]?.start??frames.length;
    const x=Math.round(s.start*r.width/frames.length),x2=Math.round(end*r.width/frames.length);
    c.fillStyle=colors[s.plan];c.fillRect(x,0,Math.max(1,x2-x-1),r.height);
    const el=document.createElement("button");el.className="event";el.style.setProperty("--c",colors[s.plan]);
    el.innerHTML='<span class="num">'+clock(s.start*dt)+'</span><b><i class="swatch"></i>'+plans[s.plan]+'</b><span class="num">'+((end-s.start)*dt).toFixed(1)+' s</span>';
    el.onclick=()=>jump(s.start);$("events").append(el);s.el=el;
  });
  put("count",(segments.length-1)+" 次切换 · 点击跳转");
  $("ticks").replaceChildren();
  for(let i=0;i<=6;i++){
    const node=document.createElement("span");node.textContent=+(i*frames.length*dt/6).toFixed(1)+" s";$("ticks").append(node);
  }
  show(0);
}
games.forEach((g,i)=>{
  const opt=document.createElement("option");
  opt.value=i;opt.textContent=(i+1)+" · "+teams[g.side]+" 对 "+g.opponent+"  ｜ 棋阵 "+g.seed;$("game").append(opt);
});
$("game").onchange=()=>load(Number($("game").value));
$("seek").oninput=e=>jump(Number(e.target.value));
$("play").onclick=toggle;$("prev").onclick=()=>jump(idx-1);$("next").onclick=()=>jump(idx+1);
$("back").onclick=()=>jump(idx>segments[seg].start?segments[seg].start:segments[Math.max(0,seg-1)].start);
$("ahead").onclick=()=>jump(segments[Math.min(seg+1,segments.length-1)].start);
for(const id of ["truth","sensor"])$(id).onclick=()=>{
  local=id==="sensor";$("truth").setAttribute("aria-pressed",String(!local));
  $("sensor").setAttribute("aria-pressed",String(local));draw(frames[idx]);
};
document.addEventListener("keydown",e=>{
  if(e.altKey||e.ctrlKey||e.metaKey||e.target.tagName==="SELECT")return;
  if(e.key===" "&&e.target.tagName!=="BUTTON"){e.preventDefault();toggle()}
  if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();jump(idx+(e.key==="ArrowRight"?1:-1))}
});
load(0);requestAnimationFrame(animate);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("viewer", type=Path)
    a = parser.parse_args()
    print(build(a.trace, a.viewer))
