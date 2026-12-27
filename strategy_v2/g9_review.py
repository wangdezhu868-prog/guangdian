"""Interactive independent confirmation replay, static samples only. No model training."""
import gzip
import json
import base64
from pathlib import Path
import numpy as np
from strategy_v2.g9_data import N,OUT,FT,T,RECORD,RIVALS_,checked,read,digest,commands,audit,plate_bits,SEEDS


def encode(data):
    return base64.b64encode(gzip.compress(data,compresslevel=5,mtime=0)).decode("ascii")


def archive():
    meta=[]
    chunks=[]
    ix=np.arange(N)
    side=ix%2
    with np.load(OUT/"predictions.npz") as p:
        rec=dict(p)
    checked(digest(OUT/"predictions.npz")==read(OUT/"report.json")["predictions"],"Prediction hash")
    cut=read(OUT/"warning.json")["fused"]["same_but_slow"]["cut"]
    for tag in SEEDS:
        if not tag.startswith("test"):
            continue
        z,ok=audit(tag)
        checked(ok.all(),"Expected full holdout")
        q=z["qpos"]
        cars=q[:,:,:,:4].reshape(5,N,T,2,2)
        pieces=q[:,:,:,4:].reshape(5,N,T,32,3)[:,:,:,:,:2]
        xy=np.rint(np.concatenate([cars,pieces],3)*1000.).astype("<i2")
        checked(xy.shape==(5,N,T,34,2),"Positions")
        chunks.append(xy.transpose(1,0,2,3,4).copy().tobytes())
        own=z["colors"]==side[:,None]+1
        touches=z["contact"].transpose(0,1,3,2,4)[:,ix,side]
        loads=z["pressure"].transpose(0,1,3,2,4,5)[:,ix,side]
        delayed=plate_bits(loads.sum(-1).reshape(5*N,T,4)).reshape(5,N,T,4)
        values=delayed.astype(int)@np.array([1,2,4,8])
        kinds=(loads.sum(3)>0).astype(int)@np.array([1,2,4])
        active=z["active"]
        at3=(touches[0,:,FT]&own).any(1)
        bits=(touches.astype(np.uint64)<<np.arange(32,dtype=np.uint64)).sum(-1)
        velocities=commands(z["cmd"][:,:,:,1],side)
        skills=z["skills"][:,:,:,1]
        board=z["board"]
        winner=z["winner"]
        times=z["gold_time"]
        colors=z["colors"]
        tracks=z["tracks"][0,:,FT]
        held=touches[0,:,16]&touches[0,:,12]&own
        dx=(pieces[0,:,16,:,0]-pieces[0,:,12,:,0])*(2*side[:,None]-1)*1000.
        for i in range(N):
            j=len(meta)
            checked(rec["board"][j]==board[i] and rec["side"][j]==side[i] and
                    (rec["bits"][j]==delayed[0,i]).all(),"Prediction order")
            visible=(tracks[i,:,4]>=0)&(tracks[i,:,4]<.61)&(tracks[i,:,5]>=.6)
            vision=np.rint(tracks[i,visible,:2]).astype(int).tolist()
            branches=[dict(end=int(active[k,i].sum()),event=round(float(times[k,i]),3),winner=int(winner[k,i]),
                  touch=bits[k,i].tolist(),pad=values[k,i].tolist(),source=kinds[k,i].tolist(),
                  velocity=velocities[k,i].tolist(),skill=skills[k,i].tolist()) for k in range(5)]
            q=rec["pred_20"][j]
            w=rec["pred_28"][j]
            slow=held[i].any() and not (held[i]&(dx[i]>=60.)).any()
            meta.append(dict(seed=int(board[i]),side=int(side[i]),dr=tag.endswith("_dr"),opp=RIVALS_[int(i//96)],
                ask=int(rec["action"][j]),g8=int(rec["g8"][j]),visionOnly=int(rec["vision"][j]),gain=rec["q"][j].round(4).tolist(),
                allowed=rec["mask"][j].tolist(),yes=bool(at3[i]),touch=round(float(q[0]),4),own=round(float(q[1]),4),
                slowP=round(float(w[4]),4),slow=bool(slow),alarm=bool(w[4]>=cut),progress=bool((held[i]&(dx[i]>=60.)).any()),
                response=np.r_[rec["response_0"][j,:,1],rec["response_1"][j,:,1]].round(4).tolist(),
                vision=vision,branches=branches,color="".join("r" if c==1 else "w" for c in colors[i])))
    checked(len(meta)==960,"Expected independent layouts")
    return meta,b"".join(chunks)


PAGE="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>G9 金球 · 触板与推进复盘</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1300px;padding:22px;background:#f2f3ed;color:#163434;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}
h1{font-size:29px;margin:4px 0 12px;line-height:1.2}h2{font-size:17px;margin:0 0 10px}p{margin:8px 0}small{font-size:13px;color:#48605c}b{color:#006756}button,select{max-width:100%;border:1px solid #c9d4cf;cursor:pointer;font:inherit;padding:7px 13px;border-radius:8px;background:#f6f8f4;color:inherit}button.on{color:white;background:#104841;border-color:#104841}
header,.card{background:white;border:1px solid #dbe1dd;border-radius:14px;padding:20px}main{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:16px;margin-top:16px}
.row{display:flex;flex-wrap:wrap;align-items:center;gap:7px}#map{width:100%;background:#e2eee2;border-radius:11px;margin:14px 0 4px}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:8px 3px;border-bottom:1px solid #e5eae6;text-align:left}tr.hi{background:#e8f6ee}input[type=range]{accent-color:#006756;flex:1 1 120px;min-width:50px}
.metric{background:#f2f7f3;border-radius:11px;padding:11px 13px;flex:1 1 104px}strong{display:block;color:#005546;font-size:23px;font-variant-numeric:tabular-nums}
.accent{color:#9f431a}.line{height:1px;background:#d9e3dc;margin:16px 0}.note{padding:12px 2px 0}
@media(max-width:880px){main{display:block}.card{margin:10px 0}}@media(max-width:480px){body{padding:9px;font-size:14px}.card,header{padding:13px}h1{font-size:23px}button,select{padding:7px 9px}td,th{font-size:13px}.metric{padding:8px}}
.pad{padding:7px;background:#e7ede8;color:#315349;border-radius:6px;font-variant-numeric:tabular-nums}.pressed{background:#a84413;color:white}.cold{color:#616c6a}#src{display:block;margin:5px 0}.signal{padding-top:10px}
</style>
<header><small>赛题一　/　金球 G9　/　294 毫米双车　/　960 个配对起点</small>
<h1>触板亮了，棋子真的在向前走吗？</h1>
<div class="row"><div class="metric">原 PPO 胜<strong>470 / 960</strong></div><div class="metric">融合策略胜<strong>472 / 960</strong></div><div class="metric">4.20 秒慢推检出<strong>43 / 48</strong></div><div class="metric">慢推误报<strong class="accent">61 / 104</strong></div></div>
<p>同一帧切换分支，核对动作、首球和对手反应。预警均来自原 PPO 轨迹。四面读数延迟 150 毫秒，当前接触另以金色圈标出。</p>
<div class="row"><select id="filter" aria-label="局面类型">
<option value="all">全部局面</option><option value="contact">3 秒碰到己棋</option><option value="slow">4.2 秒贴棋但慢</option><option value="alarm">预警命中</option><option value="false">预警误报</option><option value="miss">漏报慢推</option><option value="progress">已推进 ≥ 60 毫米</option><option value="asked">融合模型接管建议</option><option value="won">按建议翻胜</option><option value="lost">按建议失胜</option><option value="drift">原样重放改变终局</option><option value="different">两种模型意见不同</option></select>
<select id="cases" aria-label="棋阵与对手"></select><button id="next">下一局</button><b id="count"></b></div>
<p id="state">读取离线采样数据…</p></header>
<main><article class="card"><div id="arms" class="row"></div>
<svg id="map" viewBox="0 0 3000 2000" role="img" aria-label="仿真真实棋子与车辆坐标"></svg>
<div class="row"><button id="prev">− 0.15</button><input id="frame" aria-label="时刻" type="range" min="0" max="34" value="8"><button id="later">+ 0.15</button><b id="clock"></b></div>
<div class="row" style="margin-top:10px"><button id="start">看 3.00 秒</button><button id="after">看 3.60 秒</button><button id="warn">看 4.20 秒</button>
<label><input type="checkbox" id="camera">叠加 3.00 秒相机估计</label></div>
<div class="signal row" id="pad"></div><small id="src"></small>
<p id="contact"></p><small>金色圈为当帧仿真碰触的棋子，短线连接该棋 600 毫秒前的位置。点位按毫米取整。红方归左，白方归右，正 Y 朝上。蓝色十字只在 3.00 秒叠加当时的相机估计。面序按车头朝场地正 X 展示。</small></article>
<aside class="card"><h2>3.00 秒融合判断</h2>
<div class="row"><div class="metric">碰到任意棋<strong id="prob"></strong></div><div class="metric">碰到己方棋<strong id="own"></strong></div></div>
<p id="truth"></p><p id="decision"></p>
<table id="gains"></table><small>收益指相对两次原 PPO 胜率均值的模型估计。阈值 +12 个百分点。3.00 秒先决策，未接管才在 3.60 秒再判断。对手转向指 600 毫秒后与原 PPO 分支相比的速度命令主方向变化。</small>
<div class="line"></div><h2>4.20 秒原 PPO 推进预警</h2><p id="warning"></p>
<div class="line"></div><h2>当前采样点的对手指令</h2><table id="response"></table>
<div class="line"></div><h2>五条分支的终局</h2><table id="finish"></table>
<small>触板来源只供复盘，模型无法获得棋子身份、颜色真值或对手路线。对手方向按我方得分端在左归一化。变化可能来自避障。</small></aside></main>
<p class="note"><small>RTX 4060 仿真留出集，96 种棋阵 × 5 种对手 × 两色。1.80 至 6.90 秒每 150 毫秒记录一次。各面合力在上一采样点的最后物理子步计算，达到 0.06 N 置位，降至 0.03 N 释放。手动切换分支用于复盘，未用传感器实测校准。首球由完整仿真给出。原样重放受求解器漂移影响。</small></p>
<script>
const $=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%', signed=x=>(x>0?'+':'')+(100*x).toFixed(1);
const colors=['#c44032','#fefdf5'],arms=['原 PPO','原样重放','3 秒换线','3.6 秒换线','强推 0.6 秒'], dirs=['停止','向己端','向对端','负 Y','正 Y'],skills=['横推回收','沿墙','L 形组合','清理','埋棋','压哨','拦截','守门','侦察','打散','金球冲刺','反制'];
const meta64="__META__",xy64="__XY__";
let cases,xy,index=0,branch=0;
async function unpack(x){const bytes=Uint8Array.from(atob(x),c=>c.charCodeAt(0));const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));return await new Response(stream).arrayBuffer()}
function pos(a,t,k){const o=((index*5+a)*35+t)*68+2*k;return [xy[o],2000-xy[o+1]]}
function disk(x,y,r,fill,edge,width){return '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+fill+'" stroke="'+edge+'" stroke-width="'+width+'"/>'}
function label(x,y,s,color){return '<text x="'+x+'" y="'+y+'" font-size="83" font-weight="700" text-anchor="middle" fill="'+color+'">'+s+'</text>'}
function paint(){
 const c=cases[index],r=c.branches[branch],i=Number($('frame').value),t=Math.min(i,r.end-1),sec=1.8+.15*t;
 $('clock').textContent=sec.toFixed(2)+' 秒';$('frame').value=String(t);$('frame').max=r.end-1;
 $('camera').disabled=t!=8;
 let svg='<path d="M1500 0V2000" stroke="#a8c5b5" stroke-width="7"/><rect x="0" y="700" width="400" height="600" fill="#f1c2b1"/><rect x="2600" y="700" width="400" height="600" fill="#fcfaf4"/>';
 let touches=0,own=0,carry=0,details=[];
 for(let j=0;j<32;j++){
   const [x,y]=pos(branch,t,j+2),team=c.color[j]=='r'?0:1,hit=(r.touch[t]>>>j)&1;
   if(hit){
      touches++;own+=Number(team==c.side);svg+=disk(x,y,56,'none','#d98a00',14);
      let desc='#'+(j+1)+(team==c.side?' 己方':' 对方');
      if(t>=4){const [u,v]=pos(branch,t-4,j+2);svg+='<line x1="'+u+'" y1="'+v+'" x2="'+x+'" y2="'+y+'" stroke="#92622c" stroke-width="10" stroke-dasharray="15 11"/>';
        const dx=(c.side?1:-1)*(x-u);if((r.touch[t-4]>>>j)&1){desc+='，两端接触，向己端 '+dx+' 毫米';carry+=Number(dx>=60&&team==c.side)}}
      details.push(desc);
   }
   svg+=disk(x,y,33.5,colors[team],'#5a5044',5);
 }
 for(let k=0;k<2;k++){const [x,y]=pos(branch,t,k),me=k==c.side;
 svg+='<rect x="'+(x-147)+'" y="'+(y-147)+'" width="294" height="294" fill="'+colors[k]+'" fill-opacity=".84" stroke="'+(me?'#005d54':'#544c42')+'" stroke-width="'+(me?18:9)+'"/>'+label(x,y+26,me?'我方':'对方',k?'#173637':'white')}
 if(t==8&&$('camera').checked)for(const [x,y] of c.vision)svg+='<path d="M'+(x-28)+' '+(2000-y)+'h56M'+x+' '+(y-28)+'v56" stroke="#055dc1" stroke-width="10"/>';

 $('map').innerHTML=svg;
 let src=t==0?0:r.source[t-1];
 $('pad').innerHTML=['前 +X','左 +Y','后 −X','右 −Y'].map((s,j)=>'<span class="pad '+((r.pad[t]>>j)&1?'pressed':'')+'">'+s+' '+(t===0?'？':(r.pad[t]>>j)&1?'压':'空')+'</span>').join('');
 $('src').textContent=t===0?'还没有前一采样点。':'读数取自 '+(sec-.15).toFixed(2)+' 秒。该帧受力来源　'+(['棋子','对手车','墙面'].filter((s,j)=>src>>j&1).join('、')||'未测到正压力')+'。';
 $('contact').innerHTML='<b>当前碰触 '+touches+' 枚，其中己方 '+own+' 枚。</b> '+details.join(' · ')+(r.end<35&&t==r.end-1?' 已到首球前最后采样点。':'');
 $('response').innerHTML=table(c,['分支','方向','执行技能'],b=>'<td>'+(b.end>t?dirs[b.velocity[t]]:'已结束')+'</td><td>'+(b.end>t?(skills[b.skill[t]]||'巡航'):'—')+'</td>');
}
function table(c,title,line){return '<tr>'+title.map(a=>'<th>'+a+'</th>').join('')+'</tr>'+c.branches.map((b,i)=>'<tr class="'+(i==branch?'hi':'')+'"><td>'+arms[i]+'</td>'+line(b)+'</tr>').join('')}
function draw(){
 const c=cases[index];$('state').textContent=(c.dr?'随机物理':'标准物理')+'　我方执'+(c.side?'白':'红')+'　对手 '+c.opp+'　融合建议　'+arms[c.ask];
 $('arms').innerHTML=arms.map((s,i)=>'<button class="'+(i==branch?'on':'')+'">'+s+'</button>').join('');
 Array.from($('arms').children).forEach((b,i)=>b.onclick=()=>{branch=i;draw()});
 $('prob').textContent=pct(c.touch);$('own').textContent=pct(c.own);$('truth').textContent='仿真核对　'+(c.yes?'碰到己方棋子':c.branches[0].touch[8]?'仅碰到对方棋子':'当帧未接触棋子');
 $('decision').innerHTML='融合建议 <b>'+arms[c.ask]+'</b>，去除触板 '+arms[c.visionOnly]+'，上一轮 G8 '+arms[c.g8]+'。';
 $('warning').innerHTML='慢推估计 '+pct(c.slowP)+'，'+(c.alarm?'达到 11% 预警线。':'未达到 11% 预警线。')+'<br>仿真核对　<b>'+(c.progress?'同一己棋向己端推进 ≥ 60 毫米':c.slow?'同一己棋贴板，向己端推进不足 60 毫米':'未在 3.60 和 4.20 秒两次碰到同一己棋')+'</b>。';
 $('gains').innerHTML='<tr><th>动作</th><th>收益估计</th><th>对手转向</th></tr>'+c.gain.map((gain,i)=>'<tr class="'+(c.ask==i+2?'hi':'')+'"><td>'+arms[i+2]+'</td>'+(c.allowed[i]?'<td>'+signed(gain)+'%</td><td>'+pct(c.response[i])+'</td>':'<td colspan="2">不满足条件</td>')+'</tr>').join('');
 $('finish').innerHTML=table(c,['分支','胜负','首球时刻'],b=>'<td>'+(b.winner<0?'未决':b.winner==c.side?'胜':'负')+'</td><td>'+(b.event?b.event.toFixed(3)+' 秒':'—')+'</td>');
 paint()
}
function select(){index=+$('cases').value;branch=0;$('frame').value=['slow','alarm','false','miss','progress'].includes($('filter').value)?16:8;draw()}
function filter(){let mode=$('filter').value;let list=[];cases.forEach((c,i)=>{let a=c.branches[0].winner,b=c.branches[c.ask].winner,v=c.side;
 if(mode=='all'||mode=='contact'&&c.yes||mode=='slow'&&c.slow||mode=='alarm'&&c.slow&&c.alarm||mode=='miss'&&c.slow&&!c.alarm||mode=='false'&&!c.slow&&c.alarm||mode=='progress'&&c.progress||mode=='different'&&c.ask!=c.visionOnly||mode=='asked'&&c.ask||mode=='won'&&c.ask&&a!=v&&b==v||mode=='lost'&&c.ask&&a==v&&b!=v||mode=='drift'&&c.branches[1].winner!=a)list.push('<option value="'+i+'">'+c.seed+' · '+c.opp+' · '+(c.side?'白':'红')+'</option>')});
 $('cases').innerHTML=list.join('');$('count').textContent=list.length+' 局';select()}
async function boot(){cases=JSON.parse(new TextDecoder().decode(await unpack(meta64)));xy=new Int16Array(await unpack(xy64));
 if(xy.length!=cases.length*5*35*68)throw Error('帧数不符');
 $('filter').onchange=filter;$('cases').onchange=select;$('next').onclick=()=>{$('cases').selectedIndex=($('cases').selectedIndex+1)%$('cases').options.length;select()};
 $('frame').oninput=paint;$('camera').onchange=paint;
 $('prev').onclick=()=>{$('frame').stepDown();paint()};$('later').onclick=()=>{$('frame').stepUp();paint()};
 $('start').onclick=()=>{$('frame').value=8;paint()};$('warn').onclick=()=>{$('frame').value=16;paint()};$('after').onclick=()=>{$('frame').value=12;paint()};filter()}
boot().catch(e=>{$('state').textContent='无法解压数据，请使用支持 gzip 解压的现代浏览器。'+e;throw e})
</script></html>"""


def generate():
    meta,data=archive()
    path=OUT/"review.html"
    page=PAGE.replace("__META__",encode(json.dumps(meta,allow_nan=False,separators=(",",":")).encode())).replace("__XY__",encode(data))
    if path.exists():
        checked(path.read_text(encoding="utf8")==page,"Changed review")
    else:
        path.write_text(page,encoding="utf8")
    print(path,path.stat().st_size)
    return path


if __name__=="__main__":
    generate()
