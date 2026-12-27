"""Interactive independent confirmation replay, static samples only. No model training."""
import gzip
import json
import base64
from pathlib import Path
import numpy as np
from strategy_v2.g8_confirm_report import audit,CONF,SEEDS
from strategy_v2.g8_data import N,OUT,FT,HISTORY,STEPS,T,RECORD,RIVALS_,checked,read,save,digest,commands
from strategy_v2.g8_live import predict,with_time,read_model
from strategy_v2.g8_inputs import decision


def encode(data):
    return base64.b64encode(gzip.compress(data,compresslevel=5,mtime=0)).decode("ascii")


def archive():
    meta=[]
    chunks=[]
    ix=np.arange(N)
    side=ix%2
    for tag in SEEDS:
        checked(1000*(FT+RECORD)*.15==3000,"Clock changed")
        audit(tag)
        with np.load(CONF/(tag+".npz"),allow_pickle=False) as z:
            frames=z["frames"][0]
            x,ok,fast=decision(frames,z["state"][0])
            geometry=predict(with_time(frames,20),read_model(OUT/"touch.npz"))
            response=predict(x,read_model(OUT/"rival.npz"))[:,64:].reshape(N,4,3)
            q=z["qpos"]
            cars=q[:,:,:,:4].reshape(3,N,T,2,2)
            pieces=q[:,:,:,4:].reshape(3,N,T,32,3)[:,:,:,:,:2]
            xy=np.rint(np.concatenate([cars,pieces],3)*1000.).astype("<i2")
            checked(xy.shape==(3,N,T,34,2),"Positions")
            chunks.append(xy.transpose(1,0,2,3,4).copy().tobytes())
            own=z["colors"]==side[:,None]+1
            touches=z["contact"].transpose(0,1,3,2,4)[:,ix,side]
            active=z["active"]
            at3=(touches[0,:,FT]&own).any(1)
            bits=(touches.astype(np.uint64)<<np.arange(32,dtype=np.uint64)).sum(-1)
            velocities=commands(z["cmd"][:,:,FT+4:FT+5,1],side)[:,:,0]
            skills=z["skills"][:,:,FT+4,1]
            board=z["board"]
            ask=z["ask"][0]
            gain=z["gain"][0]
            winner=z["winner"]
            times=z["gold_time"]
            colors=z["colors"]
            tracks=z["tracks"][0,:,2]
            for i in range(N):
                visible=(tracks[i,:,4]>=0)&(tracks[i,:,4]<.61)&(tracks[i,:,5]>=.6)
                vision=np.rint(tracks[i,visible,:2]).astype(int).tolist()
                branches=[dict(end=int(active[k,i].sum()),event=round(float(times[k,i]),3),
                      winner=int(winner[k,i]),touch=bits[k,i].tolist(),velocity=int(velocities[k,i]),
                      skill=int(skills[k,i])) for k in range(3)]
                meta.append(dict(seed=int(board[i]),side=int(side[i]),dr=tag.endswith("_dr"),opp=RIVALS_[int(i//96)],
                    ask=bool(ask[i]),gain=round(float(gain[i]),4),fast=int(fast[i]),yes=bool(at3[i]),
                    touch=round(float(geometry[i,0]),4),own=round(float(geometry[i,1]),4),
                    response=round(float(response[i,1,1]),4),vision=vision,branches=branches,
                    color="".join("r" if c==1 else "w" for c in colors[i])))
    checked(len(meta)==960 and sum(v["ask"] for v in meta)==231,"Expected confirmation cohort")
    return meta,b"".join(chunks)


PAGE="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>G8 金球 · 接触与选线复盘</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1300px;padding:22px;background:#f2f3ed;color:#163434;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}
h1{font-size:29px;margin:4px 0 12px;line-height:1.2}h2{font-size:17px;margin:0 0 10px}p{margin:8px 0}small{font-size:13px;color:#48605c}b{color:#006756}button,select{max-width:100%;border:1px solid #c9d4cf;cursor:pointer;font:inherit;padding:7px 13px;border-radius:8px;background:#f6f8f4;color:inherit}button.on{color:white;background:#104841;border-color:#104841}
header,.card{background:white;border:1px solid #dbe1dd;border-radius:14px;padding:20px}main{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr);gap:16px;margin-top:16px}
.row{display:flex;flex-wrap:wrap;align-items:center;gap:7px}#map{width:100%;background:#e2eee2;border-radius:11px;margin:14px 0 4px}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:8px 3px;border-bottom:1px solid #e5eae6;text-align:left}tr.hi{background:#e8f6ee}input[type=range]{accent-color:#006756;flex:1 1 120px;min-width:50px}
.metric{background:#f2f7f3;border-radius:11px;padding:11px 13px;flex:1 1 104px}strong{display:block;color:#005546;font-size:23px;font-variant-numeric:tabular-nums}
.accent{color:#9f431a}.line{height:1px;background:#d9e3dc;margin:16px 0}.note{padding:12px 2px 0}
@media(max-width:880px){main{display:block}.card{margin:10px 0}}@media(max-width:480px){body{padding:9px;font-size:14px}.card,header{padding:13px}h1{font-size:23px}button,select{padding:7px 9px}td,th{font-size:13px}.metric{padding:8px}}
</style>
<header><small>赛题一　/　金球 G8　/　294 毫米双车　/　独立接管复验</small>
<h1>接触后，值得重选路线吗？</h1><div class="row"><select id="filter" aria-label="局面类型">
<option value="all">全部局面</option><option value="contact">已接触己方棋</option><option value="asked">模型重选</option><option value="won">重选后翻胜</option><option value="lost">重选后失胜</option><option value="drift">原样重放改变终局</option></select>
<select id="cases" aria-label="棋阵与对手"></select><button id="next">下一局</button><b id="count"></b></div>
<p id="state">读取离线采样数据…</p></header>
<main><article class="card"><div id="arms" class="row"></div>
<svg id="map" viewBox="0 0 3000 2000" role="img" aria-label="仿真真实棋子与车辆坐标"></svg>
<div class="row"><button id="prev">− 0.15</button><input id="frame" aria-label="时刻" type="range" min="0" max="34" value="8"><button id="later">+ 0.15</button><b id="clock"></b></div>
<div class="row" style="margin-top:10px"><button id="start">决策时刻</button><button id="after">看 3.60 秒</button>
<label><input type="checkbox" id="camera">叠加 3.00 秒相机估计</label></div>
<p id="contact"></p><small>金色外圈为与我车接触的棋子，短线连接同一枚棋子 600 毫秒前后的位置。相机估计以蓝色十字表示，仅叠加在决策帧。场地横向 3 米，左红右白。车体标明我方和对方。</small></article>
<aside class="card"><h2>3.00 秒当时的判断</h2>
<div class="row"><div class="metric">接触任意棋<strong id="prob"></strong></div><div class="metric">接触己方棋<strong id="own"></strong></div></div>
<p id="truth"></p><p id="decision"></p><div class="line"></div>
<h2>3.60 秒对手的实际反应</h2><table id="response"></table><p id="opponent"></p>
<div class="line"></div><h2>三条分支的终局</h2><table id="finish"></table>
<p><small>对手方向指发出的速度命令，横轴按我方得分端在左归一化。技能指模拟器当时执行的路线。方向变化可能只是避障。</small></p></aside></main>
<p class="note"><small>本页展示 960 个独立留出局面的离散仿真真值。时间从 1.80 至 6.90 秒，每 150 毫秒取一点。接触来自采样前最后一个物理子步。传感器模型只使用本车相机、位姿和规划器信息。实际首球时刻及终局由完整仿真给出。原样重放仍可能受求解器漂移影响。</small></p>
<script>
const $=id=>document.getElementById(id),pct=x=>(100*x).toFixed(1)+'%', signed=x=>(x>0?'+':'')+(100*x).toFixed(1);
const colors=['#c44032','#fefdf5'],arms=['原 PPO','模型分支','原样重放'], dirs=['停止','向己端','向对端','负 Y','正 Y'],skills=['横推回收','沿墙','L 形组合','清理','埋棋','压哨','拦截','守门','侦察','打散','金球冲刺','反制'];
const meta64="__META__",xy64="__XY__";
let cases,xy,index=0,branch=1;
async function unpack(x){const bytes=Uint8Array.from(atob(x),c=>c.charCodeAt(0));const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));return await new Response(stream).arrayBuffer()}
function pos(a,t,k){const o=((index*3+a)*35+t)*68+2*k;return [xy[o],xy[o+1]]}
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
 if(t==8&&$('camera').checked)for(const [x,y] of c.vision)svg+='<path d="M'+(x-28)+' '+y+'h56M'+x+' '+(y-28)+'v56" stroke="#055dc1" stroke-width="10"/>';
 $('map').innerHTML=svg;
 $('contact').innerHTML='<b>我车触碰 '+touches+' 枚，其中己方 '+own+' 枚。</b> '+details.join(' · ')+(r.end<35&&t==r.end-1?' 已到首球前最后采样点。':'');
}
function draw(){
 const c=cases[index];$('state').textContent=(c.dr?'随机物理':'标准物理')+'　我方执'+(c.side?'白':'红')+'　对手 '+c.opp+'　'+(c.ask?'模型请求重选':'模型继续原 PPO');
 $('arms').innerHTML=arms.map((s,i)=>'<button class="'+(i==branch?'on':'')+'">'+s+'</button>').join('');
 Array.from($('arms').children).forEach((b,i)=>b.onclick=()=>{branch=i;draw()});
 $('prob').textContent=pct(c.touch);$('own').textContent=pct(c.own);$('truth').textContent='仿真核对　'+(c.yes?'碰到己方棋子':c.branches[0].touch[8]?'仅碰到对方棋子':'当帧未接触棋子');
 $('decision').textContent='重选收益估计 '+signed(c.gain)+' 个百分点，阈值 +8。'+(c.ask?'选择'+skills[c.fast]+'。':'沿用原决策。')+' 该估计未经概率校准。';
 let table=(title,line)=>'<tr>'+title.map(a=>'<th>'+a+'</th>').join('')+'</tr>'+c.branches.map((b,i)=>'<tr class="'+(i==branch?'hi':'')+'"><td>'+arms[i]+'</td>'+line(b)+'</tr>').join('');
 $('response').innerHTML=table(['分支','方向','执行技能'],b=>'<td>'+(b.end>12?dirs[b.velocity]:'已结束')+'</td><td>'+(b.end>12?(skills[b.skill]||'巡航'):'—')+'</td>');
 $('opponent').textContent='若重选，预测对手改方向的概率为 '+pct(c.response)+'。'+(c.ask?'两条分支均已执行。':'本局模型未重选，不评判这项假设。');
 $('finish').innerHTML=table(['分支','胜负','首球时刻'],b=>'<td>'+(b.winner<0?'未决':b.winner==c.side?'胜':'负')+'</td><td>'+(b.event?b.event.toFixed(3)+' 秒':'—')+'</td>');
 paint()
}
function select(){index=+$('cases').value;$('frame').value=8;draw()}
function filter(){let mode=$('filter').value;let list=[];cases.forEach((c,i)=>{let a=c.branches[0].winner,b=c.branches[1].winner,v=c.side;
 if(mode=='all'||mode=='contact'&&c.yes||mode=='asked'&&c.ask||mode=='won'&&c.ask&&a!=v&&b==v||mode=='lost'&&c.ask&&a==v&&b!=v||mode=='drift'&&c.branches[2].winner!=a)list.push('<option value="'+i+'">'+c.seed+' · '+c.opp+' · '+(c.side?'白':'红')+'</option>')});
 $('cases').innerHTML=list.join('');$('count').textContent=list.length+' 局';select()}
async function boot(){cases=JSON.parse(new TextDecoder().decode(await unpack(meta64)));xy=new Int16Array(await unpack(xy64));
 if(xy.length!=cases.length*3*35*68)throw Error('帧数不符');
 $('filter').onchange=filter;$('cases').onchange=select;$('next').onclick=()=>{$('cases').selectedIndex=($('cases').selectedIndex+1)%$('cases').options.length;select()};
 $('frame').oninput=paint;$('camera').onchange=paint;
 $('prev').onclick=()=>{$('frame').stepDown();paint()};$('later').onclick=()=>{$('frame').stepUp();paint()};
 $('start').onclick=()=>{$('frame').value=8;paint()};$('after').onclick=()=>{$('frame').value=12;paint()};filter()}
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
