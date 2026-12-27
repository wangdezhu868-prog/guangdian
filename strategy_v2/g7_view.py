"""Offline review of actual paired test observations and forecasts. No training."""
import json
from pathlib import Path
import numpy as np
from strategy_v2.g7_data import OUT,audit,load,checked,read,digest,FT,save
from strategy_v2.g7_design import RIVALS_,N
from strategy_v2.g7_live import split_response,predict,load_params
from strategy_v2.g7_intent import forecast,Intent


def gather():
    report=read(OUT/"report.json")
    checked(report["predictions"]==digest(OUT/"predictions.npz"),"Predictions changed")
    with np.load(OUT/"predictions.npz",allow_pickle=False) as z:
        a=z["action"]
    d=load("test")
    k=d["keep"]&d["eligible"]
    direction,change=split_response(predict(d["x"][k],load_params("response")))
    now,skill,delta=forecast(d["frames"][k],Intent().params)
    cases=[]
    for domain,tag in enumerate(("test_main","test_dr")):
        raw,_,_=audit(tag)
        for j in range(N):
            i=domain*N+j
            if not k[i]:
                continue
            sid=len(cases)
            side=int(d["side"][i])
            info=dict(board=int(d["board"][i]),dr=domain,team=side,opp=RIVALS_[int(d["opponent"][i])],
                  choice=int(a[i]),now=int(now[sid].argmax()),actual=int(raw["skills"][0,j,FT,1]),branches=[])
            cases.append(info)
            for u in range(4):
                local=raw["local"][u,j]
                live=raw["active"][u,j]
                ox=local[:,0]
                oy=local[:,20]+1000.
                rx=np.where(local[:,11]>.5,ox-local[:,12],-1.)
                ry=np.where(local[:,11]>.5,oy+local[:,21],-1.)
                trace=np.stack((ox,oy,rx,ry,raw["skills"][u,j,:,1]),-1).round().astype(int)
                outcome=1 if d["win"][i,u] else 0 if d["pending"][i,u] else -1
                probs=lambda z:np.round(z,3).astype(float).round(3).tolist()
                info["branches"].append(dict(result=outcome,event=round(float(d["timing"][i,u]),3),
                     trace=trace[live].tolist(),forecast=direction[sid,u].argmax(1).tolist(),
                     command=d["cmd"][i,u].tolist(),skill=skill[sid,u].argmax(1).tolist(),
                     influence=probs(change[sid,u-1]) if u else None,sw=probs(delta[sid,u-1]) if u else None))
    cases.sort(key=lambda x:(not x["choice"],x["board"],x["opp"],x["team"]))
    checked(len(cases)==report["policy"]["counts"]["eligible"],"Coverage")
    return cases


PAGE="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>金球 G7 · 同一局面四种走法</title>
<style>
*{box-sizing:border-box}html{background:#f3f2e9;color:#183537;font:15px/1.65 system-ui,"Microsoft Yahei",sans-serif}
body{max-width:1130px;margin:auto;padding:24px}main{display:grid;grid-template-columns:minmax(350px,1.15fr) minmax(320px,1fr);gap:16px}
section,header{background:white;border:1px solid #d7ded7;padding:20px;border-radius:16px;margin-top:14px}
h1{font-size:29px;margin:0}h2{font-size:18px;margin:0 0 8px}p{margin:6px 0}small{color:#526766}
button,select{background:#f8f8f5;color:inherit;font:inherit;padding:7px 10px;border-radius:7px;border:1px solid #ced4ce;max-width:100%;margin:3px;cursor:pointer}
button.on{background:#164641;color:white}b{color:#007159}em{font-style:normal;color:#a54920}
svg{width:100%;background:#f8f9f4;border-radius:9px}table{border-spacing:0;width:100%;font-size:14px}td,th{text-align:left;padding:7px;border-bottom:1px solid #eceee9}
@media(max-width:800px){body{padding:10px}main{display:block}section,header{padding:14px}h1{font-size:24px}}
</style>
<header><small>赛题一　/　294 毫米双车　/　独立留出棋阵</small><h1>金球 5.10 秒 · 同一局面四种走法</h1>
<p id="coverage"></p><select id="filter"><option value="all">全部可选局面</option><option value="yes">模型建议改动作</option><option value="no">模型建议不变</option></select><select id="case"></select><button id="next">下一局</button>
<p id="meta"></p><div id="arms"></div></header>
<main><section><h2>车载观测点</h2><svg id="map" viewBox="0 0 3000 2000"></svg>
<div id="times"></div><p id="status"></p><small>横轴已镜像统一，己方得分端在左。<b>青色为本车</b>，<em>橙色为对手估计</em>。每 150 毫秒取一点，只显示该时刻以前的有效观测。方框示意 294 毫米车身。未观测时不补画当前位置，不推测棋子的运动。</small></section>
<section><h2>5.10 秒时的预测与后续执行</h2><p id="current"></p><table id="review"></table><p id="effect"></p><small>速度方向按场地坐标取指令主轴，左右为归一化长轴。预测对手执行哪一项技能，实际值由仿真记录。速度改变也可能来自避障。概率在 5.10 秒一次性生成，不读取后续观测。</small></section></main>
<section><h2>四条分支的终局</h2><table id="summary"></table>
<small>原样重放用于检查仿真漂移。比赛结果来自同一快照下各自的完整分支。界面仅复盘，不控制车辆。</small></section>
<script>
const data=__CASES__,names=['原 PPO','原样重放','侧移后恢复','换侧再推'],dir=['停止','左','右','上','下','己方先得分','对方先得分','未决'],skills=['横推回收','沿墙回收','L 形推送','远端清理','埋高分棋','压哨准备','拦截','守门','侦察','打散','金球冲刺','金球阻截','中场移动','已结束'];
const $=id=>document.getElementById(id), skill=i=>skills[i<0?12:i], outcome=x=>['对方胜','未决','我方胜'][x+1], pct=x=>(100*x).toFixed(1)+'%';
let branch=0,step=1;
function buttons(id,list,index,fn){$(id).innerHTML=list.map((v,i)=>'<button class="'+(i==index?'on':'')+'">'+v+'</button>').join('');Array.from($(id).children).forEach((b,i)=>b.onclick=()=>{fn(i);draw()})}
function options(){const mode=$('filter').value;$('case').innerHTML=data.map((d,i)=>mode=='all'||(mode=='yes')==Boolean(d.choice)?'<option value="'+i+'">'+d.board+' · '+d.opp+' · '+(d.team?'白':'红')+'</option>':'').join('');if(!$('case').options.length){$('filter').value='all';return options()}branch=0;draw()}
function draw(){const c=data[+$('case').value],r=c.branches[branch],t=10+2*step,tm=5.40+.30*step;
$('meta').innerHTML=(c.dr?'随机物理':'标准物理')+'　模型建议 <b>'+names[c.choice]+'</b>　当前查看 '+names[branch];
buttons('arms',names,branch,i=>branch=i);buttons('times',[5.40,5.70,6.00,6.30].map(v=>v.toFixed(2)+' 秒'),step,i=>step=i);
let svg='<path d="M1500 0V2000" stroke="#cfd8cd" stroke-width="9"/><g fill="#e2ece3"><rect x="0" y="700" width="400" height="600"/><rect x="2600" y="700" width="400" height="600"/></g>';
for(let j=0;j<=t&&j<r.trace.length;j++){for(let k of [0,2]){const x=r.trace[j][k],y=r.trace[j][k+1],color=k?'#cb6638':'#077869';if(x<0)continue;
if(j==t)svg+='<rect x="'+(x-147)+'" y="'+(y-147)+'" width="294" height="294" fill="'+color+'" fill-opacity=".16" stroke="'+color+'" stroke-width="12"/>';
svg+='<circle cx="'+x+'" cy="'+y+'" r="'+(j==8?41:24)+'" opacity="'+(.28+.7*j/t)+'" fill="'+color+'"/>';}}
$('map').innerHTML=svg;$('status').textContent=tm.toFixed(2)+' 秒　'+(r.trace.length<=t?'比赛已结束，保留此前观测点':r.trace[t][2]<0?'当前未观测到对手':'当前可观测对手')+'　大点为分支起点';
$('current').textContent='分支开始时预测 '+skill(c.now)+'，实际执行 '+skill(c.actual);
$('review').innerHTML='<tr><th>时刻</th><th>速度预测 / 实际</th><th>技能预测 / 实际</th></tr>'+r.command.map((a,i)=>'<tr style="background:'+(step==i?'#eef5ec':'white')+'"><td>'+(5.4+.3*i).toFixed(2)+'</td><td>'+dir[r.forecast[i]]+' / '+dir[a]+'</td><td>'+skill(r.skill[i])+' / '+(a<5?skill(r.trace[10+2*i][4]):'已结束')+'</td></tr>').join('');
const base=c.branches[0],active=r.command[step]<5&&base.command[step]<5;
$('effect').textContent=!branch?'选择其他分支可对照原策略。':'相对原 PPO，方向改变概率 '+pct(r.influence[step][1])+'，技能改变概率 '+pct(r.sw[step][1])+'。'+(active?'实际方向'+(r.command[step]==base.command[step]?'相同':'改变')+'，技能'+(r.trace[t][4]==base.trace[t][4]?'相同':'改变')+'。':'至少一支已结束，无法比较。')+'概率包含至少一支提前结束的可能。';
$('summary').innerHTML='<tr><th>动作</th><th>结果</th><th>首球时刻</th></tr>'+c.branches.map((b,i)=>'<tr><td>'+names[i]+'</td><td>'+outcome(b.result)+'</td><td>'+(b.event?b.event.toFixed(3)+' 秒':'未记录首球')+'</td></tr>').join('')}
$('coverage').textContent='共 '+data.length+' 个满足决策条件的局面，其中 '+data.filter(x=>x.choice).length+' 个建议改变动作。';
$('filter').onchange=options;$('case').onchange=draw;$('next').onclick=()=>{$('case').selectedIndex=($('case').selectedIndex+1)%$('case').options.length;draw()};options()
</script></html>"""


if __name__=="__main__":
    rows=gather()
    path=OUT/"review.html"
    rendered=PAGE.replace("__CASES__",json.dumps(rows,separators=(",",":"),allow_nan=False))
    if path.exists():
        checked(path.read_text(encoding="utf8")==rendered,"Review changed")
    else:
        path.write_text(rendered,encoding="utf8")
    print(path,len(rows),path.stat().st_size)
