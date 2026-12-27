"""Offline G10 replay. Counterfactual outcomes always shown separately from estimated signals."""
from pathlib import Path
import base64
import gzip
import json
import numpy as np
from strategy_v2.g10_report import OUT,G9,ROOT,ID,read,load,checked,digest,save,batched,model,plate_bits
from strategy_v2.g10_data import SEEDS,RECORD,SLOTS,N
from strategy_v2.g10_inputs import BENCH


def replay():
    d=load("test")
    fields=[]
    with np.load(OUT/"observations.npz") as p:
        predictions=p["window_fused"]
        vision=p["window_vision"]
    from strategy_v2.g10_lane import lane
    bits=plate_bits(d["force"])
    cut=read(OUT/"window.json")["limits"]["fused"]["same_but_slow"]
    checked(cut==.3,"Threshold")
    offset=0
    for tag in SEEDS:
        if not tag.startswith("test"):
            continue
        here=slice(offset,offset+N)
        with np.load(G9/(tag+".npz")) as z:
            pos=z["qpos"][0]
            active=z["active"][0]
            tr=z["tracks"][0]
            end=z["winner"]
            colors=z["colors"]
            choice=z["contact"][0]
        for j,t in enumerate(BENCH):
            i=ID[j]
            a=t-RECORD
            x=lane(d["x"][here,i-4:i+1],tr[:,a],d["side"][here])
            event=batched(x,model("event"))
            score=batched(x,model("lane"))[:,1]
            for k in np.flatnonzero(active[:,a]):
                n=offset+k
                side=int(d["side"][n])
                cars=pos[k,a,:4].reshape(2,2)
                disks=pos[k,a,4:].reshape(32,3)[:,:2]
                xy=np.rint(np.concatenate((cars,disks))*1000.).astype(int).tolist()
                after=np.rint(pos[k,a+4,:4].reshape(2,2)*1000.).astype(int).tolist() if active[k,a+4] else []
                truth=d["binary"][n,i].astype(int).tolist()
                p=predictions[n,j]
                flag=int(p[2]>=cut)
                f=fields
                f.append(dict(board=int(d["board"][n]),step=t,s=side,op=["PPO","BR2","BR3","raid","buzzer"][k//96],
                    dr=int(d["domain"][n]),xy=xy,after=after,hit=np.flatnonzero(choice[k,a,side]).tolist(),
                    color=(colors[k]-1).astype(int).tolist(),truth=truth,p=p.round(4).tolist(),view=vision[n,j].round(4).tolist(),
                    bits=bits[n,a].astype(int).tolist(),f=flag,win=end[:,k].astype(int).tolist(),event=int(d["event"][n,i]),
                    dist=event[k].round(4).tolist(),sideP=round(float(score[k]),4),seen=bool(d["x"][n,i,11]>.5)))
        offset+=N
    checked(len(fields)==read(OUT/"report.json")["rivals"]["pooled"]["mixed"]["event"]["fused"]["all"]["n"],"Replay count")
    return fields


PAGE="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>G10 金球　触板与对手抢棋</title><style>
body{margin:auto;max-width:1180px;background:#f2f3f0;color:#15383b;font:15px/1.6 system-ui,"Microsoft YaHei";padding:24px}
*{box-sizing:border-box}header,article{background:white;border:1px solid #d7e0df;border-radius:17px;padding:19px}
h1,h2,p{margin:6px 0 12px}h2{font-size:18px}h1{font-size:28px}small{color:#496568;font-size:13px}
select,button{cursor:pointer;min-width:0;max-width:100%;font:inherit;color:inherit;background:#f7f8f4;border:1px solid #c7d4d0;border-radius:8px;padding:6px 9px}
main{display:grid;grid-template-columns:minmax(0,1.24fr) minmax(0,1fr);gap:14px;margin:14px 0}.row{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
#map{border-radius:12px;background:#edf6ec;width:100%}b{color:#097260}strong{color:#a04729}
table{border-collapse:collapse;width:100%;margin-bottom:16px}td,th{text-align:left;padding:8px 3px;border-bottom:1px solid #dde6e2}
span{border-radius:8px;background:#ecf2ed;padding:5px 10px}.on{color:white;background:#964026}
.callout{background:#ecf5f3;border-radius:9px;padding:12px;margin:10px 0}hr{border:0;border-bottom:1px solid #cedad7}
@media(max-width:850px){main{display:block}article{margin-bottom:12px}body{padding:11px;font-size:14px}h1{font-size:23px}header,article{padding:13px}}
</style><header><small>金球　/　G10　/　CPU 留出复核　/　标准与随机物理</small>
<h1>推的是己棋吗，下一步对手会抢哪边？</h1>
<p>原 PPO 的 960 个起点，共 5,093 个首球前采样点。同一局的多个时点有关联。实线表示当前车身，虚线表示 0.60 秒后的位置。</p>
<div class=row><select id=t aria-label=时刻><option value=28>4.20 秒</option><option value=20>3.00 秒</option><option value=24>3.60 秒</option><option value=32>4.80 秒</option><option value=36>5.40 秒</option><option value=40>6.00 秒</option></select>
<select id=mode aria-label=类型><option value=all>全部采样点</option><option value=hit>慢推命中</option><option value=fp>慢推误报</option><option value=fn>慢推漏报</option><option value=steady>持续推进</option><option value=silent>未亮灯但碰己棋</option><option value=wrong>对手抢棋半区判错</option><option value=missing>尚未看到对手</option></select>
<select id=sel aria-label=选择棋阵></select><button id=next>下一例</button><b id=count></b></div></header>
<main><article><h2 id=title></h2><svg id=map viewBox="0 0 3000 2000" role=img aria-label="当前仿真真实场地"></svg>
<div class=row id=bits></div><p id=plate></p><small>颜色按仿真红白两侧。场地 X 向右，Y 向下。橙色圈为在采样点与我车接触的棋子，虚线框仅在双方尚未终局时显示。触板取样比画面早 0.15 秒。坐标与棋色真值仅用于复盘。</small>
<p class=callout id=final></p><a href="../g9/review.html">打开 G9 五分支完整轨迹</a></article>
<article><h2>本车正在做什么</h2><table id=metrics></table><small>慢推指 0.60 秒前后接触同一己棋、向己端推进不足 60 毫米。持续推进要求五个采样点都接触同一己棋，且至少推进 60 毫米。</small>
<hr><h2>对手未来 0.60 秒的新触棋</h2><p id=event></p><p id=lane class=callout></p><small>仅当对手首次新碰到自己的棋，且棋子落在单一半区时，才比较半区对错。若跨两区同时触棋、没有新触棋或提前结束，此项不计分。该预测利用相机和对手运动估计。</small></article></main>
<small>各表为条件预测，未实车标定。画面读取仿真离散坐标，不补全未记录运动。动作未交由观察器控制。</small>
<script>
const $=k=>document.getElementById(k),pct=p=>(100*p).toFixed(1)+'%',label=['碰到己棋','端点推进','慢推','下一段推进','持续推进','下一段持续'];
const events=['没有新触棋','上半区 Y < 1000','下半区 Y ≥ 1000','两半区同时','提前终局'];let samples;
function render(){const c=samples[+$('sel').value];if(!c)return;
 $('title').textContent=(c.dr?'随机':'标准')+'物理 · 我车'+(c.s?'白':'红')+' · 对手 '+c.op;
 let svg='<rect width="400" height="600" y="700" fill="#edb6ac"/><rect width="400" height="600" x="2600" y="700" fill="#fffffa"/><path d="M0 1000H3000" stroke="#52a09c" stroke-width="10"/>';
 c.xy.forEach(([x,y],i)=>{if(i<2)return;svg+='<circle cx="'+x+'" cy="'+y+'" r="33.5" fill="'+(c.color[i-2]?'white':'#c24534')+'" stroke="#49434d" stroke-width="6"/>';
 if(c.hit.includes(i-2))svg+='<circle cx="'+x+'" cy="'+y+'" r="62" stroke="#ed9300" stroke-width="16" fill="none"/>'});
 for(let i=0;i<2;i++){let [x,y]=c.xy[i],stroke=i==c.s?'#024e41':'#924a20';
 svg+='<rect x="'+(x-147)+'" y="'+(y-147)+'" width="294" height="294" fill="'+stroke+'"/><text text-anchor="middle" x="'+x+'" y="'+(y+32)+'" fill="white" font-size="102">'+(i==c.s?'我':'对')+'</text>';
 if(c.after.length){[x,y]=c.after[i];svg+='<rect x="'+(x-147)+'" y="'+(y-147)+'" width="294" height="294" stroke="'+stroke+'" stroke-width="13" stroke-dasharray="33 16" fill="none"/>'}}
 $('map').innerHTML=svg;$('bits').innerHTML=['+X','+Y','−X','−Y'].map((s,i)=>'<span class="'+(c.bits[i]?'on':'')+'">'+s+(c.bits[i]?' 压':' 空')+'</span>').join('');
 $('plate').innerHTML='慢推预警　<strong>'+(c.f?'触发':'未触发')+'</strong>　'+(c.f==c.truth[2]?'判断正确':c.f?'误报':'漏报');
 $('metrics').innerHTML='<tr><th>状态</th><th>无触板</th><th>融合</th><th>真值</th></tr>'+label.map((s,i)=>'<tr><td>'+s+'</td><td>'+pct(c.view[i])+'</td><td>'+pct(c.p[i])+'</td><td>'+(c.truth[i]?'是':'否')+'</td></tr>').join('');
 $('event').innerHTML=(c.seen?'有对手位置估计':'无新鲜对手位置估计')+'。预测有新触棋 '+pct(c.dist[1]+c.dist[2]+c.dist[3])+'，实际为 <b>'+events[c.event]+'</b>。';
 $('lane').innerHTML='在单一半区新触棋的条件下，下半区概率为 <b>'+pct(c.sideP)+'</b>。'+([1,2].includes(c.event)?(c.sideP>=.5)==(c.event==2)?'判对。':'判错。':'本例不评判半区。');
 const result=i=>c.win[i]<0?'未决':c.win[i]==c.s?'胜':'负';$('final').textContent='原 PPO '+result(0)+(c.step==20?'，此时换线 '+result(2):c.step==24?'，此时换线 '+result(3)+'，短推 '+result(4):'。此时没有新增换线分支。');
}
function filter(){let list=[];const mode=$('mode').value;samples.forEach((c,i)=>{if(c.step!=+$('t').value)return;
 if(({all:true,hit:c.f&&c.truth[2],fp:c.f&&!c.truth[2],fn:!c.f&&c.truth[2],steady:c.truth[4],silent:c.truth[0]&&!c.bits.some(Boolean),wrong:[1,2].includes(c.event)&&(c.sideP>=.5)!=(c.event==2),missing:!c.seen})[mode])
 list.push('<option value="'+i+'">'+c.board+' · '+c.op+' · '+(c.s?'白':'红')+'</option>')});
 $('sel').innerHTML=list.join('');$('count').textContent=list.length+' 个采样点';$('next').disabled=!list.length;document.querySelector('main').hidden=!list.length;if(list.length)render()}
async function boot(){const b=Uint8Array.from(atob('__DATA__'),c=>c.charCodeAt(0));samples=await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).json();
 $('mode').onchange=filter;$('t').onchange=filter;$('sel').onchange=render;$('next').onclick=()=>{$('sel').selectedIndex=($('sel').selectedIndex+1)%$('sel').options.length;render()};filter()}boot();
</script></html>"""


if __name__=="__main__":
    samples=replay()
    data=base64.b64encode(gzip.compress(json.dumps(samples,separators=(",",":"),allow_nan=False).encode(),mtime=0)).decode("ascii")
    file=OUT/"review.html"
    html=PAGE.replace("__DATA__",data).replace("body{","[hidden]{display:none!important}body{")
    if file.exists():
        checked(file.read_text(encoding="utf8")==html,"Changed review")
    else:
        file.write_text(html,encoding="utf8")
    print(file,len(samples),file.stat().st_size)
