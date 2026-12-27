"""Observed first events only. Preserve both simultaneous scores and full-length unscored trials."""
import json
from pathlib import Path
import numpy as np
from strategy_v2.g11_design import OUT,RIVALS_,read,save,digest,checked
from strategy_v2.g11_report import verify,evaluation
from strategy_v2.g11_detail import trace
from strategy_v2.g6_report import paired_gain


def paired_events():
    verify()
    d,_=evaluation()
    k=np.flatnonzero(d["keep"])
    n=len(k)
    times=trace()[0]
    rep=read(OUT/"report.json")
    checked(rep["predictions"]==digest(OUT/"predictions.npz"),"Decision checksum")
    with np.load(OUT/"predictions.npz") as f:
        arm=f["fused"][k]
    events=[]
    for a in (np.zeros(n,int),arm,np.ones(n,int)):
        t=times[a,k].astype(float)
        w=d["win"][k,a].astype(bool)
        p=d["pending"][k,a].astype(bool)
        checked(((t>0)|p).all(),"Missing first event")
        # Finished own-only / rival-only / both. Time zero means unfinished by 60 seconds.
        events.append((t,np.where(p,2,np.where(w,0,1))))
    rows=np.column_stack([d["board"][k],d["domain"][k],d["side"][k],d["opponent"][k],arm,
                         *[v for pair in events for v in pair]])
    counts={}
    for time in (5,6,8,12,20,60):
        z=[np.where((t>0)&(t<=time),r,3) for t,r in events]
        row={name:np.bincount(v,minlength=4).tolist() for name,v in zip(("ppo","fused","repeat"),z)}
        for label,g in (("wins",0),("losses",1)):
            delta=(z[1]==g).astype(float)-(z[0]==g)
            row[label]=paired_gain(delta,d["board"][k],d["domain"][k])
        counts[str(time)]=row
    for name in ("ppo","fused","repeat"):
        checked(counts["60"][name][0]==rep["comparisons"][name]["wins"],name)
    return rows,counts


PAGE="""<!doctype html><html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>金球 G11 · 同一起点的两条路</title>
<style>
*{box-sizing:border-box}body{background:#f4f3ed;color:#183638;margin:auto;padding:32px 18px;max-width:970px;font:16px/1.6 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1{font-size:clamp(25px,5vw,38px);margin:6px 0;line-height:1.2}small,p{color:#4e6261}p{margin:8px 0}header{border-top:5px solid #173e3b;padding-top:18px}b.teal{color:#006a58}b.red{color:#af491f}
main{background:white;padding:clamp(12px,3vw,26px);border-radius:12px;margin:18px 0}select,button{background:#fff;color:#173e3b;font:inherit;border:1px solid #a3b4af;border-radius:6px;padding:5px 8px}button{cursor:pointer}
nav,section{display:flex;flex-wrap:wrap;gap:7px;align-items:baseline}nav{margin-top:20px}section{justify-content:space-between}
table{width:100%;text-align:right;border-collapse:collapse;font-size:clamp(13px,2.7vw,16px)}td,th{padding:8px 3px;border-bottom:1px solid #e3e8e6}td:first-child,th:first-child{text-align:left}#delta{font-size:23px}
svg{display:block;width:100%}input{width:100%;margin:14px 0;accent-color:#007057}
summary{cursor:pointer}details div{overflow:auto;max-height:360px}details table{white-space:nowrap}details th{position:sticky;top:0;background:#f4f3ed}
</style></head><body><header><small>G11　/　金球首球　/　RTX 4060 仿真 · 96 个棋阵</small>
<h1>前八秒多赢 34 局，终局少赢 2 局</h1>
<p>每个起点都走完原策略与两种换线分支。按事先训练的模型选择一条分支，没建议时沿用原局。下图比较同一批开局截至指定时间的胜负。</p></header>
<nav><select id="domain" aria-label="物理环境"><option value="">两种物理环境</option><option value="0">标准物理</option><option value="1">随机物理</option></select>
<select id="action" aria-label="建议"><option value="">全部起点</option><option value="2">3 秒换线</option><option value="3">3.6 秒换线</option><option value="0">沿用 PPO</option></select>
<select id="op" aria-label="对手"><option value="">全部对手</option></select><strong id="sample"></strong></nav>
<main><section><div><b class="teal">━━ G11</b>　<b class="red">━━ 原 PPO</b></div><b id="delta"></b></section>
<p id="metric"></p><svg id="chart" viewBox="0 0 800 240" role="img" aria-label="随时间累计己方独得首球的局数"></svg>
<section><b id="time"></b><span><button data-time="6">6 秒</button> <button data-time="8">8 秒</button> <button data-time="12">12 秒</button> <button data-time="60">终局</button></span></section>
<input id="slider" type="range" min="0" max="60" value="8" step="0.5" aria-label="观察截止时间">
<table><thead><tr><th>策略</th><th>己胜</th><th>对胜</th><th>同时</th><th>未进</th></tr></thead><tbody id="numbers"></tbody></table>
<p>“同时”指仿真同一步双方均进球。“未进”含截止时仍在打的局。原样重放从 3.6 秒同一快照继续 PPO，差异反映仿真波动。</p></main>
<details><summary>逐局查证 · 调整筛选查看全部对应起点</summary>
<p>下表固定显示到 60 秒。时间为首球时刻，单位为秒。先列出纯胜结果有变化的对局。</p>
<div><table><thead><tr><th>棋阵</th><th>色</th><th>对手</th><th>建议</th><th>原 PPO</th><th>G11</th><th>重放</th></tr></thead><tbody id="detail"></tbody></table></div></details>
<p>仅 60 秒全样本纯胜比例为主指标。时间切片和筛选用于复盘。相同棋阵上的多场并不独立，未校正多次比较。触板来自仿真近似，控制器没有接管实车。</p>
<script>
const data=DATA, names=RIVALS, el=id=>document.getElementById(id);
names.forEach((n,i)=>el('op').add(new Option(n,i)));
let rows=[];
function totals(j,t){
 const counts=[0,0,0,0];
 rows.forEach(r=>counts[r[j]>0&&r[j]<=t?r[j+1]:3]++);
 return counts;
}
function update(){
 const t=+el('slider').value, z=[5,7,9].map(j=>totals(j,t)), d=z[1][0]-z[0][0];
 el('time').textContent='第 '+t.toFixed(1)+' 秒';
 el('delta').textContent=rows.length?'胜局数变化 '+(d>0?'+':'')+d:'无匹配起点';
 el('metric').textContent=rows.length?'累计己胜数 · 与原 PPO 相差 '+(100*d/rows.length).toFixed(2)+' 个百分点':'请调整筛选';
 el('sample').textContent=rows.length+' 局';
 el('numbers').innerHTML=z.map((v,i)=>'<tr><td>'+['原 PPO','G11','原样重放'][i]+'</td>'+v.map(n=>'<td>'+n+'</td>').join('')+'</tr>').join('');
 const x=u=>52+u*12, top=Math.max(1,totals(5,60)[0],totals(7,60)[0]),y=n=>205-186*n/top;
 let h='';
 for(const n of new Set([0,Math.round(top/2),top])){
 h+='<path d="M52 '+y(n)+' H772" stroke="#d4dfdb"/><text x="44" y="'+(6+y(n))+'" text-anchor="end">'+n+'</text>'}
 for(const u of [0,10,20,30,40,50,60]) h+='<text x="'+x(u)+'" text-anchor="middle" y="233">'+u+'</text>';
 [5,7].forEach((j,k)=>{
 let path='M52 205',n=0;
 rows.filter(r=>r[j+1]===0).map(r=>r[j]).sort((a,b)=>a-b).forEach(u=>path+='H'+x(u)+'V'+y(++n));
 h+='<path d="'+path+'H772" stroke="'+['#af491f','#006a58'][k]+'" stroke-width="3.5" fill="none"/>';
 });
 h+='<path d="M'+x(t)+' 8 V205" stroke="#233736" stroke-width="2" stroke-dasharray="5 4"/>';
 el('chart').innerHTML='<g fill="#334845" font-size="19">'+h+'</g>';
}
function filter(){
 rows=data.filter(r=>[['domain',1],['action',4],['op',3]].every(([id,i])=>el(id).value===''||+el(id).value===r[i]));
 const changed=r=>+(r[6]===0)!==+(r[8]===0);
 rows.sort((a,b)=>Number(changed(b))-Number(changed(a)));
 const fmt=(r,j)=>r[j]?['胜','负','同时'][r[j+1]]+' '+r[j].toFixed(2):'未进';
 el('detail').innerHTML=rows.map(r=>'<tr>'+[r[0],r[2]?'白':'红',names[r[3]],['保留','','3.0','3.6'][r[4]],fmt(r,5),fmt(r,7),fmt(r,9)].map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('');
 update();
}
document.querySelectorAll('select').forEach(v=>v.onchange=filter);
document.querySelectorAll('button').forEach(v=>v.onclick=()=>{el('slider').value=v.dataset.time;update()});
el('slider').oninput=update;filter();
</script></body></html>"""


if __name__=="__main__":
    rows,counts=paired_events()
    payload=[[float(v) if i in (5,7,9) else int(v) for i,v in enumerate(row)] for row in rows]
    html=PAGE.replace("DATA",json.dumps(payload,separators=(",",":"))).replace("RIVALS",json.dumps(RIVALS_))
    path=OUT/"review.html"
    path.write_bytes(html.encode("utf8"))
    save(OUT/"time.json",dict(report=digest(OUT/"report.json"),html=digest(path),
               script=digest(Path(__file__)),order=["own_only","rival_only","both","unscored"],counts=counts))
    for t,v in counts.items():
        print(t,v)
