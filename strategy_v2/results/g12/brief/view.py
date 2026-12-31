"""Offline G12 dashboard. Embed only observed outcomes and true reset coordinates."""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
MODELS=("ppo","vision","vision100","fused","fused100","repeat")
OPTION=("ppo","repeat","race","late")
EVENT=("win","loss","both","unscored")
OPPS=("ppo","br2","br3","raid","buzzer")


def tables():
    data=[]
    manifest=json.loads((ROOT/"verified.json").read_text("utf8"))
    for file in ("pairs.csv","main_A.npz","main_B.npz"):
        if hashlib.sha256((ROOT/file).read_bytes()).hexdigest()!=manifest["data"][file]:
            raise RuntimeError("Archive changed")
    with (ROOT/"pairs.csv").open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            if r["included"]!="1":
                raise RuntimeError("Expected balanced data")
            v=[int(r["board"]),int(r["domain"]=="random"),int(r["variant"]=="B"),
               int(r["side"]=="white"),OPPS.index(r["opponent"]),float(r["gap_mm"])]
            for m in MODELS:
                v.append([EVENT.index(r[m+"_outcome"]),float(r[m+"_time"]),OPTION.index(r[m+"_arm"]),int(r[m+"_risk"])])
            data.append(v)
    initial={}
    for tag in ("A","B"):
        with np.load(ROOT/("main_"+tag+".npz"),allow_pickle=False) as z:
            q=z["q0"][:96:2]
            c=z["colors"][:96:2]
            for b,p,color in zip(z["board"][:96:2],q,c):
                xy=np.rint(p[4:].reshape(32,3)[:,:2]*1000.).astype(int)
                initial[str(b)+tag]=np.column_stack([xy,color]).tolist()
    return json.dumps([data,initial],separators=(",",":"))


PAGE="""<!doctype html><html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>金球 G12 │ 100 mm 换线复验</title>
<style>
:root{--ink:#122d39;--muted:#4c6468;--sea:#00755f;--orange:#b04720;--rule:#d3ded9}
*{box-sizing:border-box}body{margin:auto;max-width:1050px;padding:22px;color:var(--ink);background:#f4f5ef;font:16px/1.6 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{border-top:5px solid var(--ink);padding-top:16px}h1,h2,p{margin:0}h1{font-size:clamp(26px,5vw,40px);letter-spacing:-1px;margin:6px 0}h2{font-size:21px;line-height:1.4}
small,p{color:var(--muted)}p{margin-top:9px}small{font-size:14px}.flex{display:flex;gap:9px;align-items:center;flex-wrap:wrap}.split{justify-content:space-between}
main,article{margin-top:18px;padding:clamp(14px,3.2vw,28px);border:1px solid var(--rule);border-radius:14px;background:white}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0}.kpis>div{background:#eff5f3;padding:14px;border-radius:9px}
.kpis strong{display:block;font-size:clamp(20px,4vw,30px);line-height:1.45}.kpis span{font-size:14px;color:var(--muted)}
select,button{font:inherit;font-size:15px;border-radius:7px;border:1px solid #97aaa8;background:white;color:var(--ink);padding:6px 8px;max-width:100%}
button{cursor:pointer}button:hover{background:#e4f5ed}select:focus,button:focus{outline:2px solid #078d70}
table{width:100%;border-collapse:collapse;font-size:15px}td,th{text-align:right;padding:9px 4px;border-bottom:1px solid #e3e9e7}
td:first-child,th:first-child{text-align:left}th{color:var(--muted);font-weight:500}tr.emph{background:#e1f5ed;color:#005b49;font-weight:700}
.plus{color:var(--sea)}.minus{color:var(--orange)}.aside{padding:10px 13px;background:#fff6ec;border-left:4px solid #cb7243;color:#713a1f;margin-top:12px}
.scorebar{display:grid;grid-template-columns:85px 1fr 75px;gap:12px;align-items:center;margin-top:12px}
.scorebar>div{background:#edf0ed;height:15px;border-radius:4px;position:relative}.scorebar>div:before{content:"";position:absolute;left:50%;top:-4px;bottom:-4px;width:1px;background:#778b88}
.scorebar i{position:absolute;height:100%;border-radius:2px}.scorebar b{text-align:right}.scroll{overflow:auto}.scroll table{min-width:480px}
.sub{margin-top:23px;margin-bottom:10px}.courts{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin-top:18px}
figure{margin:0}svg{width:100%;display:block;margin:8px 0}figcaption{display:flex;justify-content:space-between;gap:4px;flex-wrap:wrap}
.detail{font-size:14px}details{margin-top:16px}summary{cursor:pointer}.duo{display:grid;grid-template-columns:1.1fr 1fr;gap:24px}
@media(max-width:700px){body{padding:14px}.kpis,.duo,.courts{grid-template-columns:1fr 1fr}.duo,.courts{grid-template-columns:1fr;gap:15px}.kpis>div{padding:10px}td,th{font-size:13px;padding:8px 2px}h2{font-size:19px}.scorebar{margin-top:7px}.flex{gap:7px}}
</style></head><body>
<header><div class="flex split"><small>G12　/　金球独立复验　·　48 个新棋阵</small><small>RTX 4060　·　7,680 条终局分支</small></div>
<h1>加上 100 mm 条件，只比 PPO 多赢 1 局</h1>
<p>原视觉策略多赢 24 局。额外条件挡掉 134 次早换，少赢 23 局。主比较 95% 区间为 −0.89 至 +1.04 个百分点，风险标记多 4 局。<b>保留原 PPO。</b></p></header>
<main><div class="flex split"><h2>01　同一起点比较</h2><div class="flex">
<select id="model" aria-label="策略"><option value="1">仅视觉 · 主比较</option><option value="3">视觉与触板</option></select>
<select id="domain" aria-label="物理环境"><option value="">两种物理环境</option><option value="0">标准物理</option><option value="1">随机物理</option></select>
<select id="opp" aria-label="对手"><option value="">五种对手</option></select></div></div>
<section class="kpis" id="summary"></section>
<div class="scroll"><table><thead><tr><th>60 秒纯胜</th><th>己胜</th><th>对胜</th><th>同时 / 未进</th><th>风险局</th><th>较 PPO</th></tr></thead><tbody id="results"></tbody></table></div>
<p id="veto" class="aside"></p>
<details><summary>查看 3 秒时原模型提出的换线建议</summary>
<table><thead><tr><th>异色棋间隙</th><th>起点</th><th>PPO 胜</th><th>原模型胜</th><th>加条件胜</th></tr></thead><tbody id="gaps"></tbody></table>
<p>仅在原模型已建议换线、且异色棋到挡板的估计间隙小于 100 mm 时放行。否则沿 PPO 到 3.6 秒再看晚换建议。仅视觉版的间隙由相机和里程估算。</p></details>
</main>
<article><h2>02　对称后，角色也要互换</h2>
<p>固定棋阵与物理参数。把棋心绕场心旋转 180°、交换棋色，A 红与 B 白对应，A 白与 B 红对应。下面比较加条件后相对同起点 PPO 的胜局变化。</p>
<div class="duo sub"><div id="bars"></div><table><thead><tr><th>角色</th><th>起点</th><th>换线</th><th>原 PPO 胜</th><th>加条件胜</th></tr></thead><tbody id="roles"></tbody></table></div>
<div class="flex split sub"><b>查真实初始棋阵</b><div class="flex">
<select id="seed" aria-label="棋阵号"></select>
<select id="side" aria-label="镜像执方"><option value="0">A 红 ↔ B 白</option><option value="1">A 白 ↔ B 红</option></select></div></div>
<div class="courts" id="courts"></div>
<p>高亮车框为当前执方。红车得分区在左，白车得分区在右。图中显示开局位置，间隙与建议取自 3 秒或 3.6 秒时的相机与控制记录。选择具体对手和环境可查看单局首球。</p></article>
<article><h2>03　赢得早，还是最终赢得多</h2>
<div class="flex split sub"><small>累计己方独得首球局数</small><b id="stamp"></b></div>
<input style="width:100%;accent-color:#006f59" type="range" aria-label="观察截止时间" id="time" min="0" max="60" step="0.5" value="8">
<table><thead><tr><th>截至所选时间</th><th>己胜</th><th>对胜</th><th>同时</th><th>未进</th></tr></thead><tbody id="events"></tbody></table>
<div class="flex sub"><button data-t="6">6 秒</button><button data-t="8">8 秒</button><button data-t="12">12 秒</button><button data-t="60">终局</button></div>
<p>同一仿真步双方均进球记为同时。未进指截止此刻尚未得分。原样重放也可能发生分歧，不能把每一次翻盘都归因于换线。</p></article>
<article><h2>04　下一步只测一个问题</h2>
<p>4.2 秒看到对方棋更接近得分区时，尝试一次合法的横向解围能否挽回败局？原 PPO 全样本中有 182 个起点同时满足距离告警和初步拦截几何，其中 160 局最终输掉，139 局在 8 秒前后已由对方拿到首球。这个筛查只能说明风险，尚未验证解围是否能赢。</p>
</article>
<footer><p>所有筛选均基于同一批仿真分支。首段结论和第 04 节固定为全样本。独立统计单位为 48 个基准棋阵，筛选后样本更少。触板为仿真近似，未修改默认控制器。</p></footer>
<script>
const [rows,base]=PAYLOAD;
const el=k=>document.getElementById(k), opp=['PPO','BR2','BR3','Raid','Buzzer'];
opp.forEach((o,i)=>el('opp').add(new Option(o,i)));
[...new Set(rows.map(r=>r[0]))].forEach(b=>el('seed').add(new Option(b,b)));
let data=[],m=1;
const signed=n=>(n>0?'+':'')+n, hue=n=>n>0?'plus':n<0?'minus':'';
const count=(a,k,t=60)=>{const s=[0,0,0,0,0,0]; for(const r of a){const [e,time,arm,f]=r[k+6];s[time<=t?e:3]++;s[4]+=f;s[5]+=Number(arm>1)}return s};
const win=(a,k)=>count(a,k)[0];
const name=k=>['原 PPO','原视觉','视觉 + 100 mm','原融合','融合 + 100 mm','PPO 重放'][k];
const td=cols=>cols.map(v=>'<td>'+v+'</td>').join('');
function clock(){
 const t=+el('time').value;el('stamp').textContent=t.toFixed(1)+' 秒';
 el('events').innerHTML=[0,m,m+1].map(k=>'<tr>'+td([name(k),...count(data,k,t).slice(0,4)])+'</tr>').join('');
}
function draw(){
 const board=+el('seed').value, side=+el('side').value;
 el('courts').innerHTML=['A','B'].map((letter,i)=>{
 const c=side^i;
 const group=data.filter(r=>r[0]===board&&r[2]===i&&r[3]===c);
 const q=base[board+letter];
 let g='<svg viewBox="-14 -14 3028 2028" aria-label="中心对称初始棋阵 '+letter+'" role="img"><rect width="3000" height="2000" fill="#eaf0eb" stroke="#66847c" stroke-width="12"/><rect x="0" y="700" width="400" height="600" fill="#f3d3c9"/><rect x="2600" y="700" width="400" height="600" fill="#fff" stroke="#b5c2c1" stroke-width="8"/><path d="M1500 0V2000" stroke="#a8bab8" stroke-width="8" stroke-dasharray="28 28"/>';
 q.forEach(([x,y,v])=>g+='<circle cx="'+x+'" cy="'+y+'" r="33" fill="'+(v===1?'#c54931':'#fff')+'" stroke="#465b63" stroke-width="6"/>');
 [[53,1653],[2653,53]].forEach(([x,y],s)=>g+='<rect x="'+x+'" y="'+y+'" width="294" height="294" rx="14" stroke="'+(c===s?'#00795b':'#778c89')+'" stroke-width="'+(c===s?35:10)+'" fill="'+(s?'white':'#ba4a35')+'"/>');
 g+='</svg>';
 const score=win(group,m+1)-win(group,0);
 let detail=group.length+' 个起点　换线 '+count(group,m+1)[5]+' 次　胜 '+win(group,0)+' → '+win(group,m+1);
 if(group.length===1){const r=group[0],e=r[m+7];detail='间隙 '+r[5].toFixed(1)+' mm　'+['沿用 PPO','重放','3 秒早换','3.6 秒晚换'][e[2]]+'　'+['胜','负','同时','未进'][e[0]]+(e[1]?' '+e[1].toFixed(2)+' 秒':'')}
 return '<figure><figcaption><b>'+letter+(c?' 白':' 红')+'</b><span class="'+hue(score)+'">胜局变化 '+signed(score)+'</span></figcaption>'+g+'<span class="detail">'+detail+'</span></figure>';
 }).join('');
}
function change(){
 m=+el('model').value;data=rows.filter(r=>[['domain',1],['opp',4]].every(([id,j])=>el(id).value===''||r[j]===+el(id).value));
 const B=count(data,0),V=count(data,m),G=count(data,m+1),loss=G[0]-V[0];
 el('summary').innerHTML=[['起点',data.length],['加条件后换线',G[5]],['较原 PPO 胜局',signed(G[0]-B[0])],['较原模型胜局',signed(loss)]].map(([k,x])=>'<div><span>'+k+'</span><strong>'+x+'</strong></div>').join('');
 el('results').innerHTML=[0,m,m+1,5].map(k=>{const [w,l,b,u,f]=count(data,k);return '<tr class="'+(k===m+1?'emph':'')+'">'+td([name(k),w,l,b+' / '+u,f,signed(w-B[0])])+'</tr>'}).join('');
 const early=data.filter(r=>r[m+6][2]===2), sets=[early.filter(r=>r[5]<100),early.filter(r=>r[5]>=100)];
 el('gaps').innerHTML=sets.map((v,k)=>'<tr>'+td([k?'≥ 100 mm':'< 100 mm',v.length,win(v,0),win(v,m),win(v,m+1)])+'</tr>').join('');
 el('veto').textContent='原模型建议早换 '+early.length+' 次，间隙条件放行 '+sets[0].length+' 次。被挡掉的 '+sets[1].length+' 个起点中，原模型赢 '+win(sets[1],m)+' 局，加条件后赢 '+win(sets[1],m+1)+' 局。';
 const groups=[[0,0],[1,1],[0,1],[1,0]].map(([a,b])=>{const k=data.filter(r=>r[2]===a&&r[3]===b);const z=count(k,m+1),v=win(k,0);return ['AB'[a]+' '+(b?'白':'红'),k.length,z[5],v,z[0],z[0]-v]});
 const max=Math.max(1,...groups.map(z=>Math.abs(z[5])));
 el('bars').innerHTML=groups.map(([k,n,h,v,w,x])=>{const width=Math.abs(x)*49/max;return '<div class="scorebar"><span>'+k+'</span><div><i style="width:'+width+'%;left:'+(x<0?50-width:50)+'%;background:'+(x<0?'#b04720':'#00755f')+'"></i></div><b class="'+hue(x)+'">'+signed(x)+' 局</b></div>'}).join('');
 el('roles').innerHTML=groups.map(g=>'<tr>'+td(g.slice(0,5))+'</tr>').join('');
 draw();clock();
}
['model','domain','opp'].forEach(k=>el(k).onchange=change);
['seed','side'].forEach(k=>el(k).onchange=draw);
el('time').oninput=clock;
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{el('time').value=b.dataset.t;clock()});change();
</script></body></html>"""


if __name__=="__main__":
    path=ROOT/"review.html"
    path.write_bytes(PAGE.replace("PAYLOAD",tables()).encode("utf8"))
    print(path.name,path.stat().st_size)
