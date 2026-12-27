"""Offline interactive gold race chart. CPU only, no simulated interpolation of decisions."""
import json
import numpy as np
from strategy_v2.g4_report import OUT,domain,load
from strategy_v2.g4_audit import audit


def extract(stages):
    ds=[domain(OUT/f,k) for f in stages for k in ("standard","dr")]
    names=load(OUT/stages[0]/"manifest.json")["arms"]
    data={}
    for i,a in enumerate(names):
        frames=data[a]=[]
        for keep,p,_,event,*_ in ds:
            values=p[i][keep]
            times=event[i][keep]
            # The physics step is 5 ms. Preserve the true count in each time slice.
            events=[np.rint(1000*times[values==target]).astype(int).tolist() for target in (1.,0.)]
            frames.append([values.size,*events])
    return data


def render():
    audit()
    data={"dev":extract(["dev"]),"combined":extract(["confirm","extra"]),
          "sel":load(OUT/"selection.json")["winner"],"summary":load(OUT/"combined.json"),
          "devsum":load(OUT/"dev"/"summary.json")}
    html=PAGE.replace("__DATA__",json.dumps(data,ensure_ascii=False,separators=(",",":")))
    (OUT/"金球对照.html").write_text(html,encoding="utf8")


PAGE="""<!DOCTYPE html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>金球首球时间与胜率对照</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f4f5;color:#152d3d;font-family:system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1140px;margin:auto;padding:26px 26px 40px}header,nav,.controls,.head,.legend,.ledger,.right{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
header,.head,nav{justify-content:space-between}header{margin-bottom:16px}h1,h2,p{margin:0}h1{font-size:28px;letter-spacing:.03em}
h2{font-size:18px}.tag{color:#25685a;font-weight:700;letter-spacing:.12em;font-size:12px;margin-bottom:5px}
p,footer,.hint{font-size:13px;color:#526874;line-height:1.75}.pill{font-size:13px;color:#365467}
nav{padding:14px 0 16px}.controls{gap:8px}button,select{font:inherit;cursor:pointer;font-size:14px;background:white;color:inherit;border:1px solid #cbd5d8;border-radius:7px;padding:8px 13px}
button[aria-pressed=true]{background:#153847;color:white;border-color:#153847}button:hover,select:hover{box-shadow:0 0 0 2px #b7d6db}
article{background:white;border:1px solid #dde6e8;border-radius:14px;padding:20px 24px;margin-bottom:14px}
.legend{font-size:13px;gap:17px}.legend i{display:inline-block;width:11px;height:11px;border-radius:2px;vertical-align:middle;margin-right:5px}
.chart{display:block;width:100%;height:auto;min-width:580px;cursor:crosshair;touch-action:pan-y}#chartBox{overflow:auto;margin:7px 0 2px}
.slides{display:grid;grid-template-columns:86px 1fr auto;align-items:center;gap:18px}output{font-size:23px;font-weight:700}input{width:100%;accent-color:#06776a}
.ledger{justify-content:space-between;align-items:baseline}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;margin:9px 0 10px}
th,td{text-align:right;padding:12px 9px;border-bottom:1px solid #e6ecee}th:first-child,td:first-child{text-align:left;padding-left:0}th{color:#58717a;font-size:13px;font-weight:500}
td:nth-child(2){font-size:18px;font-weight:700}td:first-child{font-weight:600}.call{color:#82511e;background:#fff8eb;border-radius:6px;padding:10px 13px;margin-top:12px}
#headline{font-size:14px;color:#25445a}footer{padding:4px 5px}#sample{font-weight:600;margin:2px 0}
@media(max-width:720px){main{padding:15px 10px}article{padding:16px 12px}h1{font-size:23px}.slides{grid-template-columns:75px 1fr;gap:10px}.right{grid-column:1/-1;justify-content:flex-end;gap:6px}button,select{font-size:13px;padding:7px 9px}.legend{gap:10px}}
</style>
<main><header><div><div class="tag">赛题一　/　金球实验 04</div><h1>提早换向，能多赢几局？</h1></div>
<div class="pill">双相机 · 红白互换 · 5 种对手</div></header>
<nav><div class="controls" id="source"><button data-v="combined">独立确认</button><button data-v="dev">开发筛选</button>
<select id="arm" aria-label="候选方案"></select></div><div class="controls" id="domain"><button data-v="pooled">合并</button><button data-v="standard">标准</button><button data-v="dr">扰动</button></div></nav>
<article><div class="head"><h2>截至所选时间，已拿到首球的比例</h2><div class="legend" id="legend"></div></div>
<p id="sample"></p><div id="chartBox"><svg class="chart" id="plot" role="img" aria-label="三种策略的累计胜率阶梯图" viewBox="0 0 970 238"></svg></div>
<div class="slides"><output id="clock"></output><input type="range" min="0" max="600" value="60" id="time" aria-label="选择金球时间，每格0.1秒">
<div class="right"><button data-sec="6">6 秒</button><button data-sec="8">8 秒</button><button data-sec="60">终局</button></div></div>
<p id="headline"></p></article>
<article><div class="ledger"><h2 id="cut"></h2><span class="hint">右侧三列始终显示终局数据</span></div>
<div class="scroll"><table><thead><tr><th>方案</th><th>已赢</th><th>已输</th><th>未决</th><th>终局胜率</th><th>较原 PPO / 95% 区间</th><th>接触警报局</th></tr></thead>
<tbody id="rows"></tbody></table></div><p id="readout"></p><p class="call" id="note"></p></article>
<footer>每个棋阵与对手须在全部方案、两种阵营都有效。曲线直接累计仿真首球事件，按 5 毫秒物理步记录。未决包含尚未出现首球、超时或同一物理步双方得分。首球胜率分母包含未决。<br>
独立确认的主要比较是合并双域的终局纯胜率。差值与区间单位为百分点，在各批次各域内按棋阵配对重采样 8,192 次。接触警报为仿真代理指标。开发数据与分域结果只用于探索。</footer></main>
<script>
const db=__DATA__, el=id=>document.getElementById(id), colors=['#156393','#cf6411','#008372'];
const names={ppo:'原 PPO',lane:'G3 侧翼',entry:'切入即退',push45:'推 0.45 秒',push90:'推 0.90 秒',push150:'推 1.50 秒',cap450:'4.5 秒截止',cap540:'5.4 秒截止',progress:'进展检查',visible:'可见性检查',align:'跟带微调',short_align:'短推微调'};
let source='combined',domain='pooled',arm=db.sel;
const str=(q,s=2)=>(q>0?'+':'')+q.toFixed(s),pct=(n,N)=>(100*n/N).toFixed(2)+'%';
const one=(tag,val)=>[...el(tag).querySelectorAll('button')].forEach(b=>b.setAttribute('aria-pressed',b.dataset.v===val));
function group(key,cb){for(const b of el(key).querySelectorAll('button'))b.onclick=()=>{cb(b.dataset.v);draw()}}
group('domain',v=>domain=v);group('source',v=>{source=v;arm=db.sel});
function line(values,n,x,y,max){
 let p='M'+x(0)+' '+y(0),cnt=0;
 for(const ms of values){if(ms>max)break;p+='H'+x(ms)+'V'+y(100*++cnt/n)}
 return p+'H'+x(max)
}
function draw(){
 const T=Number(el('time').value)*100, max=T<=12000?12000:60000, tick=max/6;
 one('source',source);one('domain',domain);
 el('arm').hidden=source!=='dev';
 if(!el('arm').options.length)for(const key of Object.keys(db.dev).slice(2))el('arm').add(new Option(names[key],key));
 el('arm').value=arm;
 const keys=['ppo','lane',arm],s=source==='dev'?db.devsum:db.summary,stats=s[domain];
 const data=keys.map(k=>{
  const z=db[source][k].filter((_,i)=>domain==='pooled'||i%2===Number(domain==='dr'));
  const n=z.reduce((a,b)=>a+b[0],0),wins=z.flatMap(f=>f[1]).sort((a,b)=>a-b),loss=z.flatMap(f=>f[2]);
  const w=wins.filter(t=>t<=T).length,l=loss.filter(t=>t<=T).length;
  return {n,wins,w,l,u:n-w-l,r:stats[k]}
 });
 const X=t=>+(55+879*t/max).toFixed(2),Y=q=>+(206-184*q/80).toFixed(2);
 let svg='<g font-size="13" fill="#597482">';
 for(let p=0;p<=80;p+=20)svg+='<path stroke="#e3eaed" d="M55 '+Y(p)+'H934"/><text x="42" y="'+(Y(p)+5)+'" text-anchor="end">'+p+'%</text>';
 for(let t=0;t<=max;t+=tick)svg+='<text x="'+X(t)+'" y="230" text-anchor="middle">'+t/1000+'s</text>';
 svg+='<rect x="'+X(T)+'" y="20" width="'+(934-X(T))+'" height="186" fill="#e9eef0" opacity=".46"/>';
 for(const [i,r] of data.entries())svg+='<path d="'+line(r.wins,r.n,X,Y,max)+'" stroke="'+colors[i]+'" fill="none" stroke-width="2.4" '+(i===1?'stroke-dasharray="7 4"':'')+'/>';
 svg+='<path stroke="#4a6574" stroke-width="1.4" d="M'+X(T)+' 13V206"/>';
 for(const [i,r] of data.entries())svg+='<circle cx="'+X(T)+'" cy="'+Y(100*r.w/r.n)+'" r="4.5" stroke="white" fill="'+colors[i]+'"/>';
 el('plot').innerHTML=svg+'</g>';
 el('legend').innerHTML=keys.map((k,i)=>'<span><i style="background:'+colors[i]+'"></i>'+names[k]+'</span>').join('');
 const sec=(T/1000).toFixed(1)+' 秒';
 el('clock').textContent=sec;el('cut').textContent=sec+' 时的逐局结果';
 el('sample').textContent='每方案 '+data[0].n+' 局　·　图示 '+(max/1000)+' 秒范围　·　拖动滑块或点选曲线区域';
 el('rows').innerHTML=data.map(({n,w,l,u,r},i)=>{
 const d=r.vs_ppo,interval=d?str(d.delta_pp)+' ['+d.ci_pp.map(q=>str(q)).join(', ')+']':'基准';
 return '<tr><td style="color:'+colors[i]+'">'+names[keys[i]]+'</td><td>'+w+'（'+pct(w,n)+'）</td><td>'+l+'</td><td>'+u+'</td><td>'+pct(r.wins,n)+'</td><td>'+interval+'</td><td>'+r.risky_games+'</td></tr>'
 }).join('');
 const a=data[2],b=data[0],diff=n=>n===0?'持平':(n>0?'多赢 ':'少赢 ')+Math.abs(n)+' 局';
 el('headline').textContent=sec+' 时，'+names[arm]+' 比原 PPO '+diff(a.w-b.w)+'。到终局，'+names[arm]+' 比原 PPO '+diff(a.r.wins-b.r.wins)+'。';
 el('readout').textContent=source==='dev'?'开发阶段比较十种改变退出或跟进方式的方案。先取纯胜最多者，平手时优先接触警报更少者。':'所选方案在横推阶段检查向己方推进的距离。0.60 秒内未达到 80 毫米时，交还原 PPO。';
 el('note').textContent=source==='dev'?'开发筛选会高估优胜方案。请切到独立确认查看复验。':'只使用仿真相机检测与本地记忆。即使没有额外退出，同逻辑对局也可能出现漂移，单局差值不能直接归因于换向。';
}
el('arm').onchange=ev=>{arm=ev.target.value;draw()};
el('time').oninput=draw;
for(const b of document.querySelectorAll('[data-sec]'))b.onclick=()=>{el('time').value=Number(b.dataset.sec)*10;draw()};
el('plot').onclick=e=>{const rect=el('plot').getBoundingClientRect(),max=Number(el('time').value)<=120?120:600;
 el('time').value=Math.round(Math.max(0,Math.min(1,((e.clientX-rect.left)*970/rect.width-55)/879))*max);draw()};
draw();
</script></html>"""


if __name__=="__main__":
    render()
