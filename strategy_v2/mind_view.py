"""Single-file opponent forecast explorer. CPU-only, replays held-out ONNX inputs."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import onnxruntime as ort
import torch

from strategy_v2.mind_features import ACTIONS, HORIZONS, DIRECTIONS
from strategy_v2.mind_net import labels

OUT=Path(__file__).resolve().parent/"results"/"mind"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(path,expected):
    if sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError(f"Stale source {path}")


def heldout():
    torch.set_num_threads(1)
    model=OUT/"model"
    meta=read(model/"fit.json")
    for key in ("mind_net.py","mind_features.py"):
        check(OUT.parents[1]/key,meta["sha256"][key])
    file=model/"opponent.onnx"
    check(file,meta["sha256"][file.name])
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=opts.inter_op_num_threads=1
    session=ort.InferenceSession(str(file),opts,providers=["CPUExecutionProvider"])
    cases=[]
    metrics=[]
    rivals=None
    for domain,tag in enumerate(("normal","randomized")):
        path=OUT/tag
        m=read(path/"manifest.json")
        check(path/"data.pt",m["sha_data"])
        assert meta["data"][tag]==m["sha_data"]
        assert list(ACTIONS)==m["arms"] and list(HORIZONS)==m["horizons"]
        if rivals is None:
            rivals=m["opponents"]
        assert rivals==m["opponents"]
        d=torch.load(path/"data.pt",weights_only=True,map_location="cpu")
        y,ok=labels(d)
        rows=torch.where(ok&((d["board"]-m["seed"])%8==0))[0]
        for i in rows.tolist():
            board=int(d["board"][i])
            tick=int(d["tick"][i])
            role=int(d["role"][i])
            side=i%2
            # Confirm color and filtering from the original unmasked index.
            assert i%m["worlds"]==2*(role*m["layouts"]+board-m["seed"])+side
            assert tick==m["times"][i//m["worlds"]]
            hist=d["history"][i:i+1].numpy()
            pred=session.run(["pred"],{"history":hist})[0][0]
            initial=d["initial"][i].numpy()
            truth=d["outcome"][i].numpy()
            classes=y[i,:,:,:5].argmax(-1).numpy()
            assert pred.shape==(6,3,13) and truth.shape==(7,3,9)
            assert np.isfinite(pred).all() and np.isfinite(truth).all()
            # Scene positions and model displacement in mm. Never invent an
            # unobserved ego trajectory. The rival's Y was stored relative to 1 m.
            init=np.rint((initial[:2]+[0,1])*1000.).astype(int)
            loc=np.rint((truth[:,:,:2]+[0,1])*1000.).astype(int)
            cmd=np.rint(truth[:,:,7:9]*1000.).astype(int)
            actual=np.concatenate([loc,classes[...,None],cmd],axis=-1)
            prob=np.rint(pred[:,:,:5]*1e5).astype(int)
            change=np.rint(pred[:,:,7]*1e5).astype(int)
            change[0,:]=-1 # No change loss on the base head.
            forecasts=np.concatenate([np.rint(pred[:,:,5:7]*1000.).astype(int)+init,
                                     pred[:,:,:5].argmax(-1)[...,None],change[...,None],prob],axis=-1)
            cases.append(dict(d=domain,b=board,t=tick,r=role,s=side,o=init.tolist(),
                              a=actual.tolist(),p=forecasts.tolist()))
            metrics.append((pred,classes))
    p=np.stack([x[0] for x in metrics])
    a=np.stack([x[1] for x in metrics])
    dif=a[:,1:6]!=a[:,:1]
    checks={"cmd_accuracy":(p[...,:5].argmax(-1)==a[:,:6]).mean((0,1)),
            "natural_accuracy":(p[:,0,:,:5].argmax(-1)==a[:,0]).mean(0),
            "change_rate":dif.mean((0,1)),
            "spontaneous_replay_change":(a[:,6]!=a[:,0]).mean(0),
            "change_brier":((p[:,1:,:,7]-dif)**2).mean((0,1))}
    for key,v in checks.items():
        np.testing.assert_allclose(v,meta["blind"][key],atol=1.e-5,rtol=0.)
    if len(cases)!=meta["blind"]["n"] or len(set(c["b"] for c in cases))!=meta["distinct_layouts"][2]:
        raise ValueError("Unexpected sample size")
    return dict(cases=cases,rivals=rivals,dirs=DIRECTIONS,horizons=[.15*t for t in HORIZONS],
                arms=ACTIONS,blind=meta["blind"],model_sha256=meta["sha256"][file.name])


def build():
    data=heldout()
    blob=json.dumps(data,ensure_ascii=True,separators=(",",":"),allow_nan=False)
    blob=blob.replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    dest=OUT/"opponent.html"
    dest.write_text(HTML.replace("__DATA__",blob),encoding="utf8")
    print(dest,len(data["cases"]),"held-out starts",dest.stat().st_size,"bytes")


HTML=r"""<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>推棋车 · 对手反应实验室</title>
<style>
:root{--ink:#172e43;--muted:#566c7e;--faint:#e5ebf0;--sea:#007d76;--blue:#3b61ce;--red:#b96122;--plum:#7446a0;--paper:#f2f5f8}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--paper);font:14px/1.55 "Microsoft YaHei","PingFang SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1460px;margin:auto;padding:23px clamp(12px,3.2vw,48px) 28px}
header,.row,.spread,.legend,.filters,.choice{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.spread{justify-content:space-between}
h1,h2,h3,p{margin:0} h1{font-size:26px;letter-spacing:.05em}h2{font-size:17px}h3{font-size:14px}
p,.note,small,footer{font-size:12px;color:var(--muted)}
small{display:block}
.code{font:600 12px Consolas,monospace;letter-spacing:.12em;color:var(--sea)}
.stamp{border:1px solid #c7d9dc;background:#e6f2f0;color:#126760;border-radius:6px;padding:6px 10px;font-size:12px}
.panel{padding:16px 19px;border:1px solid #dbe4ed;border-radius:13px;background:white;box-shadow:0 3px 7px #36597405}
.filters{margin-top:17px;padding:12px 16px;gap:7px}
.filters label{font-size:12px;color:var(--muted)}
select,button{appearance:auto;font:inherit;color:inherit;border:1px solid #d8e2eb;background:white;padding:7px 11px;border-radius:7px;cursor:pointer;min-height:36px}
button:hover,select:hover{background:#f2f9fc;border-color:#9abacb}
button[aria-pressed=true]{background:#18364e;color:white;border-color:#18364e}
button:focus-visible,select:focus-visible{outline:3px solid #76bdd0;outline-offset:2px}
#case{min-width:245px;max-width:100%;font-size:13px}
#filtersCount{margin-left:auto}
.numbers{display:grid;grid-template-columns:1.15fr 1fr 1fr 1fr;margin-top:12px;gap:12px}
.kpi{padding:12px 17px}
.kpi strong{display:block;font-size:24px;font-weight:650;line-height:1.3;letter-spacing:.01em}
.kpi b{font-size:12px;font-weight:500;color:var(--muted)}
.kpi:first-child{border-color:#b7dcd9;background:#edf8f6;color:#075955}
.section{display:grid;grid-template-columns:1.04fr 1fr;align-items:stretch;gap:12px;margin-top:12px}
.panel article,.section>*{min-width:0}
#court{display:block;width:100%;max-height:385px;margin:14px auto 10px;height:auto;border-radius:9px}
.legend{gap:7px 14px;font-size:12px}
.legend span{display:flex;align-items:center;gap:5px}
.legend i{display:inline-block;width:18px;border-top:3px solid}
.legend i.dash{border-top-style:dashed}
#scenario{font-weight:500;font-size:12px;color:var(--muted)}
#caption{margin-top:8px}
#clock button{min-width:70px}
.tactics{display:grid;grid-template-columns:repeat(3,1fr);gap:7px;margin:12px 0}
.tactics button{font-weight:600}
#callout{display:grid;grid-template-columns:1fr 1fr;gap:10px}
#callout>div{padding:10px 13px;border-radius:9px;background:#f1f4fb}
#callout>div:last-child{background:#eaf7f4}
#callout b{display:block;font-size:20px;font-weight:600;color:var(--blue)}
#callout strong{color:var(--sea);font-size:20px}
#bars{display:grid;gap:9px;margin:14px 0}
.bar{display:grid;grid-template-columns:70px 1fr 54px;align-items:center;gap:8px;font-size:13px}
.bar span:nth-child(3){text-align:right}
.track{height:8px;background:#edf1f5;border-radius:5px;overflow:hidden}
.track i{display:block;background:#a5b8ee;height:100%;border-radius:5px}
.top .track i{background:var(--blue)}
.top span{font-weight:600;color:var(--blue)}
#trajectory{display:flex;align-items:center;justify-content:space-between;gap:4px;border-top:1px solid var(--faint);padding:12px 0 8px}
#trajectory button{font-size:13px;width:31%;padding:5px 6px}
#trajectory small{color:inherit;opacity:.8}
#drift{border-top:1px solid var(--faint);padding-top:10px;font-size:12px;color:var(--muted)}
#drift.drift{color:var(--red)}
.all{margin-top:12px}
.table-scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;text-align:right;font-size:13px;min-width:740px;margin-top:10px}
td,th{padding:8px;border-bottom:1px solid #ebeff3;white-space:nowrap}
th{color:var(--muted);font-size:12px;font-weight:500}
td:first-child,th:first-child{text-align:left}
tr.picked{background:#edf7f5}
td button{border:0;background:transparent;padding:0 6px;color:#14645e;min-height:25px}
td button:hover{background:#cee9e5}
.cl{color:var(--sea);font-weight:600}
.dim{color:var(--muted)}
.prob{display:flex;gap:6px;align-items:center;justify-content:flex-end}
.prob i{height:6px;width:77px;display:block;background:#e4ecf0;border-radius:6px}
.prob u{display:block;height:100%;background:#829de5;border-radius:6px}
.foot{margin:10px 0 0}
details{margin:12px 0}
summary{cursor:pointer;font-weight:600}
details p{margin-top:8px}
footer{word-wrap:break-word;overflow-wrap:anywhere}
@media(max-width:1000px){.section{grid-template-columns:1fr}.numbers{grid-template-columns:1fr 1fr}#filtersCount{margin-left:0}.panel{padding:13px}#court{max-height:450px}}
@media(max-width:560px){main{padding-top:13px}h1{font-size:21px}.panel{padding:12px}#case{width:100%}.filters select{max-width:100%}.kpi strong{font-size:20px}.tactics button{padding:7px 3px}.section,.numbers{gap:7px}#clock button{min-width:62px}.row{gap:6px}.stamp{display:none}.kpi b,.kpi small{font-size:11px}}
</style></head>
<body><main>
<header><div class="row"><div><div class="code">MIND　/　01　·　推棋车战术复盘</div><h1>我换个打法，对手会改主意吗？</h1></div></div>
<div class="row"><span id="count" class="stamp"></span><div id="clock" class="choice" role="group" aria-label="切换预测时距"></div></div></header>
<section class="panel filters">
<label for="domain">场地</label><select id="domain"><option value="">全部</option><option value="0">标准</option><option value="1">随机化</option></select>
<label for="role">对手</label><select id="role"><option value="">全部</option></select>
<button id="prev" title="上一个起点" aria-label="上一个起点">←</button>
<select id="case" aria-label="选择起点"></select>
<button id="next" title="下一个起点" aria-label="下一个起点">→</button>
<select id="jump" aria-label="按结果跳转"><option value="">查找下一例…</option><option value="hit">预判改变且实际改变</option><option value="miss">漏判改变</option><option value="false">误判改变</option><option value="drift">原样重放也变了</option></select>
<span id="filtersCount" class="note" aria-live="polite"></span>
</section>
<section class="numbers" id="kpis" aria-label="当前筛选范围统计"></section>
<section class="section">
<article class="panel">
<div class="spread"><h2>对手位置 · 同一起点分叉</h2><span id="scenario"></span></div>
<svg id="court" viewBox="0 0 900 600" role="img" aria-label="对手在赛场中的起点、预测位置与仿真位置"></svg>
<div class="legend"><span><i style="color:#007d76"></i>所选战术实测</span><span><i class="dash" style="color:#3b61ce"></i>所选战术预测</span><span><i style="color:#737e8c"></i>延续原打法</span><span><i class="dash" style="color:#ac6b27"></i>原样重放</span></div>
<div id="caption" class="note"></div>
</article>
<article class="panel">
<div class="spread"><h2>我方先做哪一步</h2><small id="hlabel"></small></div>
<div class="tactics" id="actions" role="group" aria-label="六种我方战术"></div>
<div id="callout"></div>
<div id="bars"></div>
<div class="spread"><h3>对手实际指令</h3><small>各观察点前 0.9 秒的平均指令</small></div>
<div id="trajectory"></div><div id="drift"></div>
</article>
</section>
<section class="panel all">
<div class="spread"><h2>六种战术横向比较</h2><small id="tableNote"></small></div>
<div class="table-scroll"><table><thead><tr><th>战术</th><th>预测最可能指令</th><th>实测指令</th><th>预测改变概率</th><th>实测改变</th><th>位置误差</th><th>样本改变率</th></tr></thead><tbody id="compare"></tbody></table></div>
<p class="foot">“改变”指对手在该战术下的平均指令类别与同一起点、同时距的原打法不同。样本改变率按当前场地和对手筛选计算。改变方向不一定改善赛果。</p>
</section>
<details class="panel"><summary>如何读图与复核数据</summary>
<p>每个起点都从同一段本车观察历史分叉。六种战术各续跑 4.8 秒，另将原打法重跑一次。网络输入为 8 个时间帧，每帧 32 项本地观测。测试集按布局完整留出，同一棋阵下的所有颜色、时点与对手都在同一分组。</p>
<p>所有场地都沿横轴翻转到己门在左，对方归位向右，进攻向左，纵向保持原场地方向。速度低于 0.10 m/s 归为停留，其他指令按绝对值较大的分量归类。指令是对方控制器发出的命令，受碰撞和延迟影响，未必等于实际位移。</p>
<p>起点和后续位置为仿真裁判读数，单位为毫米。网络预测相对位移，图中将它叠加到同一个裁判起点，仅供误差核验。折线连接离散观察点，点间仅作线性插值。没有完整路径、己车运动或棋子轨迹。预测落在场地外时，图形停在边界，数值保留原坐标。</p>
<p>改变概率来自单独的二分类输出头，并非两个最可能类别的差值。原打法自身是参照，未训练该头。跳转示例以超过 50% 为预测改变，仅用于查阅命中、漏判、误判。原样重放也可能因仿真漂移而改变指令。各分支和各时距相互关联，不能当作独立比赛。</p>
<p id="source"></p></details>
<footer id="hash"></footer>
</main>
<script type="application/json" id="records">__DATA__</script>
<script>"use strict";
const $=id=>document.getElementById(id), data=JSON.parse($("records").textContent), all=data.cases;
const tactics=["延续原打法","直接清棋","诱离门前","诱使回防","整带送分","反侧切入"];
const roles=["组合","守门","直攻","早压","追击","回防","诱离","诱回"];
const words=["停留","回防","进攻","上移","下移"], arrows=["·","→","←","↑","↓"];
const fixed=x=>x.toFixed(1), pct=x=>(x*100).toFixed(1)+"%", pc=x=>pct(x/100000);
const dname=x=>x===0?"标准":"随机化";
const dist=(a,b)=>Math.round(Math.hypot(a[0]-b[0],a[1]-b[1]));
const command=k=>arrows[k]+" "+words[k], count=(items,f)=>items.reduce((s,c)=>s+Number(f(c)),0);
const clock=k=>"+"+fixed(data.horizons[k])+" s";
const boards=items=>new Set(items.map(x=>x.b)).size;
const label=c=>[dname(c.d),"棋阵 "+c.b,roles[c.r],c.s?"我白":"我红",fixed(c.t*.15)+" s"].join(" · ");
const change=(c,i,h)=>c.a[i][h][2]!==c.a[0][h][2];
const colors=["#737e8c","#ac6b27","#3b61ce","#007d76"];
let pool=[], chosen=0, h=2, arm=2, rates=[];
function group(id,names,selected,click){
  $(id).replaceChildren();
  names.forEach((name,i)=>{
    let b=document.createElement("button");b.textContent=name;
    b.setAttribute("aria-pressed",String(i===selected));b.onclick=()=>click(i);$(id).append(b)
  })
}
function stats(){
  const n=pool.length;
  const acc=count(pool,c=>c.a[0][h][2]===c.p[0][h][2]);
  const drift=count(pool,c=>change(c,6,h));
  rates=tactics.map((_,j)=>count(pool,c=>change(c,j,h))/n);
  const yes=rates.slice(1).reduce((s,x)=>s+x,0)/5;
  const pred=pool.reduce((s,c)=>s+c.p.slice(1).reduce((r,x)=>r+x[h][3]/100000,0),0)/(5*n);
  const cards=[
    ["原打法指令预测命中率",pct(acc/n),acc+" / "+n+" 个起点"],
    ["五种变招实测改变率",pct(yes),Math.round(yes*n*5)+" / "+(n*5)+" 次比较"],
    ["模型平均改变概率",pct(pred),clock(h)+" · 五种变招等权"],
    ["原样重放改变率",(drift*100/n).toFixed(2)+"%",drift+" / "+n+" 个起点"]
  ];
  $("kpis").innerHTML=cards.map(([label,x,y])=>'<div class="panel kpi"><b>'+label+'</b><strong>'+x+'</strong><small>'+y+'</small></div>').join("");
  $("count").textContent=boards(pool)+" 个留出棋阵 · "+n+" 个起点";
}
function selectCases(){
  let d=$("domain").value,r=$("role").value;
  pool=all.filter(c=>(!d||c.d===+d)&&(!r||c.r===+r));
  const option=document.createDocumentFragment();
  pool.forEach((c,i)=>option.append(new Option(label(c),i)));
  $("case").replaceChildren(option);
  chosen=0;stats();paint()
}
function court(c){
  let svg='<rect width="900" height="600" rx="10" fill="#f2f6f9"/>';
  for(let x=75;x<900;x+=75)svg+='<path d="M'+x+' 0V600" stroke="#dee6ed"/>';
  for(let y=75;y<600;y+=75)svg+='<path d="M0 '+y+'H900" stroke="#dee6ed"/>';
  svg+='<rect x="1" y="1" width="898" height="598" rx="9" fill="none" stroke="#b3c5d4" stroke-width="3"/>';
  svg+='<path d="M450 0V600" stroke="#a7bac7" stroke-width="2" stroke-dasharray="9 6"/>';
  svg+='<rect x="2" y="210" width="118" height="180" fill="#e2eaf5" stroke="#94acbf"/><rect x="780" y="210" width="118" height="180" fill="#faebd9" stroke="#c9aa87"/>';
  svg+='<g font-size="19" fill="#5b7188" text-anchor="middle"><text x="61" y="198">己门</text><text x="839" y="198">对方门</text><text x="450" y="28">对方进攻 ←　　→ 对方回防</text></g>';
  const clamp=(x,m)=>Math.max(7,Math.min(x*.3,m-7));
  const pos=x=>[clamp(x[0],900),clamp(x[1],600)];
  const paths=[c.a[0],c.a[6],c.p[arm],c.a[arm]];
  paths.forEach((path,j)=>{
    let col=colors[j],pts=[c.o,...path.slice(0,h+1)].map(pos),dash=["","3 9","10 7",""][j];
    let coords=pts.map(p=>p.join(",")).join(" ");
    svg+='<polyline fill="none" points="'+coords+'" stroke="'+col+'" stroke-width="'+[8,5,5,5][j]+'" stroke-dasharray="'+dash+'" stroke-linejoin="round" stroke-linecap="round"/>';
    for(let i=1;i<pts.length;i++){
      const [x,y]=pts[i],r=(i===h+1?[16,13,10,7]:[8,7,5,4])[j];
      const tip=[tactics[0],"原样重放","模型预测","战术实测"][j]+" "+clock(i-1)+" · "+path[i-1].slice(0,2).join(" / ")+" mm";
      svg+='<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+(j===3?col:"none")+'" stroke="'+(j===3?"white":col)+'" stroke-width="'+(j===3?2:3)+'"><title>'+tip+'</title></circle>'
    }
  });
  const [x,y]=pos(c.o);
  svg+='<rect x="'+(x-7)+'" y="'+(y-7)+'" width="14" height="14" fill="#192f45" stroke="white" stroke-width="2"/>';
  const tx=Math.max(33,Math.min(x,865)),ty=y>70?y-30:y+45;
  svg+='<text x="'+tx+'" y="'+ty+'" fill="#1c3748" font-size="20" stroke="white" stroke-width="6" paint-order="stroke" font-weight="600" text-anchor="middle">起点</text>';
  $("court").innerHTML=svg;
}
function setH(i){h=i;stats();paint()}
function setA(i){arm=i;paint()}
function paint(){
  const c=pool[chosen], ref=c.a[0][h], repeat=c.a[6][h], actual=c.a[arm][h], p=c.p[arm][h];
  $("case").value=chosen;
  $("filtersCount").textContent=(chosen+1)+" / "+pool.length;
  group("clock",data.horizons.map((v,i)=>clock(i)),h,setH);
  group("actions",tactics,arm,setA);
  $("scenario").textContent=label(c);
  $("hlabel").textContent="观察到 "+fixed(c.t*.15+data.horizons[h])+" 秒";
  court(c);
  $("caption").textContent="起点 ("+c.o.join(", ")+")　预测 ("+p.slice(0,2).join(", ")+")　实测 ("+actual.slice(0,2).join(", ")+") mm。线段仅连接离散观察点，未记录点间真实路径。";
  $("callout").innerHTML='<div><small>预测最可能指令</small><b>'+command(p[2])+'</b><small>实测 '+command(actual[2])+'</small></div><div><small>相对原打法改变概率</small><strong>'+(arm?pc(p[3]):"参照组")+'</strong><small>'+(arm?(change(c,arm,h)?"实测已改变":"实测未改变"):"原打法是比较起点")+'</small></div>';
  $("bars").innerHTML=words.map((name,i)=>'<div class="bar '+(i===p[2]?"top":"")+'"><span>'+command(i)+'</span><div class="track"><i style="width:'+pc(p[i+4])+'"></i></div><span>'+pc(p[i+4])+'</span></div>').join("");
  $("trajectory").replaceChildren();
  for(let i=0;i<3;i++){
    const v=c.a[arm][i],b=document.createElement("button");
    b.setAttribute("aria-pressed",i===h);
    b.innerHTML="<small>"+clock(i)+"</small>"+command(v[2]);
    b.title="平均指令 ("+v[3]+", "+v[4]+") mm/s";
    b.onclick=()=>setH(i);$("trajectory").append(b)
  }
  $("drift").textContent="原打法 "+command(ref[2])+"，原样重放 "+command(repeat[2])+"。两次位置相差 "+dist(ref,repeat)+" mm，指令类别"+(change(c,6,h)?"不一致。":"一致。");
  $("drift").classList.toggle("drift",change(c,6,h));
  $("tableNote").textContent=clock(h)+"　·　点选战术名切换上图";
  $("compare").innerHTML=tactics.map((name,j)=>{
    const pred=c.p[j][h],truth=c.a[j][h],diff=change(c,j,h);
    let bar=j?'<div class="prob"><i><u style="width:'+pc(pred[3])+'"></u></i>'+pc(pred[3])+'</div>':"参照";
    return '<tr class="'+(j===arm?"picked":"")+'"><td><button data-k="'+j+'">'+name+'</button></td><td>'+command(pred[2])+'</td><td>'+command(truth[2])+'</td><td>'+bar+'</td><td class="'+(diff?"cl":"dim")+'">'+(!j?"—":diff?"改变":"相同")+'</td><td>'+dist(pred,truth)+' mm</td><td>'+(j?pct(rates[j]):"—")+'</td></tr>'
  }).join("");
  $("compare").querySelectorAll("button").forEach(b=>b.onclick=()=>setA(+b.dataset.k))
}
function shift(delta){chosen=(chosen+delta+pool.length)%pool.length;paint()}
function find(kind){
  for(let j=1;j<=pool.length;j++){
    const i=(chosen+j)%pool.length,c=pool[i],idx=arm||2;
    const yes=change(c,idx,h),called=c.p[idx][h][3]>50000;
    if(({hit:yes&&called,miss:yes&&!called,false:!yes&&called,drift:change(c,6,h)})[kind]){
      chosen=i;if(kind!=="drift")arm=idx;paint();return
    }
  }
  $("filtersCount").textContent="当前筛选和时距下没有该类起点"
}
$("domain").onchange=$("role").onchange=selectCases;
$("case").onchange=e=>{chosen=+e.target.value;paint()};
$("prev").onclick=()=>shift(-1);$("next").onclick=()=>shift(1);
$("jump").onchange=e=>{find(e.target.value);e.target.value=""};
roles.forEach((name,i)=>$("role").add(new Option(name,i)));
$("source").textContent="数据来自 normal 与 randomized 两组冻结分叉。按棋阵编号减该组起始种子后能被 8 整除来选留出组，再排除无效分支、死锁重开、非有限值及末帧无有效对车追踪的样本。共 "+boards(all)+" 个留出棋阵，"+all.length+" 个起点。上方四个统计卡按当前时距和筛选变化。";
$("hash").textContent="离线文件 · CPU ONNX Runtime 推理 · opponent.onnx SHA256  "+data.model_sha256;
selectCases();
if(location.hash==="#check"){
  function assert(ok){if(!ok)throw Error("failed UI audit")}
  const click=id=>$(id).click();
  for(let i=0;i<3;i++){
    $("clock").children[i].click();
    for(let j=0;j<6;j++){
      $("actions").children[j].click();
      assert(h===i&&arm===j&&$("compare").children.length===6&&$("bars").children.length===5);
      assert($("court").querySelectorAll("circle").length===4*(h+1));
      assert($("callout").textContent.includes(command(pool[chosen].a[j][i][2])))
    }
  }
  click("next");assert(chosen===1);click("prev");assert(chosen===0);
  $("compare").querySelector('[data-k="2"]').click();assert(arm===2);
  find("drift");assert(change(pool[chosen],6,h));
  $("trajectory").children[0].click();assert(h===0);
  $("domain").value="1";$("role").value="4";selectCases();
  assert(pool.length>0&&pool.every(c=>c.d===1&&c.r===4));
  document.body.dataset.verified="passed";
}
</script></body></html>"""
if __name__=="__main__":
    build()
