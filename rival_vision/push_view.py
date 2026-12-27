"""Self-contained two-pane playback of a fixed synthetic observation sequence."""
from argparse import ArgumentParser
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path

import cv2

from hardware_v3.stop.log import check
from . import contact_view as cv, push_memory as pm

ROOT = pm.ROOT
METHODS = {
    "stock": ["原策略记忆", "使用当拍策略实际收到的有效棋子记忆槽。"],
    "hold": ["保留检测位置", "保留这一帧检出的棋子位置，不跟踪漏检目标。"],
    "translate": ["检测随车平移", "把本次曝光以来的自车位移加到每个检测位置。"],
    "free": ["仅初始棋阵", "用首次检测初始化，后续只按里程计重放推板碰撞。"],
    "all": ["所有检测校正", "按里程计重放碰撞，用后续所有检测尝试校正位置。"],
    "full": ["完整覆盖校正", "重放碰撞，只用整枚落入单相机标定区的后续检测校正。"],
    "low_mu": ["低摩擦", "完整覆盖校正，预测器中棋子地面摩擦系数减小 25%。"],
    "high_mu": ["高摩擦", "完整覆盖校正，预测器中棋子地面摩擦系数增大 25%。"],
    "under": ["里程偏小", "完整覆盖校正，预测器中自车位移缩小 5%。"],
    "over": ["里程偏大", "完整覆盖校正，预测器中自车位移放大 5%。"],
}


def overlay(pos, target, group):
    # Return the very same greedy matches as contact_view.centers. Only replace
    # the text labels on temporary copies so we can retrieve the original index.
    numbered = [dict(p, team="index", kind=str(i)) for i,p in enumerate(pos)]
    matches, extra = cv.centers(numbered, target)
    ids, errors = {}, []
    for disk, match in enumerate(matches):
        if match["pred"] is not None:
            index = int(match["pred"].split("_")[1])
            ids[index] = disk
            errors.append(match["error"])
    check(extra == len(pos)-len(ids), "estimate used twice")
    return dict(points=[[p["x"], p["y"], ids.get(i)] for i,p in enumerate(pos)],
                hits=len(ids), first=len(group.intersection(ids.values())),
                extra=extra, mean=cv.stats(errors)["mean"])


def camera_images(world, state, capture):
    check(state["own_mm"] == capture["odom_mm"], "camera pose mismatch")
    views = world.draw(state, state["ms"]/1000)
    images = {}
    for key in ("front", "rear"):
        image = views[key]
        check(sha256(image.tobytes()).hexdigest() == capture["image_sha256"][key],
              "camera pixels differ from the recorded exposure")
        ok, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        check(ok, "PNG encoder failed")
        images[key] = "data:image/png;base64," + b64encode(png).decode("ascii")
    return images


def payload(root=ROOT):
    cv2.setNumThreads(1)
    raw = (root/"contact_red.json").read_bytes()
    data = json.loads(raw)
    audit = json.loads((root/"contact_red_audit.json").read_bytes())
    report = json.loads((root/"push_memory.json").read_bytes())
    digest = sha256(raw).hexdigest()
    check(report["input_sha256"] == audit["input_sha256"] == digest and
          report["source"] == audit["source"] == "synthetic" and
          report["sent_frames"] == audit["sent_frames"] == 0, "unexpected source")
    check(dict(input_sha256=digest, **cv.audit(data)) == audit, "changed contact audit")
    check(pm.evaluate(raw) == report, "changed prediction archive")
    check(set(report["scores"]) == set(METHODS) and len(report["frames"]) == 17, "wrong trial set")
    world = cv.ContactScene()
    reference = data["reference"]
    check(world.pieces == reference["initial_mm"] and world.labels == reference["labels"],
          "different chess artwork")
    frames = []
    group = set(audit["first_plate_disks"])
    for i, (frame, row) in enumerate(zip(report["frames"], audit["rows"], strict=True)):
        start, end = reference["snapshots"][2*i:2*i+2]
        image = data["record"]["moving_samples"][i]["exposure"]
        check(frame["ms"] == end["ms"] == start["ms"]+100 == row["decision_ms"] == 150*(i+1)
              and start["ms"] == row["exposure_ms"]
              and image["sensor_ns"] == cv.m.BEGIN+start["ms"]*cv.m.MS, "incorrect frame time")
        methods = {k:overlay(frame["positions"][k], end, group) for k in METHODS}
        kin = data["record"]["rows"][i+1]["policy_execution"]["plan"]["opp_kin"]
        frames.append(dict(t=end["ms"], exposure=start["ms"], own=end["own_mm"],
            truth=end["xy_mm"], prior=start["xy_mm"], rival=end["rival_mm"],
            estimate=kin[:2] if row["planning_rival_error_mm"] is not None else None,
            fix=row["rival_error_mm"] is not None, rivalError=row["planning_rival_error_mm"],
            covered=sum(d["covered"] for d in row["discs"]),
            firstSeen=sum(d["exposure_error_mm"] is not None for d in row["discs"] if d["disk"] in group),
            images=camera_images(world, start, image), methods=methods))
    return dict(frames=frames, scores=report["scores"], names=METHODS, group=sorted(group),
                first=audit["first_plate_ms"], sha=digest)


def page(root=ROOT):
    encoded = json.dumps(payload(root), allow_nan=False, separators=(",", ":"),
                         ensure_ascii=False).replace("<", r"\u003c")
    return TEMPLATE.replace("/*payload*/{}", encoded)


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>碰棋后的 100 毫秒 · 双摄复盘</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef3f3;color:#152e3c;font:15px/1.55 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{margin:auto;max-width:1250px;padding:22px 26px 36px}h1,h2,p,figure{margin:0}h1{font-size:clamp(23px,3vw,32px);line-height:1.35}h2{font-size:17px}
small,.hint,p{font-size:13px;color:#4e6976}.eyebrow{font-size:12px;letter-spacing:.1em;color:#25665f;font-weight:650;margin-bottom:4px}
header,.bar,.buttons,.legend,.stamp{display:flex;align-items:center;gap:10px;flex-wrap:wrap}header,.bar{justify-content:space-between}
section,article{background:#fff;border:1px solid #d7e3e4;border-radius:14px;padding:15px 18px;min-width:0}
.tag,.phase{background:#dbefe9;color:#135d53;border-radius:6px;padding:5px 10px;font-size:13px;font-weight:600}.phase{color:#8e471d;background:#fff0dc}
button,select{color:inherit;background:#fff;padding:7px 11px;border:1px solid #b8c9cf;border-radius:7px;cursor:pointer;font:inherit;font-size:14px}
button:hover,select:hover{background:#e6f3f3}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #e79b45;outline-offset:2px}
#play{background:#075c61;color:#fff;border-color:#075c61;min-width:110px}button:disabled{opacity:.45;cursor:default}
.clock{margin:15px 0 12px}.controls{margin-top:11px}input[type=range]{min-width:120px;flex:1;cursor:pointer;accent-color:#096e71}
.stamp b{font:700 22px Consolas,monospace}.stamp .arrow{color:#087474;font-weight:700}.stamp span{font-size:13px}
.jumps{gap:6px;margin-top:11px}.jumps button{font-size:12px;padding:4px 9px;background:#f6f9fa}.jumps button[aria-current=true]{background:#d9edec;color:#064e55;border-color:#8cc0bd}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.board{display:block;width:100%;border-radius:9px;background:#102d39;margin:10px 0}
.legend{gap:6px 15px;font-size:13px;color:#344f5d}.legend b{font-size:18px;vertical-align:-1px}.key{margin:0 1px 10px}
.method{padding:0 2px;min-height:42px;margin-top:6px}.method b{font-family:Consolas,monospace;color:#244452}
.side{display:inline-block;font-weight:700;font-size:13px;letter-spacing:.05em;color:#136864}
.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:4px;text-align:center}.metrics span{font-size:12px;color:#536f79}.metrics b{display:block;font:700 20px/1.45 Consolas,monospace}
.metrics>div+div{border-left:1px solid #e2ebec}.camera{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin:12px 0}
img{display:block;width:100%;aspect-ratio:5/3;object-fit:contain;border-radius:7px;background:#102d39}figcaption{font-size:12px;color:#506977;text-align:center;margin-top:5px}
.info{margin-top:14px}.explain{border-top:1px solid #e2ebec;padding-top:10px;margin-top:10px}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:13px}th,td{text-align:right;border-bottom:1px solid #e1ebed;padding:6px 5px}
td:first-child,th:first-child{text-align:left}th{color:#53717c;font-weight:500}.tablewrap{overflow-x:auto;margin:9px 0}
td button{font:inherit;border:0;background:none;padding:0;color:#075c61;text-decoration:underline;text-underline-offset:3px}
tr.a{background:#f1f5f8}tr.b{background:#e2f4ef}tr.both{background:#e2f4ef}
footer{margin-top:15px}footer p+p{margin-top:6px}code{word-break:break-all;font-size:12px}
@media(max-width:850px){main{padding:14px}.grid{grid-template-columns:1fr}.stamp{gap:6px}.stamp b{font-size:18px}.method{min-height:0}section,article{padding:12px}.controls input{order:4;min-width:100%}}
@media(max-width:480px){.legend{font-size:12px;gap:4px 8px}.metrics span{font-size:11px}.metrics b{font-size:17px}.stamp b{font-size:16px}.stamp .arrow{display:none}.stamp{font-size:12px}.controls{gap:5px}#play{min-width:93px}}
</style></head>
<body><main>
<header><div><div class="eyebrow">赛题一　 /　红方 · 金球　 /　双摄回放</div>
<h1>碰棋后的 100 毫秒，棋子在哪里？</h1></div>
<span class="tag">合成画面　·　仅离线评估　·　未发车</span></header>
<section class="clock">
<div class="bar"><div class="stamp"><span>双摄曝光</span><b id="exposure"></b><span class="arrow">── 100 ms →</span>
<span>策略决策</span><b id="when"></b><span class="phase" id="phase"></span></div><small id="index"></small></div>
<div class="buttons controls"><button id="play">播放 ×0.25</button><button id="back" aria-label="上一拍">−150 ms</button>
<input id="slider" type="range" min="0" max="16" step="1" value="5" aria-label="决策时刻">
<button id="next" aria-label="下一拍">+150 ms</button></div>
<nav id="jump" class="buttons jumps" aria-label="关键帧"></nav></section>
<div class="bar key"><div class="legend"><span><b style="color:#336577">◯</b> 决策时真值</span><span><b style="color:#ad571a">◯</b> 首触五枚</span>
<span><b style="color:#087660">●</b> 匹配估计</span><span><b style="color:#bb3b46">×</b> 未匹配估计</span><span>虚线从曝光位置指向决策位置</span></div>
<label class="hint">视图　<select id="zoom"><option value="local">推板近景</option><option value="field">全场</option></select></label></div>
<div class="grid">
<article><div class="bar"><span class="side">A　对照</span><select aria-label="左图方法" id="left"></select></div>
<p id="descA" class="method"></p><div id="panelA"></div></article>
<article><div class="bar"><span class="side">B　比较</span><select aria-label="右图方法" id="right"></select></div>
<p id="descB" class="method"></p><div id="panelB"></div></article>
</div>
<div class="grid info"><article><div class="bar"><h2>同一拍的双摄原图</h2><small id="imageTime"></small></div>
<div class="camera"><figure><img id="front" alt="前摄曝光图像"><figcaption>前摄 · 对手方向　320 × 192</figcaption></figure>
<figure><img id="rear" alt="后摄曝光图像"><figcaption>后摄 · 推棋方向　640 × 360</figcaption></figure></div>
<p id="observation"></p><p id="opponent" class="explain"></p><p class="explain">相机画面依照曝光时刻重绘，逐张核对原始像素摘要。上图在 100 ms 后按决策时刻评分，两时刻的棋位可能不同。</p></article>
<article><div class="bar"><h2>各方法的位置匹配数</h2><select aria-label="统计时间范围" id="scope">
<option value="after">首触后 · 12 拍</option><option value="before">首触前 · 4 拍</option><option value="straddling">跨首触 · 1 拍</option><option value="now">仅当前拍</option></select></div>
<div class="tablewrap"><table><thead><tr><th>点方法名切换 B</th><th>全部</th><th>首触五枚</th><th>多余</th><th>均误差 mm</th></tr></thead><tbody id="table"></tbody></table></div>
<p>按决策时刻一对一匹配，中心距离不超过 25 mm。分母为棋子出现次数，误差只统计匹配成功的估计。多余项指没匹配到真值的估计点。</p></article></div>
<footer><p>锁航车宽 294 mm。场地向右为 +X，向下为 +Y。橙圈标记首次接触的同五枚棋，编号仅用于事后核对。全场视图另以白框表示对手真值、虚框表示策略搜索中的对手估计。</p>
<p>所有方法共用原策略跑出的同一条车辆轨迹，替代估计未接回控制。里程为理想仿真读数，碰撞参数来自同类模型，片段只有一个棋阵。这里比较位置估计，不能推出实车精度、比分或胜率。</p>
<p>← → 逐拍　·　空格播放或暂停　·　原始记录 SHA-256　<code id="digest"></code></p></footer>
</main><script>
const data=/*payload*/{};
const $=id=>document.getElementById(id),slider=$("slider"),left=$("left"),right=$("right"),scope=$("scope"),zoom=$("zoom");
const keys=Object.keys(data.names),frames=data.frames;
const jumps=[[0,"首次有图"],[4,"跨首次接触"],[5,"接触后首拍"],[13,"对手首拍断更"],[16,"最后一拍"]];
let timer=null;
const mm=v=>v==null?"—":v.toFixed(1);
const point=p=>p[0]+","+p[1];
function board(f,p,wide){
 const [x,y]=f.own,[x0,y0,w,h]=wide?[-100,-50,3660,2100]:[x-590,y-270,940,540];
 const font=wide?58:17,scale=wide?2:1;
 const inside=([a,b])=>a>=x0&&a<=x0+w&&b>=y0&&b<=y0+h;
 const text=(a,b,v,color,size=font,anchor="middle")=>'<text x="'+a+'" y="'+b+'" fill="'+color+'" font-size="'+size+'" font-weight="600" text-anchor="'+anchor+'">'+v+'</text>';
 const circle=(a,b,r,fill,stroke,d)=>'<circle cx="'+a+'" cy="'+b+'" r="'+r+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="'+d+'"/>';
 const rect=(a,b,c,d,fill,color,t,style="")=>'<rect x="'+a+'" y="'+b+'" width="'+c+'" height="'+d+'" fill="'+fill+'" stroke="'+color+'" stroke-width="'+t+'" '+style+'/>';
 let s='<svg class="board" viewBox="'+[x0,y0,w,h].join(" ")+'" role="img" aria-label="决策时刻的真值和棋子估计"><title>决策 '+f.t+' ms，匹配 '+p.hits+' 枚</title>';
 const step=wide?500:100;
 for(let a=0;a<=3000;a+=step)s+='<path d="M'+a+' 0v2000" stroke="#25444e" stroke-width="'+scale+'"/>';
 for(let b=0;b<=2000;b+=step)s+='<path d="M0 '+b+'h3000" stroke="#25444e" stroke-width="'+scale+'"/>';
 s+=rect(0,0,3000,2000,"none","#7699a3",4*scale);
 for(const a of [0,2600])s+=rect(a,700,400,600,"#21515a","#477782",3*scale);
 if(wide){
   const [a,b]=f.rival;
   s+=rect(a-147,b-147,294,294,"#bdced31f","#eef3f3",10)+text(a,b-194,"对手","#eef3f3");
   if(f.estimate)s+=rect(f.estimate[0]-147,f.estimate[1]-147,294,294,"none","#94b4ff",14,'stroke-dasharray="32 16"');
   s+=text(200,1020,"己方门","#a7cacf")+text(2800,1020,"对方门","#a7cacf");
 }
 s+=rect(x-147,y-147,294,294,"#214d5d","#9ccad3",4*scale);
 s+=rect(x-147,y-147,6,294,"#ffb662","#ffb662",1);
 s+=text(x,y+(wide?16:-15),"红方本车","#fff",wide?51:25);
 if(!wide){
  s+=text(x,y+18,"294 mm","#b9d5df",21)+text(x,y+54,"推板在左侧","#ffc778",17);
  s+=text(x0+22,y0+34,"决策 "+f.t+" ms","#acc9d2",18,"start");
  s+=text(x0+22,y0+h-21,"向左推棋　−X","#acc9d2",17,"start");
  s+='<path d="M'+(x0+w-132)+' '+(y0+h-22)+'v6h100v-6" stroke="#a8c8d4" stroke-width="2" fill="none"/>';
  s+=text(x0+w-82,y0+h-29,"100 mm","#a8c8d4",15);
 }
 for(let j=0;j<f.truth.length;j++){
  const [a,b]=f.truth[j],first=data.group.includes(j),color=first?"#ffbd70":"#b1c8d0";
  s+='<g><title>仿真棋 '+j+'　('+Math.round(a)+', '+Math.round(b)+') mm</title>';
  s+=circle(a,b,33.5,first?"#6b4934":"#2c4e59",color,wide?6:3);
  if(!wide)s+=text(a,b-12,j,color,16);
  s+='</g>';
 }
 if(!wide)for(let j=0;j<f.truth.length;j++){
  const [a,b]=f.prior[j],[c,d]=f.truth[j];
  if(Math.hypot(a-c,b-d)>1){
   s+=circle(a,b,4,"none","#c0d2dc",1.8);
   s+='<polyline points="'+point([a,b])+' '+point([c,d])+'" stroke="#c0d2dc" stroke-width="2" stroke-dasharray="5 3"/>';
  }
 }
 for(const [a,b,j] of p.points){
   const r=wide?17:8;
   if(j===null){
    s+='<path transform="translate('+a+' '+b+')" d="M-'+r+' -'+r+'L'+r+' '+r+'M-'+r+' '+r+'L'+r+' -'+r+'" stroke="#ff7882" stroke-width="'+(wide?11:5)+'" stroke-linecap="round"/>';
   }else{
    const [c,d]=f.truth[j],e=Math.hypot(a-c,b-d);
    s+='<g><title>仿真棋 '+j+'　中心误差 '+e.toFixed(2)+' mm</title><path d="M'+a+' '+b+'L'+c+' '+d+'" stroke="#76f5ce" stroke-width="'+(wide?6:3)+'"/>';
    s+=circle(a,b,r,"#51ebbd","#0d3138",wide?4:2)+'</g>';
   }
 }
 const hidden=p.points.filter(q=>!inside(q)).length+f.truth.filter(q=>!inside(q)).length;
 if(hidden)s+=text(x0+w-18,y0+32,hidden+" 点在视窗外 · 切换全场","#ffbd70",17,"end");
 return s+'</svg>';
}
function metric(k,v){return '<div><span>'+k+'</span><b>'+v+'</b></div>'}
function pane(id,key,f){
 const p=f.methods[key];
 $("desc"+id).innerHTML="<b>"+key+"</b>　"+data.names[key][1];
 $("panel"+id).innerHTML=board(f,p,zoom.value==="field")+
  '<div class="metrics">'+metric("全部匹配",p.hits+"/"+f.truth.length)+metric("首触五枚",p.first+"/"+data.group.length)+metric("多余估计",p.extra)+metric("均误差 mm",mm(p.mean))+"</div>";
}
function scoreboard(f){
 $("table").innerHTML=keys.map(k=>{
   const p=f.methods[k],current=scope.value==="now",z=current?null:data.scores[k][scope.value];
   const all=current?p.hits+"/"+f.truth.length:z.all.hits+"/"+z.all.n;
   const first=current?p.first+"/"+data.group.length:z.first.hits+"/"+z.first.n;
   const extra=current?p.extra:z.all.extra,mean=mm(current?p.mean:z.all.matched_mm.mean);
   const cls=k===left.value?(k===right.value?"both":"a"):k===right.value?"b":"";
   return '<tr class="'+cls+'"><td><button data-key="'+k+'" title="'+k+'">'+data.names[k][0]+'</button></td><td>'+all+'</td><td>'+first+'</td><td>'+extra+'</td><td>'+mean+'</td></tr>';
 }).join("");
}
function draw(){
 const i=+slider.value,f=frames[i];
 $("when").textContent=f.t+" ms";$("exposure").textContent=f.exposure+" ms";
 $("index").textContent="第 "+(i+1)+" / "+frames.length+" 拍";
 $("phase").textContent=(f.t<=data.first?"首触前":f.exposure<=data.first?"跨首次接触":"首触后")+" · 首触 "+data.first+" ms";
 $("jump").innerHTML=jumps.map(([k,v])=>'<button data-i="'+k+'" aria-current="'+(i===k)+'">'+v+'　'+frames[k].t+' ms</button>').join("");
 $("back").disabled=i===0;$("next").disabled=i===frames.length-1;
 pane("A",left.value,f);pane("B",right.value,f);scoreboard(f);
 $("imageTime").textContent=f.exposure+" ms 曝光";
 $("front").src=f.images.front;$("rear").src=f.images.rear;
 $("observation").textContent="曝光时有 "+f.covered+" / "+f.truth.length+" 枚棋完整落在单个相机的标定区域内。首触五枚中检出 "+f.firstSeen+" 枚。";
 $("opponent").textContent=(f.fix?"本拍有新的对手定位。":"本拍没有新的对手定位。")+
    (f.rivalError==null?"搜索时没有可用的对手估计。":"决策时对手估计与同期真值相距 "+mm(f.rivalError)+" mm。");
}
function stop(){clearInterval(timer);timer=null;$("play").textContent="播放 ×0.25"}
function seek(i){slider.value=Math.max(0,Math.min(frames.length-1,i));draw()}
function step(i){stop();seek(+slider.value+i)}
$("play").onclick=()=>{
 if(timer!==null){stop();return}
 if(+slider.value===frames.length-1)seek(0);
 $("play").textContent="暂停";
 timer=setInterval(()=>{seek(+slider.value+1);if(+slider.value===frames.length-1)stop()},600);
};
$("next").onclick=()=>step(1);$("back").onclick=()=>step(-1);
$("jump").onclick=e=>{if(e.target.dataset.i!==undefined){stop();seek(+e.target.dataset.i)}};
$("table").onclick=e=>{if(keys.includes(e.target.dataset.key)){stop();right.value=e.target.dataset.key;draw()}};
slider.oninput=()=>{stop();draw()};
for(const el of [left,right,scope,zoom])el.onchange=()=>{stop();draw()};
document.onkeydown=e=>{
 if(e.target.matches("select,input,button"))return;
 if(e.code==="Space"){e.preventDefault();$("play").click()}
 if(e.key==="ArrowRight")step(1);if(e.key==="ArrowLeft")step(-1);
};
const options=keys.map(k=>'<option value="'+k+'">'+data.names[k][0]+' · '+k+'</option>').join("");
left.innerHTML=right.innerHTML=options;left.value="stock";right.value="full";
zoom.value="local";scope.value="after";slider.max=frames.length-1;
$("digest").textContent=data.sha;seek(5);
</script></body></html>
"""


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=ROOT/"push_view.html")
    parser.add_argument("--check", action="store_true", help="verify an existing page instead of writing")
    args = parser.parse_args()
    check(args.check or not args.out.exists(), "output exists")
    html = page()
    if args.check:
        check(args.out.read_text(encoding="utf8") == html, "viewer differs from current records")
    else:
        with args.out.open("x", encoding="utf8", newline="\n") as f:
            f.write(html)
    print(args.out, sha256(html.encode("utf8")).hexdigest())
