"""Self-contained CAD validation viewer. Only original synthetic BGR and measured predictions."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import cv2
import numpy as np
from .infer import GroundDetector
from .evaluate import inverse
from .scenes import ROOT,OUT


def build():
    cv2.setNumThreads(1)
    file=ROOT/"cache"/"cad.npz"
    manifest=json.loads((ROOT.parent/"hardware_v3/bench/vision_holdout/manifest.json").read_text("utf8"))
    assert manifest["sha256"]==sha256(file.read_bytes()).hexdigest()
    with np.load(file) as z:
        ims,tags=z["images"],z["labels"]
    models=[GroundDetector(OUT/k,threshold=.45) for k in ("v1","paired_cut")]
    records=[]
    for i,(im,tag) in enumerate(zip(ims,tags)):
        image=base64.b64encode(cv2.imencode(".png",im)[1]).decode("ascii")
        outs=[]
        for model in models:
            dets=model.detect(im,"front",i*.05)
            if not dets:
                outs.append(None)
                continue
            d=dets[0]
            error=float(np.linalg.norm(inverse(d["contact_uv"],tag)-tag[8:10])) if tag[7] else None
            outs.append(dict(score=d["confidence"],uv=d["contact_uv"],box=d["bbox_xyxy"],error=error))
        records.append(dict(id=i,seed=int(tag[14]),kind="full" if tag[0] else "edge" if tag[7] else "empty",
                    uv=tag[1:3].tolist(),xy=tag[8:10].tolist(),image=image,results=outs))
    for i,expected in enumerate((116,125)):
        assert sum(r["kind"]=="full" and r["results"][i] is not None and
                   r["results"][i]["error"]<=150. for r in records)==expected
    dest=OUT/"viewer.html"
    dest.write_text(PAGE.replace("@@ROWS@@",json.dumps(records,separators=(",",":"),allow_nan=False)),encoding="utf8")
    print(len(records),dest.stat().st_size)


PAGE="""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mini 麦轮车 · 定位复盘</title>
<style>
*{box-sizing:border-box}body{font-family:system-ui,"Microsoft YaHei",sans-serif;margin:0;color:#152c37;background:#f1f5f6}
main{max-width:1160px;margin:auto;padding:clamp(14px,3vw,42px)}header{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
h1{font-size:clamp(22px,3vw,34px);margin:7px 0}small{font-size:13px;color:#467177}p{line-height:1.66;margin:9px 0}
section,article{padding:16px;background:white;border-radius:14px;margin-top:14px}
nav,footer{display:flex;gap:10px;align-items:center;flex-wrap:wrap}button,select{font:inherit;color:#173e50;border:1px solid #b0c8d0;background:white;padding:8px 13px;border-radius:8px;cursor:pointer}button:hover{background:#ddedee}
input{width:100%;accent-color:#00857c;margin:18px 0}canvas{max-width:100%;background:#163445;border-radius:9px;display:block}
#meta{margin-left:auto}.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}article{min-width:0}h2{font-size:18px;display:flex;justify-content:space-between;flex-wrap:wrap;margin:0 0 10px}
b{font-weight:650}output{font-size:16px;font-weight:650;color:#006f67}
.warn{color:#ac4d15}.note{color:#395866;font-size:14px}.key{padding:4px 8px;color:#004b58;background:#d5f4f1;border-radius:6px}
@media(max-width:690px){.grid{grid-template-columns:1fr}#meta{margin-left:0}}
</style></head><body><main><header><div><small>MINI MEC　 /　车载视觉实验</small><h1>车底中心定位复盘</h1></div><b class="key">240 张独立渲染图　·　相同阈值 0.45</b></header>
<p>同一装配体，不同角度、距离和表面颜色。左侧为初版，右侧补充门架外形训练。全幅图中，车心误差 ≤ 150 mm 的数量从 <b>116 / 176</b> 增至 <b>125 / 176</b>。</p>
<section><nav><label for="filter">查看</label><select id="filter">
<option value="any">全部图像</option><option value="better">只有第二版合格</option><option value="worse">只有第一版合格</option>
<option value="miss">第二版漏报或偏差过大</option><option value="false">空场或截边仍检出</option><option value="edge">车身截边</option><option value="empty">无对手</option></select>
<button id="prev">← 上张</button><button id="next">下张 →</button><b id="meta"></b></nav>
<input type="range" id="pos" min="0" value="0" aria-label="图像序号"><footer><span id="info"></span><span class="note">白色十字为真值，青色框和圆点为预测</span></footer></section>
<div class="grid"><article><h2>第一版 <output id="a"></output></h2><canvas width="960" height="576" id="left"></canvas><p class="note" id="ta"></p></article>
<article><h2>第二版 <output id="b"></output></h2><canvas width="960" height="576" id="right"></canvas><p class="note" id="tb"></p></article></div>
<p class="note">每张图独立检测，未使用跟踪器。摄像头按 240 mm 高度、31° 俯角建模。全幅误差采用已知相机参数反投影计算，包含棋子局部遮挡。截边和空场均需拒绝。150 mm 只用于模型对照，不保证安全距离。真实车身与赛场光照需要另测。</p>
</main><script>
const data=@@ROWS@@;
const $=id=>document.getElementById(id);
let rows=[],idx=0,epoch=0;
const good=(r,i)=>r.kind==="full"&&r.results[i]!==null&&r.results[i].error<=150;
function select(){
const key=$("filter").value;
rows=data.filter(r=>({any:true,better:!good(r,0)&&good(r,1),worse:good(r,0)&&!good(r,1),miss:r.kind==="full"&&!good(r,1),false:r.kind!=="full"&&!!r.results[1],edge:r.kind==="edge",empty:r.kind==="empty"})[key]);
$("pos").max=rows.length-1;show(0)}
function show(j){
 idx=(j+rows.length)%rows.length;const r=rows[idx],e=++epoch;$("pos").value=idx;
 $("meta").textContent=(idx+1)+" / "+rows.length+" 张";
 $("info").textContent="编号 "+(r.id+1)+"　"+({full:"完整车身",edge:"车身截边",empty:"无对手"})[r.kind]+(r.kind==="empty"?"":"　距光心地面投影 "+Math.round(Math.hypot(...r.xy))+" mm");
 const im=new Image();im.onload=()=>{if(e!==epoch)return;
 for(let i=0;i<2;i++){
 const p=r.results[i],ctx=$(i?"right":"left").getContext("2d"),o=$(i?"b":"a");
 ctx.setTransform(3,0,0,3,0,0);ctx.drawImage(im,0,0);ctx.lineWidth=1;
 if(p){const [l,t,rr,b]=p.box;ctx.strokeStyle="#25fff1";ctx.strokeRect(l,t,rr-l,b-t);ctx.beginPath();ctx.arc(...p.uv,4,0,2*Math.PI);ctx.stroke()}
 if(r.kind!=="empty"){const [x,y]=r.uv;for(const color of ["#153145","#ffffff"]){ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=color==="#ffffff"?1:2;ctx.moveTo(x-5,y);ctx.lineTo(x+5,y);ctx.moveTo(x,y-5);ctx.lineTo(x,y+5);ctx.stroke()}}
 o.textContent=r.kind==="full"?(p?Math.round(p.error)+" mm":"漏报"):(p?"误收":"已拒绝");o.className=(r.kind==="full"?good(r,i):!p)?"":"warn";
 $(i?"tb":"ta").textContent=p?"检测分数 "+p.score.toFixed(3)+"　车心像素 ("+p.uv.map(x=>x.toFixed(1)).join(", ")+")":"没有通过单帧检测与几何过滤";
 }
 document.body.dataset.ready=String(e)};im.src="data:image/png;base64,"+r.image}
$("filter").onchange=select;$("prev").onclick=()=>show(idx-1);$("next").onclick=()=>show(idx+1);
$("pos").oninput=()=>show(+$("pos").value);select();
if(location.hash==="#check"){for(const k of ["any","better","worse","miss","false","edge","empty"]){
 $("filter").value=k;select();if(rows.length!==({any:240,better:17,worse:8,miss:51,false:5,edge:32,empty:32})[k])throw Error(k);
 $("next").click();if(idx!==1)throw Error("next");$("prev").click();if(idx!==0)throw Error("prev")}
 $("filter").value="any";select();document.body.dataset.verified="ok"}
</script></body></html>"""


if __name__=="__main__":
    build()
