"""Interactive comparison of recorded suffixes. All labels are added after inference."""
import json
import numpy as np
import torch
from strategy_v2.adapt_net import OUT,load,dataset
from strategy_v2.adapt_explain import engine,OLD,inputs
from strategy_v2.adapt_plan import LABELS
from strategy_v2.mind_net import cls


@torch.no_grad()
def records():
    inputs()
    torch.set_num_threads(2)
    net=load("cpu")
    d,ticks=dataset(("normal","random"),"cpu")
    idx=d["split"]==7
    x=d["tape"][idx]
    hx=d["history"][idx]
    logits,y=net.batch(x,ticks)
    prior=engine(OLD/"opponent.onnx")
    p=np.concatenate([prior.run(["pred"],{"history":z.numpy()})[0] for z in hx.flatten(0,1).split(1)])
    q=net.blend(y.flatten(0,1),torch.from_numpy(p)).reshape(*y.shape)
    rows=[]
    true=[]
    for name in ("normal","random"):
        raw=torch.load(OUT/name/"data.pt",map_location="cpu",weights_only=True)
        mask=raw["board"]%8==7
        true.extend(zip(raw["initial"][mask],raw["outcome"][mask],mask.nonzero().flatten()%2))
    assert len(true)==len(x)
    for i,(start,suffix,side) in enumerate(true):
        for j,t in enumerate(ticks.tolist()):
            if not d["valid"][idx][i,j]:continue
            actual=suffix[j]
            pos=actual[:,:,:2].numpy()
            pose0=start[j,:2].numpy()
            pos[:,:,1]+=1.
            pose0[1]+=1.
            b=int(d["board"][idx][i])
            me=x[i,t,:2].numpy()*np.array([3000.,1000.])+np.array([0.,1000.])
            obs=x[i,max(0,t-7):t+1,2:4].numpy()*np.array([3000.,1000.])+np.array([0.,1000.])
            yy=q[i,j].numpy()
            change=np.rint(100*yy[:,:,5]).astype(int)
            move=cls(actual[...,7:9]).numpy()
            assert np.array_equal(move,d["target"][idx][i,j,:,:,:5].numpy().argmax(-1))
            margins=actual[...,2]-actual[...,3]
            rows.append(dict(board=b,domain=int(b>=16710000),side=int(side),t=round(.3*t,1),
                opponent=LABELS[int(d["role"][idx][i])],me=np.rint(me).astype(int).tolist(),
                trail=np.rint(obs).astype(int).tolist(),start=np.rint(pose0*1000).astype(int).tolist(),
                point=np.rint(pos*1000).astype(int).tolist(),motion=move.tolist(),margin=margins.int().tolist(),
                pred=yy[:,:,:5].argmax(-1).tolist(),prob=change.tolist(),
                effect=np.rint(1000*np.stack([yy[2,:,8]-yy[2,:,10],yy[3,:,9]-yy[3,:,11]])).astype(int).tolist()))
    assert len(rows)==896 and sum(r["pred"][0][1]==r["motion"][0][1] for r in rows)==465
    return rows


def build():
    data=records()
    page=PAGE.replace("@@DATA@@",json.dumps(data,separators=(",",":"),allow_nan=False))
    (OUT/"review.html").write_text(page,"utf8")
    print(len(data),len(page))


PAGE="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>对手会改变主意吗 · 相同局面回放</title>
<style>
:root{color:#16344a;font-family:system-ui,"Microsoft YaHei",sans-serif;background:#eef3f4}*{box-sizing:border-box}
body{margin:0}main{max-width:1120px;margin:auto;padding:clamp(14px,3.8vw,46px)}small{font-weight:600;letter-spacing:.8px;color:#397071}
h1{font-size:clamp(24px,3vw,38px);margin:10px 0}p{line-height:1.65;font-size:15px;margin:9px 0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}section,article{border-radius:15px;padding:16px;background:white;margin:12px 0 0}
h2{font-size:18px;display:flex;justify-content:space-between;margin:0 0 10px}button,select{padding:7px 10px;background:#f9fbfc;border:1px solid #bdcbcf;color:#143642;border-radius:7px;font:inherit;font-size:14px}
nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap}button{cursor:pointer}button:hover{background:#d4eeee}
canvas{width:100%;border-radius:10px}input{width:100%;accent-color:#13786b;margin:15px 0 0}
.label{font-size:14px;color:#516a77}output{color:#007364;font-weight:650}.metrics{display:flex;flex-wrap:wrap;gap:12px;align-items:baseline}
.metrics b{font-size:21px}.warn{color:#aa4c21}#count{margin-left:auto}#explain{font-size:17px}
@media(max-width:620px){.grid{grid-template-columns:1fr;gap:0}article{padding:11px}}
</style>
<main><small>MINI MEC　/　对手反应实验</small><h1>同一盘棋，换个动作会怎样？</h1>
<p>从 896 个留出局面中，比较我方暂缓战术和主动出招时，对手接下来的移动。场上点位来自仿真，预测只用分叉前的车上观测。</p>
<section><nav>
<select id="act" aria-label="战术"><option value="2">侧翼引离</option><option value="3">逼回防守</option><option value="1">直接进攻</option><option value="4">推走棋带</option><option value="5">换边</option></select>
<select id="at" aria-label="观察时刻"><option value="0">1.2 秒</option><option value="1" selected>3.0 秒</option><option value="2">4.8 秒</option></select>
<select id="mode" aria-label="筛选"><option value="any">全部局面</option><option value="changed">对手改变方向</option><option value="better">改变方向且分差更优</option><option value="worse">改变方向但分差更差</option><option value="miss">基线方向预测错误</option><option value="repeat">相同动作重复也变向</option></select>
<button id="back">上一局</button><button id="next">下一局</button><b id="count"></b></nav>
<input type="range" id="idx" min="0" aria-label="局面序号"><p class="label" id="meta"></p>
<div class="metrics" id="stats"></div></section>
<div class="grid" id="panels">
<article><h2>暂缓战术 <output id="score0"></output></h2><canvas id="field0" width="720" height="480"></canvas><p id="txt0"></p></article>
<article><h2><span id="title1"></span><output id="score1"></output></h2><canvas id="field1" width="720" height="480"></canvas><p id="txt1"></p></article></div>
<section><p id="explain"></p><p class="label">深蓝方块为我车分叉时的位置估计，橙色圆环为对手起点，灰线为过去的车载追踪。青色数字点只标出 1.2、3、4.8 秒的对手位置，未插值中间运动。左右统一为向右进攻。比分为当时的分差，不等同于终局。</p>
<p class="label">方向指该时距最后 0.9 秒内对手请求速度的主方向。改变指令可能由避让、挤压或计算误差引起。筛选统计覆盖全部起点，包含平时不会主动使用这招的位置，不能当成胜率。重复实验只重跑暂缓战术。</p></section></main>
<script>
const data=@@DATA@@;
const $=id=>document.getElementById(id), names=["低速","回防","进攻","向上","向下"];
let i=0,rows=[],a=2,t=1;
const diff=r=>r.margin[a][t]-r.margin[0][t], changed=r=>r.motion[a][t]!==r.motion[0][t];
function filter(){
 a=+$("act").value;t=+$("at").value;const k=$("mode").value;
 rows=data.filter(r=>({any:true,changed:changed(r),better:changed(r)&&diff(r)>0,worse:changed(r)&&diff(r)<0,miss:r.motion[0][t]!==r.pred[0][t],repeat:r.motion[6][t]!==r.motion[0][t]})[k]);
 $("idx").max=Math.max(0,rows.length-1);show(0);
}
function show(j){
 $("panels").hidden=false;$("panels").style.display=rows.length?"grid":"none";
 $("count").textContent=rows.length?"":"无样本";$("stats").textContent="";$("meta").textContent="";$("explain").textContent="";
 if(!rows.length){$("explain").textContent="此组合没有符合条件的局面。";return}
 i=(j+rows.length)%rows.length;$("idx").value=i;
 const r=rows[i];$("count").textContent=(i+1)+" / "+rows.length;
 $("meta").textContent=(r.domain?"扰动":"标准")+"环境　棋阵 "+r.board+"　我方"+(r.side?"白":"红")+"　对手 "+r.opponent+"　比赛第 "+r.t+" 秒";
 $("title1").textContent=$("act").selectedOptions[0].textContent;
 $("stats").innerHTML=["变向","分差更优","分差更差"].map((s,k)=>'<span class="label">'+s+'</span><b>'+rows.filter(r=>[changed(r),diff(r)>0,diff(r)<0][k]).length+'</b>').join("");
 for(let z=0;z<2;z++){
 const b=z?a:0,c=$("field"+z).getContext("2d");
 c.setTransform(.24,0,0,.24,0,0);c.fillStyle="#15344b";c.fillRect(0,0,3000,2000);
 c.fillStyle="#255369";[0,2600].forEach(x=>c.fillRect(x,700,400,600));
 c.strokeStyle="#426278";c.lineWidth=5;c.beginPath();c.moveTo(1500,0);c.lineTo(1500,2000);c.stroke();
 c.strokeStyle="#92a4ab";c.lineWidth=10;c.beginPath();r.trail.forEach(([x,y],k)=>k?c.lineTo(x,y):c.moveTo(x,y));c.stroke();
 c.fillStyle="#78a3ff";c.fillRect(r.me[0]-147,r.me[1]-147,294,294);
 function dot([x,y],radius,col,filled){c.beginPath();c.arc(x,y,radius,0,Math.PI*2);c.fillStyle=c.strokeStyle=col;c.lineWidth=18;filled?c.fill():c.stroke()}
 dot(r.start,143,"#ffb27e",false);
 for(let u=0;u<=t;u++){const pos=r.point[b][u];dot(pos,u===t?105:73,u===t?"#70f5de":"#339992",true);
 c.fillStyle="#062432";c.font="bold 96px sans-serif";c.textAlign="center";c.textBaseline="middle";c.fillText(["1.2","3","4.8"][u],pos[0],pos[1])}
 const actual=r.motion[b][t],pred=r.pred[b][t];$("score"+z).textContent="分差 "+r.margin[b][t];
 $("txt"+z).textContent="预测"+names[pred]+"　实际"+names[actual];$("txt"+z).className=actual===pred?"":"warn";}
 $("explain").textContent="预计变向概率 "+r.prob[a][t]+"%。实测对手"+(changed(r)?"改变了方向":"方向未变")+"，分差比暂缓战术"+(diff(r)>0?"多 "+diff(r)+" 分":diff(r)<0?"少 "+(-diff(r))+" 分":"相同")+"。";
}
$("back").onclick=()=>show(i-1);$("next").onclick=()=>show(i+1);$("idx").oninput=()=>show(+$("idx").value);
for(const id of ["act","at","mode"])$(id).onchange=filter;filter();
if(location.hash==="#check"){for(const a0 of [1,2,3,4,5])for(const k0 of [0,1,2])for(const m0 of $("mode").options){
 $("act").value=a0;$("at").value=k0;$("mode").value=m0.value;filter();$("next").click();$("back").click();
 if(rows.length&&i!==0)throw Error("index");}
 $("act").value=2;$("at").value=1;$("mode").value="any";filter();if(rows.length!==896)throw Error("size");
 document.body.dataset.verified="ok";document.body.dataset.ready="yes"}
</script></html>"""
if __name__=="__main__":build()
