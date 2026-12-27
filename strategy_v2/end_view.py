"""Local explorer. Decision inputs are frozen; realized leaf data only for retrospective display."""
from strategy_v2.end_report import MODEL,OUT,digest,read
import torch
import numpy as np
import json

def display():
    audit=read(OUT/"audit.json")
    assert audit["model"]==digest(MODEL/"fit.json")
    z=np.load(MODEL/"decisions.npz",allow_pickle=False)
    valid=np.flatnonzero(z["ok"]&(z["board"]%10>=8))
    assert len(valid)==audit["holdout"]["n"]
    def histories(name):
        rows=[]
        for tag in ("train","random"):
            path=OUT/tag
            assert read(path/"manifest.json")["sha"]==digest(path/"tree.pt")
            v=torch.load(path/"tree.pt",map_location="cpu",weights_only=True)[name]
            rows.append(v.numpy())
        h=np.concatenate(rows)[valid,...,:256].reshape(len(valid),-1,8,32)
        return np.rint(h[:,:,:,:4]*[3000,1000,3000,1000]+[0,1000,0,1000]).astype(int)
    hx=histories("x")[:,0]
    hy=histories("y")
    data=[]
    for k,i in enumerate(valid):
        def value(key):
            return np.round(z[key][i].astype(float),4).tolist()
        a=int(z["first"][i])
        b=int(z["actual"][i])
        row=dict(board=int(z["board"][i]),team=int(z["side"][i]),rival=int((i//160)%8),
            h=hx[k].tolist(),h2=hy[k].tolist(),a=a,b=b,follow=z["second"][i].tolist(),
            q=value("q1"),r=value("q2"),p=value("change1"),p2=value("change2"),
            u=value("adv1"),u2=value("adv2"),d=z["cmd1"][i].argmax(-1).tolist(),
            e=z["cmd2"][i].argmax(-1).tolist(),first=z["oa"][i,:,0,0].tolist(),
            actual=z["mov1"][i].tolist(),actual2=z["mov2"][i].tolist(),won=z["win"][i].tolist(),
            score=z["score"][i].tolist(),reg=z["regular"][i,:,:,0].tolist(),points=z["points"][i,:,:,0].tolist())
        data.append(row)
    actual=sum(r["won"][r["a"]][r["b"]] for r in data)
    orig=sum(r["won"][0][0] for r in data)
    assert actual==audit["holdout"]["plans"]["full"]["won"] and orig==audit["holdout"]["plans"]["read"]["won"]
    t=read(OUT/"confidence.json")
    assert t["held_out"]==len(data)
    page=HTML.replace("/*TEMP*/",json.dumps([t[k]["t"] for k in ("1","2")]))
    page=page.replace("/*SCENES*/",json.dumps(data,separators=(",",":"))).replace("/*COUNT*/",str(len(data)))
    outfile=OUT/"review.html"
    outfile.write_text(page,"utf8")
    print(len(data),actual,orig,outfile.stat().st_size)
HTML="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>第 102 秒，换不换打法？</title>
<style>
*{box-sizing:border-box}body{font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;background:#f2f2eb;color:#142f36;margin:0}
main{width:min(1180px,95vw);margin:26px auto}section,nav,header,aside{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
header{justify-content:space-between}h1{font-size:clamp(26px,4vw,38px);margin:6px 0}h2{font-size:19px;margin:0 0 8px}
em{font-size:13px;font-style:normal;color:#076b63;letter-spacing:1.4px;font-weight:bold}
b{font-weight:660}p{margin:6px 0 16px}small,footer,#meta{color:#53666a;font-size:14px}
section{align-items:stretch;display:grid;grid-template-columns:0.98fr 1.26fr;margin:10px 0;gap:16px}
article{background:#fff;border:1px solid #d4dfd9;border-radius:17px;padding:16px;min-width:0}
button,select{font:inherit;color:inherit;padding:7px 12px;background:white;border:1px solid #c1d0ca;border-radius:10px;cursor:pointer}
button:hover{border-color:#008778}button.dark{background:#123d43;color:white}
input{width:100%;accent-color:#076b63;margin:12px 0}
#meta{margin-left:auto}#top{background:#123d43;color:#fff;padding:10px 16px;border-radius:12px}
table{text-align:right;width:100%;font-size:14px;font-variant-numeric:tabular-nums;border-collapse:collapse}
td,th{padding:9px 4px;border-bottom:1px solid #e7ece9}td:first-child,th:first-child{text-align:left}
th{font-size:13px;color:#476268}th.active,td.active,tr.active{background:#e3f4ec;color:#07524c}
svg{width:100%;display:block;margin:5px 0;border-radius:12px}#grid{text-align:center}
#grid button{padding:7px 4px;width:100%;font-size:14px;line-height:1.5}
#grid .user{outline:2px solid #dba642}#grid .model{border:2px solid #00695e}
.lose{background:#fff1ec}.win{background:#e1f4ec}.neutral{background:#f3f4f2}#summary,#hint{border-left:3px solid #108476;padding-left:12px;margin:12px 0 5px}
footer{padding:10px 4px 30px}#reset{margin-left:auto}strong{font-size:20px}
@media(max-width:860px){section{grid-template-columns:1fr}#meta{margin:0}article{padding:11px}th,td{padding:6px 2px}#grid button{font-size:13px}#reset{margin:0}}
</style>
<main><header><div><em>赛题一　/　终局策略复盘　/　独立留出棋阵</em><h1>第 102 秒，换不换打法？</h1></div><div id=top></div></header>
<p>每个起点都有九条真实跑完的仿真分支。点击任一格，查看当时的局部观测、预判和终局。</p>
<nav><select id=which aria-label=筛选><option value=all>全部局面</option><option value=save>换招挽回胜局</option><option value=loss>换招丢掉胜局</option><option value=change>对手变向</option><option value=gold>打进金球</option><option value=replan>不同开局选了不同后续</option></select><button id=prev>上一个</button><button class=dark id=next>下一个</button><span id=meta></span></nav>
<input type=range id=slide min=0 aria-label=样本序号>
<section><article><h2>我车看到了什么</h2><aside><span style="color:#00695e">● 我方</span><span style="color:#bf552d">● 对手</span>　<small>实线为最近约两秒的轨迹</small></aside>
<svg viewBox="0 0 600 400" id=field role=img aria-label=标准化局部观测></svg>
<aside><button id=first>102 秒</button><button id=second>111 秒</button><button id=reset>回到模型选择</button></aside>
<p id=hint></p><small>横轴统一为从己方到对方。对手方向按请求速度统计，横移正负沿场地 y 轴。位置来自局部估计，越界或缺失的点不绘制。</small>
</article><article><h2>九条分支的常规比分与最终胜负</h2>
<small>行是第 102 秒的动作，列是第 111 秒的动作。绿框为模型选择，金框为当前查看的分支。</small>
<table id=grid></table><div id=summary></div><h2 id=heading style="margin-top:17px"></h2>
<label><input type=checkbox id=calib checked style="width:auto">校准估胜率</label>　<small>只影响显示，胜差和选招沿用原始值。</small>
<table><thead><tr><th>方案</th><th>估胜率</th><th>调整后胜差</th><th>变向率</th><th>预判 / 实际</th></tr></thead><tbody id=rows></tbody></table>
<small>变向率是相对本次延续动作的预测。实际方向取出招后第 2.1～3.0 秒的平均请求速度。调整后胜差扣除模型分歧，超过 1.5 个百分点才换招。</small>
</article></section>
<footer>只显示九条分支都有效的留出局面。第 102 秒的估值考虑第 111 秒再选择，和单个终局比分含义不同。两路对手动作不同也可能源于接触数值波动。该页不能代替新棋阵的闭环检验。</footer></main>
<script>
const data=/*SCENES*/,$=k=>document.getElementById(k),dir=['停留','回防','进攻','向上','向下'],names=[['原计划','试探','清门'],['继续','清门','送棋']],rr=['压哨','BR3','PPO','突袭','BR2','影子防守','镜像','守门'];
const win=r=>r.won[r.a][r.b], rules={all:r=>true,save:r=>win(r)>r.won[0][0],loss:r=>win(r)<r.won[0][0],gold:r=>r.reg[r.a][r.b]<0,change:r=>r.actual[r.a]!==r.actual[0],replan:r=>new Set(r.follow).size>1};
let s=[],i=0,a=0,b=0,second=true,r;
const temp=/*TEMP*/;
function estimate(p){return $('calib').checked?1/(1+Math.exp(-Math.log(p/(1-p))/temp[+second])):p}
const pct=v=>(100*v).toFixed(1)+'%', result=p=>p===1?'胜':p===0?'负':'平';
function plot(){
 let h=second?r.h2[a]:r.h,z='<rect width="600" height="400" fill="#e9eee9"/><g stroke="#99ada6" fill="none"><path d="M300 0V400 M0 140H80V260H0 M600 140H520V260H600"/><circle cx="300" cy="200" r="58"/></g><text x="10" y="135" fill="#49605f">己方</text><text x="545" y="135" fill="#49605f">对方</text>';
 for(let j of [0,2]){let c=j?'#bf552d':'#00695e',prev=null;
 h.forEach((v,n)=>{let x=v[j]/5,y=v[j+1]/5;if(!(x>=0&&x<=600&&y>=0&&y<=400)){prev=null;return}
 if(prev)z+='<path d="M'+prev[0]+' '+prev[1]+'L'+x+' '+y+'" fill="none" stroke="'+c+'" stroke-width="5" opacity="'+(.2+n*.1)+'"/>';
 if(n===7)z+='<rect x="'+(x-29.4)+'" y="'+(y-29.4)+'" width="58.8" height="58.8" rx="6" fill="'+c+'" fill-opacity=".18" stroke="'+c+'" stroke-width="2"/><circle cx="'+x+'" cy="'+y+'" r="7" fill="'+c+'"/>';prev=[x,y]})}
 $('field').innerHTML=z;
}
function draw(){
 $('meta').textContent=(i+1)+' / '+s.length+'　棋阵 '+r.board+'　'+(r.team?'白方':'红方')+'　'+rr[r.rival];
 let html='<tr><th>先手 ↓</th>'+names[1].map(n=>'<th>'+n+'</th>').join('')+'</tr>';
 for(let u=0;u<3;u++){html+='<tr><th>'+names[0][u]+'</th>';for(let v=0;v<3;v++){
 let p=r.points[u][v],cls=(p===1?'win':p===0?'lose':'neutral')+(u===r.a&&v===r.b?' model':'')+(u===a&&v===b?' user':'');
 html+='<td><button class="'+cls+'" data-id="'+(3*u+v)+'">'+r.score[u][v].join(' ∶ ')+'<br>'+(r.reg[u][v]<0?'金球':'常规')+result(p)+'</button></td>'}
 html+='</tr>'}
 $('grid').innerHTML=html;
 $('summary').textContent='模型选择 '+names[0][r.a]+' → '+names[1][r.b]+'，最终'+result(r.points[r.a][r.b])+'。当前 '+names[0][a]+' → '+names[1][b]+'，最终'+result(r.points[a][b])+'。';
 $('first').className=second?'':'dark';$('second').className=second?'dark':'';
 let idx=second?b:a,values=second?r.r[a]:r.q,u=second?r.u2[a]:r.u,ch=second?r.p2[a]:r.p,pred=second?r.e[a]:r.d,truth=second?r.actual2[a]:r.actual;
 $('heading').textContent=(second?'111 秒 · '+names[0][a]+'之后':'102 秒 · 第一次比较');
 $('rows').innerHTML=names[+second].map((nm,j)=>'<tr class="'+(j===idx?'active':'')+'"><td>'+nm+'</td><td>'+pct(estimate(values[j]))+'</td><td>'+(j?pct(u[j]):'基准')+'</td><td>'+(j?pct(ch[j]):'—')+'</td><td>'+dir[pred[j]]+' / '+dir[truth[j]]+'</td></tr>').join('');
 let opt=['原计划','直攻','引离','逼回','送棋','换边'][r.first[1]]||'未触发';
 $('hint').textContent='本局试探分支实际采用'+opt+'。'+(truth[idx]===truth[0]?'所看分支与延续动作下，对手主方向相同。':'所看分支中，对手从延续时的'+dir[truth[0]]+'变为'+dir[truth[idx]]+'。');plot();
}
function load(j){i=(j+s.length)%s.length;r=s[i];a=r.a;b=r.b;$('slide').value=i;draw()}
function filter(){s=data.filter(rules[$('which').value]);$('slide').max=s.length-1;load(0)}
for(let el of $('which').options){let n=data.filter(rules[el.value]).length;el.disabled=n===0;el.textContent+=' · '+n}
$('which').onchange=filter;$('slide').oninput=e=>load(+e.target.value);$('next').onclick=()=>load(i+1);$('prev').onclick=()=>load(i-1);
$('first').onclick=()=>{second=false;draw()};$('second').onclick=()=>{second=true;draw()};$('reset').onclick=()=>load(i);
$('calib').onchange=draw;
$('grid').onclick=e=>{let el=e.target.closest('button');if(el){let k=+el.dataset.id;a=Math.floor(k/3);b=k%3;second=true;draw()}};
$('top').textContent=data.length+' 对　·　模型 '+data.reduce((n,x)=>n+win(x),0)+' 胜　·　原计划 '+data.reduce((n,x)=>n+x.won[0][0],0)+' 胜';
filter();document.body.dataset.ready='yes';
if(location.hash==='#check'){
 let before=$('rows').textContent;$('calib').click();if(before===$('rows').textContent||before.includes('NaN'))throw Error('temperature');$('calib').click();
 for(let el of $('which').options){if(el.disabled)continue;$('which').value=el.value;filter();$('next').click();$('prev').click();
 for(let j=0;j<9;j++){$('grid').querySelectorAll('button')[j].click();$('first').click();$('second').click();if(a*3+b!==j||$('rows').children.length!==3)throw Error(j)}}
 $('which').value='all';filter();if(s.length!==/*COUNT*/||$('field').innerHTML.includes('NaN'))throw Error();document.body.dataset.verified='ok';
}
</script></html>"""
if __name__=="__main__":display()
