"""Portable inspection of the frozen paired lane scores. No camera or network needed."""
from base64 import b64encode
from hashlib import sha256
import json
import numpy as np
import cv2
from .lane_eval import ROOT, FONTS, make_bank, render, offers, TAGS, summarize

def build():
    cv2.setNumThreads(1)
    stats=json.loads((ROOT/"lanes.json").read_text("utf8"))
    raw=(ROOT/"lane_rows.json").read_bytes()
    assert sha256(raw).hexdigest()==stats["rows"]
    rows=json.loads(raw)
    for k,v in summarize(rows).items():assert v==stats[k]
    banks={f:make_bank(["C:/Windows/Fonts/"+f]) for f in FONTS}
    items=[]
    for r in rows:
        truth,imgs=render(r["seed"],banks[r["font"]])
        assert offers(truth).tolist()==r["true"]
        def enc(k):
            if r is rows[0]:
                assert np.array_equal(cv2.imdecode(np.fromfile(ROOT/("lanes_"+k+".png"),np.uint8),1),imgs[k])
            return b64encode(cv2.imencode(".jpg",imgs[k],[cv2.IMWRITE_JPEG_QUALITY,85])[1]).decode()
        items.append(dict(**r,images=[enc("near"),enc("front")]))
    page=HTML.replace("/*ROWS*/",json.dumps(items,separators=(",",":")))
    dest=ROOT/"lanes.html"
    dest.write_text(page,"utf8")
    print(len(items),dest.stat().st_size)

HTML="""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>哪一片值得推 · D54 离线复盘</title>
<style>
*{box-sizing:border-box}body{font:16px/1.55 system-ui,"Microsoft Yahei",sans-serif;background:#f4f5f2;color:#162e32;margin:0}
main{width:min(1080px,94vw);margin:30px auto}header,nav,footer,.line{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
header{justify-content:space-between}h1{font-size:clamp(25px,4vw,39px);margin:.25em 0;letter-spacing:1px}
small,p,footer{color:#536565}p{margin:4px 0 18px}b{font-weight:650}strong{font-size:25px;display:block}
.tag{color:#126b5f;font-weight:700;font-size:13px;letter-spacing:2px}
section{display:grid;grid-template-columns:1.25fr 1fr;gap:14px;margin:15px 0}
article,figure{margin:0;background:white;border:1px solid #d7dfda;border-radius:16px;overflow:hidden;min-width:0}
button,select{font:inherit;border:1px solid #b7c8c1;background:white;color:inherit;border-radius:9px;padding:8px 13px;cursor:pointer}
button:hover{border-color:#126b5f}button.main{background:#125f54;color:#fff}input{accent-color:#136c60;width:100%;margin:18px 0 5px}
#key{margin-left:auto;font-variant-numeric:tabular-nums}img{width:100%;display:block;aspect-ratio:16/9;object-fit:contain;background:#d6dad7}
figcaption{padding:15px 18px;display:flex;align-items:center;justify-content:space-between}article{padding:15px 16px}
table{font-size:15px;width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:13px 3px;border-bottom:1px solid #e2e8e4}
td:first-child,th:first-child{text-align:left}th{font-size:13px;color:#536565}tr:last-child{background:#e6f3ee}
#memo{border-left:4px solid #147363;padding-left:13px;margin:20px 0 4px;min-height:48px}footer{font-size:14px;margin:12px 0}
@media(max-width:830px){section{grid-template-columns:1fr}#key{margin:0}main{margin-top:15px}td{padding:9px 2px}}
</style>
<main>
<header><div><div class=tag>赛题一　/　白方　/　D54</div><h1>哪一片值得推？</h1></div><div><small>双路识字选中最优动作</small><strong>370 / 432</strong></div></header>
<p>一片九枚，白字加分，红字扣分。每个局面都可以选择左推、右推或放弃。对照使用同一对合成图。</p>
<nav><select id=filter aria-label=筛选结果><option value=all>所有局面</option><option value=better>双路识字挽回损失</option><option value=worse>双路识字反而更差</option><option value=bad>双路识字推到负分</option><option value=skip>双路识字选择不推</option></select>
<button id=prev>上一个</button><button class=main id=next>下一个</button><button id=jump>看最大损失</button><span id=key></span></nav>
<input id=index type=range min=0 value=0 aria-label=局面序号>
<section><figure><img id=view alt=当前局面合成输入><figcaption><span id=source></span><button id=swap>看主摄</button></figcaption></figure>
<article><table><thead><tr><th>识别方式</th><th>左估分</th><th>右估分</th><th>动作</th><th>实得</th></tr></thead><tbody id=rows></tbody></table><div id=memo></div></article></section>
<footer>估分含置信度。实得按整片全部进入得分区计算，最高分并列时任一最优动作都计对。图片为原场景重绘的 JPEG 预览，模型使用压缩前图像。无接触动力学和对手。本页完全离线。</footer>
</main>
<script>
const data=/*ROWS*/, $=id=>document.getElementById(id), keys=['no_patch','near','both','true'],labels=['原双摄','近摄识字','双路识字','真实分值'];
const names=['不推','左推','右推'],pick=a=>a.indexOf(Math.max(...a)),gain=(r,k)=>r.true[pick(r[k])],loss=r=>Math.max(...r.true)-gain(r,'both');
const rules={all:r=>true,better:r=>gain(r,'both')>gain(r,'no_patch'),worse:r=>gain(r,'both')<gain(r,'no_patch'),bad:r=>gain(r,'both')<0,skip:r=>pick(r.both)===0};
let cases=[],idx=0,cam=0;
function show(k){
 idx=(k+cases.length)%cases.length;
 const r=cases[idx];$('index').value=idx;$('key').textContent=(idx+1)+' / '+cases.length+'　·　'+r.seed;
 $('view').src='data:image/jpeg;base64,'+r.images[cam];$('source').textContent=(cam?'31° 主摄':'54° 近摄')+'　·　'+r.font;
 $('swap').textContent=cam?'看近摄':'看主摄';
 $('rows').innerHTML=keys.map((t,i)=>'<tr><td>'+labels[i]+'</td><td>'+r[t][1].toFixed(1)+'</td><td>'+r[t][2].toFixed(1)+'</td><td>'+names[pick(r[t])]+'</td><td>'+gain(r,t)+'</td></tr>').join('');
 $('memo').textContent='双路识字选择'+names[pick(r.both)]+'，整片得 '+gain(r,'both')+' 分。'+(loss(r)?'比最优少 '+loss(r)+' 分。':'达到本局面最优分值。');
}
function filter(){cases=data.filter(rules[$('filter').value]);$('index').max=cases.length-1;show(0)}
$('filter').onchange=filter;$('index').oninput=e=>show(+e.target.value);$('next').onclick=()=>show(idx+1);$('prev').onclick=()=>show(idx-1);
$('swap').onclick=()=>{cam=1-cam;show(idx)};$('jump').onclick=()=>show(cases.map(loss).indexOf(Math.max(...cases.map(loss))));
filter();document.body.dataset.ready='yes';
if(location.hash==='#check'){
 for(let k of Object.keys(rules)){$('filter').value=k;filter();$('jump').click();$('prev').click();$('next').click();$('swap').click();if(!cases.length||$('rows').children.length!==4)throw Error(k)}
 if(data.filter(r=>!loss(r)).length!==370||data.filter(rules.bad).length!==30||data.length!==432)throw Error('totals');
 cam=0;$('filter').value='all';filter();document.body.dataset.verified='ok';
}
</script></html>"""
if __name__=="__main__":build()
