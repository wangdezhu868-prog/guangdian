import {Stadium} from './stadium.js'
import {mark,colors} from './art.js'
import {Replay} from './replay.js'
import {Sound} from './sound.js'
import * as ui from './ui.js'

const $=s=>document.querySelector(s)
const $$=s=>[...document.querySelectorAll(s)]
const randomSeed=()=>crypto.getRandomValues(new Uint32Array(1))[0]%1000000000
const sound=new Sound()
const opts={sfx:true,music:false,volume:.65,quality:'high',tactic:false,intro:!matchMedia('(prefers-reduced-motion: reduce)').matches}
let config={seed:randomSeed(),red:'human',white:'tree',redMass:2200,whiteMass:2200,sealed:false}
try{
 Object.assign(opts,JSON.parse(localStorage.getItem('yf-options')||'{}'))
 const pref=JSON.parse(localStorage.getItem('yf-config')||'{}')
 if(ui.names[pref.red]&&ui.names[pref.white]) Object.assign(config,pref,{seed:randomSeed()})
}catch{}
function save(){
 try{localStorage.setItem('yf-options',JSON.stringify(opts));localStorage.setItem('yf-config',JSON.stringify(config))}catch{}
}
let arena,ws,latest=null,view=null,ready=false,frame=0,popup='',pending='',instant=false,restarting=false
let record=new Replay(),rate=1,roll=false,watch=false,prev=performance.now(),inGame=false
let toastTimer,fadeTimer,popTimer,lastInput='',lastTime=0,moving=null,mouse=null,timerText=''
const down=new Set()
const overlay=$('#overlay'),ctx=overlay.getContext('2d')
const names=['赤隼','霜狼']
const rows=$$('.telemetry')
const clock=s=>{let t=Math.max(0,Math.ceil(s));return String(Math.floor(t/60)).padStart(2,'0')+':'+String(t%60).padStart(2,'0')}
const opponent=()=>ui.modeOf(config)
function send(type,data={}){if(ws?.readyState===1)ws.send(JSON.stringify({type,...data}))}
function message(s){
 const t=$('#toast');t.textContent=s;t.style.opacity='1';clearTimeout(toastTimer);toastTimer=setTimeout(()=>t.style.opacity='0',2050)
}
function loading(s,fail=false){
 $('#load').hidden=false;$('#load p').textContent=s
 if(fail){$('#load span').style.display='none';if(!$('#retry'))$('#load div').insertAdjacentHTML('beforeend','<button id="retry" class="btn" data-do="reload">重新连接</button>')}
}
function controls(){
 $('.shuffle').disabled=Boolean(config.sealed)
 $('.shuffle').title=config.sealed?'裁判布棋，开赛揭罩':'重新随机布棋 (R)'
 $('#mode').textContent=ui.modes[opponent()]
 $('#redTitle').textContent=ui.modeTag(config,'red')
 $('#whiteTitle').textContent=ui.modeTag(config,'white')
 $('#speed').hidden=opponent()!==2
 $('.shortcuts').innerHTML=opponent()===2?'<button data-do="tactic"><kbd>T</kbd>战术分析</button><button data-do="camera"><kbd>C</kbd>视角</button>':opponent()===1?'<span class="keys"><kbd>WASD</kbd></span>红方 <kbd>← ↑ ↓ →</kbd>白方 <button data-do="camera"><kbd>C</kbd>视角</button>':
 '<span class="keys"><kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd></span>移动<kbd class="wide">Shift</kbd>慢推<button data-do="camera"><kbd>C</kbd>视角</button>'
}
function menu(id){
 clearTimeout(toastTimer);$('#toast').style.opacity='0'
 clearKeys()
 if(watch&&id){roll=false;replayBar()}
 if(id&&latest&&['playing','countdown'].includes(latest.status)&&!watch){
   pending=id;send('pause');return
 }
 const panel=$('#panel')
 popup=id;$('#veil').hidden=!popup
 if(!id){panel.replaceChildren();return}
 let html=''
 switch(id){
   case 'teams': html=ui.teams(config);break
   case 'settings':html=ui.settings(opts,arena.cameraMode);break
   case 'rules':html=ui.rules();break
   case 'pause':html=ui.pause(latest);break
   case 'judge':html=ui.judge(latest);break
   case 'result':html=ui.result(latest,config,record);break
   case 'quit':html=ui.pane('退出当前比赛？','END MATCH','<p>本场不会结算，将返回赛前布阵。</p><div class="buttons">'+ui.btn('back','取消')+ui.btn('lobby','确认退出','danger')+'</div>');break
   case 'loss':html=ui.pane('确认直接判负？','REFEREE','<p>判罚立即生效，本场将结束。</p><div class="buttons">'+ui.btn('back','取消')+ui.btn('confirmLoss','确认判负','danger')+'</div>');break
 }
 panel.innerHTML=html;panel.scrollTop=0
 if(id==='teams')updateMode()
}
function updateMode(){
 const i=ui.modeOf({red:$('#red').value,white:$('#white').value})
 $('#seedRow').hidden=$('#sealed').checked
 $('#seed').disabled=$('#sealed').checked
 $$('.options button').forEach((b,n)=>b.classList.toggle('on',i===n))
 $('#description').textContent=['练习模式 · 玩家控制指定一方，与电脑对战。','练习模式 · 红方使用 WASD，白方使用方向键。','赛题一 · 两车自主决策，支持 1×、2× 和 4× 观战。'][i]
}
function back(){
 if(popup==='result')return act('lobby')
 if(popup==='pause')return act('resume')
 if(popup==='loss')return menu('judge')
 menu(latest?.status==='paused'?'pause':'')
}
function applyOptions(){
 sound.configure(opts)
 $('[data-do=audio]').innerHTML=ui.icon(opts.sfx||opts.music?'sound':'mute')
 if(arena&&arena.quality!==opts.quality){arena.quality=opts.quality;arena.resize()}
 $('.bar [data-do=tactic]').classList.toggle('active',opts.tactic)
}
function configure(){
 if(config.sealed)config.seed=randomSeed()
 controls();restarting=true;watch=false;instant=true
 send('config',{config});menu('')
}
function replayBar(){
 $('#seek').max=Math.max(.001,record.duration);$('#seek').value=String(record.t)
 $('[data-do=replayPlay]').innerHTML=ui.icon(roll?'pause':'play')
 $('#replayRate').textContent=rate+'×'
}
function drawTimeline(){
 const canvas=$('#points'),pen=canvas.getContext('2d')
 canvas.width=1200;canvas.height=22
 for(const {s} of record.events){
   const x=s.t/Math.max(.001,record.duration)*1197
   pen.fillStyle=s.round?'#ffbf43':s.score[0]===s.score[1]?'#deeafe':colors[Number(s.score[1]>s.score[0])]
   pen.fillRect(x,0,3,20)
 }
}
function switchCam(n){
 arena.cameraMode=n
 $('#cameraLabel').textContent=ui.camNames[n]
 if(!popup)message(ui.camNames[n]+'视角')
}
let judgeSide, mutestate=null
function act(id){
 if(id==='reload')return location.reload()
 if(!latest||restarting)return
 if(id==='back')return back()
 if(id==='start'&&latest.status==='lobby'){send('start');sound.cue('start');return}
 if(id==='teams')return menu(latest.status==='lobby'?'teams':'rules')
 if(['rules','settings','judge','pause','quit'].includes(id))return menu(id)
 if(id==='resume'){pending='';menu('');send('resume');return}
 if(id==='full'){
   if(!document.fullscreenElement)document.documentElement.requestFullscreen?.().catch(()=>message('浏览器未允许全屏'))
   else document.exitFullscreen()
 }else if(id==='audio'){
   if(opts.sfx||opts.music){mutestate=[opts.sfx,opts.music];opts.sfx=opts.music=false}
   else [opts.sfx,opts.music]=mutestate||[true,false]
   applyOptions();save()
 }else if(id==='speed'){
   send('speed',{speed:latest.speed===4?1:latest.speed*2})
 }else if(id==='camera')switchCam((arena.cameraMode+1)%4)
 else if(id==='tactic'){opts.tactic=!opts.tactic;applyOptions();save();message(opts.tactic?'战术视图 · 300 mm 推送带':'战术视图已关闭')}
 else if(id==='lobby'||id==='shuffle'||id==='rematch'){
   if(id==='shuffle'&&config.sealed)return message('裁判随机布棋 · 开赛后揭罩')
   if(id==='rematch')pending='start'
   config.seed=randomSeed();configure()
   if(id==='shuffle')message('新棋阵  #'+config.seed)
 }else if(id.startsWith('mode')){
   const n=+id.at(-1)
   $('#sealed').checked=n===2
   $('#red').value=n===2?'br2':'human';$('#white').value=n===1?'human':'tree';updateMode()
 }else if(id==='reroll')$('#seed').value=randomSeed()
 else if(id==='apply'){
   for(const el of $$('#panel input')){
     if(el.value===''||!el.reportValidity()){el.focus();return message('请检查检录质量与棋阵编号')}
   }
   config={red:$('#red').value,white:$('#white').value,redMass:+$('#redMass').value,whiteMass:+$('#whiteMass').value,seed:+$('#seed').value,sealed:$('#sealed').checked}
   save();configure()
 }else if(id.startsWith('judge_')){
   const [,action,side]=id.split('_')
   if(action==='loss'){judgeSide=+side;menu('loss')}
   else send('judge',{action,side:+side})
 }else if(id==='confirmLoss')send('judge',{action:'loss',side:judgeSide})
 else if(id==='export')record.export(config)
 else if(id==='replay'&&record.frames.length){
   watch=true;record.at(0);rate=1;instant=true;menu('');roll=true;replayBar();drawTimeline()
   document.body.dataset.screen='replay'
 }else if(id==='eventPrev'||id==='eventNext'){
   const event=record.jump(id==='eventPrev'?-1:1)
   roll=false;instant=true;replayBar();message(event||'已到事件边界')
 }else if(id==='replayExit'){
   watch=false;roll=false;instant=true;document.body.dataset.screen='running';menu('result')
 }else if(id==='replaySpeed'){
   rate=({.25:.5,.5:1,1:2,2:4,4:.25})[rate];replayBar()
 }else if(id==='replayPlay'){
   if(record.t>=record.duration)record.at(0)
   roll=!roll;replayBar()
 }
}
function clearKeys(){
 down.clear();moving=null;$('#stick').style.display='none';lastInput=''
 send('input',{keys:[0,0,0,0]})
}
function input(force=false){
 if(!latest||popup||watch||opponent()===2||!['playing','countdown'].includes(latest.status))return
 const t=performance.now()
 const has=k=>Number(down.has(k))
 const one=has('ShiftLeft')?.35:1,two=has('ShiftRight')?.35:1
 const a=[(has('KeyD')-has('KeyA'))*one,(has('KeyS')-has('KeyW'))*one]
 const b=[(has('ArrowRight')-has('ArrowLeft'))*two,(has('ArrowDown')-has('ArrowUp'))*two]
 const keys=[0,0,0,0]
 for(let i=0;i<2;i++){
   const gamepad=navigator.getGamepads?.()[i]
   for(let j=0;j<2;j++){
     const pad=gamepad?.axes[j]||0
     const side=opponent()===0?(config.red==='human'?0:1):i
     let v=i?b[j]:a[j]
     if(Math.abs(pad)>.16&&Math.abs(pad)>Math.abs(v))v=pad
     if(moving&&side===moving.side)v=moving.v[j]
     if(Math.abs(v)>Math.abs(keys[side*2+j]))keys[side*2+j]=v
   }
 }
 const sig=keys.join(',')
 if(force||sig!==lastInput||t-lastTime>100){send('input',{keys});lastInput=sig;lastTime=t}
}
function events(){
 window.addEventListener('keydown',e=>{
  sound.unlock()
  if(popup){
    if(e.code==='Escape'&&!e.repeat)back()
    else if(popup==='pause'&&e.code==='Space'&&!e.repeat){e.preventDefault();act('resume')}
    return
  }
  if(e.altKey||e.metaKey||e.ctrlKey)return
  if(['Space','ArrowDown','ArrowUp','ArrowLeft','ArrowRight','Enter'].includes(e.code))e.preventDefault()
  if(e.repeat)return
  if(watch&&['ArrowLeft','ArrowRight'].includes(e.code))return act(e.code==='ArrowLeft'?'eventPrev':'eventNext')
  down.add(e.code);input(true)
  if(!latest)return
  const cmd={KeyF:'full',KeyC:'camera',KeyT:'tactic',KeyM:'audio',KeyH:'rules',KeyR:latest.status==='lobby'?'shuffle':'',Enter:'start',Space:watch?'replayPlay':latest.status==='lobby'?'start':'pause',Escape:watch?'replayExit':latest.status==='lobby'?'settings':'pause'}[e.code]
  if(cmd)act(cmd)
 })
 window.addEventListener('keyup',e=>{down.delete(e.code);input(true)})
 document.addEventListener('pointerdown',()=>sound.unlock(),{passive:true})
 document.addEventListener('click',e=>{
   const b=e.target.closest('button')
   if(b&&!b.disabled){b.blur();sound.cue('click');act(b.dataset.do)}
   if(e.target===$('#veil')&&popup!=='result')back()
 })
 document.addEventListener('pointerover',e=>{const b=e.target.closest('button');if(b&&!b.contains(e.relatedTarget))sound.cue('hover')})
 document.addEventListener('input',e=>{
   const el=e.target,k=el.id
   if(k==='seek'){record.at(+el.value);roll=false;instant=true;replayBar()}
   else if(popup==='teams'&&(k==='red'||k==='white'||k==='sealed'))updateMode()
   else if(popup==='settings'){
     if(k==='camera')switchCam(+el.value)
     else if(k in opts)opts[k]=el.type==='checkbox'?el.checked:k==='volume'?+el.value/100:el.value
     applyOptions();save()
   }
 })
 window.addEventListener('blur',clearKeys)
 document.addEventListener('visibilitychange',()=>{
   if(document.hidden){clearKeys();if(!watch&&['playing','countdown'].includes(latest?.status))send('pause')}
 })
 window.addEventListener('resize',resize)
 const canvas=$('#arena')
 canvas.onpointerdown=e=>{
   if(!inGame||watch||popup||opponent()===2||moving)return
   canvas.setPointerCapture(e.pointerId)
   moving={id:e.pointerId,x:e.clientX,y:e.clientY,v:[0,0],side:opponent()===1?Number(e.clientX>innerWidth/2):Number(config.white==='human')}
   Object.assign($('#stick').style,{display:'block',left:e.clientX-58+'px',top:e.clientY-58+'px'})
   $('#stick div').style.transform=''
 }
 canvas.onpointermove=e=>{
   mouse=[e.clientX,e.clientY]
   if(moving&&moving.id===e.pointerId){
      let x=e.clientX-moving.x,y=e.clientY-moving.y
      let m=Math.max(39,Math.hypot(x,y))
      moving.v=[x/m,y/m];$('#stick div').style.transform='translate('+x/m*40+'px,'+y/m*40+'px)';input(true)
   }
 }
 canvas.onpointerleave=()=>mouse=null
 canvas.onlostpointercapture=canvas.onpointercancel=canvas.onpointerup=e=>{if(moving?.id===e.pointerId){moving=null;$('#stick').style.display='none';input(true)}}
}
function surprise(str){
 const b=$('#banner');b.innerHTML=str;clearTimeout(fadeTimer);fadeTimer=setTimeout(()=>b.innerHTML='',850)
}
function receive(s){
 if(s.error){restarting=false;message(s.error);return}
 const old=latest
 if(!old||s.seq!==old.seq){
   record=new Replay()
   restarting=false;ready=true;clearKeys();$('#banner').innerHTML='';$('#scorepop').textContent=''
 }
 latest=s
 s.covered=Boolean(config.sealed&&s.status==='lobby')
 inGame=['playing','countdown'].includes(s.status)
 if(!watch)document.body.dataset.screen=s.status==='lobby'?'lobby':'running'
 if(s.status==='lobby'&&pending==='start'){pending='';act('start')}
 if(s.status==='countdown'&&(s.count!==old?.count||old.status!==s.status)){
   clearTimeout(fadeTimer)
   if(old.status!=='countdown'&&s.count===3&&opts.intro&&arena.cameraMode===0)arena.introAt=performance.now()/1000
   $('#banner').innerHTML='<span>'+s.hint+'</span><b>'+s.count+'</b>'
   $('#banner').lastChild.animate([{opacity:0,transform:'scale(1.4)'},{opacity:1,transform:'scale(1)'}],{duration:250,easing:'ease-out'})
   sound.cue(s.hint==='金球加赛'&&s.count===3?'gold':'tick')
 }
 if(s.status==='playing'&&old?.status==='countdown'){sound.cue('go');surprise('<b>GO</b>');input(true)}
 if(s.status==='paused'){
   $('#banner').innerHTML='';sound.cue('pause')
   const page=pending||(popup==='judge'?'judge':'pause');pending='';menu(page)
 }
 if(old&&s.seq===old.seq&&s.round===old.round&&s.status==='playing'){
   s.score.forEach((n,i)=>{
     let v=n-old.score[i]
     if(v){
     const el=$('#scorepop');clearTimeout(popTimer)
     $(i?'#b':'#a').animate([{transform:'scale(1.25)',color:v>0?'#ffd05c':'#ffa591'},{transform:'scale(1)',color:'#fff'}],{duration:380})
       el.textContent=names[i]+'  '+(v>0?'+':'')+v
       el.style.color=i?'#7cc6ff':'#ff7666';popTimer=setTimeout(()=>el.textContent='',1080)
       s.pieces.forEach((p,j)=>{if(p[3]===i&&p[6]!==old.pieces[j][6])arena.pulse(p[0],p[1],i)})
       sound.cue(v>0?'score':'lost',i)
     }
   })
   if(Math.ceil(s.remaining)!==Math.ceil(old.remaining)&&s.remaining<10)sound.cue('alert')
 }
 if(s.status!=='lobby')record.push(s,old)
 if(s.status==='finished'&&old?.status!=='finished'){
   clearTimeout(fadeTimer);$('#banner').innerHTML=''
   sound.cue('win',s.winner);menu('result')
 }
}
function connect(){
 ws=new WebSocket('ws://'+location.host+'/match')
 ws.onopen=()=>configure()
 ws.onmessage=e=>receive(JSON.parse(e.data))
 ws.onclose=()=>{ready=false;inGame=false;sound.update(null,false);loading('本地比赛服务已断开。请确认启动窗口仍在运行。',true)}
}
function resize(){
 arena.resize()
 const d=Math.min(devicePixelRatio,2)
 overlay.width=innerWidth*d;overlay.height=innerHeight*d;ctx.setTransform(d,0,0,d,0,0)
}
function heads(s){
 $('#a').classList.toggle('long',String(s.score[0]).length>2)
 $('#b').classList.toggle('long',String(s.score[1]).length>2)
 const label=clock(s.remaining)
 if(timerText!==label){$('#clock').textContent=label;timerText=label;$('.clock').classList.toggle('urgent',s.remaining<=10)}
 for(const [sel,text] of [['#a',s.score[0]],['#b',s.score[1]],['#phase',s.round?'金球 '+s.round:'常 规 赛'],['#speed',s.speed+'×'],['#flag',s.resetBlocked?'发车区有棋 · 暂缓复位':watch?'REPLAY':s.round?'金球加赛 · 先进球获胜':'']]){
   const el=$(sel);if(el.textContent!==String(text))el.textContent=text
 }
 if(inGame){
   rows.forEach((r,i)=>{
     let [,,vx,vy]=s.cars[i],speed=Math.hypot(vx,vy)
     const tag=names[i]+' · '+(ui.brains[s.actions[i]]||'路径规划')
     if(r.querySelector('label').textContent!==tag)r.querySelector('label').textContent=tag
     r.querySelector('strong').textContent=(speed/1000).toFixed(2)+' m/s'
     r.style.setProperty('--pct',Math.min(100,speed/6.5)+'%')
   })
 }
}
function extras(s){
 ctx.clearRect(0,0,innerWidth,innerHeight)
 const info=$('#info');info.style.display='none'
 if(mouse&&!moving&&!popup&&!s.covered){
   const [x,z]=arena.at(...mouse)
   const p=s.pieces.find(p=>Math.hypot(p[0]-x,p[1]-z)<35)
   if(p){
     info.textContent=(p[3]?'白':'红')+' · '+p[4]+'　'+p[5]+' 分'+(p[6]?'　已入门':'')
     info.style.setProperty('--line',colors[p[3]])
     Object.assign(info.style,{display:'block',left:Math.min(innerWidth-180,mouse[0]+14)+'px',top:mouse[1]-55+'px'})
   }
 }
 if(!opts.tactic)return
 s.cars.forEach(([x,y,vx,vy],i)=>{
   const path=arena.trails[i]
   if(path.length&&Math.hypot(x-path.at(-1)[0],y-path.at(-1)[1])>260)path.length=0
   if(!path.length||Math.hypot(x-path.at(-1)[0],y-path.at(-1)[1])>14)path.push([x,y])
   if(path.length>52)path.shift()
   ctx.save();ctx.lineWidth=3;ctx.strokeStyle=colors[i];ctx.globalAlpha=.69
   ctx.beginPath();path.forEach(p=>ctx.lineTo(...arena.project(...p)));ctx.stroke()
   if(Math.hypot(vx,vy)>60){
     const u=Math.max(-x+150,Math.min(2850-x,vx*.74)),v=Math.max(-y+150,Math.min(1850-y,vy*.74))
     const a=Math.sign(u)||1,b=Math.sign(v)||1
     ctx.beginPath()
     for(const [ox,oy] of [[-150*a,150*b],[150*a,150*b],[150*a,-150*b]])ctx.lineTo(...arena.project(x+u+ox,y+v+oy))
     for(const [ox,oy] of [[150*a,-150*b],[-150*a,-150*b],[-150*a,150*b]])ctx.lineTo(...arena.project(x+ox,y+oy))
     ctx.closePath();ctx.lineWidth=1.7;ctx.setLineDash([5,4]);ctx.stroke();ctx.fillStyle=colors[i];ctx.globalAlpha=.13;ctx.fill()
   }
   ctx.restore()
 })
}
function draw(t){
 if(ready&&(popup||latest.status==='lobby')&&t-prev<1000/45){frame=requestAnimationFrame(draw);return}
 const dt=Math.min(.1,(t-prev)/1000);prev=t
 if(ready){
   view=latest
   if(watch){
     view=record.at(record.t+(roll?dt*rate:0))
     if(roll&&record.t>=record.duration){roll=false;replayBar()}
     $('#seek').value=String(record.t);$('#progress').textContent=clock(view.remaining)
   }
   input();heads(view);arena.draw(view,dt,t/1000,instant);instant=false
   extras(view);sound.update(view,!popup&&(watch?roll:latest.status==='playing'))
   if(!$('#load').hidden)$('#load').hidden=true
 }
 frame=requestAnimationFrame(draw)
}
async function boot(){
 for(const el of $$('[data-icon]'))el.innerHTML=ui.icon(el.dataset.icon)
 $$('.crest').forEach((el,i)=>el.innerHTML=mark(i))
 rows.forEach(el=>el.innerHTML='<span><label></label><strong></strong></span><i></i>')
 await document.fonts.ready
 arena=new Stadium($('#arena'))
 resize();events();applyOptions();controls();connect();requestAnimationFrame(draw)
}
window.addEventListener('error',e=>{if(!ready||!$('#load').hidden)loading(e.message,true)})
boot().catch(e=>{console.error(e);loading('初始化失败 · '+e.message+'。请使用支持 WebGL 2 的浏览器。',true);$('#retry').onclick=()=>location.reload()})
