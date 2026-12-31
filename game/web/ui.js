import {mark} from './art.js'
const icons={
 prev:'M5 5v14 M19 5 8 12l11 7Z',next:'M19 5v14 M5 5l11 7-11 7Z',
 book:'M12 6C9 4 5 4 2 5v14c3-1 7-1 10 1 3-2 7-2 10-1V5c-3-1-7-1-10 1v14',
 sound:'M11 4 6 9H2v6h4l5 5z M15 8q4 4 0 8 M18 5q7 7 0 14',
 mute:'M11 4 6 9H2v6h4l5 5z M16 9l6 6 M22 9l-6 6',
 gear:'M10 2h4l.8 2.5 1.9 1.1 2.6-.4 2 3.6-1.7 1.9v2.6l1.7 1.9-2 3.6-2.6-.4-1.9 1.1L14 22h-4l-.8-2.5-1.9-1.1-2.6.4-2-3.6 1.7-1.9v-2.6L2.7 8.8l2-3.6 2.6.4 1.9-1.1Z M15.5 12a3.5 3.5 0 1 0-7 0 3.5 3.5 0 1 0 7 0',
 full:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
 pad:'M8 5h8q4 0 5 4l1.4 8c.4 3-2.5 4.1-4.2 2L15 16H9l-3.2 3c-1.7 2.1-4.6 1-4.2-2L3 9q1-4 5-4z M6 11h4M8 9v4m7-1h.2m2-2h.2',
 swap:'m7 9 5-5 5 5 M7 15l5 5 5-5',
 dice:'M7 2 21 6q2 .6 1.4 2.5l-3.6 12q-.4 1.8-2.5 1.2L3 18q-1.7-.4-1.2-2.4L5 3.5Q5.4 1.6 7 2 M8.3 6.6h.4m7.9 2.3h.4m-5.2 3h.4M6 14.3h.4m8 2.6h.4',
 cam:'M3 7h4l2-3h6l2 3h4v13H3Z M16 13a4 4 0 1 0-8 0 4 4 0 1 0 8 0',
 target:'M12 2v5m0 10v5M2 12h5m10 0h5M20 12a8 8 0 1 0-16 0 8 8 0 1 0 16 0M12 12h.1',
 close:'M5 5l14 14M5 19 19 5',pause:'M8 4v16m8-16v16',play:'M6 4v16l14-8Z'
}
export const icon=k=>'<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="'+(k==='pause'?4:1.8)+'" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+icons[k]+'"/></svg>'
export const names={human:'玩家',br2:'延后守门',tree:'动态守门',trail:'落后反击',ppo:'全能型',raid:'清门型'}
export const modes=['人机对战','双人同屏','自主对抗']
export const modeOf=c=>(c.red==='human'&&c.white==='human')?1:(c.red!=='human'&&c.white!=='human')?2:0
export const modeTag=(c,s)=>c[s]==='human'?'玩家 0'+(s==='red'||modeOf(c)===0?1:2):'AI · '+names[c[s]]
export const camNames=['转播','俯视','跟随红方','跟随白方']
export const brains={ready:'待命',human:'手动驾驶',hold_goal:'守住己门',stop:'停止',return_x:'横向回收',return_y:'纵向回收',exile_clear:'清理对方球门',king_exile:'高分棋推边',stage_buzzer_beater:'压哨推送',tempo_intercept:'中场拦截',shadow_guard:'影子防守',active_recon_raid:'侧翼侦察',scatter_split:'打散棋阵',gold_blitz:'金球冲刺',midfield_cruise:'中场巡航'}
export function btn(id,text,css=''){return '<button data-do="'+id+'" class="btn '+css+'">'+text+'</button>'}
export function pane(title,sub,body,exit=true){
  return '<div class="over">'+sub+'</div><h1 id="panelTitle">'+title+'</h1>'+(exit?'<button class="x iconbtn" data-do="back" aria-label="关闭">'+icon('close')+'</button>':'')+body
}
export function rules(){
 return pane('比赛规则与操作','RULEBOOK  /  01',`
  <p><b>常规赛 120 秒</b>　红字送左门，白字送右门。棋子完整入区、不压线才得分。推错颜色不会扣分，帮对方送入对方门则对方得分。可以清走已进门的棋。</p>
  <div class="statline"><b>10</b>帅 / 将<b>5</b>车<b>3</b>马、炮</div>
  <div class="statline"><b>2</b>相 / 象、仕 / 士<b>1</b>兵 / 卒</div>
  <p>每方 16 枚共 45 分。过程比分为即时参考，终场等棋停稳再结算。平局重新布棋，金球 60 秒先入胜。均未进球或同时进球，检录质量轻者胜，同质量继续金球。</p>
  <h3>驾驶与观战</h3>
  <p><b>W A S D</b> 移动，左 Shift 慢推。第二位玩家使用方向键和右 Shift。单人也可用方向键、手柄左摇杆或在场地拖动。车辆固定朝向，四面均可推棋。</p>
  <p><b>C</b> 切换视角　<b>T</b> 战术轨迹　<b>空格 / Esc</b> 暂停<br><b>M</b> 声音　<b>F</b> 全屏　<b>R</b> 赛前换阵　<b>H</b> 本页</p>
  <p>悬停棋子看分值。双方卡滞可由模拟裁判复位，单车停滞继续计时。暂停后可判罚，偶发接触不自动扣分。</p>
  <p class="note">赛题一要求车辆自主运行。选「自主对抗」观看 AI 实战，人机与同屏仅用于模拟练习。</p>
  <div class="buttons">${btn('back','明白了','primary')}</div>`)
}
const select=(id,opts,value)=>'<select id="'+id+'">'+Object.entries(opts).map(([v,n])=>'<option value="'+v+'" '+(v==value?'selected':'')+'>'+n+'</option>').join('')+'</select>'
export function teams(c){
 const m=modeOf(c)
 const slot=(s,i)=>`<section class="slots ${s}"><strong>${mark(i)} ${i?'霜狼 · 白方':'赤隼 · 红方'}</strong>
 ${select(s,{...names},c[s])}
 <label class="row">质量 / g <input type="number" step="1" id="${s}Mass" min="1" max="2499" value="${c[s+'Mass']}"></label></section>`
 return pane('对战设置','MATCH SETUP',`
 <div class="options">${modes.map((t,i)=>btn('mode'+i,t,m===i?'on':'')).join('')}</div>
 <div class="split">${slot('red',0)}${slot('white',1)}</div>
 <label id="drawMode" class="row draw">裁判随机布棋 · 开赛揭罩<input id="sealed" type="checkbox" ${c.sealed?'checked':''}></label>
 <div class="row" id="seedRow"><label for="seed">棋阵编号</label><div class="split"><input id="seed" type="number" min="0" max="999999999" value="${c.seed}">${btn('reroll','随机')}</div></div>
 <p id="description" class="note"></p>
 <p>选择不同控制器可自由换边。延后守门以 4 分为门槛，动态守门会伺机出击，落后反击使用局部观测估计局势。检录质量参与物理计算与金球平局判定。</p>
 <div class="buttons">${btn('back','取消')}${btn('apply','应用设置','primary')}</div>`)
}
export function settings(o,cam){
 const check=(id,title)=>`<label class="row">${title}<input type="checkbox" id="${id}" ${o[id]?'checked':''}></label>`
 return pane('游戏设置','PREFERENCES',`
 <div class="row"><label for="camera">镜头</label>${select('camera',camNames,cam)}</div>
 <div class="row"><label for="quality">渲染质量</label>${select('quality',{high:'精细 · 动态阴影',low:'流畅 · 接触阴影'},o.quality)}</div>
 ${check('intro','开场运镜')}${check('tactic','战术轨迹与推送范围')}${check('sfx','场馆与碰撞音效')}${check('music','电子配乐')}
 <label class="row">主音量<input type="range" id="volume" min="0" max="100" value="${Math.round(o.volume*100)}"></label>
 <div class="buttons">${btn('back','完成','primary')}</div>`)
}
const stats=s=>`<div class="vs row"><span class="red">${mark(0)} ${s.score[0]}</span><small>VS</small><span class="blue">${s.score[1]} ${mark(1)}</span></div>`
const stat=(a,b,c)=>`<div class="statline"><b>${a}</b><span>${b}</span><b>${c}</b></div>`
export function pause(s){
  return pane('比赛暂停','TIMEOUT',stats(s)+
   stat(s.penalties[0],'本轮扣分',s.penalties[1])+stat(s.warnings[0],'一般违规次数',s.warnings[1])+
   '<div class="buttons">'+btn('judge','裁判台')+btn('settings','设置')+btn('rules','规则')+'</div><div class="buttons">'+btn('quit','退出本局')+btn('resume','继续比赛','primary')+'</div>',false)
}
export function judge(s){
 return pane('裁判台','REFEREE',stats(s)+stat(s.penalties[0],'本轮扣分',s.penalties[1])+stat(s.warnings[0],'一般违规次数',s.warnings[1])+
  ['warning','penalty','loss'].map((a,i)=>'<div class="buttons">'+[0,1].map(j=>btn('judge_'+a+'_'+j,(j?'白方':'红方')+[' · 一般违规',' · 扣 5 分',' · 直接判负'][i],i===2?'danger':'')).join('')+'</div>').join('')+
  '<p class="note">一般违规首次警告，再次起每次扣 5 分。仅在两车相互卡住时由裁判复位，保留棋子位置。</p><div class="buttons">'+btn('judge_reset_0','双车卡滞复位')+btn('back','返回','primary')+'</div>')
}
function graph(d){
 const samples=d.frames.filter(f=>!f.round)
 if(!samples.length)return ''
 const final=d.frames.at(-1).regulationScore
 if(final&&samples.at(-1).t<120)samples.push({t:120,score:final})
 const end=Math.max(.01,samples.at(-1).t),ymin=Math.min(0,...samples.map(f=>Math.min(...f.score)))
 const ymax=Math.max(5,...d.peak),traces=[0,1].map(i=>{
   const path=[]
   let v
   for(const f of samples){
     const x=(500*f.t/end).toFixed(2),y=(70-62*(f.score[i]-ymin)/(ymax-ymin)+i*2).toFixed(2)
     if(y!==v){
        if(v!==undefined)path.push(x+','+v)
        path.push(x+','+y);v=y
     }
   }
   path.push('500,'+v)
   return '<polyline class="'+(i?'blue':'red')+'" style="stroke:var(--light)" points="'+path.join(' ')+'"/>'
 })
 return '<strong class="ruler"><span>常规赛比分走势</span><span>0 — '+end.toFixed(1)+' s</span></strong><svg class="highlights" viewBox="0 0 500 80" preserveAspectRatio="none" role="img" aria-label="红白双方常规赛即时分数曲线"><path d="M0 24H500M0 48H500M125 0V80M250 0V80M375 0V80" stroke="#8597bc33" stroke-dasharray="3 3"/>'+traces.join('')+'</svg>'
}
export function result(s,c,d){
 const a=s.regulationScore||s.score
 return pane((s.winner?'霜狼':'赤隼')+' 获胜',s.round?'GOLDEN GOAL  /  '+s.round:'MATCH RESULT','<div class="winner '+(s.winner?'blue':'red')+'">'+mark(s.winner)+'</div>'+stats(s)+
 '<p style="text-align:center">'+s.reason+'　·　棋阵 '+s.seed+'</p>'+
 graph(d)+stat(a[0],'常规赛终场',a[1])+stat(d.peak[0],'常规赛最高分',d.peak[1])+stat(Math.round(d.path[0]*10)/10,'行驶里程 / m',Math.round(d.path[1]*10)/10)+stat(c.redMass,'检录质量 / g',c.whiteMass)+
 '<div class="buttons">'+btn('lobby','返回赛场')+btn('replay','本局回放')+btn('rematch','再战一局','primary')+'</div><button class="export" data-do="export">导出比赛事件表　↓ CSV</button>',false)
}
