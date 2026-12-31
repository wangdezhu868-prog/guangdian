// Original team crests. Both the stadium print and scorebug use these vectors.
export const paths = [
  'M2 10 51 30 95 12 81 33 54 44 85 38 70 54 53 57 66 61 48 91 36 61 47 55 34 46 44 48 62 37 48 38 14 27 Z M8 34 31 43 40 52 23 50 Z M21 56 31 58 43 84 Z',
  'M7 5 35 21 50 15 65 21 93 5 87 43 98 61 80 59 66 81 50 94 35 81 20 59 2 61 13 43 Z M17 21 25 42 42 52 29 34 Z M83 21 71 34 58 52 75 42 Z M24 49 32 62 44 63 40 56 Z M76 49 60 56 56 63 68 62 Z M38 71 50 85 62 71 50 74 Z'
]
export const colors = ['#ff392e','#2d9bff']
export function mark(i) {
  return '<svg viewBox="0 0 100 100" fill="currentColor" aria-hidden="true"><path fill-rule="evenodd" d="'+paths[i]+'"/></svg>'
}
export function surface(w,h,paint) {
  const a=document.createElement("canvas");a.width=w;a.height=h
  paint(a.getContext('2d'),w,h)
  return a
}
function type(c,s,x,y,sz,col,align='center',font='Oxanium') {
  c.save();c.textAlign=align;c.textBaseline='middle';c.fillStyle=col
  c.font='900 '+sz+'px '+font+', Arial, "Microsoft YaHei"'
  c.fillText(s,x,y);c.restore()
}
export function crest(c,i,x,y,w,fill) {
  c.save();c.translate(x-w/2,y-w/2);c.scale(w/100,w/100)
  c.fillStyle=fill;c.fill(new Path2D(paths[i]),'evenodd');c.restore()
}
function line(c,x,y,x2,y2,color,w=2){
  c.strokeStyle=color;c.lineWidth=w;c.beginPath();c.moveTo(x,y);c.lineTo(x2,y2);c.stroke()
}
export function matArt() {
 return surface(3072,2048,(c,w,h)=>{
  c.scale(1.024,1.024)
  const base=c.createLinearGradient(0,0,3000,1750)
  base.addColorStop(0,'#d8dee6');base.addColorStop(.34,'#f3f6fa');base.addColorStop(.66,'#e6ebef');base.addColorStop(1,'#c9d4e0')
  c.fillStyle=base;c.fillRect(0,0,3000,2000)
  // The printed court carries the regulatory 400 mm wings and the 600 mm square.
  for(let i=0;i<2;i++){
    const x=i?2600:0, center=x+200, ink=i?'#1763c7':'#d33335', faded=i?'#9acbef':'#efafad'
    c.fillStyle=faded;c.globalAlpha=.69;c.fillRect(x,0,400,2000);c.globalAlpha=1
    c.save()
    c.beginPath();c.rect(x,0,400,2000);c.clip()
    for(let y=-500;y<2450;y+=26)line(c,x,y,x+400,y-400,ink+'12',5)
    for(let y of [75,1850])for(let j=0;j<6;j++)line(c,x+20+j*26,y+60,x+50+j*26,y,ink+'45',12)
    c.restore()
    const gx=i?2600:400
    line(c,gx,0,gx,2000,ink+'8a',3)
    // Technical scale, on the approach to each goal.
    for(let n=0;n<=70;n++){
      const dx=(n%10===0?24:n%5===0?16:8)*(i?-1:1)
      line(c,gx,125+n*25,gx+dx,125+n*25,ink+'99',2)
    }
    const startY=i?50:1650
    c.strokeStyle=ink;c.lineWidth=4;c.strokeRect(x+50,startY,300,300)
    c.fillStyle=ink+'1a';c.fillRect(x+50,startY,300,300)
    const gy=c.createLinearGradient(x,700,x+400,1300)
    gy.addColorStop(0,i?'#1562cc':'#c3202a');gy.addColorStop(1,i?'#4591ef':'#ff5b4d')
    c.fillStyle=gy;c.fillRect(x,700,400,600)
    c.save();c.beginPath();c.rect(x,700,400,600);c.clip()
    for(let j=-600;j<700;j+=98)line(c,x+j,1300,x+j+460,700,'#ffffff0d',51)
    c.restore()
    c.strokeStyle=ink;c.lineWidth=6;c.strokeRect(x+3,703,394,594)
    c.strokeStyle='#ffffffbd';c.lineWidth=3;c.strokeRect(x+16,716,368,568)
    crest(c,i,center,966,215,'#fdfdffed')
    type(c,i?'F R O S T':'B L A Z E',center,1124,31,'#ffffff')
    for(let j=0;j<3;j++){
      c.strokeStyle=ink+(j===1?'b0':'62');c.lineWidth=j===1?4:2
      c.beginPath()
      c.arc(i?3000:0,1000,585+j*16,i?Math.PI-.825:-.825,i?Math.PI+.825:.825)
      c.stroke()
    }
    // Direction marks point to each team's scoring side.
    c.save();c.translate(i?2310:690,1000);c.scale(i?-1:1,1)
    for(let j=0;j<3;j++){
      c.fillStyle=ink+['87','55','28'][j]
      c.beginPath();c.moveTo(0,-52);c.lineTo(-29,0);c.lineTo(0,52);c.lineTo(18,52);c.lineTo(-11,0);c.lineTo(18,-52);c.fill()
      c.translate(36,0)
    }
    c.restore()
    type(c,i?'02':'01',center,i?1610:384,130,ink+'67')
    type(c,i?'W H I T E':'R E D',center,i?1695:474,27,ink+'c8')
    type(c,i?'START   02':'START   01',center,i?399:1604,26,ink+'dd')
  }
  // Pantograph and registration marks are flush ink only.
  const grid='#64789320'
  for(let x=500;x<2600;x+=100)for(let y=100;y<2000;y+=100) {
    line(c,x-5,y,x+5,y,grid,1.7);line(c,x,y-5,x,y+5,grid,1.7)
  }
  c.save();c.translate(1500,1000)
  for(let s of [-1,1]){
    line(c,0,s*505,0,s*975,'#657a924a',3)
    for(let j=0;j<75;j++){
      const x=j*26-962
      line(c,x,s*982,x,s*(j%5?965:948),'#495e6e52',j%5?2:4)
    }
  }
  c.strokeStyle='#50648340';c.lineWidth=3;c.beginPath();c.arc(0,0,455,0,Math.PI*2);c.stroke()
  for(let j=0;j<120;j++){
    c.rotate(Math.PI/60)
    line(c,0,466,0,j%5?475:489,j%5?'#607a942e':'#546c8a64',j%5?2.5:4)
  }
  c.strokeStyle='#33435e99';c.lineWidth=4;c.setLineDash([20,14]);c.strokeRect(-300,-300,600,600);c.setLineDash([])
  for(let j=0;j<4;j++){
    c.rotate(Math.PI/2)
    line(c,-308,-309,-247,-309,'#3b506aaf',7)
    line(c,-309,-308,-309,-247,'#3b506aaf',7)
  }
  c.restore()
  for(let i=0;i<2;i++){
    c.save();c.translate(1500,i?1710:272);c.transform(1,0,-.19,1,0,0)
    type(c,i?'PUSH  ARENA':'光 电 象 棋 对 抗 赛',0,0,i?67:37,'#384f6899')
    c.restore()
  }
  type(c,'R O B O T I C S    /    0 1',1500,1782,18,'#3043668c')
  // Micrograin in substrate and panel machining. Deterministic across restarts.
  const px=c.getImageData(0,0,w,h);let seed=8051
  for(let n=0;n<px.data.length;n+=4){
    seed=(Math.imul(1664525,seed)+1013904223)|0
    const v=seed>>28
    for(let i=n;i<n+3;i++)px.data[i]+=v
  }
  c.putImageData(px,0,0)
  for(let i=0;i<4;i++){
    c.save();c.translate(i===1||i===2?3000:0,i>=2?2000:0);c.rotate(i*Math.PI/2)
    const g=c.createLinearGradient(0,0,0,70)
    g.addColorStop(0,'#0b132faa');g.addColorStop(.2,'#0b142d43');g.addColorStop(1,'#1c294100')
    c.fillStyle=g;c.fillRect(0,0,3100,70);c.restore()
  }
 })
}
export function adArt(){
 return surface(2048,112,(c,w,h)=>{
  const g=c.createLinearGradient(0,0,w,0)
  for(const [t,col] of [[0,'#e52519'],[.21,'#651321'],[.35,'#0c131d'],[.65,'#0c131d'],[.79,'#142f69'],[1,'#036bf8']])g.addColorStop(t,col)
  c.fillStyle=g;c.fillRect(0,0,w,h)
  for(let i=0;i<2;i++){
    const x=i?1700:348
    crest(c,i,x-143,56,81,'white')
    type(c,i?'FROST':'BLAZE',x+19,58,61,'#ffffff')
    c.save(); if(i){c.translate(w,0);c.scale(-1,1)}
    for(let j=0;j<5;j++)line(c,554+j*36,8,595+j*36,104,'#ffffff8f',14)
    c.restore()
  }
  c.save();c.translate(1024,57);c.transform(1,0,-.18,1,0,0)
  type(c,'PUSH   ARENA',0,0,65,'white')
  c.restore()
  for(let i=2;i<h;i+=5)line(c,0,i,w,i,'#090e1990',1.7)
 })
}
