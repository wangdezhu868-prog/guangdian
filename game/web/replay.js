// Store only positions at display cadence plus every score intervention. Keep the
// simulation clock, not packet frequency, as the timeline (1x/2x/4x spectators).
export class Replay {
  constructor(){
    this.frames=[];this.events=[];this.duration=0;this.index=0
    this.peak=[0,0];this.path=[0,0];this.t=0
  }
  push(s,prev){
    const same=prev?.seq===s.seq&&prev.round===s.round
    if(same&&prev.resetCount===s.resetCount){
      s.cars.forEach(([x,y],i)=>this.path[i]+=Math.hypot(x-prev.cars[i][0],y-prev.cars[i][1])/1000)
    }
    if(!s.round)s.score.forEach((v,i)=>this.peak[i]=Math.max(this.peak[i],v))
    if(s.regulationScore)s.regulationScore.forEach((v,i)=>this.peak[i]=Math.max(this.peak[i],v))
    const delta=same?Math.max(0,prev.remaining-s.remaining):prev&&prev.round===0?prev.remaining:0
    this.duration+=delta
    const changed=same&&s.score.some((v,i)=>prev.score[i]!==v)
    const penalty=same&&s.warnings.some((v,i)=>v!==prev.warnings[i])
    const old=this.frames.at(-1)
    if(!old||this.duration-old.t>=.0399||changed||penalty||s.status==='finished'||s.resetCount!==old.resetCount||s.round!==old.round){
      s.t=this.duration
      if(changed||!same||s.resetCount!==old?.resetCount||s.status==='finished'||penalty){
        let event=s.round?'金球加赛':'常规赛'
        if(same){
          if(s.resetCount!==prev.resetCount)event='双车复位'
          else if(s.status==='finished'&&s.reason)event=s.reason
          else if(!changed)event='裁判警告'
          else event=s.score.map((n,i)=>{
            const v=n-prev.score[i]
            if(!v)return ''
            const pieces=s.pieces.filter((p,j)=>p[3]===i&&p[6]!==prev.pieces[j][6]).map(p=>p[4]).join('')
            return (i?'白方':'红方')+' '+(v>0?'+':'')+v+' '+pieces
          }).filter(Boolean).join('  /  ')
        }
        this.events.push({s,event})
      }
      this.frames.push(s)
    }
  }
  at(t){
    this.t=Math.max(0,Math.min(t,this.duration))
    const f=this.frames
    let lo=0,hi=f.length
    while(lo+1<hi){let mid=(lo+hi)>>1;if(f[mid].t<=this.t)lo=mid;else hi=mid}
    this.index=lo
    return f[lo]
  }
  jump(sign){
    const choices=sign<0?this.events.slice().reverse():this.events
    const hit=choices.find(e=>(e.s.t-this.t)*sign>.05)
    if(!hit)return null
    this.at(hit.s.t)
    return hit.event
  }
  export(c){
    const header=['棋阵编号','加赛轮次','余时秒','红方策略','白方策略','红方质量g','白方质量g','红方积分','白方积分','红方动作','白方动作','红方Xmm','红方Ymm','白方Xmm','白方Ymm','事件']
    const lines=this.events.map(({s,event})=>[c.seed,s.round,s.remaining.toFixed(3),c.red,c.white,c.redMass,c.whiteMass,
      ...s.score,...s.actions,...s.cars.flatMap(a=>a.slice(0,2)),event].join(','))
    const blob=new Blob(['\ufeff'+header.join(',')+'\r\n'+lines.join('\r\n')],{type:'text/csv;charset=utf-8;'})
    const a=document.createElement('a')
    a.href=URL.createObjectURL(blob);a.download='PUSH-ARENA-'+c.seed+'.csv'
    a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000)
  }
}
