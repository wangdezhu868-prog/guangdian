import * as T from 'three'
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js'
import { createRobot, createDisc } from './models.js'
import { surface, matArt, adArt, colors } from './art.js'

const pi=Math.PI
const coat=(color,metalness=.45,roughness=.44,extra={})=>new T.MeshStandardMaterial({color,metalness,roughness,...extra})
const ink=(color,extra={})=>new T.MeshBasicMaterial({color,...extra})
function map(c){
  const t=new T.CanvasTexture(c)
  t.colorSpace=T.SRGBColorSpace;t.anisotropy=8
  return t
}
function glowMap(shadow=false){
  return map(surface(128,128,(c)=>{
    const g=c.createRadialGradient(64,64,0,64,64,64)
    for(const [p,a] of (shadow?[[0,1],[.56,.87],[.8,.3],[1,0]]:[[0,1],[.24,.42],[.55,.105],[1,0]]))
      g.addColorStop(p,'rgba(255,255,255,'+a+')')
    c.fillStyle=g;c.fillRect(0,0,128,128)
  }))
}
const glow=glowMap(), shadow=glowMap(true)
function plane(parent,mat,x,y,z,w,d){
  const p=new T.Mesh(new T.PlaneGeometry(w,d),mat)
  p.position.set(x,y,z);p.rotation.x=-pi/2;parent.add(p);return p
}
function aura(parent,x,y,z,col,w,h,opacity){
  const p=new T.Sprite(new T.SpriteMaterial({map:glow,color:col,opacity,depthWrite:false,blending:T.AdditiveBlending}))
  p.position.set(x,y,z);p.scale.set(w,h,1);parent.add(p);return p
}
function stadium(scene){
  const black=coat(0x080f1b,.38),iron=coat(0x243248,.66), steel=coat(0x566986,.74),slab=coat(0x111a2a,.47)
  const ice=ink(0xd8f5ff),teal=ink(0x668eaf),dim=ink(0x27395a)
  const lamps=[ink(0xff3128),ink(0x228bff)],lights=[ink(0xffaa8e),ink(0x90deff)]
  const chassis=[coat(0xa82321,.4),coat(0x1355b0,.44)]
  const ground=plane(scene,coat(0xbbc3ce,.04,.56,{map:map(matArt()),envMapIntensity:.21}),0,0,0,3,2)
  ground.receiveShadow=true
  const batches=new Map()
  function box(mat,x,y,z,w,h,d,ry=0,rx=0,rz=0){
    const g=new T.BoxGeometry(w,h,d)
    g.applyMatrix4(new T.Matrix4().makeRotationFromEuler(new T.Euler(rx,ry,rz)))
    g.translate(x,y,z)
    if(!batches.has(mat))batches.set(mat,[])
    batches.get(mat).push(g)
  }
  // Machined, recessed edge assembly and suspended glass barriers.
  box(slab,0,-.116,0,3.24,.225,2.23)
  box(iron,0,-.064,0,3.29,.103,2.275)
  box(black,0,-.071,0,3.292,.042,2.279)
  const glass=new T.MeshPhysicalMaterial({color:0xa0d7ff,transparent:true,opacity:.095,
    roughness:.16,metalness:.25,depthWrite:false,side:T.DoubleSide,envMapIntensity:1.35})
  const banner=new T.Mesh(new T.PlaneGeometry(3.04,.16),ink(0xffffff,{map:map(adArt())}))
  banner.position.set(0,.109,-1.038);banner.rotation.x=-.48;scene.add(banner)
  box(black,0,.108,-1.055,3.12,.213,.025,0,-.48)
  box(steel,0,.2,-1.105,3.16,.018,.025)
  for(let j=0;j<2;j++){
    const s=j?1:-1, side=s*1.5
    box(black,side+s*.059,.027,0,.117,.091,2.06)
    box(iron,side+s*.074,.084,0,.076,.026,2.18)
    box(chassis[j],side+s*.045,.086,0,.049,.023,2.04)
    box(lamps[j],side+s*.019,.096,0,.014,.011,2.05)
    box(glass,side+s*.004,.153,0,.006,.297,2)
    box(lamps[j],side+s*.009,.295,0,.012,.009,2.01)
    box(steel,side+s*.014,.305,0,.015,.009,2.01)
    for(let y=-10;y<=10;y++){
      box(black,side+s*.078,.099,y*.1,.052,.009,.072)
      box(y%4?lamps[j]:lights[j],side+s*.079,.104,y*.1,.031,.004,.056)
      if(y%5===0){
        box(iron,side+s*.016,.19,y*.1,.028,.232,.023)
        box(chassis[j],side+s*.016,.208,y*.1,.032,.118,.025)
        box(lights[j],side+s*.016,.31,y*.1,.026,.009,.017)
      }
    }
    for(let y of [-.81,-.42,0,.42,.81]){
      aura(scene,side+s*.037,.126,y,colors[j],.25,.56,.45)
    }
    // The near barrier cuts away for the broadcast camera.
    box(black,.76*s,-.004,1.038,1.52,.034,.076)
    box(steel,.76*s,.009,1.068,1.52,.016,.017)
    box(lamps[j],.755*s,.013,1.014,1.508,.009,.013)
    box(lamps[j],.755*s,.213,-1.1,1.508,.01,.014)
    box(lamps[j],.815*s,-.058,1.142,1.605,.009,.008)
    box(iron,.75*s,.017,-1.013,1.5,.033,.03)
    box(glass,.75*s,.24,-1.012,1.5,.118,.004)
    for(let r=0;r<16;r++){
      const x=(r+.5)*.095*s
      box(r%4===1?teal:iron,x,.014,1.042,.076,.004,.009)
      box(black,x,-.005,1.097,.077,.028,.033)
      box(steel,x,.01,1.108,.058,.003,.007)
    }
    for(let z of [-1,1]){
      box(black,1.561*s,.087,z*1.026,.145,.22,.162)
      box(iron,1.567*s,.17,z*1.027,.15,.064,.17)
      box(chassis[j],1.567*s,.211,z*1.027,.145,.025,.165)
      box(black,1.57*s,.227,z*1.023,.118,.019,.136)
      for(let k=0;k<3;k++)box(lights[j],1.57*s,.24,z*1.023+.032*(k-1),.087,.009,.013,.19)
      box(lamps[j],1.567*s,.114,z*1.027,.151,.018,.175)
      aura(scene,1.57*s,.26,z*1.027,colors[j],.43,.32,.55)
    }
    // Perimeter floodlights, ventilation strips, ducts and seating.
    for(let z of [-1,1]){
      box(black,s*1.94,-.26,z*.565,.64,.22,1.09)
      box(iron,s*1.94,-.147,z*.565,.619,.028,1.073)
      box(slab,s*1.94,-.122,z*.565,.595,.023,1.042)
      for(let r=0;r<27;r++)box(black,s*1.758,-.11,z*(.096+r*.036),.119,.01,.024,.25)
      for(let r=0;r<12;r++)box(iron,s*2.03,-.109,z*(.103+r*.082),.19,.015,.046,.27)
      box(black,s*1.91,-.096,z*.565,.127,.061,1.035)
      box(lamps[j],s*1.86,-.062,z*.565,.006,.003,1)
      for(let k=0;k<2;k++){
        const pos=z*(.266+.575*k)
        box(iron,s*1.92,-.067,pos,.099,.055,.298)
        box(black,s*1.92,-.032,pos,.088,.023,.277)
        for(let r=-2;r<=2;r++){
          box(lights[j],s*1.92,-.017,pos+r*.05,.063,.009,.036)
        }
        aura(scene,s*1.92,0,pos,colors[j],.78,.85,.56)
        aura(scene,s*1.92,0,pos,0xeefaff,.2,.44,.32)
      }
      for(let k=0;k<5;k++){
        const x=(k+.5)*.338*s
        box(iron,x,-.12,z*1.306,.317,.107,.226)
        box(black,x,-.05,z*1.306,.302,.064,.207)
        for(let l=-4;l<5;l++)box(steel,x+l*.029,-.018,z*1.306,.014,.006,.16,.25)
        box(k===1||k===3?ice:dim,x,-.02,z*1.192,.252,.012,.017)
        if(k%2)aura(scene,x,.016,z*1.192,0x72bcff,.6,.22,.5)
      }
    }
  }
  for(let j=0;j<9;j++){
    const pos=1.57+j*.245,h=-.31+j*.117
    for(let s of [-1,1]){
      box(j%2?black:slab,0,h,s*pos,6+j*.26,.17,.24)
      box(dim,0,h+.071,s*(pos-.127),6+j*.26,.014,.01)
      box(black,s*(pos+.81),h,0,.24,.17,pos*2)
      box(iron,s*(pos+.684),h+.067,0,.01,.006,pos*2)
      for(let t=-8;t<=8;t++){
        const x=t*.35
        box(slab,x,h+.1,s*pos,.304,.05,.135)
        if((t+j)%4===0)box(t<0?lamps[0]:lamps[1],x,h+.13,s*(pos-.075),.226,.018,.017)
        if((t+j)%5===1)box(s<0?lamps[0]:lamps[1],s*(pos+.79),h+.105,x,.021,.018,.213)
      }
    }
  }
  for(const [material,list] of batches){
    const batch=new T.Mesh(mergeGeometries(list),material)
    scene.add(batch);list.forEach(g=>g.dispose())
  }
  const bgLight=[]
  let seed=7894
  const rnd=()=>((seed=Math.imul(seed,1664525)+1013904223|0)>>>0)/4294967296
  for(let i=0;i<3800;i++){
    let x=rnd()*8-4,z=rnd()*6-3
    if(Math.abs(x)<2.3 && Math.abs(z)<1.47)continue
    const h=Math.max(Math.abs(x)-2.3,Math.abs(z)-1.47)
    bgLight.push(x,h*.54-.09+rnd()*.18,z)
  }
  const lightsGeo=new T.BufferGeometry()
  lightsGeo.setAttribute('position',new T.Float32BufferAttribute(bgLight,3))
  scene.add(new T.Points(lightsGeo,new T.PointsMaterial({size:.016,color:0x86baff,opacity:.5,map:glow,transparent:true,depthWrite:false,blending:T.AdditiveBlending})))
  const dir=new T.DirectionalLight(0xfff8ef,1.53)
  dir.position.set(-1.7,4,-1.65)
  dir.castShadow=true
  dir.shadow.mapSize.set(2048,2048)
  Object.assign(dir.shadow.camera,{left:-1.94,right:1.94,top:1.97,bottom:-1.97,near:.3,far:8})
  dir.shadow.normalBias=.002;dir.shadow.bias=-.00019;dir.shadow.radius=3
  scene.add(dir,new T.HemisphereLight(0xe4f4ff,0x6f86aa,.65))
  const rim=new T.DirectionalLight(0xc9eaff,.63);rim.position.set(2,.92,1.8);scene.add(rim)
  const scores=colors.map((color,i)=>{
    let l=new T.PointLight(color,.15,1.12,1.5);l.position.set((i?1:-1)*1.63,.41,.09);scene.add(l);return l
  })
  return scores
}
export class Stadium{
  constructor(canvas){
    const renderer=this.r=new T.WebGLRenderer({canvas,antialias:true,powerPreference:'high-performance',alpha:false,preserveDrawingBuffer:false})
    renderer.shadowMap.enabled=true
    renderer.shadowMap.type=T.PCFSoftShadowMap
    const s=this.scene=new T.Scene()
    this.camera=new T.PerspectiveCamera(32,1,.04,50)
    s.background=new T.Color(0x030713)
    const env=new T.PMREMGenerator(renderer),room=new RoomEnvironment()
    s.environment=env.fromScene(room,.03).texture
    room.dispose();env.dispose();s.environmentIntensity=.43
    s.fog=new T.FogExp2(0x071021,.022)
    this.scores=stadium(s)
    this.cars=[0,1].map(t=>{
      let group=createRobot(t)
      plane(group,ink(0x050a14,{map:shadow,transparent:true,opacity:.74,depthWrite:false}),0,.0008,0,.52,.51)
      s.add(group);return group
    })
    this.cover=new T.Group()
    const caseBody=new T.Mesh(new RoundedBoxGeometry(.622,.066,.622,3,.01),coat(0x152132,.28,.6))
    caseBody.castShadow=true;caseBody.position.y=.033;this.cover.add(caseBody)
    const lidPrint=map(surface(768,768,c=>{
      c.fillStyle='#1e2c40';c.fillRect(0,0,768,768)
      c.strokeStyle='#35495e';c.lineWidth=10
      for(let j=0;j<45;j++){
        c.beginPath();c.moveTo(j*36,0);c.lineTo(j*36-768,768);c.stroke()
      }
      c.strokeStyle='#f7b52c';c.lineWidth=10;c.strokeRect(14,14,740,740)
      c.fillStyle='#101e31';c.fillRect(25,235,718,300)
      c.textBaseline='middle';c.textAlign='center'
      c.fillStyle='#ffbf35';c.font='800 52px Oxanium';c.fillText('PUSH  ARENA',384,303)
      c.font='900 79px "Microsoft YaHei"';c.fillStyle='#f0f7ff';c.fillText('裁判布棋',384,402)
      c.font='600 35px "Microsoft YaHei"';c.fillStyle='#c0d1e3';c.fillText('开  赛  揭  罩',384,485)
    }))
    plane(this.cover,ink(0xffffff,{map:lidPrint}),0,.0665,0,.61,.61)
    this.cover.visible=false;s.add(this.cover)
    this.discs=[]
    this.dShadow=ink(0x02050a,{map:shadow,transparent:true,opacity:.86,depthWrite:false})
    this.quality='high';this.cameraMode=0;this.tilt=.643;this.effects=[];this.flashes=[0,0]
    this.pingGeo=new T.RingGeometry(.85,1,48);this.zoom=1
    this.pointer=new T.Raycaster()
    this.lastKey='';this.camX=this.camZ=0
    this.trails=[[],[]];this.introAt=-100;this.bursts=[]
    const sweep=map(surface(256,4,(c)=>{
      const grad=c.createLinearGradient(0,0,256,0)
      grad.addColorStop(0,'#ffffff00');grad.addColorStop(.9,'#ffffffff');grad.addColorStop(1,'#fffffe00')
      c.fillStyle=grad;c.fillRect(0,0,256,4)
    }))
    this.sweeps=colors.map((color,i)=>{
      const band=plane(s,ink(0xffffff,{map:sweep,transparent:true,blending:T.AdditiveBlending,depthWrite:false}),0,.02,1.014,.37,.013)
      if(i)band.rotation.z=Math.PI
      return band
    })
    this.particleGeometry=new T.BoxGeometry(.006,.006,.029)
    this.particleMaterials=[0xff4828,0x34bfff,0xfff1a2].map(c=>ink(c))
    this.resize()
  }
  resize(){
    this.w=innerWidth;this.h=innerHeight
    this.r.setPixelRatio(Math.min(devicePixelRatio*(this.quality==='high'?1.32:1),this.quality==='high'?2:1.1))
    this.r.setSize(this.w,this.h,false)
    this.r.shadowMap.enabled=this.quality==='high'
    this.camera.aspect=this.w/this.h
  }
  setup(state){
    const key=state.seq+'-'+state.periodSeed
    if(this.lastKey===key)return
    this.lastKey=key
    this.discs.forEach(o=>this.scene.remove(o))
    this.discs=state.pieces.map(p=>{
      const obj=createDisc(p[3],p[4])
      plane(obj,this.dShadow,0,.0006,0,.102,.1)
      obj.position.set(p[0]/1000-1.5,0,p[1]/1000-1)
      this.scene.add(obj);return obj
    })
    this.cars.forEach((o,i)=>o.position.set(state.cars[i][0]/1000-1.5,0,state.cars[i][1]/1000-1))
    this.trails=[[],[]]
  }
  project(x,z,height=.012){
    const p=new T.Vector3(x/1000-1.5,height,z/1000-1).project(this.camera)
    return [(p.x+1)*this.w/2,(1-p.y)*this.h/2]
  }
  at(x,y){
    this.pointer.setFromCamera({x:x*2/this.w-1,y:1-y*2/this.h},this.camera)
    const hit=new T.Vector3()
    this.pointer.ray.intersectPlane(new T.Plane(new T.Vector3(0,1,0),-.017),hit)
    return [(hit.x+1.5)*1000,(hit.z+1)*1000]
  }
  pulse(x,y,team){
    const p=new T.Mesh(this.pingGeo,ink([0xff2321,0x0074e5][team],{transparent:true,depthWrite:false}))
    p.position.set(x/1000-1.5,.023,y/1000-1);p.rotation.x=-pi/2
    this.scene.add(p);this.effects.push({p,t:0});this.flashes[team]=1
    if(this.bursts.length<44&&this.quality==='high'){
      for(let i=0;i<11;i++){
        const piece=new T.Mesh(this.particleGeometry,this.particleMaterials[i%3?team:2])
        const a=Math.random()*2*pi,speed=.15+Math.random()*.43
        const v=new T.Vector3(Math.sin(a)*speed,.26+Math.random()*.7,Math.cos(a)*speed)
        piece.position.copy(p.position);piece.lookAt(piece.position.clone().add(v))
        this.scene.add(piece);this.bursts.push({piece,v,t:0})
      }
    }
  }
  draw(state,dt,time,jump=false){
    const c=this.camera, s=this.scene
    if(state)this.setup(state)
    const intro=time-this.introAt
    const feature=state?.status==='countdown'&&this.cameraMode===0&&intro>=0&&intro<1.64
    const follow=this.cameraMode>=2 && state
    const smooth=(a,b)=>T.MathUtils.smoothstep(intro,a,b)
    const weight=feature?smooth(0,.35)*(1-smooth(1.31,1.64)):0
    const heading=2*smooth(.57,1.05)-1
    const transition=1-Math.exp(-dt*6.5)
    this.tilt+=((this.cameraMode===1?.001:follow?.96:.66)-this.tilt)*transition
    const b=this.tilt+weight*.335,d=6.28
    const sB=Math.sin(b),cB=Math.cos(b)
    const span=(1.18*cB+.21*sB)/(1+1.12*sB/d)+(1.18*cB)/(1-1.18*sB/d)
    const pixels=Math.min(this.w*.91/(3.32/(1-1.09*sB/d)),this.h*.746/span)
    this.zoom+=((follow?1.77:1)-this.zoom)*transition
    c.fov=2*Math.atan(this.h*.5/(pixels*d*(this.zoom+weight*1.16)))*180/pi
    const hero=follow?this.cars[this.cameraMode-2].position:null
    this.camX+=((hero?T.MathUtils.clamp(hero.x,-.92,.92):0)-this.camX)*transition
    this.camZ+=((hero?T.MathUtils.clamp(hero.z,-.59,.59):0)-this.camZ)*transition
    const aimX=this.camX+weight*heading*.96, aimZ=this.camZ-weight*heading*.67
    c.position.set(aimX,d*cB,aimZ+d*sB)
    c.lookAt(aimX,0,aimZ)
    c.setViewOffset(this.w,this.h,0,this.h*(.018+.02*sB),this.w,this.h)
    c.updateMatrixWorld()
    if(state){
      const k=jump?1:1-Math.exp(-dt*44)
      this.cover.visible=!!state.covered
      const move=(m,p)=>{
        const x=p[0]*.001-1.5,z=p[1]*.001-1
        const a=Math.abs(x-m.position.x)+Math.abs(z-m.position.z)>.18?1:k
        m.position.x+=(x-m.position.x)*a;m.position.z+=(z-m.position.z)*a
      }
      this.discs.forEach((m,i)=>{const p=state.pieces[i];m.visible=!state.covered;move(m,p);m.rotation.y=-p[2]})
      this.cars.forEach((m,i)=>{
        let p=state.cars[i];move(m,p)
        m.userData.animate(dt,p[2]/1000,p[3]/1000,time)
      })
    }
    for(let i=0;i<2;i++){
      this.flashes[i]*=Math.exp(-dt*3)
      this.scores[i].intensity=.14+this.flashes[i]*.73
      const pos=(time*.39+i*.08)%1
      this.sweeps[i].position.x=(i?1:-1)*(1.31-pos*1.1)
      this.sweeps[i].material.opacity=Math.pow(Math.sin(pos*pi),.6)
    }
    this.bursts=this.bursts.filter(o=>{
      o.t+=dt;o.v.y-=3.6*dt;o.piece.position.addScaledVector(o.v,dt)
      o.piece.scale.setScalar(Math.max(0,1-o.t*1.9))
      if(o.piece.position.y<=.005||o.t>=.52){s.remove(o.piece);return false}
      return true
    })
    this.effects=this.effects.filter(e=>{
      e.t+=dt;const h=e.t/.65
      e.p.scale.setScalar(.04+.25*h);e.p.material.opacity=Math.max(0,1-h)**2
      if(h>1){s.remove(e.p);e.p.material.dispose();return false}return true
    })
    this.r.render(s,c)
  }
}
