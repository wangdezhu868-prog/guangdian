import numpy as np
z=np.load("tmp/laneprobe.npy")
t,x,y,ox,oy,vx,vy,seen,cx,cy=z[:,:,:10].transpose(2,0,1)
s=np.arange(x.shape[1])%2
f=1-2*s
hits=z[:,:,10:].reshape(*x.shape,32,4)
u,w,team,val=hits.transpose(3,0,1,2)
dx=(x[:,:,None]-u)*f[:,None];dy=w-y[:,:,None]
pieces=(u>0)&(dx>=175)&(dx<580)&(abs(dy)<270)&(abs(dy)<=(dx-147)*.9004)
cnt=pieces.sum(-1)
own=((team==s[:,None])&pieces&(val>0)).sum(-1)
far=(np.maximum(abs(ox-x),abs(oy-y))>470)&(seen>0)
carx=1500+(x-1500)*f
for dymax in (240,360,540):
 for vel in (1.,-.01,-.3):
    base=(abs(y-1000)<dymax)&(carx>=950)&(carx<=2330)&(cx*f<vel)&(own>0)
    print(dymax,vel,'counts >= 2,4,6',[(int(((cnt>=i)&base).any(0).sum()),int(((cnt>=i)&base&far).any(0).sum())) for i in [2,4,6]])
base=(abs(y-1000)<340)&(carx>=950)&(carx<=2330)&(cx*f<-.01)&(own>0)&(cnt>=3)&far
a=np.where(base.any(0))[0]
b=base[:,a].argmax(0)
for v in (t,carx,y,cnt,own,cx*f,cy):print(np.round(np.percentile(v[b,a],[0,25,50,75,100]),2))
