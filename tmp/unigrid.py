from unibuild import *
import numpy as np,cv2
from scipy.ndimage import label
cv2.setNumThreads(1)
sources=[(1956,1643),(970,1731),(530,1639),(223,1453)]
def cc(lay):
 cost=np.ones((1800,2800),dtype=np.uint8)
 def xy(p):return (round(p[0]-360),round(p[1]-680))
 for v in typ(pcb,'VIA'):
  if v[3]!='PB9':cv2.circle(cost,xy(v[5:7]),math.ceil(v[8]/2+10),0,-1)
 for v in typ(pcb,'LINE')+typ(pcb,'ARC'):
  if v[3]!='PB9' and v[4]==lay:cv2.line(cost,xy(v[5:7]),xy(v[7:9]),0,math.ceil(v[-2]+20)+(14 if v[0]=='ARC' else 0))
 for v in typ(pcb,'PAD'):cv2.circle(cost,xy(v[6:8]),110,0,-1)
 for v in typ(pcb,'TEARDROP'):
  if v[2]!='PB9' and v[3]==lay:cv2.circle(cost,xy(v[4][:2]),15,0,-1)
 cost[:,0:25]=0;cost[:25,:]=0
 lab,_=label(cost,np.ones((3,3)))
 print(lay,'dest',lab[260,2215],'sources',[lab[y,x] for x,y in sources])
 return lab
grids={l:cc(l) for l in [16,17,2]}
def pads_v():
 c=np.ones((1800,2800),np.uint8)
 def xy(p):return (round(p[0]-360),round(p[1]-680))
 for v in typ(pcb,'VIA'):cv2.circle(c,xy(v[5:7]),32,0,-1)
 for v in typ(pcb,'LINE')+typ(pcb,'ARC'):
  if v[4]in (1,2,16,17,15,18):cv2.line(c,xy(v[5:7]),xy(v[7:9]),0,math.ceil(v[-2]+40)+(14 if v[0]=='ARC'else 0))
 for v in typ(pcb,'COMPONENT'):
  if v[1] not in ap:continue
  for p in typ(fp(ap[v[1]]['Designator']),'PAD'):
   a,b=xy(pinpath(v[4],v[5],p,v[6]));r=round(max(p[10][1:3])/2+21)
   cv2.rectangle(c,(a-r,b-r),(a+r,b+r),0,-1)
 return c
p=pads_v()
for a in grids:
 for b in grids:
  if a==b:continue
  for x,y in sources[:2]:
   if not grids[a][y,x]:continue
   yy,xx=np.where((grids[a]==grids[a][y,x])&(grids[b]==grids[b][260,2215])&(p>0))
   if len(xx):
    i=((xx-2140)**2+(yy-1160)**2).argmin(); print(a,b,x,y,len(xx),int(xx[i])+360,int(yy[i])+680)

