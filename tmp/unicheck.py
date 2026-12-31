from unibuild import *
import shapely as sh
import networkx as nx
from shapely.geometry import box,Point,LineString
from shapely.affinity import rotate
from PIL import Image, ImageDraw, ImageFont
L=[1,2,15,16,17,18]
geo=[];objs=[];touched=[];idx={}
def put(label,n,layers,g,new=False):
 idx[label]=len(geo)
 if new:touched.append(len(geo))
 geo.append(g);objs.append((label,n,set(layers)))
ap=attrs(pcb);pa=pads(pcb)
for v in typ(pcb,'COMPONENT'):
 i=v[1];name=ap[i]['Designator']
 p=lib(ap[i]['Footprint'])
 for cutout in typ(p,'FILL'):
  if cutout[4]!=12:continue
  c=cutout[7]
  if type(c[0])==list:c=c[0]
  assert c[0]=='CIRCLE'
  x,y=pinpath(v[4],v[5],[None]*6+c[1:3],v[6])
  put(name+'-'+cutout[1],'',L,Point(x,y).buffer(c[3]))
 for a in typ(p,'PAD'):
  x,y=pinpath(v[4],v[5],a,v[6])
  w,h=a[10][1:3];g=box(x-w/2,y-h/2,x+w/2,y+h/2)
  g=rotate(g,a[8]+v[6],(x,y))
  net=pa[i].get(a[5],'')
  put(name+'.'+a[5],net,L if a[4]==12 else [v[3]],g,name in meta or (name=='U4' and a[5]=='3'))
for a in typ(pcb,'LINE'):
 if a[4] in L:put(a[1],a[3],[a[4]],LineString([a[5:7],a[7:9]]).buffer(a[9]/2),int(a[1][1:])>=110000 or a[1] in ('e273','e274'))
for a in typ(pcb,'ARC'):
 if a[4] in L:
  ang=math.radians(a[9]);x,y=a[5:7];dx,dy=a[7]-x,a[8]-y
  bx=x+(dx-dy/math.tan(ang/2))/2;by=y+(dy+dx/math.tan(ang/2))/2
  geoarc=LineString([(bx+(x-bx)*math.cos(t)-(y-by)*math.sin(t),by+(x-bx)*math.sin(t)+(y-by)*math.cos(t))for t in [ang*i/36 for i in range(37)]])
  put(a[1],a[3],[a[4]],geoarc.buffer(a[10]/2))
for a in typ(pcb,'VIA'):put(a[1],a[3],L,Point(a[5:7]).buffer(a[8]/2),int(a[1][1:])>=110000)
for a in typ(pcb,'PAD'):put(a[1],a[3],L,Point(a[6:8]).buffer(a[10][1]/2))
for a in typ(pcb,'TEARDROP'):
 pts=a[4];k=0;ps=[]
 while k<len(pts):
  if pts[k]=='L':k+=1
  elif pts[k]=='ARC':k+=2
  elif isinstance(pts[k],str):break
  else:ps.append(pts[k:k+2]);k+=2
 if len(ps)>=3:put(a[1],a[2],[a[3]],sh.Polygon(ps).buffer(0))
tree=sh.STRtree(geo);graph=nx.Graph()
worst={};issues=[]
for j in range(len(geo)):
 idj,nj,lj=objs[j]
 if not nj:continue
 graph.add_node(j)
 for i in tree.query(geo[j].buffer(24 if j in touched else .03)):
  if i==j:continue
  idi,ni,li=objs[i]
  if not lj&li:continue
  dist=geo[j].distance(geo[i])
  if ni!=nj and j in touched:
   if nj not in worst or worst[nj][0]>dist:worst[nj]=(round(dist,4),idj,idi,ni)
   if dist<5.99:issues.append((idj,idi,nj,ni,dist))
  if ni==nj and dist<0.03: graph.add_edge(j,i)
print('clearance',worst,'flags',issues[:15])
for n in ['PB8','PB9','CANH','CANL','USB2_VBUS_ISLAND','$2N1085']:
 pts=[i for i,o in enumerate(objs)if o[1]==n and '.' in o[0]]
 print(n,[[objs[i][0] for i in grp if i in pts] for grp in nx.connected_components(graph) if any(i in grp for i in pts)])
 assert pts and len(set(pts)-nx.node_connected_component(graph,pts[0]))==0
for p in ['U52.3','U52.5','C81.1','C82.1']:
 assert idx['e10490'] in nx.node_connected_component(graph,idx[p]),p
for p in ['U52.2','U52.8','D12.3','C81.2','C82.2','J1.1','J1.5','J1.6']:
 assert any(len(objs[i][2])==6 for i in nx.node_connected_component(graph,idx[p]))
print('power checks ok')
assert not issues

