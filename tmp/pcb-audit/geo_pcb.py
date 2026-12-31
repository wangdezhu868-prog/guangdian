import pathlib,zipfile,json,collections,math
root=pathlib.Path('tmp/pcb-audit')
src=next((root/'H750-Source_backup').glob('before-routing*.epro2'))
def read(f):
 z=zipfile.ZipFile(f)
 data=z.read(next(x for x in z.namelist() if x.endswith('.epru'))).decode('utf8')
 docs={}
 for line in data.split('|\n'):
  if not line:continue
  h,s=line.split('||',1); h=json.loads(h); a=json.loads(s) if s else None
  if h['type']=='DOCHEAD':
   d=docs.setdefault((a['docType'],a['uuid']),[])
  d.append((h,a))
 return docs
docs=read(src)
pcb=next(d for (kind,uid),d in docs.items() if kind=='PCB')
def by(t,d=pcb):return [(h['id'],a) for h,a in d if h['type']==t and a]
p={h['id']:a for h,a in pcb if 'id'in h}
refs={a['value']:a['parentId'] for i,a in by('ATTR') if a['key']=='Designator'}
N={tuple(json.loads(i)[1:]):a['padNet'] for i,a in by('PAD_NET')}
A=collections.defaultdict(dict)
for i,a in by('ATTR'): A[a['parentId']][a['key']]=a['value']

import shapely as S
from shapely.geometry import Point, LineString, box, Polygon
from shapely.affinity import rotate,translate
def pathpts(v):
 if v[0]=='R':
  _,x,y,w,h,*_=v
  return [(x,y),(x+w,y),(x+w,y-h),(x,y-h),(x,y)]
 if v[0]=='CIRCLE':
  return list(Point(v[1],v[2]).buffer(v[3]).exterior.coords)
 pts=[tuple(v[:2])];i=2
 while i<len(v):
  if v[i]=='L':i+=1;continue
  if v[i]=='ARC':
   a=math.radians(v[i+1]);x0,y0=pts[-1];x,y=v[i+2:i+4];i+=4
   if abs(a)>1e-7:
    cx=(x+x0)/2-(y-y0)/(2*math.tan(a/2));cy=(y+y0)/2+(x-x0)/(2*math.tan(a/2))
    n=math.ceil(abs(a)/0.1)
    for q in range(1,n):
     co=math.cos(a*q/n);si=math.sin(a*q/n)
     pts.append((cx+co*(x0-cx)-si*(y0-cy),cy+si*(x0-cx)+co*(y0-cy)))
   pts.append((x,y));continue
  if type(v[i])==str: raise Exception(str(v)[:150])
  pts.append(tuple(v[i:i+2]));i+=2
 return pts
L=(1,15,16,17,18,2)
obs=[]
def add(i,t,n,g):obs.append((i,t,n,g))
for i,a in by('VIA'): add(i,0,a['netName'],Point(a['centerX'],a['centerY']).buffer(a['viaDiameter']/2))
for i,a in by('LINE')+by('ARC'):
 if a['layerId'] not in L:continue
 v=[a['startX'],a['startY']]+(['ARC',a['angle']] if 'angle'in a else [])+[a['endX'],a['endY']]
 add(i,a['layerId'],a['netName'],LineString(pathpts(v)).buffer(a['width']/2))
for i,a in by('TEARDROP'):add(i,a['layerId'],a['netName'],Polygon(pathpts(a['path'])).buffer(0))
for ref,k in refs.items():
 c=p[k]
 for j,a in by('PAD',docs['FOOTPRINT',A[k]['Footprint']]):
  d=a['defaultPad'];w=d.get('width',100);h=d.get('height',100)
  g=box(-w/2,-h/2,w/2,h/2)
  if d['padType']=='OVAL':
   r=min(w,h)/2
   g=LineString([(-w/2+r,-h/2+r),(w/2-r,h/2-r)]).buffer(r)
  g=rotate(g,a['padAngle'],origin=(0,0))
  g=translate(g,a['centerX'],a['centerY']*(1 if c['layerId']==1 else -1))
  g=translate(rotate(g,c['angle'],origin=(0,0)),c['x'],c['y'])
  add(ref+'.'+a['num'],0 if a['hole'] else c['layerId'],N.get((k,a['num'],j),'?'),g)
idx=S.STRtree([o[-1] for o in obs])
def near(g,layer,net=None,r=40):
 return sorted([(round(g.distance(geom),3),i,t,n) for m in idx.query(g.buffer(r)) for i,t,n,geom in [obs[m]] if (not t or not layer or layer==t) and (net!=n or (t==0 and not layer)) and g.distance(geom)<=r])
def fill(i):
 out=[]
 for a in p['["POURED","'+i+'"]']['pourFill']:
  rings=[[(x*10,y*10)for x,y in pathpts(r)] for r in a['path']]
  out.append(Polygon(rings[0],rings[1:]).buffer(0))
 return out

