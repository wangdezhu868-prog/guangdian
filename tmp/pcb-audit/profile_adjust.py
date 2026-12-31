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

from pathlib import Path
dst=Path('output/H750-DM/fabrication')
tb=next(root.glob('H750-Teacher_backup/*.epro2'))
rt=next(dst.glob('*_backup/*routed*.epro2'))
def blocks(path):
 d=read(path); b=next(v for (k,u),v in d.items() if k=='PCB')
 return d,b
dt,bt=blocks(tb)
df,bf=blocks(rt)


def attrs(b):
 a=collections.defaultdict(dict)
 for i,v in by('ATTR',b):a[v['parentId']][v['key']]=v['value']
 return {v['Designator']:(k,v)for k,v in a.items()if v.get('Designator')}
def schem(doc):
 return {n:(i,v)for (t,uid),b in doc.items() if t=='SCH_PAGE' for n,(i,v)in attrs(b).items()}
def meta(doc,kind,k):
 return by('META',doc[kind,k])[0][1]
def nets(b):
 r={k:n for n,(k,v) in attrs(b).items()}
 return {(r[c],pin,pad):v['padNet'] for i,v in by('PAD_NET',b) for _,c,pin,pad in [json.loads(i)]}
def objects(b):return {h['id']:(h['type'],a) for h,a in b if a and 'id'in h}
def loadj(file):return json.loads((root/file).read_text('utf-8-sig'))

from shapely import Polygon,box
from shapely.geometry.polygon import orient
import hashlib,copy
title="H750-DM"
assert hashlib.sha256(rt.read_bytes()).hexdigest()=="32c5ded3aa4d1503a888ceee707e268b097b6c50b1d8eac996f6efb0ae0ea2e6"
B=objects(bf)
def poly(raw):
 if raw[0]=='R':
  _,x,y,w,h,theta,r=raw
  assert theta==r==0
  return box(x,y-h,x+w,y)
 assert raw[2]=='L'
 nums=raw[:2]+raw[3:]
 assert len(nums)%2==0
 return Polygon(zip(nums[::2],nums[1::2]))
board=poly(B['e220'][1]['path'])
margin=13.0 # 0.3302 mm nominal setback, including re-entrant corner
safe=board.buffer(-margin,join_style=2)
change={}
for k,v in by('POUR',bf):
 assert len(v['path'])==1
 shape=poly(v['path'][0]);assert shape.is_valid
 if safe.covers(shape):continue
 clipped=shape.intersection(safe)
 assert clipped.geom_type=='Polygon' and clipped.is_valid and len(clipped.interiors)==0
 clipped=orient(clipped,sign=1 if shape.exterior.is_ccw else -1)
 flat=[round(q,4)for xy in clipped.exterior.coords for q in xy]
 path=flat[:2]+['L']+flat[2:]
 assert poly(path).is_valid and poly(path).symmetric_difference(clipped).area<1
 assert board.boundary.distance(poly(path))>=12.999
 change[k]=dict(v,path=[path]);print(k,round(shape.area*.0254**2,2),round(clipped.area*.0254**2,2),len(path))
assert len(change)==14
line=B['e10319'][1]
assert line['netName']=='+5V' and line['layerId']==18 and line['width']==59.0551
for end,ident in [('start','e3265'),('end','e3266')]:
 assert all(B[ident][1]['center'+ax]==line[end+ax]for ax in 'XY')
change['e10319']=dict(line,width=round(1.30/.0254,4))
z=zipfile.ZipFile(rt);filename=next(k for k in z.namelist() if k.endswith('.epru'))
data=z.read(filename).decode()
def fmt(v):return json.dumps(v,ensure_ascii=False,separators=(',',':'))
head,metaPCB=bf[0]; ticket=head['ticket']; recs=[]
for h,a in bf[1:]:
 k=h['id']
 if h['type']=='POURED':continue
 if k in change:
  ticket+=1
  h=dict(h,firstTicket=h.get('firstTicket',h['ticket']),ticket=ticket)
  a=change[k]
 recs.append((h,a))
assert len(set(h["id"] for h,a in recs))==len(recs)
recs.insert(0,(dict(head,ticket=ticket+1),metaPCB))
begin=data.index('{"type":"DOCHEAD","ticket":'+str(head['ticket'])+'}||{"docType":"PCB"')
end=data.find('{"type":"DOCHEAD"',begin+1)
output=data[:begin]+''.join(fmt(h)+'||'+(fmt(a) if a is not None else '')+'|\n'for h,a in recs)+(data[end:] if end>=0 else '')
(root/'profile.epru').write_bytes(output.encode())
out=root/(title+'.epro2')
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as f:
 for k in z.namelist():
  if k==filename:f.writestr(title+'.epru',output.encode())
  elif k=='project2.json':f.writestr(k,fmt(dict(json.loads(z.read(k)),title=title)))
  elif not k.endswith(metaPCB['uuid']+'.webp'):f.writestr(k,z.read(k))
dnew,bnew=blocks(out)
assert set(dnew)==set(df)
assert all(dnew[k]==df[k]for k in dnew if k[0]!='PCB')
assert bnew==recs
assert nets(bnew)==nets(bf)
print(out,len(bnew),len(change),len(by('POUR',bnew)))
