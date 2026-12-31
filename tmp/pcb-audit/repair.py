"""Construct local JLCEDA 3.2 project archive from the native before-routing backup."""
from geo_pcb import *
from copy import deepcopy
import hashlib,sys
title='H750-DM-Drive'
z=zipfile.ZipFile(src)
fn=next(k for k in z.namelist() if k.endswith('.epru'))
data=z.read(fn).decode('utf8')
(root/'before.epru').write_bytes(data.encode())
assert len(pcb)==9317 and len(refs)==159 and p['e934']['startX']==2221.7136
assert p[refs['C83']]['layerId']==2 and p[refs['C84']]['y']<0 and p[refs['C85']]['y']<0
assert len(by('POURED'))==20 and len(by('POUR'))==20
P='+3.3V'; G='GND'; V='VDDA_3V3'
new=[];change={};checks=[]
def modify(key,**d):
 a=deepcopy(p[key]);a.update(d);change[key]=a
def insert(kind,tag,template,**kwargs):
 a=deepcopy(p[template]);a.update(kwargs);a['zIndex']=max(x.get('zIndex') or 0 for x in p.values() if isinstance(x,dict))+len(new)+1
 uid=hashlib.sha256(('H750-DM pcb '+tag).encode()).hexdigest()[:16]
 assert uid not in p
 new.append(({'type':kind,'id':uid},a))
def via(tag,net,x,y):
 g=Point(x,y).buffer(8.95)
 gaps=[r for r in near(g,0,None,30) if r[3]!=net or '.' in r[1] or r[2]==0]
 print(tag,'via',x,y,gaps[:3]);assert not gaps or gaps[0][0]>7
 insert('VIA',tag,'e10564',netName=net,centerX=x,centerY=y)
 checks.append((tag,0,net,g))
def tr(tag,layer,n,w,pts,edit=False):
 for j,((x,y),(u,v)) in enumerate(zip(pts,pts[1:])):
  x,y,u,v=[round(t,4) for t in (x,y,u,v)]
  g=LineString([(x,y),(u,v)]).buffer(w/2)
  args=dict(netName=n,layerId=layer,startX=x,startY=y,endX=u,endY=v,width=w)
  gaps=[r for r in near(g,layer,n,15) if r[1] not in ('e934','e935')]
  print(tag,j,gaps[:2]);assert not gaps or gaps[0][0]>6.3
  if edit: modify(tag,**args)
  else: insert('LINE',tag+str(j),'e935',**args)
  checks.append((tag+str(j),layer,n,g))
def place(ref,x,y,angle,lx,ly,size):
 k=refs[ref]
 modify(k,layerId=2,x=x,y=y,angle=angle)
 for aid,a in by('ATTR'):
  if a['parentId']!=k:continue
  extra=dict(x=lx,y=ly,fontSize=size,strokeWidth=6,angle=0) if a['key']=='Designator' else {}
  modify(aid,layerId=4,**extra)
 for j,a in by('PAD',docs['FOOTPRINT',A[k]['Footprint']]):
  n=N[k,a['num'],j];d=a['defaultPad'];w=d['width']/2;h=d['height']/2
  g=translate(rotate(box(a['centerX']-w,-h,a['centerX']+w,h),angle,origin=(0,0)),x,y)
  hits=near(g,2,None,18);print(ref,a['num'],n,g.bounds,hits[:3]);assert not hits or hits[0][0]>7
  checks.append((ref+'.'+a['num'],2,n,g))
via('VDD75',P,2215.8,1823.5)
tr('e934',1,P,10,[(2215.8,1823.5),(2204.7239,1834.5761)],True)
tr('e935',1,P,10,[(2204.7239,1834.5761),(2204.7239,1868.1143)],True)
tr('VSS74',1,G,10,[(2185.0439,1868.1143),(2185.0439,1814.9561),(2196,1804),(2196,1753.6948)])
place('C84',1603.4189,2488.6,180,1662,2526.6,40)
via('AG_return',G,1630.9789,2453.6)
tr('C84V',2,V,14,[(1575.8589,2429.9693),(1575.8589,2488.6)])
tr('C84G',2,G,15,[(1630.9789,2488.6),(1630.9789,2453.6)])
tr('C83G',2,G,15,[(1720.4574,2468.5118),(1645.8907,2468.5118),(1630.9789,2453.6)])
place('C85',2420,2634,-90,2595,2590,40)
via('DG_return',G,2365,2751.7)
tr('C85V',2,P,18,[(2426.2941,2518.0263),(2420,2524.3204),(2420,2571.3)])
tr('C85G',2,G,18,[(2420,2696.7),(2365,2751.7)])
for i,(tag,l,n,g) in enumerate(checks):
 for other,L2,N2,G2 in checks[:i]:
  if (not l or not L2 or l==L2) and N2!=n:assert g.distance(G2)>6.4,(tag,other)
# the earlier minimal layout already removed these three decorative marks
drop={'e355','e373','e471'}
modify('e1553',x=2280,text='H750 DM   针脚对应表',fontSize=92)
assert all(p[i]['layerId'] in (3,4) for i in drop)
def fmt(v):return json.dumps(v,ensure_ascii=False,separators=(',',':'))
records=[];ticket=pcb[0][0]['ticket']
for h,a in pcb[1:]:
 k=h['id']
 if k in drop or h['type']=='POURED':continue
 if k in change:
  ticket+=1
  h=dict(h,firstTicket=h.get('firstTicket',h['ticket']),ticket=ticket)
  a=change[k]
 records.append((h,a))
for h,a in new:
 ticket+=1;records.append((dict(h,ticket=ticket),a))
assert len(set(h['id']for h,a in records))==len(records)
head,meta=pcb[0]
records.insert(0,(dict(head,ticket=ticket+1),meta))
from_ind=data.index('{"type":"DOCHEAD","ticket":'+str(head['ticket'])+'}||{"docType":"PCB"')
end=data.find('{"type":"DOCHEAD"',from_ind+1)
output=data[:from_ind]+''.join(fmt(h)+'||'+(fmt(a) if a is not None else '')+'|\n'for h,a in records)+(data[end:] if end>=0 else '')
(root/'after.epru').write_bytes(output.encode())
out=root/(title+'.epro2')
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as f:
 for k in z.namelist():
  if k==fn:f.writestr(title+'.epru',output.encode())
  elif k=='project2.json':f.writestr(k,fmt(dict(json.loads(z.read(k)),title=title)))
  elif not k.endswith(meta['uuid']+'.webp'):f.writestr(k,z.read(k))
d2=read(out)
assert d2.keys()==docs.keys()
for k,d in docs.items():
 if k[0]!='PCB':assert d==d2[k]
 else:
  assert d2[k]==records
  for kind in ('PAD_NET','NET','RULE','RULE_SELECTOR','POUR','TEARDROP','LAYER','LAYER_PHYS','REGION','DIMENSION'):assert by(kind)==by(kind,d2[k])
print('Unchanged non-PCB docs',len(d2)-1,'changed IDs',list(change),'new',len(new),out)

