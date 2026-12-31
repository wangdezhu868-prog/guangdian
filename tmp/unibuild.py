import pathlib,sqlite3,json,os,re,collections,sys
f=next(pathlib.Path('.').glob('STM32H750VBT6*.eprj2'))
con=sqlite3.connect(f.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
con.row_factory=sqlite3.Row
Q=con.execute
import base64,gzip
def unpack(s):return gzip.decompress(base64.b64decode(s[6:])).decode('utf8') if s.startswith('base64') else s
def data(s):return [json.loads(l) for l in unpack(s).splitlines() if l.strip()]
docs=[data(x[0]) for x in Q("select dataStr from documents order by docType, length(dataStr) desc")]
sch,pwr,pcb=docs
def typ(rows,t):return [x for x in rows if x and x[0]==t]

def attrs(d):
 a=collections.defaultdict(dict)
 for l in typ(d,'ATTR'):
  if d is pcb:a[l[3]][l[7]]=l[8]
  else:a[l[2]][l[3]]=l[4]
 return a
ap,am,aw=map(attrs,[pcb,sch,pwr])
def pads(d):
 b=collections.defaultdict(dict)
 for l in typ(d,'PAD_NET'): b[l[1]][l[2]]=l[3]
 return b
pa=pads(pcb)
parts={ap[x[1]].get('Designator'):x[1] for x in typ(pcb,'COMPONENT')}
cp={x[1]:x for x in typ(pcb,'COMPONENT')}
devices={x[0]:x[1] for x in Q('select uuid,title from devices')}

def fp(n):return data(Q('select dataStr from components where uuid=?',[devinfo(ap[parts[n]]['Device'])['Footprint']]).fetchone()[0])

def devinfo(i):return dict(Q('select key,value from attributes where device_uuid=?',[i]))
def cmp(i):return data(Q('select dataStr from components where uuid=?',[i]).fetchone()[0])
def sym(n):return cmp(devinfo(ap[parts[n]]['Device'])['Symbol'])

from copy import deepcopy as dc
from uuid import uuid5, NAMESPACE_URL
from pathlib import Path
import math, csv
from unipower import fix
from uniarchive import export
out=Path('output/H750-DM')
out.mkdir(exist_ok=True,parents=True)
project='H750-UniBoard-DM-CAN'
def uid(s):return uuid5(NAMESPACE_URL,project+'/'+s).hex
def enc(d):return 'base64'+base64.b64encode(gzip.compress((''.join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in d)).encode('utf8'),mtime=0)).decode()
old=next(Path('output').rglob('电赛.eprj'))
ref=sqlite3.connect(old.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
base=sqlite3.connect(':memory:')
base.row_factory=sqlite3.Row
B=base.execute
for (sql,)in ref.execute("select sql from sqlite_master where sql not null and type in ('table','index') and name not like 'sqlite_%' order by type desc"):
 B(sql)
def add(t,d):
 cols=[l[1] for l in B('pragma table_info('+t+')') if l[1] in d]
 B(f'INSERT INTO {t} ('+','.join('['+k+']'for k in cols)+') VALUES ('+','.join('?'for k in cols)+')',[d[k]for k in cols])
for t in 'db_versions users projects project_members schematics attributes devices components system_config'.split():
 for r in (ref if t=='db_versions' else con).execute('select * from '+t):
  if t=='db_versions':B('insert into db_versions values (?,?)',r);continue
  a=dict(r)
  if t=='users':
   for key in ('password','username','nickname','avatar','preference'):a[key]='' if key!='nickname' else 'Local'
  if t=='projects':a.update(name=project,thumb='',content='')
  add(t,a)
print('table copied')
original=dc(pcb)
fix(sch,pwr,pcb)
remove=set(['U7','U8','R14','MOTOR_STBY','ENCODER_VCC']+['C'+str(i) for i in range(22,36)]+['D'+str(i) for i in range(8,12)]+['CN'+str(i) for i in range(2,6)])
oldnet={l[1] for l in typ(pcb,'NET') if re.match(r'(MOTOR_|ENCODER_|OUT_[ABCD][12]$|\$1N10536$)',l[1])}
print('old',len(oldnet), 'records',len(pcb))
rid={parts[n] for n in remove}
# Retain U13's CPU side and disconnect the unused odd row.
def cut_s(l):
 if l[0]=='COMPONENT':
  x,y=l[3:5]
  return x>=1600 and y<880 and not(l[1]=='e22582' or x==1830 and 230<=y<=420)
 if l[0]=='WIRE':
  x,y=l[2][0][:2]
  return x>=1600 and y<880 and not(x==1830 and 230<=y<=420)
 return l[1] in ('e5192','e5193','e27990','e28041','e28042')
sids={l[1] for l in sch if cut_s(l)}
sch[:]=[l for l in sch if str(l[1])not in sids and not(l[0]=='ATTR' and l[2].split('e',2)[0]=='' and re.match('^e[0-9]+',l[2]) and re.match('^e[0-9]+',l[2])[0] in sids)]
cnt=iter(range(110000,180000))
def idn():return 'e'+str(next(cnt))
def scattr(i,key,v,x=None,y=None,show=0):
 sch.append(['ATTR',idn(),i,key,v,0,show,x,y,0,'st4',0])
for l in typ(sym('U13'),'PIN'):
 if l[4]<0:scattr('e22582'+l[1],'NO_CONNECT','yes',1800+l[4],325+l[5])
for l in typ(sch,'HEAD'):l[1]['maxId']=180000
def cut(l):
 t,k=l[:2]
 if t=='POURED' or k in ('e17797','e17798','e17799','e22904','e22905'):return True
 if t=='LAYER' and k in (1,2,3,4,11,12,15,16,17,18,57):l[4]=1 if k==4 else 3
 if t=='ACTIVE_LAYER':l[1]=1
 if t=='NET':return k in oldnet
 if t=='RULE_SELECTOR':return k[1]in oldnet
 if t=='COMPONENT':return k in rid
 if t=='PAD_NET':
  if k==parts['U13'] and l[3]in oldnet:l[3]=''
  return k in rid
 if t=='ATTR':return l[3]in rid
 if t in ('LINE','ARC','VIA'):
  net=l[3]
  if net in oldnet: return True
  if net=='+12V' and (l[5]>1120 or k=='e893'):return True
  if net=='AGND' and (l[5]>1530 or l[6]<170 or (t!='VIA' and min(l[6],l[8])<172)):return True
  if net=='GND' and t=='VIA' and 1840<l[5]<3170 and l[6]<920:return True
  if net=='+5V' and 1800<l[5]<3200 and l[6]<1060:return True
  if net=='+3.3V' and (k in ('e10502','e10503','e10504','e10505','e11267','e11268','e10497','e10498')):return True
 if t=='STRING' and k in ('e6609','e6610','e6611','e6612'):return True
 if t=='STRING' and (re.match(r'^(?:ENC[A-D]|[ABCD]IN|PWM[ABCD])',l[6]) or 'STBY'in l[6]):return True
 if t=='POUR':
  if l[3]=='AGND':
   p=l[8][0];l[8]=[p[:15]+[1510,689.0124,1510,0,0,0,0,1221.3243]]
  if l[3]=='GND' and l[8][0][0]=='R':l[8][0][4]=3149.6063
 return False
pcb[:]=[l for l in pcb if not cut(l)]
# Remove residual cached teardrops if the parent line, component or pad is gone.
def clean():
 valid={x[1]for x in pcb if x[0] in ('LINE','ARC','VIA','PAD','COMPONENT')}
 valid.update(x[1]+x[4]for x in typ(pcb,'PAD_NET') if x[4])
 bad={x[1] for x in typ(pcb,'CONNECT') if not set(x[2])<=valid}
 pcb[:]=[x for x in pcb if not (x[0] in ('CONNECT','TEARDROP') and (x[1]in bad or (x[0]=='TEARDROP' and x[2]in oldnet)))]
clean()
print('AGND',next(x[8]for x in typ(pcb,'POUR') if x[3]=='AGND'))
def newlib(template, name, records):
 k=uid("component-"+name)
 a=dict(Q('select * from components where uuid=?',[template]).fetchone())
 a.update(uuid=k,title=name.lower(),display_title=name,description=name,source='',dataStr=enc(records))
 add('components',a)
 return k
def make_symbol(name,prefix,names,nleft):
 template=sym('U3')
 s=dc(template[:11])
 s[6][1]=name+'.1';s[6][2]={'BBOX':[-38,-10*nleft,38,10*nleft]}
 s[7][4]=name;s[8][4]=prefix+'?'
 s[9][2:6]=[-38,10*nleft,38,-10*nleft];s[10][2:4]=[-34,10*nleft-4]
 for i,label in enumerate(names,1):
  sign=-1 if i<=nleft else 1
  row=i-1 if sign==-1 else len(names)-i
  y=(nleft-1-2*row)*10 if sign==-1 or nleft*2==len(names) else 0
  pn='e'+str(5+4*i)
  s+=[['PIN',pn,1,None,sign*50,y,12,0 if sign==-1 else 180,None,0,0,1],
      ['ATTR','e'+str(6+4*i),pn,'NAME',label,False,True,sign*33,y-5,0,'st3' if sign==-1 else 'st4',0],
      ['ATTR','e'+str(7+4*i),pn,'NUMBER',str(i),False,True,sign*39,y+1,0,'st4' if sign==-1 else 'st3',0],
      ['ATTR','e'+str(8+4*i),pn,'Pin Type','Undefined',False,False,sign*50,y,0,'st2',0]]
 return newlib(ap[parts['U3']]['Device'] if False else devinfo(ap[parts['U3']]['Device'])['Symbol'], name,s)
def newdevice(template,name,supplier,manufacturer,fid,sid,prefix,desc):
 a=dict(Q("select * from devices where uuid=?",[ap[parts[template]]['Device']]).fetchone())
 k=uid('device-'+name)
 a.update(uuid=k,title=name.lower(),display_title=name,description=desc,images='',source='')
 add('devices',a)
 d={'Name':'={Manufacturer Part}','Supplier Part':supplier,'Manufacturer':manufacturer,'Manufacturer Part':name,'Supplier':'LCSC','Symbol':sid,'Designator':prefix+'?','Footprint':fid,'Description':desc,'Convert to PCB':'yes','Add into BOM':'yes','LCSC Part Name':name,'Supplier Footprint':B('select display_title from components where uuid=?',[fid]).fetchone()[0]}
 for key,value in d.items():add('attributes',dict(key=key,value=value,device_uuid=k))
 return k
def rdev(name,num,desc,foot):
 s=dc(sym('R1'))
 for l in s:
  if not l:continue
  if l[0]=='PART':l[1]=name+'.1'
  if l[0]=='ATTR'and l[3]=='Symbol':l[4]=name
 sid=newlib(devinfo(ap[parts['R1']]['Device'])['Symbol'],name,s)
 return newdevice('R1',name,num,'UNI-ROYAL',foot,sid,'R',desc)
def info(k):return dict(B('select key,value from attributes where device_uuid=?',[k]))
def lib(k):return data(B('select dataStr from components where uuid=?',[k]).fetchone()[0])
def substitute(n,ref,k):
 i=parts[n]
 d=info(k)
 assert d['Footprint']==ap[i]['Footprint']
 sc=next(i for i,ad in aw.items() if ad.get('Designator')==n)
 for l in typ(pwr,'COMPONENT'):
  if l[1]==sc:l[2]=typ(lib(d['Symbol']),'PART')[0][1]
 for l in typ(pwr,'ATTR'):
  if l[2]==sc and l[3]in ['Designator','Symbol','Device']:l[4]=dict(Designator=ref,Symbol=d['Symbol'],Device=k)[l[3]]
 for l in typ(pcb,'ATTR'):
  if l[3]==i and l[7]in ('Designator','Device'):l[8]=ref if l[7]=='Designator' else k
substitute('R1','R1',next(k for k,v in devices.items() if v=='0603waf2201t5e'))
substitute('L22','R61',rdev('0603WAF0000T5E','C21189','0R GND LINK',ap[parts['L22']]['Footprint']))
# Layout from TI package D0008A land pattern, dimensions in mil.
so='SOIC-8_TI_D0008A'
ff=[x for x in dc(fp('Q2')) if x and x[0] in ('DOCTYPE','LAYER','LAYER_PHYS','ACTIVE_LAYER')]
ff+=[['POLY','e1',0,'',48,2,['R',-129,108,258,216,0,0],0],
     ['POLY','e2',0,'',3,6,['R',-69,98,138,196,0,0],0],
     ['POLY','e3',0,'',3,6,['CIRCLE',-54,82,6],0]]
for j in range(1,9):
 x=round(2.7/0.0254,4)*(-1 if j<=4 else 1)
 y=75-50*(j-1 if j<=4 else 8-j)
 ff.append(['PAD','e'+str(j+3),0,'',1,str(j),x,y,0,None,['RECT',61.0236,23.622,0],[],0,0,90,1,0,None,None,None,None,0])
ff+=dc(fp('Q2')[-3:]);ff[-3][8]=so
fid=newlib(ap[parts['Q2']]['Footprint'],so,ff)
can=newdevice('U7','TCAN3413DR','C22433320','Texas Instruments',fid,make_symbol('TCAN3413DR','U',['TXD','GND','VCC','RXD','VIO','CANL','CANH','STB'],4),'U','3.3 V CAN transceiver')
tvs=newdevice('Q2','PESD1CAN,215','C15771','Nexperia',ap[parts['Q2']]['Footprint'],make_symbol('PESD1CAN','D',['CANH','CANL','GND'],2),'D','CAN protection')
term=rdev('0603WAF1200T5E','C22787','120R CAN end only',ap[parts['R1']]['Footprint'])


for n in ['CANH','CANL']:
 pcb.extend([['NET',n,None,None,1,None,0,None],['RULE_SELECTOR',['NET',n],4,{}]])
meta={}
def pinpath(x,y,q,angle):
 dx,dy=q[6:8]
 for _ in range(int(angle%360/90)):dx,dy=-dy,dx
 return (round(x+dx,4),round(y+dy,4))
def line2(net,a,b):
 k=idn()
 sch.append(['WIRE',k,[[*a,*b]],'st10',0]);scattr(k,'NET',net,*a)
def mark(x,y,net,ang):
 k=idn()
 sch.append(['COMPONENT',k,'',x,y,ang,0,{},0])
 for l in typ(sch,'ATTR')[:1700]:
  if l[2]=='e1284':
   t=dc(l);t[1]=idn();t[2]=k
   if t[3]=='Name':t[4]=net
   if t[3]=='Relevance':t[7:9]=[x+10,y-25]
   sch.append(t)
 assert any(l[2]==k for l in typ(sch,'ATTR'))
def part(name,dev,nets,px,py,prot,sx,sy,dx,dy,label,txtpos=None):
 dd=info(dev);s=lib(dd['Symbol']);foot=lib(dd['Footprint'])
 p=idn();i=idn();uni='GD'+i
 sch.append(['COMPONENT',i,typ(s,'PART')[0][1],sx,sy,0,0,{},0])
 scattr(i,'Symbol',dd['Symbol']);scattr(i,'Device',dev)
 scattr(i,'Unique ID',uni)
 for k in ['Channel ID','Reuse Block','Group ID']:scattr(i,k,'')
 xo,yo=txtpos or (-25,25)
 scattr(i,'Designator',name,sx+xo,sy+yo,1);scattr(i,'Name',dd['Name'],sx+xo,sy+yo-13,1)
 nums={r[2]:int(r[4]) for r in typ(s,'ATTR') if r[3]=='NUMBER'}
 for pin in typ(s,'PIN'):
  n=nums[pin[1]];net=nets[n-1]
  x,y=sx+pin[4],sy+pin[5]
  if not net:scattr(i+pin[1],'NO_CONNECT','yes',x,y);continue
  ang=(pin[7]+180)%360
  dist=25
  if name=='J1' and n in (1,3):dist=62
  a,b=x+round(math.cos(math.radians(ang))*dist),y+round(math.sin(math.radians(ang))*dist)
  line2(net,(x,y),(a,b));mark(a,b,net,ang)
 pcb.append(['COMPONENT',p,0,1,px,py,prot,{'Unique ID':uni,'Reuse Block':'','Group ID':'','Channel ID':'$1'+i},0])
 for key,val in [('Designator',name),('Device',dev),('Footprint',dd['Footprint'])]:
  pcb.append(['ATTR',idn(),0,p,3,dx,dy,key,val,0,int(key=='Designator'),'default',38,5,0,0,3,0,0,0,0,0])
 pins={}
 for pad in typ(foot,'PAD'):
  j=int(pad[5]);net=nets[j-1]
  pcb.append(['PAD_NET',p,str(j),net,pad[1]])
  pins[j]=pinpath(px,py,pad,prot)
 meta[name]=dict(id=p,pins=pins,nets=nets,sch=i,dev=dev)
def note(x,y,s,st='st4'):sch.append(['TEXT',idn(),x,y,0,s,st,0])
def silk(x,y,s,sz=40,layer=3):
 pcb.append(['STRING',idn(),0,layer,x,y,s,'default',sz,round(sz*.13,2),0,0,3,0,0,0,0,0])
for l in typ(sch,'TEXT'):
 if l[1]=='e27991':pass
 if l[1]=='e27990':l[5]='FDCAN1'
for l in typ(pcb,'STRING'):
 if l[6]=='U13':l[6]='U13 GPIO'
for l in typ(sch,'ATTR')+typ(pwr,'ATTR'):
 if l[3]=='@Project Name':l[4]=project
note(1960,850,'FDCAN1  /  DM3520-1EC   x4','st7')
note(1630,812,'PB9 = TX   /   PB8 = RX   /   AF9   /   CAN 2.0,  1 Mbit/s')
note(1630,790,'One twisted pair.   End nodes only: 120 ohm.   No motor power here.')
note(1930,366,'J1   1 GND   2 CANL   3 CANH   4 NC')
note(1930,340,'DM cable: H to H, L to L. Verify polarity.')
note(1930,315,'R60: fit at bus end only.')
note(1930,289,'U13: spare GPIO on even pins. No shunts.')
note(1930,261,'P1: regulated 12 V only. Never use 24 V.')
note(1930,235,'USB2: data only, requires local power.')
note(1310,1070,'CAN1','st4')
part('U52',can,['PB9','GND','+3.3V','PB8','+3.3V','CANL','CANH','GND'],2500,690,-90,1760,673,2665,692,'TCAN3413DR',(-35,70))
part('J1',ap[parts['U48']]['Device'],['GND','CANL','CANH','','GND','GND'],2500,138,0,2140,497,2705,119,'SM04B-GHS-TB',(-66,-35))
part('D12',tvs,['CANH','CANL','GND'],2500,350,90,2110,687,2595,367,'PESD1CAN',(-45,49))
part('R60',term,['CANL','CANH'],2500,477,0,1885,517,2595,491,'120R',(-38,32))
for j,y in enumerate([583.7008,690]):
 part('C'+str(81+j),ap[parts['C22']]['Device'],['+3.3V','GND'],2322.44,y,180,1695,540-73*j,2115,y+17,'100nF',(-16,32))
def wire(n,layer,w,*pts):
 for u,v in zip(pts,pts[1:]):
  if u==v:continue
  pcb.append(['LINE',idn(),0,n,layer,*u,*v,w,0])
def via(n,x,y):
 pcb.append(['VIA',idn(),0,n,'',x,y,12,22,0,None,None,0,[]])
 return (x,y)
def pt(n,j):return meta[n]['pins'][j]
for pin,num in [(1,2),(5,6),(6,5)]:
 x,y=pt('J1',pin)
 wire('GND',1,12,(x,y),via('GND',x+(-57 if pin==6 else 57 if pin==5 else -22),y+(22 if pin==1 else 0)))
wire('GND',1,12,pt('D12',3),via('GND',2500,355))
for s,n,j,d,r,u in [(-1,'CANL',2,2,1,6),(1,'CANH',3,1,2,7)]:
 x,y=pt('J1',j)
 wire(n,1,9,(x,y),(x,258),(2500+s*37.4,round(258+37.4-abs(x-2500),4)),pt('D12',d),(2500+s*37.4,430),(2500+s*29.66,437.74),pt('R60',r),(2500+s*29.66,520),(2500+s*25,524.66),pt('U52',u))
for k,a in [(2,736),(8,525)]:
 x,y=pt('U52',k)
 wire('GND',1,12,(x,y),via('GND',x,a))
for c in ['C81','C82']:
 x,y=pt(c,2)
 wire('GND',1,12,(x,y),via('GND',2248,y))
wire('+3.3V',1,14,pt('U52',5),pt('C81',1),pt('C82',1),via('+3.3V',2350,805))
wire('+3.3V',1,14,pt('U52',3),(2475,710),(2455,690),pt('C82',1))
wire('+3.3V',17,14,(2350,805),(2350,880),(2329.7192,900.2808),(2329.7192,961.6164))
wire('PB8',1,6,pt('U52',4),via('PB8',2425,881))
wire('PB9',1,6,pt('U52',1),via('PB9',2575,940))
silk(1570,280,'H750  /  DM CAN',65)
silk(1570,145,'1 G   2 L   3 H   4 NC',43)
silk(2800,244,'CAN1   1M',52)
silk(2800,137,'NO 24V',52)
silk(1560,513,'PB8 RX   PB9 TX',42)
silk(2790,504,'R60 120R END',40)
silk(58,111,'P1: 12V ONLY',52)
silk(684,111,'NO MOTOR POWER',44)
silk(2960,175,'USB2 DATA ONLY',42,4)
print('PB points',meta['U52']['pins'])


# The former H-bridge clearance region stays on the input side only.
for rec in typ(pcb,'REGION'):
 if rec[1]=='e17892':
  rec[6]=[rec[6][0][:15]+[1500,322.8504,1500,0,84.3787,0]]
wire('PB8',17,5,(2213.6907,2320.9794),(2210,2324.6701),(2210,2369),(2238,2397),(2335,2397),(2514,2218),(2523,2218),(2571,2170),(2571,1650),(2643,1578),(2643,1564),(2608,1529),(2601,1529),(2560,1488),(2560,1337),(2558,1335),(2558,1273),(2560,1271),(2560,1249),(2541,1230),(2541,1153),(2465,1077),(2465,921),(2425,881))
via('PB9',2639,2409)
wire('PB9',2,5,(2316.0579,2322.8343),(2294.1657,2322.8343),(2281,2336),(2281,2359),(2338,2416),(2455,2416),(2469,2402),(2503,2402),(2515,2414),(2631,2414),(2636,2409),(2639,2409))
wire('PB9',17,5,(2639,2409),(2721,2409),(2734,2396),(2734,2045),(2689,2000),(2689,1764),(2652,1727),(2652,1588),(2657,1583),(2657,1476),(2595,1414),(2595,1340),(2598,1337),(2598,1260),(2580,1242),(2580,948),(2575,943),(2575,940))
for name,m in meta.items():
 q=dc(next(x for x in typ(pcb,'ATTR') if x[3]==m['id'] and x[7]=='Device'))
 q[1]=idn();q[7]='Name';q[8]=attrs(sch)[m['sch']]['Name'];pcb.append(q)
# USB1's footprint reference is absent from the input snapshot; use identical device on USB2.
usb=dc(next(x for x in typ(pcb,'ATTR') if x[1]=='e180e60'))
usb[1]='e179e60';usb[3]='e179'
assert usb[8]==info(ap['e179']['Device'])['Footprint']
pcb.append(usb)
for l in typ(pcb,'POUR'):
 if l[3]=='AGND':assert len(l[8][0])%2==1
for l in typ(pcb,'STRING'):
 if l[6]=='CAN1   1M':l[4:6]=[2780,343];l[8]=38
 if l[6]=='NO 24V':l[4:6]=[2780,202];l[8]=38
 if l[6]=='USB2 DATA ONLY':l[4:6]=[1705,2880];l[8]=34
 if l[6]=='H750  /  DM CAN':l[8]=57
# Preserve nonmotor GPIO labels. Avoid marking CAN as simultaneous I2C.
for t in typ(sch,'TEXT'):
 if t[1]=='e110029':t[2:4]=[1360,1065];t[5]='FDCAN1'
# Project contains only active two-sheet and PCB documents. Keep the original private.
paths=[out/(project+suffix) for suffix in ['.eprj','.epro']]
for entry,records in zip(Q("select * from documents order by docType,length(dataStr) desc"),docs):
 r=dict(entry)
 r.update(dataStr=enc(records),image='')
 add('documents',r)
for tbl in ['schematics','documents','components','devices','project_members','projects']:
 field='uuid' if tbl=='projects' else 'project_uuid'
 B('update '+tbl+' set '+field+'=?',[uid('project')])
B("update devices set images='' where images='[]'")
B('delete from system_config')
# Clear any unplaced, superseded libraries from the output.
live={x[4]for a in (sch,pwr) for x in typ(a,'ATTR') if x[3]=='Device'}|{x[8]for x in typ(pcb,'ATTR') if x[7]=='Device'}
for kk, in B('select uuid from devices').fetchall():
 if kk not in live:
  B('delete from attributes where device_uuid=?',(kk,));B('delete from devices where uuid=?',(kk,))
libs={x[4]for a in (sch,pwr)for x in typ(a,'ATTR')if x[3]=='Symbol'}|{x[8]for x in typ(pcb,'ATTR') if x[7]=='Footprint'}|{x[0]for x in B("select value from attributes where key in ('Symbol','Footprint')")}
for kk, in B('select uuid from components').fetchall():
 if kk not in libs:B('delete from components where uuid=?',(kk,))
base.commit()
assert B('pragma integrity_check').fetchone()[0]=='ok'
assert not set(remove)&{r[8] for r in typ(pcb,'ATTR') if r[7]=='Designator'}
assert not {l[3]for l in typ(pcb,'PAD_NET')}&oldnet
assert len(typ(pcb,'COMPONENT'))==161
print('board generated',len(typ(pcb,'LINE')),len(typ(pcb,'VIA')))
if __name__=='__main__':
 from test_uniarchive import check
 dest=sqlite3.connect(paths[0])
 base.backup(dest);dest.close()
 export(*paths)
 print('archive check',check(*paths))

