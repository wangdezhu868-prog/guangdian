"""CPU-only, retrospective information study. NEVER use these oracle features on a vehicle."""
import csv
import json
import os
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import numpy as np
import shapely as sh
from strategy_v2 import fuse294_optics as b

HERE=Path(__file__).resolve().parent
NEAR=HERE.parent/'near'
TAGS=('fixed','noise')
R=33.5
SEEDS=(47613,83021)
# Matched-width controls for adding only home information; existing hq controls for two cameras.
SINGLE=dict(flow_control='obs',home_truth='ours',home_center='center',home_full='full',home_inner='inner')
DUAL=dict(hq_home_truth='ours',hq_home_center='center',hq_home_full='full',hq_home_inner='inner')
# Additional post-hoc analyses. Never use observed scores as calibrated lower bounds on a robot.
SINGLE.update(home_max_center='max_center',home_max_full='max_full')
DUAL.update(hq_home_max_center='max_center',hq_home_max_full='max_full')
NEW=tuple(SINGLE)+tuple(DUAL)

def calibration():
    archive=b.read(HERE/'shadow.json')
    for k,sha in archive['inputs'].items():
        assert b.digest(NEAR/k)==sha,k
    assert archive['cam']==[137,-47,240,54]
    with (NEAR/'D54_template.csv').open(encoding='utf-8-sig') as f:
        fit=[(float(p['x_forward_mm']),float(p['y_left_mm'])) for p in csv.DictReader(f)
             if p['usage']=='fit' and p['camera']=='D54' and float(p['z_mm'])==17]
    ref=b.read(NEAR/'roi_check.json')['D54']
    assert np.array_equal(fit,ref['points_y_left_mm'])
    roi=sh.Polygon(fit)
    image=sh.Polygon(archive['image_xy'])
    screen=sh.from_wkb(archive['shadow_wkb'])
    assert image.covers(roi) and abs(screen.distance(roi)-ref['min_shadow_gap_mm'])<.001
    return roi,image,screen

def camera_frame(xy,side):
    # Local +X toward OWN end. For red, +X points toward decreasing global x.
    s=2*np.asarray(side,dtype=int)-1
    return np.asarray(xy)*np.stack((s,-s),-1)

def visibility(xy,enemy):
    roi,image,screen=calibration()
    pts=sh.points(xy)
    inside=sh.covers(roi,pts)
    # Project the closed solid opponent from z=17..140 to z=17 about (137,-47,240).
    # The projected convex hull includes all silhouettes, not just the eight rim samples.
    eye=np.array([137.,-47.])
    low=enemy[:,None,:]+np.array([[147,147],[-147,147],[-147,-147],[147,-147]])
    high=eye+(low-eye)*(240-17)/(240-140)
    obstacle=sh.convex_hull(sh.multipoints(np.concatenate([low,high],axis=1)))
    gap=sh.distance(pts,obstacle)
    center=inside&(gap>0)
    image_ok=inside&(sh.distance(pts,image.boundary)>=R)
    no_self=image_ok&(sh.distance(pts,screen)>R)
    full=no_self&(gap>R)
    inner=full&(sh.distance(pts,roi.boundary)>=R)
    assert np.all(inner<=full) and np.all(full<=center)
    return dict(inside=inside,center=center,image_ok=image_ok,no_self=no_self,full=full,inner=inner)

def home(src,tag,data):
    with np.load(b.ROOT/'results'/src/tag/'data.npz') as z:
        side=z['side'].astype(int)
        n=len(side)
        idx=np.arange(n)
        car=z['first_mm'][:,-1,:4].astype(float).reshape(n,2,2)
        own=car[idx,side]
        rival=car[idx,1-side]
        p=z['mid_position']
        assert np.all(p==p[:,:1]) and np.array_equal(data['board'],z['board'])
        p=p[:,0]
        color=z['color']
        value=z['value']
    ours=(color==side[:,None]+1)
    scoring=b.in_goal(p,color)&ours
    assert np.array_equal((value*scoring).sum(1),data['ours'])
    # Process all own-color discs, including non-scoring ones near the goal boundary.
    i,j=np.nonzero(ours)
    global_xy=p[i,j].astype(float)*1000
    xy=camera_frame(global_xy-own[i],side[i])
    enemy=camera_frame(rival[i]-own[i],side[i])
    v=visibility(xy,enemy)
    truth=scoring[i,j]
    val=value[i,j]
    def points(mask,weights=val):
        return np.bincount(i[mask],weights=weights[mask],minlength=n)
    result=dict(side=side,domain=np.full(n,int(tag=='noise')),home_count=points(truth,np.ones_like(val)))
    for k,visible in v.items():
        result[k]=points(visible&truth)
        result[k+'_count']=points(visible&truth,np.ones_like(val))
    # Miss geometry is a partition by the first violated supporting line.
    x,y=xy.T
    for k,miss in [('back',x<0),('under',(x>=0)&(x<165)),('lateral',(x>=165)&(x<=615)),('far',x>615)]:
        result['miss_'+k]=points(~v['inside']&truth&miss)
    np.testing.assert_array_equal(sum(result['miss_'+k] for k in ('back','under','lateral','far')),
                                  data['ours']-result['inside'])
    # Strict score rectangle, independent centre errors in both axes. No uniform noise assumption.
    gx=np.where(side[i]==0,global_xy[:,0],3000-global_xy[:,0])
    gy=abs(global_xy[:,1]-1000)
    margin=np.minimum.reduce([gx-33.5,366.5-gx,266.5-gy])
    for eps in (2,5,10):
        result['low'+str(eps)]=points(v['full']&(margin>eps))
        result['high'+str(eps)]=points(v['full']&(margin>=-eps))
        assert np.all(result['low'+str(eps)]<=result['full'])
        assert np.all(result['high'+str(eps)]>=result['full'])
    return result

def collect(src,tag):
    d=b.collect(src,tag)
    d.update(home(src,tag,d))
    for k in ('center','full'):
        d['max_'+k]=np.maximum(d['obs'],d[k])
        assert np.all(abs(d['max_'+k]-d['ours'])<=abs(d['obs']-d['ours'])+1.e-5)
    print(src,tag,len(d['board']),flush=True)
    return d

def features(d,mode):
    if mode in SINGLE:
        own=d[SINGLE[mode]]
        return np.column_stack([d['fields'],own,own>=4]).astype('f')
    return b.features('hq',dict(d,obs=d[DUAL[mode]]))

def train(trainset):
    from sklearn.ensemble import ExtraTreesRegressor
    tr=trainset['ok']
    bags={}
    for m in NEW:
        a=features(trainset,m)[tr]
        trees=[]
        for seed in SEEDS:
            forest=ExtraTreesRegressor(n_estimators=128,max_features=.55,min_samples_leaf=12,
                    max_depth=15,random_state=seed,n_jobs=3)
            forest.fit(a,trainset['values'][tr])
            trees.extend(forest.estimators_)
        bags[m]=trees
        print('fit',m,flush=True)
    return bags

def choose(d,trees,m):
    x=features(d,m)
    q=np.mean([t.predict(x) for t in trees],axis=0)
    idx=np.arange(len(x))
    q[idx,d['anchor']]=0.
    pick=np.where((q.max(1)>.025)&d['scope'],q.argmax(1),d['anchor'])
    return d['codes'][idx,pick]

def run():
    import sklearn
    from threadpoolctl import threadpool_limits
    lock=b.read(b.LOCK)
    assert b.protocol()==lock['protocol'] and sklearn.__version__==lock['sklearn']
    assert list(SEEDS)==lock['protocol']['seeds']
    training=b.join([collect(src,tag) for src in b.SOURCES for tag in TAGS])
    assert np.unique(training['board']).tolist()==lock['boards'] and training['ok'].sum()==lock['n']
    for first,_,n in b.read(b.OUT/'design.json')['sets'].values():
        assert not set(range(first,first+n))&set(lock['boards'])
    with threadpool_limits(limits=1):
        bags=train(training)
        del training
        d=b.join([collect('fuse294',tag) for tag in TAGS])
        assert not set(d['board'])&set(lock['boards'])
        rows=np.arange(len(d['board']))
        paths={'whole':d['codes'][rows,d['anchor']]}
        paths.update({m:b.actions(d,m) for m in b.MODES})
        paths.update({m:choose(d,trees,m) for m,trees in bags.items()})
        del bags
    outcomes=[]
    for tag in TAGS:
        with np.load(b.OUT/tag/'outcomes.npz') as z:
            outcomes.append(dict(z))
    g=b.join(outcomes)
    for k in ('board','side','role'):
        assert np.array_equal(g[k],d[k])
    assert np.array_equal(g['match_alert'],g['match_warnings']>0)
    mask=d['scope']&(d['role']<8)&g['valid'].all(1)
    original=b.read(b.F/'report.json')
    assert mask.sum()==original['n']
    trace={k:v for k,v in d.items() if v.ndim==1}
    trace.update(mask=mask,names=np.array(list(paths)),code=np.column_stack(list(paths.values())))
    for k in ('win','points','match_alert','alert','match_warnings','reg','draw','sequence'):
        trace[k]=g[k][rows[:,None],trace['code']]
    for j,(m,path) in enumerate(paths.items()):
        assert np.array_equal(path[~d['scope']],paths['whole'][~d['scope']])
        wins=int(trace['win'][mask,j].sum())
        if m in original['scores']:
            assert wins==original['scores'][m]['wins']
        print(m,wins,int(trace['match_alert'][mask,j].sum()),flush=True)
    if (HERE/'traces.npz').exists():
        with np.load(HERE/'traces.npz') as old:
            cols=[trace['names'].tolist().index(m) for m in old['names']]
            for k in old.files:
                a=old[k]
                if k!='names':
                    np.testing.assert_array_equal(a,trace[k][:,cols] if a.ndim==2 else trace[k])
    np.savez_compressed(HERE/'traces.npz',**trace)
    spec=dict(sklearn=sklearn.__version__,shapely=sh.__version__,numpy=np.__version__,train_n=lock['n'],
              train_boards=len(lock['boards']),sources=lock['protocol']['sources'],model_seeds=SEEDS,
              new=list(NEW),posthoc=[m for m in NEW if '_max_' in m],
              inputs={p.relative_to(b.ROOT.parent).as_posix():b.digest(p) for p in
                  [b.LOCK,b.F/'report.json',HERE/'study.py',HERE/'shadow.json',HERE/'traces.npz']+
                  [b.OUT/tag/file for tag in TAGS for file in ('manifest.json','outcomes.npz','choices.npz')]})
    (HERE/'inputs.json').write_text(json.dumps(spec,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    run()
