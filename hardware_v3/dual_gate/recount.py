"""Pure NumPy paired recount of the compact trace. Does not fit or select a model."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import hashlib
import json
from pathlib import Path
import numpy as np
from strategy_v2.watch_metric import estimate

HERE=Path(__file__).resolve().parent

def load():
    spec=json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    path=HERE/'traces.npz'
    sources={k.replace(chr(92),'/'):h for k,h in spec['inputs'].items()}
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sources['hardware_v3/dual_gate/traces.npz']
    with np.load(path,allow_pickle=False) as z:
        return dict(z)

def visibility(d,m):
    def total(k):
        return int(d[k][m].sum())
    def metric(k,target='ours'):
        x=d[k][m].astype(float)
        y=d[target][m].astype(float)
        return dict(total=float(x.sum()),mae=float(abs(x-y).mean()),bias=float((x-y).mean()),
            at_least_four=int((x>=4).sum()),tp4=int(((x>=4)&(y>=4)).sum()),
            fp4=int(((x>=4)&(y<4)).sum()),miss4=int(((x<4)&(y>=4)).sum()),
            zero_with_score=int(((x==0)&(y>0)).sum()),exact_count=int((abs(x-y)<1.e-5).sum()))
    home={k:metric(k) for k in ('ours','obs','inside','center','image_ok','no_self','full','inner',
                                'max_center','max_full') if k in d}
    for k in home:
        if k not in ('obs','max_center','max_full'):
            home[k]['discs']=total('home_count' if k=='ours' else k+'_count')
    margins={}
    for e in ('2','5','10'):
        lo=d['low'+e][m]
        hi=d['high'+e][m]
        margins[e]=dict(low=int(lo.sum()),high=int(hi.sum()),unstable=int((lo!=hi).sum()),
                        crosses_four=int(((lo<4)&(hi>=4)).sum()))
    return dict(n=int(m.sum()),home=home,other={k:metric(k,'remote') for k in ('remote','hq')},
                roi_miss={k:total('miss_'+k) for k in ('back','under','lateral','far')},
                full_border_error_mm=margins)

def report(d):
    names=d['names'].tolist()
    mask=d['mask'].astype(bool)
    n=int(mask.sum())
    targets=dict(all=mask,fixed=mask&(d['domain']==0),noise=mask&(d['domain']==1),
                 red=mask&(d['side']==0),white=mask&(d['side']==1))
    cols=dict(count=mask,total=mask)
    results={}
    for ix,m in enumerate(names):
        a={k:float(d[k][mask,ix].sum()) for k in
           ('win','match_alert','alert','match_warnings','reg','draw','points')}
        a['choices']=np.bincount(d['code'][mask,ix]//3,minlength=3).tolist()
        a['against']={}
        refs=['local']
        if m.startswith('home_'): refs+=['flow_control']
        if m.startswith('hq_home_'): refs+=['hq',m[3:]]
        if m=='both': refs+=['remote','home_truth']
        if m=='hq_home_full': refs+=['hq_home_truth']
        if '_max_' in m: refs+=[m.replace('_max_','_')]
        for ref in refs:
            j=names.index(ref)
            win=d['win'][:,ix].astype(float)-d['win'][:,j]
            warnings=d['match_alert'][:,ix].astype(float)-d['match_alert'][:,j]
            changed=d['code'][:,ix]!=d['code'][:,j]
            assert np.all(changed==(d['code'][:,ix]//3!=d['code'][:,j]//3))
            assert np.all(changed[mask]==(d['sequence'][mask,ix]!=d['sequence'][mask,j]))
            one=dict(changed=int(changed[mask].sum()),flip_up=int((win[mask]>0).sum()),
                     flip_down=int((win[mask]<0).sum()),new_alert=int((warnings[mask]>0).sum()),
                     avoided_alert=int((warnings[mask]<0).sum()),subgroup_win={k:int(win[v].sum()) for k,v in targets.items()})
            for key in ('win','match_alert','points','alert'):
                cols[m+'|'+ref+'|'+key]=(d[key][:,ix].astype(float)-d[key][:,j])*mask
            a['against'][ref]=one
        results[m]=a
    for k,v in estimate(d['board'],cols).items():
        m,ref,key=k.split('|')
        results[m]['against'][ref][key]=v
    return dict(n=n,all_rows=len(mask),all_boards=len(np.unique(d['board'])),
                eligible_boards=len(np.unique(d['board'][mask])),
                geometry={k:visibility(d,v) for k,v in targets.items()},methods=results)

if __name__=='__main__':
    out=report(load())
    (HERE/'report.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('n',out['n'],out['all_boards'],out['eligible_boards'])
    print('mode     win alert post102 reg draw points refs: net,CI,flips,domain,side,changes,warns')
    for m,a in out['methods'].items():
        print(m,*(a[k] for k in ('win','match_alert','alert','reg','draw','points')))
        for ref,b in a['against'].items():
            print('  ',ref,b['win']['net'],np.round(b['win']['ci'],3),b['flip_up'],b['flip_down'],
                  list(b['subgroup_win'].values())[1:],b['changed'],b['new_alert'],b['avoided_alert'])
