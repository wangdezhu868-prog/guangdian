"""Offline measurement identity check. Read only the G19 test archives, no policy fitting."""
import hashlib,json
from pathlib import Path
import numpy as np
from hardware_v3.brake_fit.reversal import measure
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parents[1]/'strategy_v2/results/g19'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))

def recalc():
    inputs={}
    raw=read(BASE/'displacement.json')
    assert raw['original']==digest(BASE/'score.json')
    inputs['displacement']=digest(BASE/'displacement.json')
    result=[]
    for tag in ('fixed','noise'):
        p=BASE/'test'/tag/'model.npz'
        meta=read(p.with_suffix('.json'))
        assert meta['raw']==digest(p) and meta['setup']==digest(BASE/'protocol.json')
        inputs[tag]=meta['raw']
        with np.load(p) as z:
            d={k:z[k] for k in ('board','role','side','velocity','qpos','cmd','obs','action','active')}
        for r in raw['rows']:
            if r['domain']!=tag:continue
            i,=np.flatnonzero((d['board']==r['board'])&(d['role']==r['role'])&(d['side']==r['side']))
            assert r['ticks']==2 and abs(r['impulse']-114.)<.01 and d['action'][i,0]==2
            assert d['active'][i,23:29].all()
            sign=int(np.sign(d['obs'][i,9,24]))
            y=2*r['side']+1
            xy=d['qpos'][i,23:29,y-1:y+1].astype(float)*1000.
            rv=measure(np.column_stack((np.arange(-1,5)*150,xy,np.ones(6))),'+y' if sign>0 else '-y',150)
            cmd=sign*float(d['cmd'][i,23,0,1])*1000.
            # Original policy input observation, signed Y in mm (g7_options.local column 20).
            local=sign*float(d['obs'][i,9,20]-d['obs'][i,8,20])/.15
            v=sign*float(d['velocity'][i,24,y])*1000.
            z=(xy[1:,1]-xy[1,1])*sign
            np.testing.assert_allclose([v,z[2],z[4]],[r['prior_vy'],r['ms300']['mm'],r['ms600']['mm']],atol=1e-4)
            result.append(dict(domain=tag,board=r['board'],role=r['role'],side=r['side'],axis=rv['direction'],
                last_cmd_mm_s=cmd,instant_mm_s=v,previous_150_mm_s=rv['prior_150ms_mean_signed_mm_s'],
                policy_150_mm_s=local,
                center_0_150_300_450_600_mm=z.tolist()))
    a=np.array([[r[k] for k in ('last_cmd_mm_s','instant_mm_s','previous_150_mm_s')]+
                r['center_0_150_300_450_600_mm'][1:] for r in result])
    assert len(a)==35
    local=np.array([r['policy_150_mm_s'] for r in result])
    summary=dict(n=len(a),boards=len(set(r['board'] for r in result)),
        reverse_count_last_cmd_instant_prior150=(a[:,:3]<0).sum(0).tolist(),
        opposite_at_150_300_450_600=(a[:,3:]<0).sum(0).tolist(),
        prior_error_mm_s_percentiles_0_25_50_75_100=np.percentile(abs(a[:,1]-a[:,2]),[0,25,50,75,100]).tolist(),
        sign_changes_last_cmd_vs_instant=int(np.count_nonzero(np.sign(a[:,0])!=np.sign(a[:,1]))),
        sign_changes_prior_vs_instant=int(np.count_nonzero(np.sign(a[:,2])!=np.sign(a[:,1]))),
        obs_reverse=int((local<0).sum()),obs_vs_instant_sign_disagreement=int(((local<0)!=(a[:,1]<0)).sum()),
        obs_vs_previous_150_abs_q50_q100=np.percentile(abs(local-a[:,2]),[50,100]).tolist(),
        obs_vs_instant_abs_q50_q100=np.percentile(abs(local-a[:,1]),[50,100]).tolist(),
        crossed_and_back_300_vs_600=int(np.sum((a[:,4]<0)!=(a[:,6]<0))))
    return dict(scope='existing G19 simulation, nominal control grid, not measured',sha256=inputs,summary=summary,rows=result)

if __name__=='__main__':
    obj=recalc()
    (ROOT/'history.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n','utf8')
    print(obj['summary'])
