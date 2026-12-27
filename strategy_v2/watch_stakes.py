"""Exploratory sensitivity to the tiebreak value, with no training or controller changes."""
from pathlib import Path
import numpy as np
from strategy_v2.watch_report import check,join,OUT,read,save,digest,LOCK,RIVALS
from strategy_v2.watch_metric import estimate

def sensitivity(d):
    external=d['role']<len(RIVALS)
    use=external & d['valid'].all(axis=1)
    choice=d['eligible'].astype(int)
    ix=np.arange(len(choice))
    def gap(x,comparison):
        z=x.astype(float)
        c={'read':(z[:,0]+z[:,3])/2., 'probe':z[ix,choice], 'swing':z[ix,d['swing']]}[comparison]
        return z[:,4]-c
    def compare(scope,baseline):
        mask=scope&use
        final=gap(d['win'],baseline)
        reg=gap(d['outcome']==2,baseline)
        draws=gap(d['outcome']==1,baseline)
        assert (np.minimum(reg,reg+draws)<=final).all() and (np.maximum(reg,reg+draws)>=final).all()
        net=lambda value:float(value[mask].sum())
        n=int(mask.sum())
        g0,g1=net(reg),net(draws)
        stats=dict(count=mask,total=scope,final=mask*final,alerts=mask*gap(d["alerts"],baseline),
                   all_draws_lose=mask*reg,all_draws_win=mask*(reg+draws))
        for prob in (.25,.4,.5,.6,.75):
            stats['q'+str(int(prob*100))]=mask*(reg+prob*draws)
        for name,cond in [('red',d['side']==0),('white',d['side']==1)]:
            stats[name]=mask*cond*final
        by_foe={}
        for i,rival in enumerate(RIVALS):
            group=d['role']==i
            by_foe[rival]=dict(n=int((mask&group).sum()),net=net(group*final),reg=net(group*reg),extra_draws=net(group*draws),
                        leave_out_net=net((~group)*final))
        return dict(n=n,base=baseline,paired=estimate(d['board'],stats),by_foe=by_foe,
                 break_even_q=-g0/g1 if g1 else None,delta_draws=g1,
                 worst_foe_specific_q=net(reg)+sum(min(0.,x['extra_draws']) for x in by_foe.values()),
                 worst_case_per_world=net(np.minimum(reg,reg+draws)))
    scopes={'all':external,'flag':external&d['eligible']}
    for key,k in (('recall',3),('draw',2),('raid',1)):
        scopes[key]=scopes['flag']&(d['option'][:,1]==k)
    out={tag:{baseline:compare(scope,baseline) for baseline in ('read','probe','swing')} for tag,scope in scopes.items()}
    assert sum(out[tag]['read']['n'] for tag in ('recall','draw','raid'))==out['flag']['read']['n']
    assert sum(out[tag]['read']['paired']['final']['net'] for tag in ('recall','draw','raid'))==out['flag']['read']['paired']['final']['net']
    assert not ((d['swing']>0)&~d['eligible']&use).any()
    # For diagnostics only, couple unchanged rows to their reference branch exactly.
    flags=use&d['eligible']
    out['matched_unchanged']={}
    for base in ('probe','read'):
        metrics=dict(count=use,total=external)
        for label,metric in (('final',d['win']),('alert',d['alerts']),('reg',d['outcome']==2)):
            metrics[label]=gap(metric,base)*flags
        out['matched_unchanged'][base]=estimate(d['board'],metrics)
    out['by_action']={}
    for tag in ('recall','draw','raid'):
        used=use&scopes[tag]
        ids=ix[used]
        out['by_action'][tag]=dict(n=int(used.sum()),attacks=int((d['swing'][used]>0).sum()),
         retargets=np.bincount(d['second_actions'][used],minlength=3).tolist(),
         count_win=d['win'][used].sum(0).tolist(),count_alert=d['alerts'][used].sum(0).tolist(),
         win_after_change=int(d['win'][ids[d['second_actions'][ids]>0],4].sum()))
    return out

def run():
    ref=read(OUT/'audit.json')
    assert digest(LOCK)==ref['plan']
    trials=[]
    for name in ('verify','dr'):
        data,info=check(name)
        for k in ('gold','manifest'):
            assert ref[name][k]==info[k]
        trials.append(data)
    out=sensitivity(join(*trials))
    for tag,key in (('all','all_external'),('flag','triggered')):
        for base,word in (('read','avg'),('swing','swing')):
            assert out[tag][base]['paired']['final']==ref['both'][key]['effect']['replan_'+word+'_win']
    save(OUT/'stakes.json',dict(report=digest(OUT/'audit.json'),script=digest(Path(__file__)),notes=[
      'Post-hoc. Positive values favor the realized two-step controller. Read uses the mean of two controls.',
      'q assumes a fixed chance of eventual victory after a regulation draw for every board and opponent.',
      'The worst per-world value assigns a shared unfavorable gold outcome separately to each board, side and opponent.',
      'Role and side splits give net wins. In paired red/white entries, pp are contributions over both colors, not subgroup rates.'],**out))
    print({k:v['read']['paired']['final']['net'] for k,v in out.items() if k in ('all','flag','recall','draw','raid')})
if __name__=='__main__':run()
