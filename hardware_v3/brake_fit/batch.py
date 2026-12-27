"""Optional all-or-none batch replay. Each line references one archived open-brake trial."""
from __future__ import annotations
import argparse,csv,hashlib,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .fit import analyze,check,read,write

def summarize(a):
    values=[float(x) for x in a if x is not None]
    if not values:return dict(n=0,median=None,min=None,max=None)
    return dict(n=len(values),median=float(np.median(values)),min=min(values),max=max(values))

def pack(rows):
    check(bool(rows),'empty run set')
    check(len({r['source'] for r in rows})==1,'never mix synthetic and actual runs')
    for name,key in [('run_id',None),('log','sha256'),('body','sha256')]:
        check(len({(r[key] if key else r)[name] for r in rows})==len(rows),'duplicate '+name)
    groups=defaultdict(list)
    for r in rows:
        tx=r['events']
        step=tx.get('reduce',tx.get('pulse',{}))
        pulse_signature=(tuple(step['before_body_mm_s']),round(step['duration_to_next_or_end_s']*1.e9)) if step else None
        key=(r['setup_id'],r['profile_hash'],r['sha256']['lens'],r['face'],r['tx_profile'],
            step.get('before_cmd_mm_s'),tx['zero']['before_cmd_mm_s'],r['line']['line_x_mm'],
            r['line']['half_lane_mm'],r['plate_error_mm'],pulse_signature)
        groups[key].append(r)
    response=[]
    for k,rs in groups.items():
        values=defaultdict(list)
        for r in rs:
            values['rear_min_tail_after_error_mm'].append(r['line']['final_tail_min_margin_after_error_mm'])
            for stage,a in r['events'].items():
                b=a['fit']
                values[stage+'_positive_lag_ms'].append(b['equivalent_ms'] if b['status']=='resolved_positive' else None)
                values[stage+'_before_mm_s'].append(b['before']['slope_mm_s'] if b.get('before',{}).get('linear_fit_within_bounds') else None)
                values[stage+'_peak_edge_advance_mm'].append(a['sampled_peak_front_edge_mm'])
                values[stage+'_cross_drift_mm'].append(a['max_cross_drift_mm'])
                for ms,x in a['interpolated_horizons'].items():
                    values[stage+'_edge_'+ms+'ms_mm'].append(x['front_advance_mm'] if x else None)
        response.append(dict(setup_id=k[0],profile_hash=k[1],lens=k[2],face=k[3],profile=k[4],
            first_level_mm_s=k[5],pre_zero_level_mm_s=k[6],line_mm=k[7],half_lane_mm=k[8],
            plate_error_mm=k[9],pre_change_body_and_step_ns=k[10],
            runs=[r['run_id'] for r in rs],sample_summary={a:summarize(b) for a,b in values.items()}))
    return dict(source=rows[0]['source'],motion_authorized=False,observations_only=True,groups=response,runs=rows)

def batch(path):
    runs=[]
    with path.open(encoding='utf-8-sig',newline='') as fp:
        for row in csv.DictReader(fp):
            check(row['physical_board_is_fixed']=='yes' and row['course_empty']=='yes',
                  'use fixed plates and independently verified empty course')
            paths={k:path.parent/row[k] for k in ('body','log','lens','settings')}
            check(all(p.is_file() for p in paths.values()),'all four log paths are required')
            r=analyze(**paths,face=row['face'],pulse=row['profile']=='pulse',line_x=float(row['line_x_mm']),
                      half_lane=float(row['half_lane_mm']),edge_error=float(row['edge_error_mm']))
            check(r['run_id']==row['run_id'] and row['setup_id']==r['setup_id'] and
                  row['profile']==r['tx_profile'],'run or setup mismatch')
            cfg=read(paths['settings'])
            del cfg['run_id']
            r['profile_hash']=hashlib.sha256(json.dumps(cfg,sort_keys=True,allow_nan=False).encode()).hexdigest()
            runs.append(r)
    return pack(runs)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sheet',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    data=batch(args.sheet)
    write(args.out,data)
    print(data['source'],len(data['runs']),'independent file sets',len(data['groups']),'groups')
