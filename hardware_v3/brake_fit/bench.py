"""Read a pair of stationary B01 readings. Accept stand-alone unpowered checks without a motor log."""
from __future__ import annotations
import argparse,csv,math,json
from pathlib import Path
import numpy as np
from .fit import ROOT,HEAD,STATIONS,check,read,write

def num(r,k):
    x=float(r[k])
    check(math.isfinite(x),k)
    return x

def evaluate(rows,report=None):
    check(len(rows)==2 and {r['track'] for r in rows}==set(STATIONS),'one upper, one lower')
    for k in ('run_id','source','face','setup_id'):
        check(len({r[k] for r in rows})==1 and rows[0][k].strip(),'missing or mixed '+k)
    head={k:rows[0][k] for k in ('run_id','source','face','setup_id')}
    check(head['source'] in ('pi','manual','synthetic') and head['face'] in HEAD,'source or face')
    check((report is not None)==(head['source']=='pi') or head['source']=='synthetic','manual or recorded run')
    if report is not None:
        check(all(report[k]==v for k,v in head.items()) and report['motion_authorized'] is False,
              'source, run, setup or face mismatch')
        cx,cy,deg=report['final_xy_face_deg']
        check(abs(deg)<=2.0001 and abs(cy-500)<=15.,'outside B01 pose checks')
        a=math.radians(deg)
        n=report['normal_half_mm']
        w=report['tangent_half_mm']
        angle_error=report['yaw_error_deg']
        edge_err=report['line']['sample_edge_error_mm']
    result={}
    for r in rows:
        name=r['track']
        check(all(r[k]=='yes' for k in ('isolated','no_shift','tip_on_flat')),'physical check missing')
        y=num(r,'probe_y_mm')
        check(abs(y-STATIONS[name])<=2,'reset rail location')
        known,cp,fp=[num(r,k) for k in ('known_x_mm','cal_pointer_mm','final_pointer_mm')]
        g0,g1=[num(r,k) for k in ('cal_gap_mm','final_gap_mm')]
        err=num(r,'total_manual_error_mm')
        flat=num(r,'usable_half_mm')
        check(all(0<=p<=1500 for p in (known,cp,fp)) and 0<g0<=2 and 0<g1<=2 and
              0<err<25 and 0<flat<=150,'check dimensions, uncertainty or shim')
        bias=known+g0-cp
        face=fp+bias-g1
        check(0<=face<=1500,'outside physical scale')
        item=dict(correct_probe_minus_pointer_mm=bias,face_x_mm=face,probe_y_mm=y,error_mm=err)
        if report is not None:
            delta_y=y-cy
            tangent=(delta_y-n*math.sin(a))/math.cos(a)
            bound=(edge_err+1.5)/math.cos(math.radians(abs(deg)+angle_error))
            check(flat<=w and bound<abs(tangent)<flat-bound,
                  'probe near end, seam or invalid flat length')
            predicted=cx+n/math.cos(a)-delta_y*math.tan(a)
            tolerance=err+edge_err/math.cos(math.radians(abs(deg)+angle_error))
            item.update(predicted_x_mm=predicted,tangent_mm=tangent,manual_minus_top_mm=face-predicted,
                        combined_mm=tolerance,overlap=bool(abs(face-predicted)<=tolerance))
        result[name]=item
    l,r=result['upper'],result['lower']
    x=l['face_x_mm']-r['face_x_mm']
    y=r['probe_y_mm']-l['probe_y_mm']
    return dict(**head,motion_authorized=False,tracks=result,
                measured_face_cw_deg=math.degrees(math.atan2(x,y)),
                face_x_at_y500_mm=l['face_x_mm']-x*(500-l['probe_y_mm'])/y,
                both_overlap=None if report is None else bool(l['overlap'] and r['overlap']))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path)
    p.add_argument('--fit',type=Path)
    p.add_argument('--out',type=Path,required=True)
    v=p.parse_args()
    with v.csv.open(encoding='utf-8-sig',newline='') as f:
        data=evaluate(list(csv.DictReader(f)),read(v.fit) if v.fit else None)
    write(v.out,data)
    print(data['source'],data['both_overlap'])
