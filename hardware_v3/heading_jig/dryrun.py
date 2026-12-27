"""Synthetic dimensional check only. Does not read camera, IMU or robot values."""
import argparse,json,math
from . import reconcile as r


def mock(face,ccw,x=2.,y=-1.5,h=147.,bias=None,actual=None):
    k=r.FACES.index(face)
    if bias is None:bias=(.035,-.015,.026,-.044)[k]
    if actual is None:actual=ccw
    a=k*math.pi/2+math.radians(actual+bias)
    n=(x*math.cos(a)+y*math.sin(a)+h)
    # Intersect the two nominal global probe rays with the true panel plane.
    readings=[]
    for t in (-110,110):
        phi=k*math.pi/2
        tx,ty=-t*math.sin(phi),t*math.cos(phi)
        projection=n-tx*math.cos(a)-ty*math.sin(a)
        depth=210-projection/math.cos(a-phi)
        readings.append(round(depth,2))
    inputs=[190,-110,110,*readings,60,60,40,40,bias,h,.03,.03,.02,.04,.2,.10,.03,.03,.09]
    ident=r.tag(face,ccw)
    return dict(case_id=ident,run_id="mock_"+ident,pose_id="mock_"+ident[2:],source="synthetic",
                sample_ns="",ready_ns="",base_yaw_cw_deg=0.,**dict(zip(r.COLUMNS,inputs)))


def numbers():
    rows=[]
    for theta in r.ANGLES:
        q=math.radians(theta)
        d0,d1=r.expected(theta)
        width=294*(abs(math.cos(q))+abs(math.sin(q)))
        result=r.solve(mock("F",theta,bias=0))
        rows.append(dict(ccw_deg=theta,left_minus_right_mm=d1-d0,square_axis_projection_mm=width,
                    centred_margin_in_300_per_side_mm=(300-width)/2,
                    body_axis_motion_cross_track_per_forward_m_mm=1000*math.tan(q),
                    sample_angle_bound_deg=result["uncertainty_deg"],sample_sign_resolved=result["sign_resolved"]))
    return dict(note="Dimensional calculation and fictional bounds. Not measured, not a rule adjudication.",
                sensitivity=rows,zero_deg_uncertainty_due_to_independent_endpoint_errors_only=[
                    dict(mm_each=e,half_angle_deg=math.degrees(math.atan(2*e/220)))
                    for e in (.05,.1,.25,.5,1.)])


def main():
    a=argparse.ArgumentParser()
    a.add_argument("folder")
    dest=r.Path(a.parse_args().folder)
    dest.mkdir(parents=True,exist_ok=False)
    r.savecsv(dest/"synthetic.csv",r.HEAD,[mock(f,x) for x in r.ANGLES for f in r.FACES])
    r.check(dest/"synthetic.csv",dest/"out")
    (dest/"sensitivity.json").write_text(json.dumps(numbers(),indent=2)+"\n","utf8")

if __name__=="__main__":main()
