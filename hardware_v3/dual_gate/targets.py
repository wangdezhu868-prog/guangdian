"""Lab-only positions. Draw virtual goal lines on a flat mat. Do not push against a real wall."""
from hardware_v3.dual_gate.study import HERE, visibility, camera_frame, np
import csv

def generate():
    # Red first, all lengths mm. White is a 180 degree physical rotation around pitch centre.
    stations=[]
    for x in (180.5,186,186.5,198,199,215):
        for y in (-147.,0.,147.):
            stations.append(('plate',425.,1000.,x,y))
    for x in (33.5,34.5,35.5,38.5,43.5):
        stations.append(('back',425.,1000.,425.-x,0.))
    for sign in (-1,1):
        for gap in (-5,-2,0,2,5):
            stations.append(('side',425.,1000.+sign*100,320.,sign*(166.5+gap)))
    # The mouth is never in calibrated home-facing ROI while the true car centre is within 480.
    # Move the stationary jig OUTSIDE guard position to measure it. No field action implied.
    for gap in (-5,-2,0,2,5):
        stations.append(('mouth_outside_guard',650.,1000.,650.-366.5-gap,0.))
    pos=np.array([s[3:] for s in stations])
    assert np.all(pos[:,0]>=180.5)
    v=visibility(pos,np.array([[2200.,0]]*len(pos)))
    rows=[]
    for side in (0,1):
        for i,(purpose,x,y,dx,dy) in enumerate(stations):
            red=np.array([x,y])
            me=red if side==0 else [3000,2000]-red
            piece=me+camera_frame(np.array([dx,dy]),side)
            gx=piece[0] if side==0 else 3000-piece[0]
            margin=min(gx-33.5,366.5-gx,266.5-abs(piece[1]-1000))
            assert 33.5<=gx<=500 and v['center'][i]
            rows.append(dict(case=('W' if side else 'R')+str(i+1).zfill(2),station=purpose,
                color='white' if side else 'red',car_X=me[0],car_Y=me[1],home_camera_world_X_sign=2*side-1,
                x_forward_mm=dx,y_left_mm=dy,top_z_mm=17,disc_X=piece[0],disc_Y=piece[1],
                strict_goal_margin_mm=margin,ideal_center=int(v['center'][i]),ideal_full=int(v['full'][i]),
                ideal_inner=int(v['inner'][i]),measured_forward_mm='',measured_left_mm='',visible_fraction='',
                predicted_piece='',predicted_points='',exposure_ns='',received_ns='',decision_ns='',notes=''))
    return rows

if __name__=='__main__':
    rows=generate()
    with (HERE/'nominal_only.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        table=csv.DictWriter(fp,fieldnames=rows[0])
        table.writeheader()
        table.writerows(rows)
    print(len(rows),'nominal stations. Duplicate template before measuring.')
