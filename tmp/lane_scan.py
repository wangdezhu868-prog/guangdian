from strategy_v2 import mini_lane as p
import numpy as np
z=np.load("tmp/laneprobe.npy")
sides=np.arange(z.shape[1])%2
from collections import Counter
rows=[[] for _ in sides]
for z0 in z:
    t=z0[0,0]
    if t>=p.END:break
    v=z0[:,10:].reshape(len(sides),32,4)
    ok,mask=p.eligible(z0[:,1:8],z0[:,8:10],v,sides)
    for i in np.flatnonzero(ok):
        r,n=p.recommend(z0[i,1],sides[i],v[i,mask[i]])
        rows[i].append((n,r["own"],r["signed"],r["strip"],t))
for k in (0,1,2,3,4):
    chosen=[next((x for x in line if not k or x[0]>=k and x[1]!="pass"),None) for line in rows]
    got=[v for v in chosen if v]
    print(k,len(got),sum(y[1]!=y[2] for y in got),sum(y[1]!=y[3] for y in got),Counter(x[1] for x in got))
