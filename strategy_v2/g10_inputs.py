"""Causal G10 sensor encoding. No simulator, target, rival program or hidden-state input."""
import numpy as np
from strategy_v2.g8_inputs import vision

TIMES=tuple(range(13,41))
BENCH=tuple(range(20,41,4))
BINARY=("own_now","own_advanced","same_but_slow","advance_next","continuous","continuous_next","terminal_win")
EVENT=("none","y_below_1000","y_above_or_equal_1000","both","ended")
DRIFT=("under_100mm","minus_y","plus_y","ended")
DIRECTION=("stop","our_end","their_end","minus_y","plus_y","ended")
RESPONSE=("race","late","follow")
SIZES=(len(BINARY),len(EVENT),len(DRIFT),len(DIRECTION),len(RESPONSE))
WIDTH=40+5+8
PAD=4


def encode(t,previous,current,tracks,side,cmd):
    """Current camera and pose plus previous motion command. Distances in mm."""
    x=np.asarray(current,np.float32)
    p=np.asarray(previous,np.float32)
    tr=np.asarray(tracks,np.float32)
    s=np.asarray(side)
    c=np.asarray(cmd,np.float32)
    n=len(s)
    if x.shape!=(n,40) or p.shape!=x.shape or tr.shape!=(n,32,6) or c.shape!=(n,2) or s.shape!=(n,):
        raise ValueError("Malformed camera/command")
    if not all(np.isfinite(a).all() for a in (x,p,tr,c)) or not np.isin(s,[0,1]).all():
        raise ValueError("Invalid live frame")
    home=np.where(s==0,1.,-1.)
    rel=x[:,0,None]-np.where(s[:,None]==0,tr[:,:,0],3000.-tr[:,:,0])
    dy=tr[:,:,1]-(1000.+x[:,20,None])
    fresh=(tr[:,:,4]>=0.)&(tr[:,:,4]<.61)&(tr[:,:,5]>=.6)
    # Distance of a camera-estimated disc center from each plate contact segment.
    near=[]
    for team in (s,1-s):
        known=fresh&(tr[:,:,2]==team[:,None])
        for normal,tangent in [(rel,dy),(dy,rel),(-rel,dy),(-dy,rel)]:
            dist=np.hypot(normal-180.5,np.maximum(abs(tangent)-147.,0.))
            near.append(np.where(known,np.minimum(dist,400.),400.).min(1))
    timed=np.broadcast_to(np.asarray(t),(n,))
    return np.column_stack((x,p[:,0]-x[:,0],x[:,20]-p[:,20],-home*c[:,0],c[:,1],timed,*near)).astype(np.float32)


def pads(bits,side):
    """[B,T,4] physical +X, +Y, -X, -Y to home, +Y, away, -Y."""
    a=np.asarray(bits)
    s=np.asarray(side)
    if a.ndim!=3 or a.shape[2]!=4 or s.shape!=(len(a),) or not np.isin(s,[0,1]).all() or not np.isin(a,[0,1]).all():
        raise ValueError("Invalid plate history")
    return np.where((s==0)[:,None,None],a[:,:,[2,1,0,3]],a).astype(np.float32)
