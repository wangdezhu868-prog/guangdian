"""Read-only CPU geometry for a locked-heading car. No arena state or I/O."""
from math import isfinite


def add(p,v,t):
    return (p[0]+t*v[0],p[1]+t*v[1])


def delta(p,q):
    return (p[0]-q[0],p[1]-q[1])


def crosses(start,end,pad=328.):
    """Closed axis-aligned segment/box intersection in relative coordinates."""
    if not all(map(isfinite,(*start,*end,pad))) or pad<=0:
        raise ValueError("invalid corridor")
    lo,hi=0.,1.
    for x,y in zip(start,end,strict=True):
        step=y-x
        if abs(step)<1.e-4:
            if abs(x)>pad:
                return False
        else:
            a,b=sorted(((-pad-x)/step,(pad-x)/step))
            lo,hi=max(lo,a),min(hi,b)
    return lo<=hi


def static(me,op,v,tau,pad=328.):
    off=delta(me,op)
    return crosses(off,add(off,v,tau),pad)


def moving(me,op,v,tau,velocity,pad=328.):
    # Stop at the next waypoint even if the rival keeps moving.
    off=delta(me,op)
    at=add(off,delta(v,velocity),tau)
    return crosses(off,at,pad) or crosses(at,add(at,velocity,tau-.28),pad)


def decisions(me,anchor,velocity,direct,tau,age_s):
    """Which offline candidates would continue along the planned path?"""
    if not all(map(isfinite,(*me,*anchor,*velocity,*direct,tau,age_s))) or not (
            0.<=tau<=.280001 and 0.<=age_s<=60.):
        raise ValueError("invalid input")
    tau=min(.28,tau)
    op=add(anchor,velocity,age_s)
    young=age_s<=.450001
    return dict(expire=age_s>=.449999,
        latest=young and not static(me,anchor,direct,tau),
        predict=young and not static(me,op,direct,tau),
        relative=young and not moving(me,op,direct,tau,velocity),
        guard=(age_s<=.300001 and not static(me,anchor,direct,tau,362.)
            and not static(me,op,direct,tau,362.)
            and not moving(me,op,direct,tau,velocity,362.)))


def audit_segment(me,op,op150,op300,direct,tau,pad):
    """Piecewise linear baseline replay, with a stop at the intended waypoint.

    Not a physical counterfactual. The rival could have reacted differently.
    Missing future endpoints are censored even if the current pose is clear.
    """
    if op150 is None or op300 is None:
        return None
    def offset(t):
        start,end,u=(op,op150,t/.15) if t<=.15 else (op150,op300,(t-.15)/.15)
        return delta(add(me,direct,min(t,tau)),add(start,delta(end,start),u))
    points=[offset(t) for t in sorted({0.,.15,min(tau,.28),.28})]
    return any(crosses(a,b,pad) for a,b in zip(points,points[1:]))
