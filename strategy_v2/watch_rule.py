"""Pure decision functions shared across training evaluation and NumPy deployment."""
from strategy_v2.end_trigger import need_release

def row(xp,hist,context):
    return xp.concatenate((hist[:,-1],context[:,6:10],context[:,12:34]),1)

def recommendations(xp,permit,stage,fresh,x,prob,branch,turn,risk):
    """Read=0, probe=1, raid=2. No access to truth, current command, future or role.
    prob: behind, tied, ahead. branch: 3 actions x loss, draw, win.
    turn: probe/direct x 1.2,3,6s response change vs continuing.
    """
    behind,tie,ahead=prob[:,0],prob[:,1],prob[:,2]
    # Conservative replication. Require evidence against the car already winning.
    safe=(ahead<.30)&(behind>ahead)
    veto=permit&safe
    near=x[:,-1,2]<(1640./3000.)
    # Independent experimental expansion if the new observer sees a likely loss.
    attack=(stage==8)&fresh&safe&(permit|((behind>.60)&near))
    value=branch[:,:,2]+.5*branch[:,:,1]
    # Only replace the probe if the direct alternative is substantially better
    # and the rival appears unlikely to react to the threat. No reward for changing direction.
    direct=(value[:,2]>value[:,1]+.06)&(turn[:,0,1]<.35)&(risk[:,2]<=risk[:,1]+.05)
    raid=xp.where(direct,2,1)
    swing=xp.where(attack,raid,0)
    return xp.where(veto,1,0),swing
