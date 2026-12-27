"""Closed-loop options shared by GPU self-play and the portable ONNX runner.

Call-and-return options, with measured termination and alternative continuations.
The option graph and geometry are task-specific. No oracle scores, opposing
policy labels, global scene state or future simulator data are inputs.
"""
POLICIES = ("bank", "direct", "draw", "recall", "read", "press", "chase", "returner", "blind", "late")
NAMES = ("free", "hold", "return", "scan", "raid", "deliver",
         "show", "pull", "switch", "screen")
STAGES = ("base", "show", "pull", "recall", "switch", "raid", "cash", "recover", "bank", "screen")
# phase / entry time / flank / rival depth,y at start / time to reopen /
# draw trials & replies / recall trials & replies / total attacks / counter
# switches / cash-ins called / earliest intervention / last hit / locked.
WIDTH = 16


def step(xp, code, t, ctx, now, future, car, kin, sums, side, state):
    """Plan a contingent prefix and re-evaluate its continuation every 150 ms.

    Caller supplies zeros [B,WIDTH] float32 on reset. -1 is a passthrough for
    the native opponent. Bank is delegated to ClosingSkills on the simulator.
    """
    w = xp.where
    p = state[:, 0]
    dt = t-state[:, 1]
    me = w(side==0, car[:, 0], 3000.-car[:, 0])
    ox = w(side==0, kin[:, 0], 3000.-kin[:, 0])
    oy = kin[:, 1]-1000.
    vx = w(side==0, kin[:, 2], -kin[:, 2])
    fresh = (kin[:, 4]<.45) & (kin[:, 0]>=0.)
    home = (me<480.) & (abs(car[:, 1]-1000.)<=260.)
    busy = ctx[:, 108]>.5
    lead = now[:, 2]-now[:, 3]
    bank = home & (sums[:, 0]>=4.) & (sums[:, 2]>0.) & (t>=20.)
    locked = (state[:, 15]>0) | bank
    clear = (ctx[:, 52]>.5) & (ctx[:, 53]>0.) & (ctx[:, 56]*10.<120.-t)
    strip = ((ctx[:, 34:52:6]>.5) & (ctx[:, 35:53:6]>0.) &
             (ctx[:, 38:56:6]*10.<120.-t)).any(1)
    # DFP long-horizon utility at the leaves. These are predictions for the
    # old six options only, never fictitious value predictions for a feint.
    j = 2 if t<111 else (1 if t<115.2 else 0)
    f = future[:, :, j]
    u = .58*(f[:, :, 2]-f[:, :, 3])+.036*(f[:, :, 0]-f[:, :, 1])-.44*f[:, :, 4]
    guard = (ox>=2080.) & (abs(oy)<580.)
    raid_value = (now[:, 1]>1.65) | (sums[:, 1]>2.) | clear
    down = (lead<-.14) | (sums[:, 2]<-1.5)
    danger = (ox<920.) & (abs(oy)<540.) & (now[:, 0]>2.) & (lead>-.14)
    # A failed lure consumes a chance. Repeated refusal suppresses the same
    # test, but does not teach the robot to stop exploiting an open goal.
    draw_ok = (state[:, 7]+1.)/(state[:, 6]+2.) >= .4
    recall_ok = (state[:, 9]+1.)/(state[:, 8]+2.) >= .4
    rush = code==5
    behind = (lead<-.32) & (now[:, 1]>now[:, 0]+1.7)
    idle = (p==0) | (p==8)
    actionable = (raid_value | down | rush) & (~busy | (me>1960.) | rush)
    can_leave = (~locked | behind) & (~danger | behind) & (lead<.24)
    start = idle & fresh & actionable & can_leave & (t>=state[:, 5]) & (
        t>=w(rush, 10., w(code==9, 83., 20.))) & (t<112.) & (
        state[:, 10]<w(rush, 4., 2.)) & (code>0) & (code!=6) & (code!=7)
    start = start & ((code!=9) | behind)
    allow_show = guard & draw_ok & (code!=1) & (code!=3) & (t<107.)
    allow_recall = (ox<1640.) & recall_ok & (code!=1) & (code!=2) & (t<107.)
    first = w(allow_show, 1, w(allow_recall, 3, 5))
    flank = w(start, w(abs(oy)>120., w(oy>0.,-1,1), w(car[:, 1]>1000.,1,-1)),
              w(state[:, 2]>0.,1,-1))
    x0 = w(start,ox,state[:, 3])
    y0 = w(start,oy,state[:, 4])
    # Require a displacement AND an exposed corridor. Moving upfield before
    # we presented a threat is not a successful pull.
    pulling = (p==1) | (p==2)
    following = ((x0-ox>260.) & (ox<2300.)) | (
        ((oy-y0)*flank>245.) & (oy*flank>310.))
    returning = (ox-x0>370.) & (ox>1360.) & ((vx>80.) | (now[:, 4]>.60))
    seen = fresh & (code!=8)
    hit_draw = seen & pulling & following & ((p==2) | (dt>=.60)) & (me>=1250.)
    hit_recall = seen & (p==3) & returning & (dt>=.6) & (me>980.)
    # When the threat was ignored, cash a real clearance. A defender that
    # didn't follow no longer justifies another empty loop on the same wing.
    exit_attack = w(strip & (u[:,5]>=u[:,4]-.05), 6, w(clear | down,5,7))
    nxt = w(start,first,w(locked,8,0))
    nxt = w(p==1, w((me>=1960.) | (dt>=4.5),2,1),nxt)
    nxt = w(p==2, w((dt>=2.1) | ((me<1500.) & (dt>=.9)),exit_attack,2),nxt)
    nxt = w(hit_draw | ((p==2) & (code==8) & (dt>=1.35)),4,nxt)
    nxt = w(p==3,w(hit_recall | ((code==8) & (dt>=2.4)),6,
                    w((me>2070.) | (dt>=4.2),5,3)),nxt)
    # Switch only while the opening persists. For a quickly recovering rival
    # take the strip or recover instead of waiting at its goal face.
    sealed = (ox>2470.) & (abs(oy)<305.) & ~clear
    nxt = w(p==4,w((dt>=5.4) | (sealed & (dt>=1.35) & (code!=8)),w(strip,6,7),4),nxt)
    nxt = w(p==5,w((dt>=6.9) | ((dt>=2.7) & (me>=2380.) & ~clear & ~busy),
                    w(strip,6,7),5),nxt)
    nxt = w(p==6,w(bank,8,w((dt>=7.2) | (~strip & ~busy & (dt>1.5)),7,6)),nxt)
    nxt = w(p==7,w(home | (dt>=5.7),w(locked,8,0),7),nxt)
    abort = (p>0) & (p<6) & danger & (me<1640.) & (code!=8)
    nxt = w(abort, w(home & locked,8,7),nxt)
    # Reactive opponents act on observations too. Their identity is never
    # available to the agent. Both use BR2 when the local threat disappears.
    press = (code==6) & fresh & ((ox<1280.) | ((p==9) & (ox<1850.) & (dt<4.2)))
    cover = (code==7) & fresh & ((ox<1450.) | ((p==9) & (ox<1810.) & (dt<4.2)))
    nxt = w((code==6) | (code==7),w(press | cover,9,0),nxt)
    flank = w(press | cover, w(oy>0.,-1,1),flank)
    mode = w(nxt==0,0,w(nxt==1,6,w(nxt==2,7,w(nxt==3,6,w(nxt==4,8,
           w(nxt==5,4,w(nxt==6,5,w(nxt==7,2,w(nxt==8,1,
           w(press,w((dt>.75) & (p==9),7,9),w(home,1,2)))))))))))
    mode = w(code<=0,-1,w(fresh,mode,1))
    # Update after evaluating the entire previous state (p is a view).
    state[:, 1] = w(nxt!=p,t,state[:, 1])
    state[:, 2] = flank
    state[:, 3] = x0
    state[:, 4] = y0
    state[:, 5] = w((nxt==7) & (p!=7), t+12.,state[:, 5])
    state[:, 6] += start & (first==1)
    state[:, 7] += hit_draw & ~abort
    state[:, 8] += start & (first==3)
    state[:, 9] += hit_recall & ~abort
    state[:, 10] += start
    state[:, 11] += (nxt==4) & (p!=4)
    state[:, 12] += (nxt==6) & (p!=6)
    state[:, 13] = w(start & (state[:, 13]==0.),t,state[:, 13])
    state[:, 14] = w((hit_draw | hit_recall) & ~abort,t,state[:, 14])
    state[:, 15] = w(start,False,locked)
    state[:, 0] = nxt
    return mode, w(nxt==4,-flank,flank)
