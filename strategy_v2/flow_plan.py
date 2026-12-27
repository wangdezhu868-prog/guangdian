"""Receding-horizon option selection from DFP forecasts; shared by CUDA and NumPy."""
PROFILES = ("balanced", "press", "cover")
NAMES = ("free", "hold", "return", "scan", "raid", "deliver")


def decide(xp, profile, t, ctx, now, future, car, kin, sums, prev, age, side):
    """Use only local observations. Horizons 1.2, 4.8 and 9.0 seconds.

    Small switching costs hold a plan together. Incoming goal threats and
    observed positive clears can interrupt ordinary route approach immediately.
    """
    if profile not in PROFILES:
        raise ValueError(profile)
    protect, press = profile == "cover", profile == "press"
    left = 120.-t
    depth = xp.where(side==0,car[:,0],3000.-car[:,0])
    flank = abs(car[:,1]-1000.)
    at_goal = (depth<500.) & (flank<264.)
    current = xp.where(side==0,kin[:,0],3000.-kin[:,0])
    recent = (kin[:,4]<.45) & (kin[:,0]>=0)
    # Detect a crossing in the opponent forecast, before it reaches the goal.
    arriving = recent & (((now[:,4]<.31) & (abs(now[:,5])<.52)) |
                         ((current<820.) & (abs(kin[:,1]-1000.)<570.)))
    rival_away = recent & (current>1670.) & (now[:,4]>.48)
    lead = now[:,2]-now[:,3]
    bank = (now[:,0]>=3.0) | (sums[:,0]>=4.)
    danger = arriving & bank & (lead>-.22)
    # Distinguish visual absence from a low predicted score. A short look
    # from 840 mm can then be abandoned as soon as the rival turns back.
    blind = (now[:,0]-sums[:,0]>2.2) | (sums[:,0]-now[:,0]>3.0)
    scan = (depth<680.) & (flank<410.) & blind & rival_away & (left>4.)
    taking = (ctx[:,108]>.5)
    own_route = ((ctx[:,34:52:6]>.5) & (ctx[:,35:53:6]>0.) &
                 (ctx[:,38:56:6]*10. < left)).any(1)
    clear = (ctx[:,52]>.5) & (ctx[:,53]>0.) & (ctx[:,56]*10.<left)
    can_reach = left > (2800.-depth)/580. + 2.7
    raid = recent & (can_reach | clear) & ((now[:,1]>1.5) | (sums[:,1]>2.) | clear)
    park = at_goal & bank
    defend = (~at_goal) & (bank | ((prev==3) & (depth<1150.))) & (left>depth/650.-.5)
    if protect:
        raid = raid & ((lead<-.24) | clear)
        scan = scan & (lead<.2)
    allow = xp.stack((prev>=0, park, defend, scan, raid, own_route | (taking & (prev==5))),1)

    # DFP linear measurement goals. Predicted scores, probabilities and contact
    # events are learned. Risk tolerance and weights are explicit tuning knobs.
    score = (future[...,0]-future[...,1])*.036
    outcome = (future[...,2]-future[...,3])*.58
    utility = score+outcome-(.44 if protect else .32)*future[...,4]
    long = (.12,.30,.58) if left>=9. else ((.23,.77,0.) if left>=4.8 else (1.,0.,0.))
    u = sum(utility[...,j]*w for j,w in enumerate(long))
    hold_cost = .035 if press else (.15 if protect else .085)
    zero = lead*0.
    bonus = xp.stack((zero,hold_cost+.12*danger,.09*danger,
                      zero+(.015 if protect else .060), .07*clear+(.055 if press else .0),
                      zero+.025),1)
    same = xp.stack(tuple(prev==i for i in range(6)),1)
    continuity = xp.where(age<.9,.17+zero,.032+zero)
    continuity = xp.where((prev==3) & (depth>=750.),zero,continuity)
    u = xp.where(allow,u+bonus+same*continuity[:,None],-999.)
    plan = u.argmax(1)
    # Complete a committed strip unless an immediate threat makes it untenable.
    plan = xp.where(taking & (age<4.) & (prev!=1) & (prev!=2) & (prev!=3),prev,plan)
    plan = xp.where(clear & (depth>1850.) & (lead<.25) & ~taking,4,plan)
    rescue = danger & (depth<1600.) & ((prev==3) | (prev==4) | (prev==2) | at_goal)
    plan = xp.where(rescue,xp.where(at_goal,1,2),plan)
    # An inexpensive active look must not turn into permanent off-goal parking.
    plan = xp.where((prev==3) & (depth>755.) & bank & (lead>=-.10),2,plan)
    plan = xp.where((prev==2) & park & (lead>=-.10),1,plan)
    plan = xp.where(kin[:,4]>=.45,1,plan)
    return plan, u
