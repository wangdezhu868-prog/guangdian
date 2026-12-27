"""Follow-up: swap only which controller receives reply, at the exact same 105 s physics snapshot.
Runs in its own process; preserve the original five-way study and its hashes.
"""
import sys
def main(mode):
    import strategy_v2.reply294_duel as sim
    original=sim.design
    control=sim.PATH/"plan.json"
    assert sim.read(control)==original()
    sim.PATH=sim.OUT/"flip"
    sim.PLAN=sim.PATH/"plan.json"
    sim.BASE=34300000
    sim.COUNT=384
    sim.PAIRS=((1,0),(0,1),(0,0),(0,0))
    def protocol():
        z=original()
        z.update(primary="Within each state, place reply on one car, then the other. Score reply = (points[0]+1-points[1])/2 per state. Test vs .5. Aggregate both states per layout before bootstrap. Draw=.5, complete layouts only. Same pair of old policies twice for drift. No gold.",
            parent=sim.digest(control),source=sim.digest(sim.ROOT/"reply294_flip.py"))
        return z
    sim.design=protocol
    if mode=="lock":
        sim.PATH.mkdir(exist_ok=True)
        if sim.PLAN.exists():raise FileExistsError(sim.PLAN)
        sim.save(sim.PLAN,protocol());print(sim.digest(sim.PLAN))
    elif mode=="run":sim.run()
    else:raise ValueError(mode)
if __name__=="__main__":main(sys.argv[1])
