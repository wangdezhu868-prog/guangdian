"""Integration invariants for coupled multi-disk interventions."""
import json

from hardware_v3.coast import return_blind as b


def test_swap_disk_order_and_hide_unseen_positions():
    log = [(100,(640.,1000.),[(450.,1000.),(1000.,1200.),(950.,875.)]),
           (150,(640.,1000.),[(438.,1000.),(890.,1185.),(950.,875.)])]
    swapped = [(t,car,list(reversed(p))) for t,car,p in log]
    rig = b.return_view.ReturnView()
    a,vis = b.proposals(log,150,rig)
    q,_ = b.proposals(swapped,150,rig)
    assert {k:v[0] for k,v in a.items()}=={k:v[0] for k,v in q.items()}
    assert a["all_track"][1]=="incoming"
    assert a["all_near"][1]=="extra"
    assert vis["all"]=={"first":100,"second":150}
    # A late update cannot repair a previously missed action.
    assert not any(v[0] for v in b.proposals(log,440,rig)[0].values())


def test_extra_disk_must_stay_out():
    r = dict(extras=[dict(entered=True,status="entered_then_out")],clean=True,own=dict(status="rested_in"),
             incoming=dict(status="never_in"),hits_ms={"plate":[300],"piece":[]},contacts_ms={},
             car_final_mm=[640,1000],usable_ms=2500)
    z = b.result(r)
    assert z["clean"] and z["extra_entered"] and not z["strict"]
    r["extras"] = [dict(entered=False,status="unresolved")]
    assert not b.result(r)["strict"]


def test_each_grid_reproduces_summary():
    report = json.loads(b.OUT.read_bytes())
    assert report["sent_frames"]==0
    assert len(report["rows"])==576
    for layout in b.LAYOUTS:
        for arm in b.field.m.FACES:
            rows = [r for r in report["rows"] if r["layout"]==layout and r["arm"]==arm]
            assert len({(r["lane"],r["case"],r["start"],r["stop"],r["due"]) for r in rows})==96
            stats = b.summarize(rows)
            assert stats==report["summary"][layout][arm]
            for s in stats.values():
                assert sum(s["targets"].values())==96
                assert s["success"]==stats["hold"]["success"]+s["gained"]-s["lost"]
                assert s["both"]<=s["success"]
            for r in rows:
                assert all(vote["path"] in r["paths"] for vote in r["votes"].values())
                for action in r["votes"].values():
                    if action["path"]=="hold":
                        continue
                    assert action["capture"]+85==action["ready"]<=action["command"]<=action["capture"]+150
                    assert (action["command"]-r["resume"])%40==0


def test_coupled_subgrid():
    full = json.loads(b.OUT.read_bytes())
    sub = b.study(smoke=True)
    assert sub["rows"]==[r for r in full["rows"] if r["case"]=="center" and
                         r["start"]==1 and r["stop"]==-1 and r["lane"].endswith("_top")]


def test_online_emission_equals_branch_selection():
    rig = b.return_view.ReturnView()
    sources,_ = b.sources()
    model = b.field.sim.field()
    for i,(k,control) in enumerate(sources.items()):
        if i not in (0,13,28,43):
            continue
        arm,due = ("release",1050) if i%2 else ("fixed",1950)
        layout = "decoy" if i<20 else "solo"
        offline = b.simulate(model,rig,control,arm,due,layout)
        for view,algorithm in (("all","near"),("visible","hybrid"),("center_visible","track")):
            s = b.target.Selector(algorithm)
            def sense(t,c,p):
                pos = [p[j] for j in b.observe(rig,c,p)[view]]
                return s.step(b.target.Frame.from_centres(t,t+85,c,pos))
            actual = b.field.run(model,control,arm,due,b.clutter(layout,control),sense)
            chosen = offline["votes"][view+"_"+algorithm]["path"]
            assert chosen==b.key_for(actual["decision"])
            assert offline["paths"][chosen]==b.result(actual)
