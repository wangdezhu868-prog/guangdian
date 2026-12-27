from strategy_v2 import mini_plan as c,mini_plan_verify as verify,mini_plan_split as timing


REPLICATION=c.ROOT/"results/mini_replication"


def test_prespecified_comparison_and_nonoverlap():
    plan=c.read(REPLICATION/"design.json")
    assert plan==verify.design()
    assert (plan["primary"],plan["metric"],plan["reference"])==("push","won","lag")
    original=c.SEEDS
    before={s for _,_,layout in c.batches() for s,_,_ in layout}
    with verify.new_boards():
        after={s for _,_,layout in c.batches() for s,_,_ in layout}
    assert original is c.SEEDS and not (before & after)
    assert len(before)==len(after)==120


def test_replication_and_timing():
    root=REPLICATION/"matches"
    data=verify.confirm(root)
    assert data==c.read(root/"score.json") and data["boards"]==120 and data["starts"]==960
    result=timing.report(REPLICATION)
    assert result==c.read(REPLICATION/"timing.json")
    assert timing.reaction_ms(verify.DISCOVERY)==[150.,600.,1200.,2850.,12750.]
    with verify.new_boards():
        assert timing.reaction_ms(root)==[150.,450.,900.,2512.5,32250.]
    for group in result.values():
        for partition in (("fresh","held","missing","unrecorded"),("entry","push","other","unknown_phase"),
                          ("fallback","competing","unknown_status")):
            parts=[group[k] for k in partition if k in group]
            for k in ("n","changed","early"):
                assert sum(q[k] for q in parts)==group["accepted"][k]
            for k in ("wins","clean","risk","press"):
                assert [sum(q[k][i] for q in parts) for i in range(3)]==group["all"][k]
