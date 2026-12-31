from rival_vision import cross_drive as sim
with sim.c.closed_loop.models() as root:
    for rival in sim.c.ARMS:
        for arm in sim.guard.ARMS:
            data=sim.record(root,"free",rival,arm)
            print(rival,arm,data["end_reason"])
            for i,e in enumerate(data["moving_samples"]):
                r=e["motion"]
                print(i*150,r["guard"]["action"],r["guard"]["age_ms"],list(round(q,1) for q in r["end_mm"]),r["wire_body"],len(r["field_targets_mm_s"]))
