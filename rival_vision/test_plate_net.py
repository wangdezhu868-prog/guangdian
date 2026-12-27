import json
from . import plate_net as p


def test_net_counts_current_members_including_departures():
    labels=["white_rook","red_horse","red_cannon"]
    a,b,c=(.1,1.),(.2,1.),(.3,1.)
    outside=(.44,1.2)
    assert p.tally([a,b,c],labels)==dict(red=6,white=5,net=1,members=[0,1,2])
    assert p.tally([a,b,outside],labels)["net"]==-2
    assert p.tally([outside,b,c],labels)["net"]==6


def test_all_recorded_goal_transitions():
    result=p.report()
    assert result==json.loads((p.ROOT/"net.json").read_bytes())
    for arms in result["cases"].values():
        assert arms["stock"]==arms["cohort"]==arms["xy"]
        events=arms["stock"]["events"]
        assert events[0]["net"]==0 and events[1]["net"]<0
        assert all(x["ms"]<y["ms"]<=4050 and x["members"]!=y["members"]
                   for x,y in zip(events,events[1:]))
        assert all(e["ms"]%5==0 and e["net"]==e["red"]-e["white"] for e in events)
