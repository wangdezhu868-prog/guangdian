"""GMR target and phase tests. Set MINI_TEST_DEVICE=cuda:0 for GPU parity."""
import os

import numpy as np
import pytest

from hardware_v3.electronics.gmr import smooth
from strategy_v2 import mini_gmr as g


def test_serial_phases():
    # Simulate a FIFO independently using absolute microsecond events.
    from collections import Counter
    beats=Counter()
    for start in g.SEEDS.values():
        for s in range(start,start+g.BLOCKS*g.COUNT):
            beat,mcu=g.phase(s)
            beats[beat]+=1
            dur=g.costs(s)[:23]
            times={g.CONTROL*i+int(c):i for i,c in enumerate(dur)}
            for extra in (False,True):
                events=set(range(beat,len(dur)*g.CONTROL,g.HEARTBEAT))
                if extra:
                    events.update(times)
                free=0
                sample=mcu
                observed={}
                for t in sorted(events):
                    origin=max((i for r,i in times.items() if r<=t),default=-1)
                    free=max(t,free)+955
                    while sample<free:
                        sample+=10000
                    if origin>=0:
                        observed.setdefault(origin,sample-origin*g.CONTROL)
                np.testing.assert_array_equal(g.timeline(dur,beat,mcu,extra),[observed[i] for i in range(len(dur))])
    assert beats=={i*5000:15 for i in range(8)}
    assert g.timeline([9045,9046],0,0,True).tolist()==[10000,20000]
    assert g.timeline([8001],8000,9500,True).tolist()==[19500]
    with pytest.raises(ValueError):
        g.timeline([145000],0,0,True)


def test_phase_pairs():
    boards=set()
    for _,_,group in g.batches():
        wait,late,rep,ready,sw,sr,zw,zr=g.schedule(group).reshape(8,len(group),-1)
        assert np.array_equal(wait,rep)
        assert np.array_equal(late[:,:10],wait[:,:10])
        assert np.array_equal(late[:,10:],ready[:,10:])
        for first,second in ((sw,wait),(sr,ready),(zw,wait),(zr,ready)):
            np.testing.assert_array_equal(first[:,1:],second[:,1:])
        assert np.all(ready[:,2:]<=wait[:,2:]) and np.any(ready[:,2:]<wait[:,2:])
        assert np.all(wait[:,2:]<30)
        boards.update(s for s,_,_ in group)
    assert len(boards)==120
    assert boards.isdisjoint({s for _,_,group in g.previous.batches() for s,_,_ in group})


def test_plant():
    import warp as wp
    from strategy_v2 import mini_gmr_kernels as kern
    wp.init()
    dev=os.environ.get("MINI_TEST_DEVICE","cpu")
    with wp.ScopedDevice(dev):
        # Both seats, both additional transport delays, all three firmware modes,
        # all phases, 150 ms boundary crossings, full reversal and one-axis braking.
        rows=[(g.SEEDS["fixed"]+i,"ppo",seat) for i in range(16) for seat in (0,1)]
        profiles=g.schedule(rows,("lag","ready","sample_wait","sample_ready","zero_wait","zero_ready"))
        n=len(profiles)
        idx=np.arange(n)
        seat=(idx%2).astype("i4")
        delay=(idx//2%2).astype("i4")
        def d(x):
            return wp.array(np.ascontiguousarray(x),device=dev)
        def z(cols,dtype=float):
            return wp.zeros((n,cols),dtype=dtype,device=dev)
        params=np.ones((n,7),dtype="f4")
        args=[1,d(seat),d(np.ones(n,dtype="i4")),d(profiles),d(delay),d(params)]
        mem,count,pen,prior=z(8),z(9,int),wp.zeros((n,2,3),dtype=int,device=dev),z(2)
        target=np.zeros((n,2),dtype="f4")
        expected=target.copy()
        commands=np.array([[.30,-.18],[.30,-.18],[-.30,-.15],[-.30,.18],[0,0],[.01,.08],
                           [.220,-.040],[0,0]],dtype="f4")
        for t,vel in enumerate(commands):
            cmd=np.zeros((n,2,2),dtype="f4")
            cmd[idx,seat]=vel
            src=d(cmd.reshape(n,4))
            dst=d(np.full((n,4),-.73,dtype="f4"))
            # Direct scalar reference. Sum time on the MCU clock before mapping to physics.
            for k in range(30):
                wp.launch(kern.apply,n,[t,k,*args,src,dst,mem,count,pen,prior],device=dev)
                for i,(mode,parity,*off) in enumerate(profiles):
                    if (k%2)!=parity:
                        continue
                    source=t-int(delay[i])
                    old=target[i].copy()
                    if source>=0 and k==off[source]:
                        target[i]=commands[source]
                    for a,u in enumerate(target[i]):
                        if mode==2 and u*old[a]<0:
                            u=0
                        expected[i,a]=smooth(expected[i,a],u) if mode else u
                actual=dst.numpy().reshape(n,2,2)
                np.testing.assert_array_equal(actual[idx,seat],expected)
                assert np.all(actual[idx,1-seat]==np.float32(-.73))
        # End on a scoring substep, then keep pushing. Post-score proximity must not count.
        flags=np.zeros(n,dtype="i4")
        qpos=np.zeros((n,4),dtype="f4")
        qpos[:,2]=.293
        vel=np.tile(np.array([.31,0.,-.31,0.],dtype="f4"),(n,1))
        for k in range(8):
            if k==4:
                flags.fill(2)
            wp.launch(kern.observe,n,[args[1],args[2],d(flags),d(qpos),d(vel),d(vel),count],device=dev)
        assert np.all(count.numpy()[:,[2,3,5,8]]==5)


def test_gmr_archive():
    from strategy_v2.mini_gmr_score import score,read
    path=g.ROOT/"results/mini_gmr"
    result=score(path)
    assert result==read(path/"score.json")
    assert (result["starts"],result["invalid"],result["boards"])==(960,0,120)
    assert {k:v["n"] for k,v in result["phase_ms"].items()}=={str(i*5):120 for i in range(8)}
    for k in set(g.ARMS)-{"repeat"}:
        for name in ("phase_ms","delayed","domain","opponent"):
            for field in ("wins","ever","alerts","risk_ticks_games","reset_games","press600_games"):
                assert sum(x[k][field] for x in result[name].values())==result["totals"][k][field]
    for a,b in g.PAIRS:
        c=result["paired"][a+"_vs_"+b]
        assert c["added"]-c["lost"]==result["totals"][a]["wins"]-result["totals"][b]["wins"]
    for a,val in result["legacy"]["changed_records"].items():
        assert val==0 or a.startswith("periodic")


def test_goals_stop_risk_window():
    from strategy_v2.mini_gmr_score import check_counters
    record=dict(dr=1,ram=0,pin=0,reset=0,alerts=0,steps=30,touch_ticks=0,risk_ticks=0,
                press_peak=0,changes=1,reversals=0,seconds=.150,winner=1)
    check_counters(record)
    for bad in (dict(steps=31),dict(press_peak=31),dict(seconds=0.),dict(dr=2),dict(pin=1)):
        with pytest.raises(ValueError):
            check_counters(dict(record,**bad))
