import json
import numpy as np
import pytest
import warp as wp

from hardware_v3.electronics import chassis_link as link, gmr
from strategy_v2 import mini_heartbeat as hb, mini_pulse as p, mini_pulse_score as scores
from strategy_v2.mini_pulse_kernel import apply
from rival_vision.closed_loop import heartbeat_audit

ROOT=p.ROOT/"results/mini_pulse"


def reference(costs,beat,mcu,immediate,missing,pose_gap=()):
    """Run original gates with signed, unique test requests well inside the 0.30 budget."""
    # Shift the interval start so a periodic opportunity lies exactly at beat.
    # Inject the offset before the first decision. Discard leading idle slots.
    base=10**9
    t0=base+(40000-beat)%40000*1000
    end=t0+150000000*len(costs)
    times=list(range(t0,end,50_000_000))
    poses=[t for t in times if (t-t0)//10**6 not in pose_gap]
    frames=[t for t in times if (t-t0)//10**6 not in missing]
    enabled=link.State(False,0.,0.,0.,(0,0,0),(0,0,0),12.)
    rows=[]
    for i,delay in enumerate(costs):
        start=t0+i*150_000_000
        ready=start+int(delay)*1000
        ok=(ready-max(t for t in frames if t<=ready)<120_000_000 and
            ready-max(t for t in poses if t<=ready)<100_000_000)
        rows.append(dict(decision_ns=start,preview_ns=ready,preview_gate="ok" if ok else "stale",
                         request_m_s=[(1+i)*.001,0.],action="gold_blitz"))
    gate=heartbeat_audit(rows,(poses,[(t,[0.,0.,0.]) for t in poses]),
                         (frames,[(t,enabled) for t in frames]),0.,base,end,on_ready=immediate)
    trace=[r for r in gate["trace"] if r["slot_ns"]>=t0]
    table=hb.schedule(trace,t0,end,mcu*1000)
    result=np.full(len(rows)*30,p.HOLD,dtype=np.int32)
    for _,step,j,_ in table:
        if step>=len(result):
            continue
        code=0
        if j>=0 and trace[j]["origin"] is not None:
            row=trace[j]
            idx=1+(row["origin"]-t0)//150000000
            code=idx if row["status"]=="ok" else -idx
            assert row["body_mm_s_mrad_s"][0]==max(code,0)
        result[step]=code
    return result


@pytest.mark.parametrize("immediate",[True,False])
@pytest.mark.parametrize("missing,pose",[((),()),((350,),()),((350,400),()),((400,450),()),
                                         ((300,350,400),()),((),(350,400))])
def test_compiled_schedule_against_full_gates(immediate,missing,pose):
    costs=np.array([0,10000,19500,60000,5000,15001,9500,100],np.int64)
    for beat in range(0,40000,5000):
        for mcu in (0,1000,5000,6000,9000):
            expected=reference(costs,beat,mcu,immediate,missing,pose)
            assert np.array_equal(p.compile_clock(costs,beat,mcu,immediate,missing,pose),expected)


def test_slot_parity_and_bad_inputs():
    groups={i:set() for i in range(8)}
    for domain in p.SEEDS:
        assert sorted(map(p.slot,range(60)))==list(range(60))
        for i in range(60):
            beat,_=p.g.phase(p.g.SEEDS[domain]+p.slot(i))
            groups[beat//5000].add(i%2)
    assert all(v=={0,1} for v in groups.values())
    for args in (([60001],0,0,True),([1],-1,0,False),([2],0,10000,True),([1],0,0,False,(15,))):
        with pytest.raises(ValueError):
            p.compile_clock(*args)


@pytest.mark.parametrize("mcu",[0,6000])
@pytest.mark.parametrize("reset",[False,True])
def test_controller_follows_target_history(mcu,reset):
    wp.init()
    requests=np.asarray([[0,0],[220,35],[260,-10],[-260,130],[-85,120],[0,0]],np.int32)
    src=p.compile_clock([5000]*len(requests),0,mcu,True,(350,400))
    with wp.ScopedDevice("cpu"):
        n=4
        active=wp.full(n,1,dtype=int)
        sides=wp.array(np.array([0,1,1,0],np.int32))
        delay=wp.array(np.array([0,1,0,1],np.int32))
        table=wp.array(src[None,:].copy())
        index=wp.array(np.asarray([[0,0,0],[0,0,0],[0,1,0],[0,1,0]],np.int32))
        dr=wp.full((n,3),1.,dtype=float)
        cmd=wp.zeros((n,4),dtype=float)
        out=wp.zeros((n,4),dtype=float)
        mem=wp.zeros((n,12),dtype=float)
        counts=wp.zeros((n,15),dtype=int)
        foul=wp.zeros((n,2,3),dtype=int)
        history=[]
        for i in range(len(src)):
            if reset and i==90:
                foul.numpy()[:,:,2]=1
            cmd.numpy()[:]=np.tile(requests[i//30]/1000.,2)
            out.numpy()[:]=.7
            wp.launch(apply,n,[i//30,i%30,sides,active,table,index,delay,dr,cmd,out,mem,counts,foul])
            sample=out.numpy().reshape(n,2,2)
            assert np.all(sample[np.arange(n),1-sides.numpy()]==np.float32(.7))
            history.append(sample[np.arange(n),sides.numpy()].copy())
        assert not counts.numpy()[:,14].any()
        for k in range(n):
            held=np.zeros(2,np.float32)
            prior=np.zeros(2,np.int32)
            for i in range(len(src)):
                if reset and i==90:
                    held[:]=0.
                    prior[:]=0
                j=i-30*(k%2)
                code=src[j] if j>=0 else p.HOLD
                if code not in (p.HOLD,0):
                    q=requests[code-1] if code>0 and not (reset and i>=90 and code<=3) else np.zeros(2,np.int32)
                    for axis in (0,1):
                        value=0 if k>=2 and prior[axis]*q[axis]<0 else q[axis]
                        held[axis]=gmr.smooth(held[axis],gmr.decode_axis(value))
                    prior=q.copy()
                assert np.array_equal(held,history[i][k])


def test_first_round_clock_and_terminal_sample():
    meta,keys,groups=scores.read_groups(ROOT/"base",0)
    assert len(groups)==len(keys)==960
    assert meta["verified"]==120
    group=groups[0]
    group["single"]["cut_nonzero"]+=1
    domain,seed,layout=next(p.batches())
    with pytest.raises(ValueError,match="one missed"):
        scores.validate(group,p.schedule(domain,layout),0)


def test_paired_recount():
    report=scores.report(ROOT)
    assert report==json.loads((ROOT/"score.json").read_bytes())
    assert report["unique_boards"]==120 and report["matches"]==15360
    for case in ("base","shift"):
        totals=report[case]["totals"]
        assert totals["single"]==totals["lag"]
        assert totals["pair"]["first_cut"]["n"]>0 and totals["late"]["first_cut"]["n"]>0
        assert totals["pair"]["first_inhibit"]["range_ms"][0]>=420
        assert totals["late"]["first_inhibit"]["range_ms"][0]>=1620
        assert totals["zero"]["raw_diff"]["n"]==0 and totals["zero"]["target_diff"]["n"]>0
