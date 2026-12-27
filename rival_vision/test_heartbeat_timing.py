from .closed_loop import heartbeat_audit,records

M=1_000_000


def test_dual_clocks_and_disable():
    def stream(name,items):
        return records([dict(sample_ns=t*M,ready_ns=t*M,**{name:v}) for t,v in items],name)
    pose=stream("pose",[(t,[500.,500.,0.]) for t in range(0,360,40)])
    normal=(bytes([123])+bytes(21)+bytes([123,125])).hex()
    off=(bytes([123,1])+bytes(20)+bytes([122,125])).hex()
    fb=stream("feedback_hex",[(t,normal) for t in range(0,360,40)])
    cmd=[dict(decision_ns=d*M,preview_ns=(d+5)*M,action="push",
              preview_gate="ok",request_m_s=[.4,.4]) for d in (0,150,300)]
    normal_case=heartbeat_audit(cmd,pose,fb,0.,0,360*M)
    ready=heartbeat_audit(cmd,pose,fb,0.,0,360*M,on_ready=True)
    assert ready["first_ok_age_ms"]["maximum"]==5
    assert normal_case["first_ok_age_ms"]["maximum"]==40
    assert ready["distinct_ok"]==normal_case["distinct_ok"]==3
    assert ready["slots"]==normal_case["slots"]+3
    assert ready["trace"][0]["origin"] is None
    assert ready["trace"][1]["body_mm_s_mrad_s"]==[149,-149,0]
    assert not any(a["transmitted"] for a in (ready,normal_case))
    mixed=stream("feedback_hex",[(0,normal),(80,normal),(148,off),(150,normal),(220,normal)])
    lost=heartbeat_audit(cmd,pose,mixed,0.,0,360*M,on_ready=True)
    assert lost["disabled_latched"]
    assert all(s["status"]=="disabled" and s["body_mm_s_mrad_s"]==[0,0,0]
               for s in lost["trace"] if s["slot_ns"]>=148*M)
