"""CPU-only tests, no real GPIO or USB call."""
import binascii
from copy import deepcopy
import csv
from pathlib import Path
import pytest

from . import reader
from .reader import Reader,CHANNELS,decode,Stream
from .pico_main import Bank,level,encode,crc16
from .dryrun import synthetic,sequence,run,grade,UID,TICK
from .calibrate import fit,single,certify,timing,read
from .capture import feed,replay


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    root=tmp_path_factory.mktemp("touch")
    summary=run(root)
    return (summary,root,read(root/"timed.json"))


def test_crc_transfer_and_timer():
    assert crc16(b"123456789")==0x29b1
    for i in (0,3,70,124,99999):
        value=encode(UID,i,42,1990,level(i),[3500]*8,[2000]*8)
        raw=bytes.fromhex(value[4:])
        assert binascii.crc_hqx(raw[:-2],0xffff)==int.from_bytes(raw[-2:],"little")
        assert decode((value+"\r\n").encode())["signal"]==[1500]*8
        with pytest.raises(ValueError): decode(value[:-1])
        with pytest.raises(ValueError,match="timing_flags"):
            decode(encode(UID,i,42,1500,level(i)|2,[3200]*8,[2200]*8))


def test_bank_hardware_shim():
    class Pin:
        def value(self,v): self.state=v
    class SPI:
        def write_readinto(self,q,r):
            assert cs.state==0
            channel=((q[0]&1)<<2)|(q[1]>>6)
            assert q[0] in (6,7) and q[2]==0
            expected=3560+channel-800*led.state
            r[:]=bytes((0,expected>>8,expected&255))
    led=Pin()
    cs=Pin()
    wait=[]
    bank=Bank(SPI(),cs,led,wait.append)
    assert bank.scan(0)==list(range(3560,3568))
    assert bank.scan(1)==list(range(2760,2768))
    assert cs.state==1 and led.state==0 and wait==[450,450]
    class Dead:
        def write_readinto(self,q,r): raise OSError("MISO")
    with pytest.raises(OSError):
        Bank(Dead(),cs,led,wait.append).scan(1)
    assert cs.state==1 and led.state==0


def test_expected_stress(case):
    summary,root,profile=case
    assert summary["normal"]==dict(packets=630,all_faces_valid=622,correct_vector=622,
             fp_faces=0,missed_faces=0,unknown_after_1p2s=5)
    for problem,out in summary["faults"].items():
        assert not out["fp_faces"] and out["unknown_after_1p2s"]>=400,problem
    vals=summary["sensitivity_by_fraction_of_rest_to_stop_light_loss"]
    assert vals["0.1"]["missed_faces"]==100 and vals["0.45"]["missed_faces"]==0
    assert [c["channel"] for c in profile["timing"]]==list(range(8))
    assert all(10.<c["max_ms"]<50. and c["press_n"]==6 for c in profile["timing"])


def test_no_fabricated_release_on_boot_or_stale(case):
    _,root,profile=case
    assert Reader().snapshot(42)["pressed"]==[None]*4
    with pytest.raises(ValueError,match="source_mismatch"): Reader(profile)
    with pytest.raises(ValueError,match="reference trials"):
        Reader(read(root/"bench.json"),source="synthetic")
    r=Reader(profile,source="synthetic")
    log=read(root/"observe.json")
    for event in log["events"]: sample=feed(r,event)
    rx=sample["received_ns"]
    assert sample["valid"] and sample["pressed"]==[False]*4
    assert not r.snapshot(rx+180_000_000)["valid"]
    assert r.snapshot(rx+180_000_000)["pressed"]==[None]*4
    assert r.snapshot(rx-1)["pressed"]==[None]*4


def test_single_prototype_masks_unbuilt_channels(case):
    _,root,_=case
    obj=read(root/"single.json")
    assert single(obj)["channel"]=="front.plus"
    assert single(obj)["rest_minus_held_counts"]>400
    with pytest.raises(ValueError):fit(obj)


def test_replay_orders_and_transition(case):
    _,root,profile=case
    log=read(root/"observe.json")
    result=replay(log,profile)
    rows=result["observations"]
    assert rows[50]["pressed"][0] is None
    assert rows[51]["pressed"]==[True,False,False,False]
    assert rows[86]["pressed"]==[True,True,False,False]
    assert rows[181]["pressed"]==[False,False,True,False]
    assert rows[281]["pressed"]==[False,False,False,True]
    assert all(f["quality"]<=1 and f["sample_ns"]<=r["received_ns"]
               for r in rows for f in r["faces"])
    assert result["valid"]==622


@pytest.mark.parametrize("fault",["cable","saturated","ambient","no_light"])
def test_local_fault_is_latched_until_restart(case,fault):
    *_,profile=case
    log=synthetic(channel=3,problem=fault)
    good=synthetic(channel=3)
    q=Reader(profile,source="synthetic")
    for e,g in zip(log["events"],good["events"]):
        item=feed(q,g if e["ns"]>log["start_ns"]+1_500_000_000 else e)
    assert not item["valid"] and item["pressed"]==[False,None,False,False]
    assert item["faces"][1]["reason"]=="fault_latched"


def test_no_edge_routing_alias(case):
    _,root,profile=case
    log=read(root/"observe.json")
    stream=Stream()
    for event in log["events"]:
        if event["kind"]=="sync": continue
        assert stream.accept(event["line"],event["ns"]) is None
    delayed=deepcopy(log)
    for e in delayed["events"]:
        if e["kind"]=="packet": e["ns"]+=1_000_000_000
    delayed["events"].sort(key=lambda x:x["ns"])
    # Even an integer number of 500ms periods cannot produce a valid pulse pair.
    assert not replay(delayed,profile)["valid"]


def test_cross_talk_and_completeness(case):
    _,root,profile=case
    with pytest.raises(ValueError,match="cross_talk"):fit(synthetic("fit",problem="cross"))
    bench=read(root/"bench.json")
    first=read(root/"L0.json")
    with pytest.raises(ValueError,match="all_eight"):
        certify(bench,[first]*8)
    wrong=deepcopy(first)
    wrong["channel"]=2
    with pytest.raises(ValueError,match="other_half"):timing(wrong,bench)
    with pytest.raises(ValueError,match="cycles"):
        timing(synthetic("latency",cycles=3),bench)
    with pytest.raises(ValueError,match="missing_or_bad"):
        timing(synthetic("latency",problem="crc"),bench)
    metrics=timing(synthetic("latency",delay=200),bench)
    assert metrics["miss"]==metrics["extra"]==12


def test_degraded_or_mixed_profile(case):
    _,root,profile=case
    for mutate in (lambda x:x["timing"][0].update(miss=1),
                   lambda x:x["cal"][7].update(rest=float("nan")),
                   lambda x:x["cal"][5].update(release=.8),
                   lambda x:x["channels"].reverse()):
        broken=deepcopy(profile)
        mutate(broken)
        with pytest.raises(ValueError): Reader(broken,source="synthetic")
    with pytest.raises(ValueError): Reader(profile,source="synthetic",max_age_ms=181.)
    with pytest.raises(ValueError): replay(dict(read(root/"observe.json"),setup="other"),profile)


def test_pin_table_crosscheck():
    folder=Path(__file__).parent/"boards"
    def net(name):
        with (folder/(name+"_pins.csv")).open(encoding="utf8") as f:
            return {(r["ref"],int(r["pin"])):r["net"] for r in csv.DictReader(f)}
    head=net("head")
    carrier=net("carrier")
    assert [head["U1",i] for i in range(1,5)]==list("AKEC")
    assert [head["J1",i] for i in range(1,5)]==list("AKEC")
    assert [carrier["U1",i] for i in (17,20,21,22,24,25,36)]==["PWM","SYNC","MISO","CS","CLK","MOSI","P3V3"]
    assert [carrier["U2",i] for i in range(9,17)]==["GND","CS","MOSI","MISO","CLK","GND","P3V3","P3V3"]
    for i in range(8):
        assert carrier["U2",i+1]==carrier["J"+str(i),4]=="CH"+str(i)
        assert [carrier["J"+str(i),p] for p in range(1,4)]==["A"+str(i),"K","GND"]


def test_policy_packet_history(case):
    from .history import History
    summary,root,profile=case
    chart={r["width_ms"]:r for r in summary["policy_sampling"]}
    assert chart[10]["recent_press"]==0
    assert chart[20]["instantaneous"]==10 and chart[20]["recent_press"]==150
    assert chart[60]["instantaneous"]==50 and chart[60]["recent_press"]==150
    assert all(r["unsupported"]==0 for r in chart.values())
    h=History()
    rows=replay(read(root/"observe.json"),profile)["observations"]
    for r in rows[:55]: h.push(r)
    t=rows[54]["received_ns"]
    report=h.between(t-150_000_000,t)
    assert report["complete"] and report["events"][0]["pressed"]
    assert report["events"][0]["sample_ns"]<t
    h.push(rows[59])
    assert not h.between(t,rows[59]["received_ns"])["complete"]


def test_blocked_when_never_released(case):
    profile=case[2]
    log=synthetic(motion=lambda t:[.8]+[0.]*7)
    result=replay(log,profile)
    assert result["valid"]==0
    assert result["observations"][-1]["faces"][0]["reason"]=="need_unloaded_sample"
