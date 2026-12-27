"""Fit channel travel and independently audit contact timing from passive recordings."""
from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import argparse
import json
import statistics
from .reader import (Stream,Detector,CHANNELS,MAX_AGE_MS,validate_profile,
                     require,ns,raw_quality)


def save(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf8") as f:
        json.dump(value,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write("\n")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(data):
    return sha256(json.dumps(data,allow_nan=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def upper(values,p=.95):
    ordered=sorted(values)
    return ordered[min(len(values)-1,int(p*len(values)))]


def stats(values):
    if not values: return None
    return dict(n=len(values),p50=statistics.median(values),p95=upper(values),max=max(values))


def extract(log):
    require(log["schema"]==1 and log["clock"]=="CLOCK_BOOTTIME" and
            log["source"] in ("pi","synthetic") and log["complete"] is True,"recording")
    a,b=ns(log["start_ns"]),ns(log["end_ns"])
    require(a<b,"invalid_interval")
    stream=Stream()
    samples=[]
    reference=[]
    for event in log["events"]:
        t=ns(event["ns"])
        if event["kind"]=="sync":
            require(stream.edge(t,event["level"]),"sync_sequence")
        elif event["kind"]=="packet":
            row=stream.accept(event["line"],t)
            if a<=t<=b:
                require(row is not None,"missing_or_bad_data_"+str(stream.reason))
                samples.append(row)
        elif event["kind"]=="foil":
            require(event["level"] in (0,1) and (not reference or reference[-1][0]<t),"foil_sequence")
            if a<=t<=b: reference.append((t,event["level"]==0))
        else: raise ValueError("unknown event")
    require(len(samples)>=80 and samples[0]["rx_ns"]-a<=30_000_000 and
            b-samples[-1]["rx_ns"]<=30_000_000,"short_or_stalled")
    require(all(0<=r["rx_ns"]-l["rx_ns"]<=30_000_000 for l,r in zip(samples,samples[1:])),
            "usb_gap")
    require(90<=len(samples)*1e9/(b-a)<=110,"unexpected_rate")
    return samples,reference


def single(log):
    require(log["mode"]=="single","single prototype only")
    i=log["channel"]
    require(type(i) is int and 0<=i<8,"channel")
    rows,foil=extract(log)
    require(not foil,"no_foil")
    results={}
    require([w["phase"] for w in log["windows"]]==["idle","selected","return_idle"],"single_phases")
    for w in log["windows"]:
        plate=[r for r in rows if w["start_ns"]<=r["sample_ns"] and r["rx_ns"]<=w["end_ns"]]
        require(len(plate)>=80,"short_single")
        for r in plate: raw_quality(r,i)
        results[w["phase"]]={k:stats([r[k][i] for r in plate]) for k in ("dark","lit","signal")}
    rest=results["idle"]["signal"]["p50"]
    return dict(prototype_only=True,source=log["source"],channel=CHANNELS[i],
                stationary=log.get("stationary",False),
                rest_minus_held_counts=rest-results["selected"]["signal"]["p50"],
                return_drift_counts=results["return_idle"]["signal"]["p50"]-rest,
                plateaus=results)


def fit(log):
    require(log["mode"]=="fit","wrong_mode")
    rows,foil=extract(log)
    require(not foil,"remove_foil")
    sets=log["windows"]
    require([w["phase"] for w in sets]==["idle",*CHANNELS,"return_idle"],"phase_order")
    plateaus=[]
    prior=log["start_ns"]
    for w in sets:
        start=ns(w["start_ns"])
        end=ns(w["end_ns"])
        require(prior<=start<end<=log["end_ns"],"phase_time")
        selected=[r for r in rows if start<=r["sample_ns"] and r["rx_ns"]<=end]
        require(len(selected)>=80,"short_plateau")
        for r in selected:
            for i in range(8): raw_quality(r,i)
        plateaus.append(selected)
        prior=end
    cal=[]
    for i in range(8):
        idle=[r["signal"][i] for r in plateaus[0]]
        end=[r["signal"][i] for r in plateaus[i+1]]
        back=[r["signal"][i] for r in plateaus[-1]]
        baseline=statistics.median(idle)
        minimum=statistics.median(end)
        span=baseline-minimum
        require(span>=120,CHANNELS[i]+" low_span_or_reversed")
        dark=statistics.median(r["dark"][i] for r in plateaus[0])
        require(max(abs(r["dark"][i]-dark) for batch in plateaus for r in batch)<=100,
                CHANNELS[i]+" ambient_or_cable")
        noise=max(1.,max(abs(v-baseline) for v in idle+back))
        require(noise<=.10*span,CHANNELS[i]+" drift_or_noise")
        require(max(abs(v-minimum) for v in end)<=.12*span,CHANNELS[i]+" unstable_load")
        cross=max(abs(r["signal"][i]-baseline)/span for j,batch in enumerate(plateaus[1:-1])
                  if i!=j for r in batch)
        require(cross<=.15,CHANNELS[i]+" cross_talk_or_swap")
        # Hysteresis on normalized light loss, never a conversion to force.
        release=max(.16,1.5*cross,2.*noise/span)
        press=max(.30,release+.10,release+2*noise/span)
        cal.append(dict(dark=dark,rest=baseline,end=minimum,noise=noise,
                    press=press,release=release,max_cross_talk=cross))
    cfg=dict(schema=1,source=log["source"],device=rows[0]["device"],stage="bench",
             setup=log["setup"],channels=list(CHANNELS),cal=cal,fit_log=digest(log))
    validate_profile(cfg,bench=True)
    return cfg


def timing(log,cfg):
    validate_profile(cfg,bench=True)
    require(log["mode"]=="latency" and cfg["source"]==log["source"] and
            cfg["setup"]==log["setup"],"setup_or_source")
    rows,refs=extract(log)
    require(rows[0]["device"]==cfg["device"],"wrong_device")
    i=log["channel"]
    require(type(i) is int and 0<=i<8 and len(refs)>=10 and len(refs)%2==0,"at least five cycles")
    require(refs[0][0]-rows[0]["rx_ns"]>=250_000_000 and rows[-1]["rx_ns"]-refs[-1][0]>=250_000_000
            and all(state==(j%2==0) for j,(_,state) in enumerate(refs))
            and all(t-u>=240_000_000 for (u,_),(t,_) in zip(refs,refs[1:])),
            "reference_bounce_or_cropped_trial")
    detector=Detector(cfg)
    seen=[]
    state=False
    last=None
    for r in rows:
        halves=detector.update(r)
        for j,h in enumerate(halves):
            require(h["reason"] in (None,"confirming","ambiguous"),"fault_in_timing")
            if j!=i:
                require(h["pressed"] is not True,"other_half_triggered")
        hit=halves[i]
        if not hit["valid"]: continue
        if last is None: require(not hit["pressed"],"initially_pressed")
        last=hit["pressed"]
        if last!=state:
            seen.append((r["rx_ns"],last))
            state=last
    require(last is False,"not_released")
    misses=0
    matched=set()
    lags={True:[],False:[]}
    for t,value in refs:
        # Pressure can drop before the electrical foil separates. Preserve
        # this lead with a negative sign and count larger leads as failures.
        early_ns=0 if value else 30_000_000
        candidates=[(j,(s-t)*1.e-6) for j,(s,z) in enumerate(seen) if z==value and
                    j not in matched and t-early_ns<=s<=t+int(MAX_AGE_MS*1e6)]
        if len(candidates)!=1:
            misses+=1
            continue
        index,delay=candidates[0]
        matched.add(index)
        lags[value].append(delay)
    extra=len(seen)-len(matched)
    return dict(channel=i,press_n=len(lags[True]),release_n=len(lags[False]),
            press_ms=stats(lags[True]),release_ms=stats(lags[False]),
            min_signed_release_ms=min(lags[False],default=None),
            max_ms=max(lags[True]+lags[False],default=None),miss=misses,extra=extra,
            scan_ms=stats([r["span"]*.001 for r in rows]),
            transport_ms=stats([(r["rx_ns"]-r["sample_ns"])*1.e-6 for r in rows]),
            recording=digest(log))


def certify(cfg,logs):
    require(cfg["stage"]=="bench","start_from_bench")
    times=sorted([timing(log,cfg) for log in logs],key=lambda r:r["channel"])
    require([t["channel"] for t in times]==list(range(8)),"need_all_eight_channels")
    require(len({t["recording"] for t in times})==8,"repeated_file")
    result=dict(cfg,timing=times,stage="timed")
    require(all(t["miss"]==t["extra"]==0 for t in times),"misses_or_false_positives")
    validate_profile(result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["fit","single","audit","finish"])
    p.add_argument("inputs",type=Path,nargs="+")
    p.add_argument("--bench",type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    items=[read(path) for path in a.inputs]
    if a.action!="finish" and len(items)!=1: p.error("expect one log")
    if a.action=="fit": data=fit(items[0])
    elif a.action=="single": data=single(items[0])
    elif a.bench:
        base=read(a.bench)
        data=timing(items[0],base) if a.action=="audit" else certify(base,items)
    else: p.error("--bench required")
    save(a.out,data)
    print(a.action,data.get("stage",data.get("miss")),a.out)
