"""Fit measured single heads without fabricating the other seven channels."""
from __future__ import annotations
import argparse
import statistics
from pathlib import Path
import math
from hardware_v3.touch_io.calibrate import read,save,single,extract,digest
from hardware_v3.touch_io.reader import Stream,Detector,require,ns,CLOCK_PAD_NS,raw_quality


def fit(logs):
    """Physical prototype only. Both fronts are possible, neither is mandatory as a pair."""
    require(1<=len(logs)<=2,"one or two independently measured front heads")
    by_index={}
    setup=logs[0]["setup"]
    source=logs[0]["source"]
    uid=None
    for log in logs:
        i=log["channel"]
        require(type(i) is int and i in (0,1) and str(i) not in by_index and
                not log.get("stationary",False) and setup and setup==log["setup"] and
                source==log["source"],"wrong fixture, channel or tilt test")
        probe=single(log)
        rows,_=extract(log)
        if uid is None: uid=rows[0]["device"]
        require(uid==rows[0]["device"],"different board")
        a,b,c=log["windows"]
        def window(w):
            return [r for r in rows if w["start_ns"]<=r["sample_ns"] and r["rx_ns"]<=w["end_ns"]]
        idle,load,back=map(window,(a,b,c))
        # Same single-channel thresholds as touch_io.calibrate.fit, no false
        # claim of a cross-talk test on uninstalled channels.
        rest=probe["plateaus"]["idle"]["signal"]["p50"]
        end=probe["plateaus"]["selected"]["signal"]["p50"]
        dark=probe["plateaus"]["idle"]["dark"]["p50"]
        span=rest-end
        require(span>=120 and max(abs(r["dark"][i]-dark) for r in rows)<=100,"span or ambient")
        noise=max(1.,max(abs(r["signal"][i]-rest) for r in idle+back))
        require(noise<=.1*span and max(abs(r["signal"][i]-end) for r in load)<=.12*span,
                "unstable reference")
        release=max(.16,2*noise/span)
        by_index[str(i)]=dict(dark=dark,rest=rest,end=end,noise=noise,release=release,
                      press=max(.30,release+.10,release+2*noise/span),raw_sha256=digest(log))
    return dict(schema=1,stage="front_fixture_only",source=source,device=uid,setup=setup,heads=by_index)


def checked(profile):
    require(profile["schema"]==1 and profile["stage"]=="front_fixture_only" and
            profile["source"] in ("pi","synthetic") and profile["setup"] and
            0<len(profile["heads"])<=2 and set(profile["heads"])<={"0","1"},"fixture profile")
    for c in profile["heads"].values():
        require(all(math.isfinite(c[k]) for k in ("rest","end","noise","dark","release","press"))
                and 3170<=c["dark"]<=3870 and 35<=c["end"]<c["rest"]<3900
                and c["rest"]-c["end"]>=120 and 1<=c["noise"]<=.1*(c["rest"]-c["end"])
                and .10<=c["release"]<c["press"]<=.65,"calibration")
    return {int(k):v for k,v in profile["heads"].items()}


class Fixture:
    """A partial instrument. A missing half is never silently called released."""
    def __init__(self,profile):
        self.profile=profile
        mapping=checked(profile)
        self.channels=sorted(mapping)
        self.filter=Detector(dict(cal=mapping))
        self.stream=Stream()
        self.latch=set()
        self.known={}
        self.last=-1

    def feed(self,event):
        t=ns(event["ns"])
        if event["kind"]=="sync":
            require(self.stream.edge(t,event["level"]),"sync order")
            return None
        if event["kind"]=="foil": return None
        require(event["kind"]=="packet" and t>=self.last,"serial order")
        self.last=t
        r=self.stream.accept(event["line"],t)
        if r is None:
            self.filter.reset()
            self.known.clear()
            return dict(rx_ns=t,sample_ns=None,reason=self.stream.reason,heads={},edges=[])
        require(r["device"]==self.profile["device"],"board mismatch")
        heads={}
        changes=[]
        for i in self.channels:
            h=self.filter.sample(r,i)
            if h["reason"] not in (None,"ambiguous","confirming"): self.latch.add(i)
            if i in self.latch:
                h.update(valid=False,pressed=None,quality=0.,reason=h["reason"] or "electrical_latch")
            if h["valid"]:
                if i not in self.known and h["pressed"]:
                    h.update(valid=False,pressed=None,quality=0.,reason="need_idle")
                else:
                    if i in self.known and self.known[i]!=h["pressed"]:
                        changes.append(dict(channel=i,pressed=h["pressed"],sample_ns=r["sample_ns"],
                             rx_ns=t,seq=r["seq"],quality=h["quality"],travel=h["travel"]))
                    self.known[i]=h["pressed"]
            heads[str(i)]=h
        return dict(sample_ns=r["sample_ns"],rx_ns=t,seq=r["seq"],heads=heads,edges=changes,reason=None)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files",nargs="+",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    a=parser.parse_args()
    cfg=fit([read(path) for path in a.files])
    save(a.out,cfg)
    print(cfg["source"],"front half channels",sorted(cfg["heads"]))
