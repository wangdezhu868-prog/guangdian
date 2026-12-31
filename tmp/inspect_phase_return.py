from pathlib import Path
import gzip,json
root = Path("rival_vision/results")
def inspect(folder,mode,seed):
    for arm in ('continue','return'):
        f=next((root/folder/"matches").glob(f"{mode}_{seed}_*_{arm}_*gz" if folder=='edge' else f"{seed}_*_{arm}_*_{mode}.json.gz"))
        d=json.loads(gzip.decompress(f.read_bytes()))
        events = d.get('evidence') if folder=='edge' else [dict(v.get("event") or {},ms=v["ms"], ready=v.get("side_ready",5000)) for v in d["packets"]]
        print(f.stem)
        for now,s in enumerate(d.get("moving_samples") or d["samples"]):
            t=now*150
            if not now:continue
            a=next((v for v in reversed(events) if v['ready']<=t),None)
            g=s["motion"]["guard"]
            row=(d.get("rows") or d["trace"]["rows"])[now]
            ex=row["policy_execution"] or {}
            wp=ex.get("route_input",{}).get("remaining_mm")
            box=a.get("proposal") if a else None
            p=tuple(round(i) for i in box['box']) if box else None
            print(t,a and a["ms"],str(p),round(box["score"],2) if box else "-",a and (a.get('edge') or {}).get("phase"),(row["observation"] or {}).get("pieces"),g["action"],g["age_ms"],s["cmd"]["action"],round(s["cmd"]["vx_m_s"],2),wp[:1] if wp else None)
for d in [("phase","nominal_watch",8130000),("edge","watch",8240008),("phase","nominal_host",8130000)]:
    inspect(*d)
