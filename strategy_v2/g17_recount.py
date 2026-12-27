"""Self-contained CSV-level G17 recount. Standard library only."""
import csv
import json
from pathlib import Path
from hashlib import sha256

ROOT=Path(__file__).resolve().parent


def checked(ok,name):
    if not ok:
        raise ValueError(name)


def load(name):
    return json.loads((ROOT/name).read_text("utf8"))


def main():
    for f,h in load("SHA256.json").items():
        checked(sha256((ROOT/f).read_bytes()).hexdigest()==h,f)
    report=load("report.json")
    with (ROOT/"pairs.csv").open(encoding="utf-8-sig",newline="") as file:
        rows=list(csv.DictReader(file))
    ids=set()
    sets={}
    for r in rows:
        ids.add(tuple(r[k] for k in ("board","domain","variant","side","opponent")))
        sets.setdefault(r["board"],[]).append(int(r["included"]))
        act=0
        for i,t in enumerate(("20","24")):
            if float(r["adv"+t])>.08 and int(float(r["legal"+t])) and not int(float(r["held"+t])):
                act=2+i
                break
        checked(int(r["route"])==act,"G11 control gate")
    checked(len(ids)==len(rows)==1920 and len(sets)==48,"Bad key count")
    checked(all(len(v)==40 and len(set(v))==1 for v in sets.values()),"Incomplete group")
    rows=[r for r in rows if int(r["included"])]
    for tag,a,b,key in (("primary","ppo","vision","route"),("repeat","ppo_repeat","vision_repeat","route_repeat")):
        for group in ("all","red","white","A","B","main","random","strong","op_ppo","op_br2","op_br3","op_raid","op_buzzer"):
            relevant=lambda r: r["opponent"] in ("raid","buzzer") if group=="strong" else (
                group in ("all",r["side"],r["variant"],r["domain"],"op_"+r["opponent"]))
            subset=[r for r in rows if relevant(r)]
            ref=report[tag][group]
            checked(len(subset)==ref["n"],"Stratum size")
            scores=[sum(r[arm+"_event"]=="win" for r in subset) for arm in (a,b)]
            flags=[sum(int(r[arm+"_flag"]) for r in subset) for arm in (a,b)]
            checked(scores==ref["wins"] and flags==ref["risk"],"Endpoint")
            checked(abs(100.*(scores[1]-scores[0])/len(subset)-ref["estimate"]["pp"])<=.000051,"Effect")
            for label,code in (("early",2),("late",3)):
                checked(sum(int(r[key])==code for r in subset)==ref[label],"Timing")
    for key in ("ppo","vision","pass"):
        use=[r for r in rows if key!="pass" or not int(r["route"])]
        checked(sum(int(r[key+"_bits"]) for r in use)==report["stability"][key]["physical_bits"],"Replay bits")
    print("G16 historical fixture" if report["fixture"] else "G17 verified",len(rows),report["primary"]["all"]["wins"])


if __name__=="__main__":
    main()
