"""Remove the corresponding layout from the cache. References enter only after lane selection."""
from argparse import ArgumentParser
import json
from hashlib import sha256

from hardware_v3.stop.log import check
from . import plate_shuffle as trial, plate_lookup as lookup

OUT=trial.ROOT.parent/"transfer.json"


def evaluate(folder=trial.ROOT):
    bank=lookup.library()
    records=trial.report(folder)["cases"]
    cases={}
    for name,line in records.items():
        raw=(folder/(name+".json")).read_bytes()
        check(sha256(raw).hexdigest()==line["sha256"],"different shuffle")
        d=json.loads(raw)
        layout=name.rsplit("_",1)[0]
        partial=[e for e in bank if e[0]!=layout]
        check(len(partial)==len(bank)-1,"missing family")
        alt=lookup.query(partial,d["packet"]["pieces"])
        check(alt["layout"]!=layout,"excluded layout selected")
        earned=0 if alt["lane"]=="pass" else d["scored"][alt["lane"]]["known"]
        cases[name]=dict(earned=earned,all_templates=line["earned"]["lookup"],
                         template=alt["layout"],matched=alt["matched"],lane=alt["lane"],
                         changed=alt["lane"]!=d["lookup"]["lane"],straight=line["earned"]["straight"])
    totals={k:sum(fn(v) for v in cases.values()) for k,fn in {
          "total":lambda r:r["earned"],"positive":lambda r:r["earned"]>0,"negative":lambda r:r["earned"]<0,
          "changed":lambda r:r["changed"],"better":lambda r:r["earned"]>r["straight"],
          "worse":lambda r:r["earned"]<r["straight"]}.items()}
    return dict(totals=totals,cases=cases)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--save",action="store_true")
    args=cli.parse_args()
    result=evaluate()
    if args.save:
        trial.p.net.loop.cv.write(OUT,result)
    check(result==json.loads(OUT.read_bytes()),"changed transfer")
    print(result["totals"])
