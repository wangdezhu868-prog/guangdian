"""Replication on new boards. The sole primary comparison is empty versus lag."""
from argparse import ArgumentParser
from contextlib import contextmanager
import csv
import json
from pathlib import Path
from unittest.mock import patch

from strategy_v2 import mini_fork as c,mini_fork_score as audit

DISCOVERY=c.ROOT/"results/mini_fork"
SEEDS={"fixed":85100000,"noise":85200000}
PRIMARY="empty"
FIRST=c.SEEDS.copy()


def match_archive(rows,events):
    meta=c.read(DISCOVERY/"finished.json")
    for part,suffix in ((rows,""),(events,"_events")):
        path=audit.verify_file(DISCOVERY,meta,"fixed_84100000"+suffix+".csv")
        with path.open(encoding="utf8",newline="") as f:
            if list(csv.DictReader(f))!=[{k:str(v) for k,v in r.items()} for r in part]:
                raise ValueError("CUDA replay changed "+path.name)
    return {"games":len(rows),"events":len(events)}


@contextmanager
def new_boards():
    # The full 8-way design preserves GPU batch size and the shared-prefix checks.
    # No arm selection on these seeds. Restore the process state even on errors.
    with patch.object(c,"SEEDS",SEEDS):
        yield


def design():
    meta=audit.protocol(DISCOVERY)
    return dict(primary=PRIMARY,reference="lag",metric="won",unit="board",
                safety=["risk","press600","alerts","clean"],seeds=SEEDS,
                kernel=c.digest(c.ROOT/"mini_fork_kernel.py"),source=c.digest(Path(__file__)),score_source=c.digest(c.ROOT/"mini_fork_score.py"),
                discovery=c.digest(DISCOVERY/"finished.json"),
                score=c.digest(DISCOVERY/"score.json"),arms=meta["arms"])


def confirm(root):
    if c.read(root.parent/"design.json")!=design():
        raise ValueError("changed selection or scoring")
    with new_boards():
        meta=audit.protocol(root)
        initial=c.read(DISCOVERY/"finished.json")
        initial["sha256"]["strategy_v2/mini_fork_kernel.py"]=c.digest(c.ROOT/"mini_fork_kernel.py")
        if c.read(root.parent/"replay.json")!={"games":960,"events":827}:
            raise ValueError("prior GPU replay missing")
        for name in ("sha256","engine","planes","reference","device","dr_seed","arms"):
            if meta[name]!=initial[name]:
                raise ValueError("changed conditions "+name)
        return audit.scores(root)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument("--score",action="store_true")
    group.add_argument("--save",action="store_true")
    group.add_argument("--resume",action="store_true")
    p.add_argument("--trim-self",action="store_true")
    args=p.parse_args()
    root=args.directory/"matches"
    path=args.directory/"design.json"
    if args.score or args.save:
        data=confirm(root)
        report=root/"score.json"
        if args.save:
            with report.open("x",encoding="utf8",newline="\n") as f:
                json.dump(data,f,allow_nan=False,indent=2)
                f.write("\n")
        elif c.read(report)!=data:
            raise ValueError("replication score changed")
        print(data["boards"],data["starts"],data["invalid"])
        for name in ("paired","risk","press600","clean"):
            print(name,data[name][PRIMARY])
        return
    if not args.directory.exists():
        if args.resume:
            raise ValueError("no experiment to resume")
        desc=design()
        args.directory.mkdir(parents=True)
        with path.open("x",encoding="utf8",newline="\n") as f:
            json.dump(desc,f,indent=2)
            f.write("\n")
    if c.read(path)!=design() or args.resume!=root.exists():
        raise ValueError("different experiment or destination already exists")
    run=c.run
    def replay(runner,planes,domain,group,table):
        actual=run(runner,planes,domain,group,table)
        if group[0][0]==82200000:
            with patch.object(c,"SEEDS",FIRST):
                old=c.layout(84100000,15)
                same=match_archive(*run(runner,planes,"fixed",old,c.schedule(old)))
            print("all previous arms reproduced",same,flush=True)
            proof=path.parent/"replay.json"
            if proof.exists():
                if c.read(proof)!=same:
                    raise ValueError("changed replay")
            else:
                with proof.open("x",encoding="utf8",newline="\n") as f:
                    json.dump(same,f)
        return actual
    with new_boards(),patch.object(c,"run",replay):
        c.main(root,args.resume,args.trim_self)


if __name__=="__main__":
    main()
