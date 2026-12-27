"""Replication on new boards. The sole primary comparison is push versus lag."""
from argparse import ArgumentParser
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

from strategy_v2 import mini_plan as c,mini_plan_score as audit

DISCOVERY=c.ROOT/"results/mini_routes"
SEEDS={"fixed":81100000,"noise":81200000}
PRIMARY="push"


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
                source=c.digest(Path(__file__)),score_source=c.digest(c.ROOT/"mini_plan_score.py"),
                discovery=c.digest(DISCOVERY/"finished.json"),
                score=c.digest(DISCOVERY/"score.json"),arms=meta["arms"])


def confirm(root):
    if c.read(root.parent/"design.json")!=design():
        raise ValueError("changed selection or scoring")
    with new_boards():
        meta=audit.protocol(root)
        initial=c.read(DISCOVERY/"finished.json")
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
    with new_boards():
        c.main(root,args.resume,args.trim_self)


if __name__=="__main__":
    main()
