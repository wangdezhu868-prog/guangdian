"""Quick proof on unrelated probe layouts; never use as training or evaluation."""
from strategy_v2.g20_data import *
def main():
    f=file("probe","fixed","20");meta=read(f.with_suffix(".json"))
    check(meta["raw"]==sha(f),"probe raw")
    with np.load(f) as z:d=dict(z)
    goal,source,detail=verify("probe","fixed","20",d)
    check(detail["links"]>0 and detail["commits"]>0 and detail["anchored"]>0,"no targets")
    print(detail,np.unique(goal[:,24],return_counts=True),flush=True)
if __name__=="__main__":main()
