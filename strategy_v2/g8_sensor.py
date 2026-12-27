"""Secondary calibration checks against the pre-existing 35 mm camera edge flag."""
from pathlib import Path
import numpy as np
from strategy_v2.g8_data import OUT,STEPS,load,read,save,digest
from strategy_v2.g8_live import predict,read_model,with_time
from strategy_v2.g8_inputs import FIELDS
from strategy_v2.g8_transfer import fresh_labels
from strategy_v2.g8_confirm_report import SEEDS,load as fresh
from strategy_v2.g6_report import paired_gain


def binary(truth,test):
    hit=int((truth&test).sum())
    return dict(tp=hit,fp=int((~truth&test).sum()),tn=int((~truth&~test).sum()),fn=int((truth&~test).sum()),
           recall=round(hit/max(int(truth.sum()),1),5),precision=round(hit/max(int(test.sum()),1),5))


def compare(t,f,y,board,domain):
    near=f[:,2,FIELDS.index("own_edge_count")]>0
    prob=predict(with_time(f,t),read_model(OUT/"touch.npz"))[:,1]
    predicted=prob>=.5
    gain=(predicted==y).astype(int)-(near==y).astype(int)
    return dict(n=len(y),model=binary(y,predicted),edge=binary(y,near),
       model_when_no_edge=binary(y[~near],predicted[~near]),model_accuracy_gain=paired_gain(gain,board,domain))


def main():
    d=load("test")
    out={}
    for j,t in enumerate(STEPS):
        k=d["active"][:,0,j]&d["keep"]
        out[f"{.15*t:.2f}"]=compare(t,d["frames"][k,j:j+3],d["labels"][k,0,j,1],d["board"][k],d["domain"][k])
    d=fresh()
    rows=[fresh_labels(tag) for tag in SEEDS]
    frames=np.concatenate([q["x"] for q in rows])
    own=np.concatenate([q["own"] for q in rows])
    k=d["keep"]
    out["confirm_3.00"]=compare(20,frames[k],own[k],d["board"][k],d["domain"][k])
    out.update(code=digest(Path(__file__)),transfer=digest(OUT/"transfer.json"))
    save(OUT/"sensor.json",out)
    print(out["3.00"])
    print(out["confirm_3.00"])
    return out


if __name__=="__main__":
    main()
