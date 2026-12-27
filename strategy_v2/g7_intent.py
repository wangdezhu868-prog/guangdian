"""Secondary LIAM-style opponent skill forecasting. Outputs are simulator labels, not inferred thoughts."""
from pathlib import Path
import numpy as np
from strategy_v2.g7_live import BASE,TIMES,CHANGED
from strategy_v2.g7_options import decision_input,NAMES

SKILLS=("return_x","wall_slide_return","l_combo_score","exile_clear","king_exile","stage_buzzer_beater",
        "tempo_intercept","shadow_guard","active_recon_raid","scatter_split","gold_blitz","gold_spoil",
        "midfield_cruise","ended")
CLOCK=(5.1,*TIMES)


def logistic(x):
    return 1./(1.+np.exp(-np.clip(x,-70.,70.)))


def softmax(x):
    q=np.exp(x-x.max(-1,keepdims=True))
    return q/q.sum(-1,keepdims=True)


def forecast(frames,p):
    x=np.asarray(frames,np.float32)
    decision_input(x)
    current=[]
    for i in range(len(p["mean"])):
        h=np.zeros((len(x),24),np.float32)
        for j in range(3):
            z=np.clip((x[:,j]-p["mean"][i])/p["scale"][i],-5.,5.)
            a=z@p["rnn.weight_ih_l0"][i].T+p["rnn.bias_ih_l0"][i]
            b=h@p["rnn.weight_hh_l0"][i].T+p["rnn.bias_hh_l0"][i]
            r,u=np.split(logistic(a[:,:48]+b[:,:48]),2,1)
            c=np.tanh(a[:,48:]+r*b[:,48:])
            h=c+u*(h-c)
        out=h@p["linear.weight"][i].T+p["linear.bias"][i]
        current.append(out)
    z=np.stack(current)
    main=softmax(z[:,:,:238].reshape(len(current),len(x),17,14)).mean(0)
    change=softmax(z[:,:,238:].reshape(len(current),len(x),3,4,3)).mean(0)
    return main[:,0],main[:,1:].reshape(len(x),4,4,14),change


class Intent:
    def __init__(self,root=BASE):
        with np.load(Path(root)/"intent.npz",allow_pickle=False) as h:
            self.params=dict(h)

    def predict(self,history):
        now,future,change=forecast(np.asarray(history)[None],self.params)
        out=dict(current_skill=dict(zip(SKILLS,now[0].tolist())),future={})
        for i,name in enumerate(NAMES):
            seq=out["future"][name]={}
            for j,t in enumerate(TIMES):
                v=seq[f"{t:.2f}"]=dict(skill=dict(zip(SKILLS,future[0,i,j].tolist())))
                if i>0:
                    v["comparison"]=dict(zip(CHANGED,change[0,i-1,j].tolist()))
        return out
