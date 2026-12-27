"""Optional retrospective GRU comparison, NumPy inference. No action hook."""
import numpy as np
from strategy_v2.g8_inputs import decision
from strategy_v2.g8_live import BASE,DIRECTIONS

ENDS=(64,76,80,84)


def logistic(x):
    return 1./(1.+np.exp(-np.clip(x,-70.,70.)))


def softmax(x):
    z=np.exp(x-x.max(-1,keepdims=True))
    return z/z.sum(-1,keepdims=True)


def forecast(frames,state,p):
    flat,_,_=decision(frames,state)
    outputs=[]
    for i in range(len(p["mean"])):
        z=np.clip((flat-p["mean"][i])/p["scale"][i],-5.,5.)
        seq=z[:,:120].reshape(len(z),3,40)
        h=np.zeros((len(z),24),np.float32)
        for j in range(3 if str(p["kind"])=="gru" else 1):
            e=seq[:,j if str(p["kind"])=="gru" else 2]
            a=e@p["rnn.weight_ih_l0"][i].T+p["rnn.bias_ih_l0"][i]
            b=h@p["rnn.weight_hh_l0"][i].T+p["rnn.bias_hh_l0"][i]
            r,u=np.split(logistic(a[:,:48]+b[:,:48]),2,1)
            n=np.tanh(a[:,48:]+r*b[:,48:])
            h=n+u*(h-n)
        latent=np.column_stack([h,z[:,120:]])
        outputs.append(latent@p["head.weight"][i].T+p["head.bias"][i])
    raw=np.stack(outputs)
    return [softmax(v.reshape(len(outputs),len(flat),*shape)).mean(0)
          for v,shape in zip(np.split(raw,ENDS,axis=-1),[(2,4,8),(4,3),(4,),(2,2),(2,14)])]


class Recurrent:
    def __init__(self,path=BASE/"gru.npz"):
        with np.load(path,allow_pickle=False) as f:
            self.p=dict(f)

    def predict(self,history,state):
        cmd,response,paired,touch,skill=forecast(np.asarray(history)[None],np.asarray(state)[None],self.p)
        return dict(original_3_60=dict(zip(DIRECTIONS,cmd[0,0,1].tolist())),
              race_3_60=dict(zip(DIRECTIONS,cmd[0,1,1].tolist())),
              influence_3_60=dict(zip(("same","changed","ended_in_either"),response[0,1].tolist())),
              skill_distribution_3_60=skill[0].tolist(),any_touch=float(touch[0,0,1]),own_touch=float(touch[0,1,1]),
              expected_gain=float(paired[0,2]-paired[0,1]))
