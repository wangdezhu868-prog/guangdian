"""Export only the causal prefix of the fitted recurrent model."""
import torch, numpy as np
import onnxruntime as ort
from strategy_v2.lanes_net import Joint,MODES,MODEL,digest,read,save,options
class Style(torch.nn.Module):
    def __init__(self,ensemble):
        super().__init__()
        self.all=ensemble.members
    def forward(self,x):
        return torch.stack([m.behavior(m.temporal(m.project(x))[0][:,-1]).softmax(-1) for m in self.all]).mean(0)
def run():
    torch.set_num_threads(2)
    m=read(MODEL/"manifest.json")
    assert m["weights"]==digest(MODEL/"lanes.pt") and m["fixture"]==digest(MODEL/"fixtures.npz")
    net=Joint(np.zeros((MODES,2,2),np.float32))
    net.load_state_dict(torch.load(MODEL/"lanes.pt",map_location="cpu",weights_only=True))
    q=Style(net).eval()
    target=MODEL/"style.onnx"
    with np.load(MODEL/"fixtures.npz",allow_pickle=False) as f:
        x=f["x"]
        torch.onnx.export(q,(torch.from_numpy(x[:1,:21]),),str(target),opset_version=17,dynamo=False,
            input_names=["x"],output_names=["profile"],dynamic_axes={"x":{0:"n",1:"steps"},"profile":{0:"n"}})
        sess=ort.InferenceSession(str(target),providers=["CPUExecutionProvider"],sess_options=options())
        errs=[]
        for n in [21,51,101,151,171]:
            y=sess.run(None,{"x":x[:,:n]})[0]
            with torch.no_grad():d=q(torch.from_numpy(x[:,:n])).numpy()
            errs.append(float(abs(y-d).max()))
        errs.append(float(abs(y-f["style"]).max()))
        assert max(errs)<.001,errs
    save(MODEL/"style.json",dict(parent=m["onnx"],onnx=digest(target),error=errs))
    print(errs)
if __name__=="__main__":run()
