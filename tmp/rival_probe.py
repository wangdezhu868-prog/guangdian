from rival_vision import crossing as c,infer
import pathlib,json,numpy as np
from rival_vision.cross_nofix import prefix,rollout
ref=json.loads(pathlib.Path("rival_vision/results/cross_drive/matches/free_return_native.json").read_bytes())
det=infer.GroundDetector(threads=1)
world=c.Rig(475,"return")
for cut in (300,450,600):
 curve=rollout(prefix(ref,cut))["xy"]
 print("cut",cut)
 for ts in [*range(50,501,50),*range(1250,1950,150)]:
    u,v=curve[ts//5];x,y=c.path("return",475,ts/1000)
    im,tag=c.scene(726161,target=True,pose=(x-u-116,y-v,0.))
    def stat(img):
        field=det.net.run(None,{"rgb":np.ascontiguousarray(img[:,:,::-1].transpose(2,0,1)[None])})[0]
        score=round(float(1/(1+np.exp(-field[0,0].max()))),2)
        return (score,'ok' if infer.decode(field,'front',ts/1000,320,192,det.threshold) else '-')
    print(ts,round(u),tag[0],stat(im),stat(im[:,::-1]))
