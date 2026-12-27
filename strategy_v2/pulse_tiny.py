"""Build a minimal NumPy scorer and test it in isolation on real simulated observation tapes."""
import json,sys
from subprocess import run
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from strategy_v2.pulse_data import ROOT,OUT,MODEL,read,digest,save
from strategy_v2.pulse_min import TreeObserver

CHECK="""import sys,json
from pathlib import Path
from time import perf_counter
from hashlib import sha256
import numpy as np
here=Path(__file__).resolve().parent
for line in (here/'SHA256SUMS').read_text('utf8').splitlines():
    h,k=line.split(maxsplit=1)
    assert h==sha256((here/k).read_bytes()).hexdigest()
sys.path.insert(0,str(here))
for name in ('torch','sklearn','onnxruntime','mujoco','scipy','warp'):
    sys.modules[name]=None
from strategy_v2.pulse_min import TreeObserver
net=TreeObserver(here)
with np.load(here/'cases.npz',allow_pickle=False) as z:
    x=z['x'];target=z['code']
for a,b in zip(x,target):
    net.reset()
    for i,row in enumerate(a):
        item=net.push(.6*i+.04,row,8,.1)
        if i<170:assert item is None
    assert item["code"]==b and item["status"]=="evaluated"
    assert net.push(102.04,a[-1],8,.1) is None
for stage,age,t,gold in ((8,.45,102,False),(3,0.,102,False),(8,0.,102.15,False),(8,0.,102,True)):
    assert net.decide(x[:1],stage,age,elapsed_s=t,golden=gold)['code']==0
net.reset()
assert net.push(.6,x[0,0],8,0.)['code']==0 and net.closed
assert net.decide(x[:1,:170],8,0.,elapsed_s=102.)['code']==0
times=[]
for i in range(525):
    j=i%len(x)
    t=perf_counter()
    q=net.decide(x[j:j+1],8,.0,elapsed_s=102.04)
    if i>=25:times.append((perf_counter()-t)*1.e3)
    assert q['code']==target[j]
print(json.dumps(dict(rows=len(x),tests=500,p50_95_99=np.percentile(times,[50,95,99]).tolist(),numpy=np.__version__)))
"""
README="""# Mini 294 第 102 秒候选动作观察器

只依赖 NumPy。解压后在当前目录运行 `python -I check.py`，核对哈希、真实仿真片段、错序、过期和速度。本程序不连接电机。不能把输出直接换算成四轮速度。

```python
import numpy as np
from strategy_v2.pulse_min import TreeObserver
net = TreeObserver(".")
with np.load("cases.npz", allow_pickle=False) as data:
    history = data["x"][0]
for i, frame in enumerate(history):
    item = net.push(i * .6 + .04, frame, stage=8, age_s=.10)
    if item is not None:
        print(item)
```

演示用上游已计算的 58 维 float32 特征。正式回放时，每局 reset() 一次，每 0.6 s 只提交一行，时间是距开赛的秒数，允许落在每个时间槽的前 0.15 s。stage 是真实策略阶段，8 表示当前守门。age_s 是距离最近有效对手测量的秒数。禁止把示例常量作为实际观测。缺帧、乱序、无效观测均停止本局新增干预。金球应设置 golden=True 并沿用原 PPO。

完整项目使用 strategy_v2.watch_rule.row 生成相同特征。列 0–31 是 mind_features.features 的最新一行，32–35 来自 flow_features.encode 的 context[6:10]，36–57 来自 context[12:34]。包中附 reference 目录供核对。上游估分、定位、视觉与底层控制需要另用完整联调包。

输出 0 维持原计划，1 按现有 end_actions.select 选择走侧翼、逼回防或直接清门，2 直接清门。gain 是两种替代动作相对原计划的常规胜分差估计，未包含金球。status 为 evaluated 时才有预测。仅作实验观察。
"""
def build():
    folder=OUT/"main"
    assert digest(folder/"data.npz")==read(folder/"manifest.json")["sha"]
    with np.load(folder/"data.npz",allow_pickle=False) as f,np.load(folder/"selected.npz",allow_pickle=False) as g:
        mask=(f["act"][:,0,1]==1)&(f["role"]<8)&g["valid"].all((1,2))
        code=g["pol_tree"]
        pick=np.concatenate([np.flatnonzero(mask&(code==k))[:12] for k in range(3)])
        assert len(pick)==36
        x=f["early_x"][pick,0]
        expected=code[pick]
    with TemporaryDirectory(dir=OUT) as tmp:
        tmp=Path(tmp)
        cases=tmp/"cases.npz"
        np.savez_compressed(cases,x=x,code=expected)
        files={"check.py":CHECK.encode(),"README.md":README.encode(),"strategy_v2/__init__.py":b"",
               "cases.npz":cases.read_bytes()}
        for name in ("extra.npz","trees.json"):files[name]=(MODEL/name).read_bytes()
        for k in ("watch_alt","pulse_data","pulse_forest","pulse_min"):
            files["strategy_v2/"+k+".py"]=(ROOT/(k+".py")).read_bytes()
        for k in ("watch_rule","mind_features","flow_features","end_actions"):
            files["reference/"+k+".py"]=(ROOT/(k+".py")).read_bytes()
        files["SHA256SUMS"]="".join(sha256(v).hexdigest()+"  "+k+"\n" for k,v in sorted(files.items())).encode()
        archive=tmp/"observer.zip"
        with ZipFile(archive,"w",ZIP_DEFLATED) as z:
            for k,v in sorted(files.items()):z.writestr(k,v)
        with ZipFile(archive) as z:
            assert z.testzip() is None
            z.extractall(tmp/"extract")
        a=run([sys.executable,"-I","check.py"],capture_output=True,cwd=tmp/"extract")
        if a.returncode:raise RuntimeError(a.stderr.decode("utf8","replace"))
        info=json.loads(a.stdout)
        archive.replace(OUT/"tree_observer.zip")
        info.update(sha=digest(OUT/"tree_observer.zip"),bytes=(OUT/"tree_observer.zip").stat().st_size)
        print(info)
        save(OUT/"tiny.json",info)
if __name__=="__main__":build()
