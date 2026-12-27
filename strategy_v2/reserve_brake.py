"""No training. CPU audit of strategy_v2/results/reserve/fit only.

python -B -m strategy_v2.reserve_brake
python -B -m strategy_v2.reserve_brake --write    # write 制动差异.md only
"""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
FIT=HERE/"results"/"reserve"/"fit"
DT=.005
G=9810.
R=33.5
BOARD=np.array([3000.,2000.])
FACE=147.


def norm(a):
    return np.linalg.norm(a,axis=-1)


def free(speed,mu,k=None):
    """Stop distance under the actual semi-implicit 5 ms floor update, mm."""
    a=mu*G
    n=np.floor(speed/(DT*a))
    if k is not None:n=np.minimum(k,n)
    return DT*n*speed-.5*a*DT**2*n*(n+1.)


def direction(v):
    return v/np.maximum(norm(v)[...,None],1.e-15)


def wall(x):
    return np.minimum(x,BOARD-x).min(-1)-R


def box(x,cars):
    return norm(np.maximum(abs(x[:,None]-cars)-FACE,0.)).min(-1)-R


def grade(x,color):
    # Scoring is in float32 metres. 0.0335f -> 33.50000083 mm is still on the line.
    q=(x*.001).astype(np.float32)
    a,b=q[...,0],q[...,1]
    return (b>.7335)&(b<1.2665)&np.where(color==1,(a>.0335)&(a<.3665),(a>2.6335)&(a<2.9665))


def read_training():
    manifest=json.loads((FIT/"manifest.json").read_text(encoding="utf8"))
    assert (manifest["seed"],manifest["layouts"],manifest["dr"])==(23000000,96,True)
    path=FIT/"data.npz"
    digest=sha256()
    with path.open('rb') as stream:
        for data in iter(lambda:stream.read(1<<20),b''):digest.update(data)
    assert digest.hexdigest()==manifest["sha"]
    with np.load(path,allow_pickle=False) as z:
        d={k:z[k] for k in ("points","score","health","stage","dr","stop","final","velocity",
                             "side","role","board","settled","speed","color","value","index","act","mid_act")}
        d["cars"]=z["mm"][:,:,-2:,:4].reshape(-1,10,2,2,2).astype(float)
        d["lastcmd"]=z["motion"][:,:,-1,9:11].astype(float)*1000.
    assert np.array_equal(np.unique(d["board"]),23000000+np.arange(96))
    assert d["points"].shape==(2304,10) and (d["index"]==np.arange(10)).all()
    assert not d["act"][:,[0,9]].any() and not d["mid_act"][:,0].any()
    ok=d["points"]>=0
    assert not d["health"][ok].any() and (d["speed"][ok]<.5).all()
    assert (d["settled"][ok]>24000).all() and (d["settled"][ok]<=24600).all()
    for k in ("stop","final","velocity"):
        assert np.isfinite(d[k][ok]).all()
        d[k]=d[k].astype(float)*1000.
    assert ((d["dr"][:,0]>=.23999)&(d["dr"][:,0]<=.40001)).all()
    return d,ok,digest.hexdigest()


def screen(x,v,mu,cars,out):
    """Use free predicted paths only. Actual final poses never define 'clear'.

    A contact between 5 ms samples can be missed near a tangent. Also bound the
    minimum possible gap along each path using half an interval of relative speed.
    """
    u=norm(v)
    moving=np.nonzero(u>5.)
    row,disk=moving
    speed=u[moving]
    unit=direction(v)
    steps=int(np.ceil((u/(G*mu[:,None]*DT)).max()))
    xf=x+free(u,mu[:,None])[...,None]*unit
    wg=np.minimum(wall(x[moving]),wall(xf[moving]))
    cg=np.full(len(row),np.inf);pg=cg.copy()
    for start in range(0,len(row),768):
        sl=slice(start,start+768)
        r,i=row[sl],disk[sl]
        ids=np.arange(len(r))
        others=u[r].copy()
        others[ids,i]=0.
        for k in range(steps+1):
            t=x[r]+free(u[r],mu[r,None],k)[...,None]*unit[r]
            point=t[ids,i]
            delta=norm(t-point[:,None])-2*R
            delta[ids,i]=np.inf
            pg[sl]=np.minimum(pg[sl],delta.min(1))
            cg[sl]=np.minimum(cg[sl],box(point,cars[r]))
        # The archive rounds both car coordinates to the nearest mm.
        cg[sl]-=np.sqrt(.5)+speed[sl]*DT*.5
        pg[sl]-=(speed[sl]+others.max(1))*DT*.5
    w,p,c=wg<=0,pg<=0,cg<=0
    clean=~(w|p|c)
    masks={"全部":clean|~clean,"无直接干涉候选":clean,"仅挡板":c&~w&~p,
           "仅场边":w&~p&~c,"仅邻棋":p&~w&~c,"多类并存":(c&p)|(w&c)|(w&p)}
    actual=out[moving]-x[moving]
    dist=norm(actual)
    residual=norm(out[moving]-xf[moving])
    cont=speed**2/(2*G*mu[row])
    cont_err=norm(actual-cont[:,None]*unit[moving])
    return dict(moving=moving,speed=speed,xf=xf,dist=dist,err=residual,cont_err=cont_err,
                pred=norm(xf[moving]-x[moving]),cont=cont,masks=masks,
                w=w,p=p,c=c,mins=np.minimum.reduce([wg,pg,cg]))


def validate():
    u=np.linspace(0.,1300.,401)
    mu=np.linspace(.24,.4,len(u))
    v=u.copy();x=np.zeros_like(u)
    for j in range(1,160):
        v=np.maximum(v-mu*G*DT,0.)
        x+=v*DT
        np.testing.assert_allclose(x,free(u,mu,j),rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(x,free(u,mu),atol=1e-9)
    assert np.all(free(u,mu)<=u*u/(2*mu*G)+1e-12)
    assert np.array_equal(grade(np.array([[33.5,1000],[34.,1000],[366.5,1000],[2660.,1000]]),
                                np.array([1,1,1,2])),[False,True,False,True])
    board=np.zeros((1,4,2));board[0]=[[1000,500],[1050,500],[2900,700],[400,800]]
    v=np.zeros_like(board);v[:]=[700.,0.]
    board[0,1,0]=1080.;v[0,1]=0
    out=screen(board,v,np.array([.30]),np.array([[[750,400],[650,800]]]),board)
    assert out["p"].tolist()==[True,False,False]
    assert out["w"].tolist()==[False,True,False]
    assert out["c"].tolist()==[False,False,True]

def margin(q,color):
    a,b=np.where(color==1,q[...,0],3000.-q[...,0]),q[...,1]
    return np.minimum.reduce([a-33.5,366.5-a,b-733.5,1266.5-b])


def scores(inside,c,val,s):
    return np.stack([((c==(1+t[:,None]))*val*inside).sum(1) for t in (s,1-s)],1)


def quant(x,digits=2,percentiles=(50,90,99,100)):
    if not len(x):return "—"
    return " / ".join(f"{v:.{digits}f}" for v in np.percentile(x,percentiles))


def changed(a,b):
    return int((a!=b).any(1).sum()),int((np.sign(a[:,0]-a[:,1])!=np.sign(b[:,0]-b[:,1])).sum())


def group(lines,d,ok,count):
    line=lines.append
    r,a=np.where(ok[:,:count])
    x=d["stop"][r,a];v=d["velocity"][r,a];out=d["final"][r,a]
    s=d["side"][r];mu=d["dr"][r,0].astype(float);c=d['color'][r];val=d['value'][r]
    cars=d["cars"][r,a,-1]
    i=np.arange(len(r))
    caravg=norm(cars[i,s]-d["cars"][r,a,-2][i,s])/.6
    z=screen(x,v,mu,cars,out)
    m=z["moving"]
    current=grade(x,c);final=grade(out,c);guess=grade(z["xf"],c)
    at=scores(current,c,val,s);fs=scores(final,c,val,s);blind=scores(guess,c,val,s)
    assert np.array_equal(fs,d["score"][r,a])
    flips=current!=final
    slow=norm(v)<=5.
    travel=norm(out-x)
    check=margin(out,c)
    dist0=margin(x,c)
    clear=z["masks"]["无直接干涉候选"]
    fail=guess!=final
    valid=changed(at,fs);wrong=changed(blind,fs)
    rec=(d["settled"][r,a]-24000)*DT
    title="主样本，105 和 111 秒均继续原策略" if count==1 else "扩展样本，全部九种排程，含主样本"
    line(f"## {title}")
    line("")
    line(f"有效 {len(r):,} / {len(ok)*count:,}，按档案的双方顺序独立复算静止得分，全部一致。"
         f"停表后 {int((~current&final).sum())} 枚入门、{int((current&~final).sum())} 枚出门，"
         f"共 {valid[0]} 条比分变化，{valid[1]} 条常规胜平负变化。把所有棋都按无碰撞离散制动外推，"
         f"对静止判线会错 {int(fail.sum())} 枚，涉及 {wrong[0]} 条比分和 {wrong[1]} 条胜平负。")
    line("")
    line("|观测量|中位 / P90 / P99 / 最大值|")
    line("|---|---|")
    items=[("我方末次请求速度，限幅和延迟前，mm/s",norm(d["lastcmd"][r,a])),
        ("我方最后 0.6 s 中心弦长除以时间，mm/s",caravg),
        ("每条分支最快棋速，mm/s",norm(v).max(1)),
        ("棋速大于 5 mm/s 的末速度，mm/s",z["speed"]),
        ("该组实际净位移，mm",z["dist"]),
        ("该组连续公式的终点误差，mm",z["cont_err"]),
        ("该组离散公式的终点误差，mm",z["err"]),
        ("首次检出全部棋平移速度低于 0.5 mm/s，ms",rec*1000.)]
    for label,values in items:line(f"|{label}|{quant(values)}|")
    line("")
    line("|直线自由路径筛查，v > 5 mm/s|枚次|末速中位 mm/s|实际位移中位 mm|离散终点误差中位 / P90 / P99 / 最大 mm|错判枚次|")
    line("|---|---:|---:|---:|---|---:|")
    for name,use in z["masks"].items():
        line(f"|{name}|{use.sum()}|{quant(z['speed'][use],1,[50])}|{quant(z['dist'][use],2,[50])}|"
             f"{quant(z['err'][use],3)}|{int(fail[m][use].sum())}|")
    line("")
    assert np.sum([k.sum() for k in list(z["masks"].values())[1:]])==len(z['speed'])
    line(f"棋速不超过 5 mm/s 仍移动超过 1 mm 的有 {int((slow&(travel>1.)).sum())} 枚次，"
         f"超过 10 mm 的有 {int((slow&(travel>10.)).sum())}。低速组 {int((slow&flips).sum())} 次入门状态变化，"
         f"其中 {int((slow&flips&(travel<=1.)).sum())} 次净位移不超过 1 mm。"
         f"非低速组的 {int((~slow&flips).sum())} 次变化里，"
         f"自由轨迹筛查可能涉及场边 {int((z['w']&flips[m]).sum())} 次、邻棋 {int((z['p']&flips[m]).sum())} 次、"
         f"挡板 {int((z['c']&flips[m]).sum())} 次，各类可重合。")
    line("")
    cuts=[]
    for epsilon in (1,3,5):
        firm=flips&(np.minimum(abs(check),abs(dist0))>epsilon)
        cuts.append(str(int(firm.sum())))
    line(f"若要求起终点两侧各离线超过 1 / 3 / 5 mm，仍保留的入门状态变化依次为 {' / '.join(cuts)}。"
         f"无直接干涉候选里误差超过 1 mm 的有 {int((clear&(z['err']>1.)).sum())} 枚次，间接撞击与挤压仍可能存在。")
    line("")
    if count>1:
        line("### 按动棋末速分档")
        line("")
        line("|mm/s，上界不含|枚次|实际净位移中位 / P90 / P99 / 最大 mm|离散外推误差 P90 mm|状态变化|")
        line("|---|---:|---|---:|---:|")
        bins=(5,100,200,300,400,500,600,700,np.inf)
        for lo,hi in zip(bins[:-1],bins[1:]):
            use=(z["speed"]>=lo)&(z["speed"]<hi)
            tail=str(hi) if np.isfinite(hi) else "∞"
            line(f"|{lo}…{tail}|{use.sum()}|{quant(z['dist'][use])}|{quant(z['err'][use],2,[90])}|{int(flips[m][use].sum())}|")
        line("")
        line("### 低速且状态变化的复核索引")
        line("")
        line("棋号为档案中从零开始的索引，目标颜色由该局 color 决定。初始邻棋距为圆面间隙，正值分离，负值为几何重叠。")
        line("")
        line("|行 / 排程 / 棋号|棋速 mm/s|净位移 mm|入门余量始→末 mm|初始最近邻棋隙 mm|最近棋末速 mm/s|自由路径最接近的棋号 / 其初速 mm/s|")
        line("|---|---:|---:|---:|---:|---:|---:|")
        example=None
        for j,u in zip(*np.nonzero(slow&flips)):
            gap=norm(x[j]-x[j,u])-2*R
            gap[u]=np.inf
            near=gap.argmin()
            speed=norm(v[j])
            ks=np.arange(int(np.ceil(speed.max()/(DT*G*mu[j])))+1)[:,None]
            t=x[j]+free(speed[None],mu[j],ks)[...,None]*direction(v[j])
            projected=norm(t-t[:,u:u+1]).min(0)-2*R
            projected[u]=np.inf
            other=projected.argmin()
            line(f"|{r[j]} / {a[j]} / {u}|{norm(v[j,u]):.3f}|{travel[j,u]:.3f}|{dist0[j,u]:+.3f} → {check[j,u]:+.3f}|{gap[near]:.3f}|{norm(v[j,near]):.1f}|{other} / {speed[other]:.1f}|")
            if (not current[j,u] or projected[other]>0 or speed[other]<=5 or gap[other]<=0 or
                    (example is not None and travel[j,u]<=example[0])):continue
            heading=direction(v[j,other])
            lateral=np.array([-heading[1],heading[0]])
            along,cross=np.stack([heading,lateral])@(x[j,u]-x[j,other])
            if abs(cross)>=2*R or along<=0:continue
            run=along-np.sqrt((2*R)**2-cross**2)
            example=(travel[j,u],j,u,other,along,cross,run)
        line("")
        if example is not None:
            drift,j,u,other,along,cross,run=example
            x7=950.5+along;y7=428.+cross
            line("### 可复现的偏碰位置")
            line("")
            line(f"选取低速出门且与一枚运动棋的自由路径交叠、初始间隙为正的样本里净位移最大者。"
                 f"行 {r[j]}，排程 {a[j]}，目标棋 {u} 初始余量 {dist0[j,u]:.1f} mm，停后移动 {drift:.1f} mm，"
                 f"最终余量 {check[j,u]:.1f} mm。初始最近邻不是唯一需要盯的棋。"
                 f"沿棋 {other} 的速度方向建立 +X，目标相对来棋的纵横向间距为 ({along:.1f}, {cross:.1f}) mm。"
                 f"原样本来棋速度 {norm(v[j,other]):.1f} mm/s 仅用于溯源，手推无需模仿该速度。")
            line("")
            line(f"在无墙台架上，若 ID4 停板时位于 (950.5,428)，则另开试验将 ID7 放在 ({x7:.1f},{y7:.1f})，"
                 f"来棋沿 +X 再走 {run:.1f} mm 即与静止棋相切。实际按停板位置重算，保留两棋量测误差。"
                 f"可用虚拟 F={x7-400+R+dist0[j,u]:.1f}、T=128 给 ID7 设置同等初始出界余量。"
                 "在本次 pair 的配置副本中将 F 加入 front_lines_mm，T 加入 top_lines_mm，"
                 "读取 goals[\"7\"] 中对应线位的 at_pin 和 final，另可用 trajectory.id7 的前两列复核。"
                 "这是两棋相对位置的类比，省略了原场其它棋、角速度和墙体，不能证明唯一碰撞因果。")
            line("")


def repeat(lines,d,ok):
    line=lines.append
    use=ok[:,0]&ok[:,9]
    assert np.array_equal(d['stage'][use,0],d['stage'][use,9])
    score0=d['score'][use,0];score9=d['score'][use,9]
    n,b=changed(score0,score9)
    line("## 同动作重放的差异")
    line("")
    line(f"排程 0 和 9 从 111 秒的同一父状态继续。{int(use.sum()):,} 组成对有效，"
         f"其中 {n} 组最终比分不同，{b} 组常规胜平负不同。"
         f"9 相对 0 的新增常规胜局 {int(((d['points'][use,9]==1)&(d['points'][use,0]<1)).sum())}，"
         f"失去胜局 {int(((d['points'][use,9]<1)&(d['points'][use,0]==1)).sum())}。")
    line("")
    line("|每组取 32 棋中最大的差异|中位 / P90 / P99 / 最大|超过 1 的组数|超过 10 的组数|")
    line("|---|---|---:|---:|")
    for key,title in [("stop","停表棋心 mm"),("final","静止棋心 mm"),("velocity","停表速度向量 mm/s")]:
        e=norm(d[key][use,0]-d[key][use,9]).max(1)
        line(f"|{title}|{quant(e,5)}|{int((e>1.).sum())}|{int((e>10.).sum())}|")
    line("")
    line("这些偏差累计自共同父状态后的约 9 秒及静止过程。不能把重放差异归因于某一类接触，也不能当成量具误差。"
         "出现少量计分反转时需要重复整条分支，尤其是末态几乎压线的样本。")
    line("")


def rig(lines):
    line=lines.append
    line("## 首批台架试验")
    line("")
    line("使用 [coast 台架](../../../hardware_v3/coast/README.md)、[工况矩阵](../../../hardware_v3/coast/matrix.csv) 与 "
         "[顶摄采集](../../../hardware_v3/coast_io/README.md)。表中的速度指棋子刚开始自由滑动时的速度，"
         "仅作事后分箱，不能作为手推或车辆速度指令。先在真实比赛垫上无墙测量，再决定是否值得加障碍。")
    line("")
    line("|参考速度 mm/s|连续式 μ=0.32 位移 mm|离散式 μ=0.40 / 0.32 / 0.24 位移 mm|μ=0.32 时停前帧间隔数，60 Hz|μ=0.32 速度偏 ±20 时位移范围 mm|")
    line("|---:|---:|---|---:|---|")
    for v in [200.,300.,400.,450.,500.,550.,600.]:
        a=G*.32
        vals=" / ".join(f"{free(v,mu):.1f}" for mu in (.40,.32,.24))
        line(f"|{v:.0f}|{v*v/(2*a):.1f}|{vals}|{60*v/a:.1f}|{free(v-20.,.32):.1f}…{free(v+20.,.32):.1f}|")
    line("")
    line("这些距离只反映给定摩擦与测速扰动的敏感性。±20 mm/s 为算例，不代表相机精度或置信区间。"
         "实际棋重、垫面、朝向、棋子偏心、滚动与墙体挠度另录。仿真固定棋子平面运动，不能估计侧立滚出。")
    line("")
    line("1. **先无墙。** 按标尺将 ID4 放在 (830.5,428)，N04 接触软垫时名义棋心 (950.5,428)。"
         "用实测 pin 与首次确认离板位置替代该名义坐标。优先收集 300、400、500 mm/s 附近的自然滑行，每档争取至少 5 次可重复记录，另留不同棋或不同批次复核。"
         "200 mm/s 常不足六个运动采样，适合判线与停距复查。优先看 400 和 500 档的自由减速，与模拟同初速重放比终点向量和停稳时间。")
    line("2. **再测双棋。** 末速较低仍可能被撞入或推出。先按原表放 ID7 在 (1110,428)，"
         "相切需 92.5 mm，适合验证未碰。若实测自由滑行足够，移到 (1050,428) 或 (1050,408 / 448)，分别需 32.5 或约 35.6 mm。"
         "要同时跟踪第二枚，禁止只看第一枚的衰减。名义 500 mm/s 在 μ=0.32 下能到达近档，在 μ=0.40 下可能未碰。")
    line("3. **再加墙。** W1020 墙距名义 36 mm，优先观察自由轨迹能过 36 mm 的既有速度档。"
         "W1050 距 66 mm，优先作为未撞参考。不要为了碰撞加速。面板固定与防翻检查沿用原工装，"
         "ID4 和 ID6 至少四个可见分离且无碰撞的样本用于校验初状态。60 Hz 下首末相隔 50 ms，"
         "过短则仅记录碰撞、落点和判线，不反推恢复系数。")
    line("4. **虚拟判线。** 同一条无墙轨迹取 T=128，F=920、940、960，名义棋心沿 +X 分别再走超过 3、23、43 mm 才过前线。"
         "沿 +Y 可取 T=392 / 395 / 398，在 y=428 处余量约 +2.5 / −0.5 / −3.5 mm。"
         "墙档使用与墙对齐的真实后界时取 F=Xw−400，禁止混用不相容的墙位。测量误差带内标不确定并静态复尺。")
    line("")


def report():
    validate()
    d,ok,sha=read_training()
    lines=["# 末速、滑行与计分的制动差异","",
           "**先测无墙自由滑行和静止第二枚棋受撞。** 单独看停表速度会漏掉低速棋的计分变化，"
           "接近门线时还要测起终点余量。本文仅作无电机台架打样依据，未得到真实车辆制动参数。","",
           f"只读训练域 fit/data.npz，SHA-256 为 `{sha}`。96 个棋局种子，12 个对手角色，每个棋局双方换色。"
           "训练域包含随机摩擦、速度和观测扰动。全程仅使用 NumPy，所有汇总都是描述性统计，排程和同一棋局上的角色不可当作独立样本。",""]
    group(lines,d,ok,1)
    repeat(lines,d,ok)
    group(lines,d,ok,9)
    rig(lines)
    lines.extend(["## 算法与适用边界","",
     "- 120 秒最后一个物理步后的棋心和速度取自 [reserve_arena.py](../../reserve_arena.py)。按 [arena_v2.py](../../arena_v2.py) 和 [device_arena.py](../../../win_lab/device_arena.py) 的静止判定，先把两车中心固定，再每 25 ms 检查一次棋速，最长 3 秒。没有转速、翻滚、车辆惯性停车或指令到达延迟的停后轨迹。车体只有 0.6 秒间隔的毫米坐标和末次请求，车体弦长均速的坐标取整误差至多约 2.36 mm/s，不能还原车辆瞬时末速度。",
     "- 将棋速 v 换为 mm/s，a=9810μ，μ 读取每局 dr[0]。连续自由距离 v²/(2a)。按 [场地 Euler 步进](../../../win_lab/warp_match.py) 和驱动核，先减速再积分，h=0.005 s，n=⌊v/(ah)⌋，离散距离 hnv−ah²n(n+1)/2。沿原速度向量平移。自检对照 401 组逐步递推。实际净位移和终点误差取欧氏距离，不等于碰撞路径长度。",
     "- 终点和入门状态在 float32 米制严格判线。以西侧贴墙为例，0.0335 的 float32 值放大到双精度毫米后约 33.50000083，脱离原始精度会误判。判线余量作为毫米近似只用于敏感性分析。胜平负仅指常规时段，未叠加任何金球结果。",
     "- 直线路径筛查只用停表姿态与速度。场边按起终点与四壁的最小距离。邻棋均独立自由减速，每隔 5 ms 核对中心距；车辆按停表时两个 294 mm 方盒到圆心的距离。筛查时对两次采样间的位移补偿半步最大相对速度，对车位另留 0.7072 mm 量化界。触及、贴着离开和过近都可能被纳入，因此分组仅表示可能的直接干涉。未存停后接触力和完整路径，不能由分组判断单次撞击因果。",
     "- 复算命令为 `python -B -m strategy_v2.reserve_brake`，仅打印报告。加 `--write` 可更新本文。无仿真设备要求，不读取训练域以外的对局。",""])
    return "\n".join(lines)


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):raise SystemExit("use --write or no options")
    result=report()
    if sys.argv[1:]:
        path=FIT.parent/"制动差异.md"
        path.write_text(result,encoding="utf8")
        if hasattr(sys.stdout,"reconfigure"):sys.stdout.reconfigure(encoding="utf8")
        print(path)
    else:
        if hasattr(sys.stdout,"reconfigure"):sys.stdout.reconfigure(encoding="utf8")
        print(result)
