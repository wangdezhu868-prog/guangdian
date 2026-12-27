"""Render predeclared strata from the locked report without changing any model or test."""
from strategy_v2.early294_trial import OUT
from strategy_v2.pulse_data import read


def ci(g):
    if g is None:
        return "—"
    lo,hi = g["ci95"]
    return f"{g['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def rate(delta,key):
    if delta.get("additional") is None:
        return "—"
    val = delta["additional"][key][2]-delta["prevented"][key][2]
    return f"{val:+.1%}"


def render(data):
    strata = data["strata"]
    lines = ["# 哪些局面值得提前离门", "",
       "这里列出预先定义的时间和局面，不按收益排序。每次干预都从同一原打法快照开始，"
       "没有把 36 秒的选择带入 60 秒。下表只使用留出棋阵、外部八种对手。",
       "", "## 9.6 秒净分差增量与警报", "",
       "每格为同局平均增量和 95% 棋阵重采样区间。时间和局面属于探索性分组，"
       "没有校正多次比较。警报差计有警报的组数相对延续增加或减少多少。",
       "", "|秒|可见条件|组 / 阵|直攻|诱离换翼|逼回照旧|逼回换翼|局部预测|预测主动率|预测警报差|",
       "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    groups = (("","全部"),("_bank","本车已守门"),("_home","对手在门区"),("_advanced","对手在前场"))
    for tick in (240,400,600):
        for key,label in groups:
            s = strata.get(str(tick)+key)
            if not s:
                continue
            a = s["learned"]
            g = a["gain"]
            rate_active = 1.-a["actions"][0]/g["n"]
            gains = "|".join(ci(s[k]["gain"]) for k in ("raid","draw","recall","recall_cross","learned"))
            lines.append(f"|{int(.15*tick)}|{label}|{g['n']} / {g['boards']}|{gains}|{rate_active:.1%}|"
                         f"{a['alerts']-s['read']['alerts']:+d}|")
    lines += ["", "守门取本车计划阶段 8。对手在门区取本车跟踪 x ≥ 2.08 m、|y| < 0.58 m。"
       "对手在前场取 x < 1.64 m。三种局面均需跟踪新鲜，可能互相重叠。",
       "", "## 对手实际反应", "",
       "仅统计跟踪新鲜、六分支均无重置的组。改向和位置差均相对同局原打法。"
       "离门只看起始确在门区的组，回门只看起始确在外的组。净比例为干预额外触发减去阻止，"
       "按第 6 秒的物理位置判断。轨迹改向也可能来自避碰或推挤。",
       "", "|秒|战术|组数|改向 1.2 / 3 / 6 秒|6 秒位置差|起始在门|净离门|起始在外|净回门|",
       "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for tick in ("240","400","600"):
        r = data["reaction"].get(tick)
        if not r:
            continue
        for i,title in enumerate(("直攻","诱离换翼","逼回照旧","逼回换翼")):
            dep,ret = r["depart"],r["return_gate"]
            turns = " / ".join(f"{p[0]:.1%}" for p in r["labels"][i])
            lines.append(f"|{int(.15*int(tick))}|{title}|{r['n']}|{turns}|{r['gap_m'][i][2]*1000:.0f} mm|"
                  f"{dep['n']}|{rate(dep,i)}|{ret['n']}|{rate(ret,i)}|")
    pair = data["cross_vs_cash"]
    actual = pair["observed"]
    lines += ["","## 相同回防信号之后，换翼的独立贡献","",
       f"全部外部组换翼相对照旧的增量为 {ci(pair['all'])} 分。"
       f"实际达到回撤切换条件的 {actual['n'] if actual else 0} 组为 {ci(actual)} 分。"
       f"换翼相对照旧新增警报 {pair['additional_alerts']} 组，消除 {pair['avoided_alerts']} 组。",
       "", "对照已核对指令分歧前逐拍一致。以上均为短期门分，未对终局胜率作判断。"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    content = render(read(OUT/"summary.json"))
    with (OUT/"windows.md").open("x",encoding="utf8") as out:
        out.write(content)
