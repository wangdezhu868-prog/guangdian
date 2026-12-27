"""Read-only M294 mass worksheet. No connected scale, files or controller are written."""
from pathlib import Path
from decimal import Decimal as D,InvalidOperation
import sys,argparse,json,csv
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent.parent
LIMIT=D("2500")
FIELDS=["covers","mass_g","error_g","source","all_onboard","notes"]
LABEL={
 "frame":"D54 车顶 G10、立柱、相机支架和夹片，不含八块推板和七个外设打印件",
 "holders":"四只超声架、急停架、封闭盒底和盖共七件",
 "chassis":"Mini 上车保留底盘、麦轮、电机和驱动板，不含电池，拆掉未装车材料",
 "battery":"满配电池、保护板、固定带和电池插头",
 "power":"车上电源分配、降压、保护、急停和断能器件",
 "host":"Pi 5 主板、卡、散热件，降压板归 power",
 "cameras":"实际带上车的全部相机、排线及额外采集器，断电但未拆除也计入",
 "sonar":"四只超声模块、超声 Pico A09 和分路板 A11，支架归 holders",
 "optics":"封闭光电组件及内部支承件，打印盒归 holders",
 "common_fix":"原车通用螺丝、相机紧固、共同线束、接头、护套、胶和其它实装附件",
 "fixed_skin":"原轻量版八块固定推板，不含共用立柱",
 "fixed_mount":"固定版的 Pico 安装小件及此版本独有附件",
 "floats":"触板 T01 T02 T03a T03b 各四，合计十六件，不含弹片与粘胶",
 "film":"32 片 PET 弹片，不含胶",
 "laminate":"八头 PCB、采集载板和上下 G10 两板基材，焊好后应与 touch_elec 合称",
 "touch_elec":"八路光电门元件、独立触板 Pico、ADC、载板元器件与焊料等增量",
 "touch_fix":"触板新增线束、16颗M2、胶、防脱线、层间固定等，不含底部四根5mm柱或其专用螺钉",
 "post5":"无雷达版的四根 5 mm 底部隔柱及其紧固件",
 "tower":"标准 T07 四根和 T09 四片，不含雷达 G10 托板",
 "lower":"低版 T07 四根和 T09 四片，不含雷达 G10 托板",
 "lidar_deck":"T08 2 mm G10 托板，实际开孔后称",
 "lidar":"实际雷达、线、专用电源和减振件",
 "lidar_fix":"雷达紧固件、替换四根5mm柱后的夹具螺丝和额外抗振装置"
}
COMMON=set("frame holders chassis battery power host cameras sonar optics common_fix".split())
TOUCH=COMMON|set("floats film laminate touch_elec touch_fix".split())
WITH_RADAR=TOUCH|{"lidar_deck","lidar","lidar_fix"}
PROFILES={"fixed":COMMON|{"fixed_skin","fixed_mount"},"touch":TOUCH|{"post5"},
          "std":WITH_RADAR|{"tower"},"low":WITH_RADAR|{"lower"}}
def check(ok,msg):
    if not ok:raise ValueError(msg)
def load(path):
    return json.loads((ROOT/path).read_text(encoding="utf8"),parse_float=D,parse_int=D)
def estimates():
    base=load("mechanical/light/inspection.json")
    near=load("near/inspection.json")["assembly"]["D54"]
    holders=load("electronics/parts/checks.json")["total_solid_mass_g_at_1p27"]
    m=load("tactile/inspection.json")["mass_g"]
    a,b=(load("tactile/alternate/"+prefix+"fit.json") for prefix in ("","low/"))
    frame=base["FDM_if_solid_g"]+base["deck_solid_g"]+near["delta_print_g"]-m["removed"]
    check(frame+holders+m["removed"]==near["structure_plus_holders_g"],"D54 质量口径变更")
    check(a["g10_g"]==b["g10_g"] and len(a["removed"])==len(b["removed"])==4,"雷达安装件变更")
    check(abs(load("touch_io/cad/geometry.json")["bare_laminate_g_if_1p85"]-m["electric_bare_laminates"])<D(".001"),"基材变更")
    check(m["full_density_PETG"]+m["PET"]+m["electric_bare_laminates"]-m["removed"]==m["delta_including_bare_boards"],"触板口径变更")
    return dict(frame=frame,holders=holders,fixed_skin=m["removed"],floats=m["full_density_PETG"],
                film=m["PET"],laminate=m["electric_bare_laminates"],tower=a["brackets_g"],
                lower=b["brackets_g"],lidar_deck=a["g10_g"])

def blank(stream):
    w=csv.writer(stream,lineterminator="\n");w.writerow(FIELDS)
    for name,text in LABEL.items():w.writerow([name,"","","","",text])
    for name in PROFILES:w.writerow(["@"+name,"","","","","装好后的独立整车称量，不与分项相加"])
def num(v):
    try:a=D(v)
    except InvalidOperation:raise ValueError("克数不是数字")
    check(a.is_finite() and 0<a<D(100000) and a.as_tuple().exponent>=-6,"质量或秤误差必须为正克数")
    return a
def parse(rows):
    groups=[]
    seen=set();whole={};sources=set()
    for row in rows:
        check(set(row)==set(FIELDS) and None not in row.values(),"CSV 列错误")
        name,x,e,src,all_onboard,_=[row[k].strip() for k in FIELDS]
        if not any((x,e,src,all_onboard)):continue
        check(src in {"measured","synthetic"},"填写 measured 或 synthetic")
        sources.add(src)
        mass=num(x);err=num(e) if e else None
        if name.startswith("@"):
            key=name[1:]
            check(key in PROFILES and key not in whole,"配置不存在或整车重复称量")
            check(all_onboard in {"yes","no"},"整车必须确认 yes 或 no")
            whole[key]=(mass,err,all_onboard=="yes")
        else:
            parts=name.split("+")
            ids=set(parts)
            check(len(parts)==len(ids) and ids<=set(LABEL) and not all_onboard,"分项名称或确认列错误")
            check(any(ids<=scope for scope in PROFILES.values()),"不允许把互斥配置的部件合称")
            check(not ids&seen,"重复称量 "+str(sorted(ids&seen)))
            seen.update(ids);groups.append((ids,mass,err))
    check(len(sources)<=1,"禁止实测与合成混用")
    return groups,whole,next(iter(sources),"empty")
def process(rows):
    cad=estimates()
    groups,whole,src=parse(rows)
    report={"source":src,"strict_limit_g":2500,"cad_g":cad,"profiles":{}}
    for name,scope in PROFILES.items():
        unweighed=set(scope);skip=[]
        total=D(0);unc=D(0)
        for ids,mass,e in groups:
            if ids<=scope:
                unweighed-=ids;total+=mass
                unc=unc+e if unc is not None and e is not None else None
            elif ids&scope:skip.append("+".join(sorted(ids)))
        missing=sorted(unweighed-set(cad))
        assumed=sorted(unweighed&set(cad))
        partial=total+sum(cad[i] for i in assumed)
        p=dict(subtotal_g=partial,entered_groups_g=total,estimated=assumed,missing=missing,
               remaining_exclusive_g=LIMIT-partial,nontransferable_groups=skip,
               whole_g=None,whole_upper_g=None,strict_raw_below=None,whole_screen="NOT_WEIGHED")
        if name in whole:
            m,e,full=whole[name]
            upper=m+e if e is not None else None
            gap=LIMIT-m
            outcome=("INCOMPLETE" if not full else "AT_OR_OVER_LIMIT" if m>=LIMIT else
                     "ERROR_UNKNOWN" if upper is None else "MARGIN_UNCERTAIN" if upper>=LIMIT else "BELOW_WITH_MARGIN")
            p.update(whole_g=m,whole_upper_g=upper,whole_margin_g=gap,strict_raw_below=(m<LIMIT if full else None),
                     whole_screen=outcome if src=="measured" else "SYNTHETIC_ONLY")
            if full and not missing:p["whole_minus_parts_g"]=m-partial
            if full and total:
                if unc is not None and e is not None:
                    conflict=(total-unc>upper if unweighed else abs(m-total)>e+unc)
                else:
                    conflict=total>m if unweighed else total!=m
                p["recheck_parts"]=conflict
                if conflict and p["whole_screen"]=="BELOW_WITH_MARGIN":
                    p["whole_screen"]="RECHECK_DISCREPANCY"
        report["profiles"][name]=p
    report["whole_deltas"]={}
    for a,b in [("fixed","touch"),("touch","std"),("touch","low"),("std","low")]:
        if a in whole and b in whole and whole[a][2] and whole[b][2]:
            ea,eb=whole[a][1],whole[b][1]
            report["whole_deltas"][a+"_to_"+b]=dict(delta_g=whole[b][0]-whole[a][0],
               summed_error_g=(ea+eb if ea is not None and eb is not None else None))
    # Conditional delta budget from a *weighed* touch vehicle. No residual is
    # credited for removed parts without their separate measured lower bound.
    report["radar_planning_only"]={}
    if report["profiles"]["touch"]["whole_screen"]=="BELOW_WITH_MARGIN":
        base=whole["touch"][0]+whole["touch"][1]
        credit=next((max(D(0),x-u) for ids,x,u in groups if ids=={"post5"} and u is not None),D(0))
        for key,post in (("std","tower"),("low","lower")):
            required={"lidar_deck",post}
            support=D(0)
            for ids,x,u in groups:
                if ids<=required and u is not None:
                    support+=x+u
                    required-=ids
            support+=sum(cad[i] for i in required)
            report["radar_planning_only"][key]=dict(credit_g=credit,estimated_support=sorted(required),
                 support_g=support,radar_plus_hardware_exclusive_g=LIMIT-base+credit-support)
    return report

def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        r=csv.DictReader(f)
        check(r.fieldnames==FIELDS,"表头不匹配")
        return process(r)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("worksheet",type=Path,nargs="?")
    p.add_argument("--template",action="store_true")
    p.add_argument("--json",action="store_true")
    p.add_argument("--hardware",type=Path)
    p.add_argument("--profile",choices=list(PROFILES))
    a=p.parse_args()
    if a.template:blank(sys.stdout);return
    report=read_csv(a.worksheet) if a.worksheet else process([])
    if a.hardware:
        check(a.profile is not None,"选择 --profile")
        item=report["profiles"][a.profile]
        check(item["whole_screen"]=="BELOW_WITH_MARGIN","必须提供完整整车称量和秤误差，且保守上端严格低于限值")
        h=json.loads(a.hardware.read_text(encoding="utf-8-sig"))
        check(type(h.get("mass_g")) in (int,float) and D(str(h["mass_g"]))==item["whole_g"],"整车质量与硬件表不一致")
        sys.path.insert(0,str(ROOT.parent))
        from hardware_v3.electronics.check_hardware import inspect
        report["hardware"]=inspect(h)
    if a.json or a.hardware:
        print(json.dumps(report,default=float,ensure_ascii=False,indent=2));return
    print("单位 g，来源",report["source"],"。分项预算含估算，只有全装实秤可用于限重筛查。")
    for name,row in report["profiles"].items():
        print(name,"  已计",row["subtotal_g"],"  预算剩余（不含等号）",row["remaining_exclusive_g"],
              "  整车称重",row["whole_g"] or "未称","  含误差上端",row["whole_upper_g"] or "未知",row["whole_screen"])
        print("  缺失",", ".join(row["missing"]) or "无","  CAD 估算",", ".join(row["estimated"]) or "无")
        if row["nontransferable_groups"]:print("  跨版本不可拆分",row["nontransferable_groups"])
    if report["whole_deltas"]:print("整车差值",json.dumps(report["whole_deltas"],default=float))
    for key,b in report["radar_planning_only"].items():
        print("方案估算",key,"  雷达含固定件/供电/线须小于",b["radar_plus_hardware_exclusive_g"],
              "g，支架仍用CAD的项",b["estimated_support"],"。改装后重新称整车。")
if __name__=="__main__":
    if hasattr(sys.stdout,"reconfigure"):sys.stdout.reconfigure(encoding="utf-8")
    try:main()
    except (ValueError,KeyError,OSError) as err:sys.exit(str(err))
