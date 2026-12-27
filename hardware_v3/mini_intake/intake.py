"""Mini M294 worksheet co-ordinator. Read-only except explicit init into a new folder."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import re
import shutil
import sys
import xml.etree.ElementTree as ET

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
HW=HERE.parent
sys.path.insert(0,str(HW.parent))
from hardware_v3.tactile_fit import weigh

MECH=HW/"mechanical"
CUT=MECH/"light"/"cut"
SHEETS={"session.json":HERE/"session.template.json",
        "measurement.csv":MECH/"measurement.csv",
        "称重.csv":HW/"tactile_fit"/"称重.csv",
        "electronics.json":HW/"electronics"/"measured.example.json"}
NAMES=("右前","左前","左后","右后")
SIGNS=((1,-1),(1,1),(-1,1),(-1,-1))
SIZE_KEYS=("max_length_mm","max_width_mm","max_height_mm")
NONE="未填"
PLAN="只供复核，不授权开孔、供电、发车或认定通过检录"


def require(ok,why):
    if not ok:raise ValueError(why)


def read(path):
    def unique(pairs):
        value=dict(pairs)
        require(len(value)==len(pairs),f"{path.name} 有重复键")
        return value
    def reject(s):
        raise ValueError(f"{path.name} 含非法数字 {s}")
    return json.loads(path.read_text("utf-8-sig"),object_pairs_hook=unique,parse_constant=reject)


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.reader(f))


def init(folder):
    # No merge or replacement of an earlier build.
    for src in SHEETS.values():require(src.is_file(),str(src))
    folder.mkdir(parents=True,exist_ok=False)
    for name,src in SHEETS.items():shutil.copyfile(src,folder/name)


def point_gap(p,poly):
    """Point to a planar polygon, with side and edge distance reported separately."""
    x,y=p
    inside=False
    best=math.inf
    for (a,b),(c,d) in zip(poly,poly[1:]+poly[:1]):
        dx,dy=c-a,d-b
        if dx==dy==0:continue
        if (b>y)!=(d>y) and x<a+(y-b)*dx/dy:inside=not inside
        t=max(0,min(1,((x-a)*dx+(y-b)*dy)/(dx*dx+dy*dy)))
        best=min(best,math.hypot(x-a-t*dx,y-b-t*dy))
    return inside,best


def plate():
    root=ET.parse(CUT/"deck_1_to_1.svg").getroot()
    grp=root.find("{*}g")
    require(grp.get("transform")=="translate(160 160) scale(1 -1)","原顶板 SVG 坐标已变")
    polygons=[[tuple(map(float,t.split(","))) for t in q.get("points").split()]
              for q in grp.findall("{*}polygon")]
    holes=rows(CUT/"interfaces.csv")[1:]
    fixed=[(key,float(x),float(y),float(d)) for key,x,y,d,cut in holes if cut=="True" and key!="stock"]
    require(len(fixed)==39 and sum(k[0]=="stock" and k[4]=="False" for k in holes)==4
            and len(holes)==43 and len(polygons)>1,"顶板版本已变，重审配合")
    cfg=read(MECH/"geometry_light.json")
    require(cfg["stock_holes_measured"] is False and cfg["deck_z_mm"]==140 and
            cfg["outer_mm"]==294 and cfg["deck_thickness_mm"]==1.5,"请重审底盘版本")
    return polygons,fixed


def clearance(p,polys,fixed):
    # Distance available from the post axis. A negative value means void.
    inside,d=point_gap(p,polys[0])
    a=[(d if inside else -d,"外缘")]
    for i,q in enumerate(polys[1:]):
        inside,d=point_gap(p,q)
        a.append((-d if inside else d,"开窗"+str(i+1)))
    a.extend((math.hypot(p[0]-x,p[1]-y)-dia/2,role) for role,x,y,dia in fixed)
    return min(a)


def worksheet(path):
    matrix=rows(path)
    base=rows(SHEETS["measurement.csv"])
    require(matrix and matrix[0]==base[0] and all(len(r)==4 for r in matrix),
            "measurement.csv 只填实测值，多数值用空格分开")
    byname={r[0]:r for r in matrix[1:]}
    require(len(matrix)==len(base) and len(matrix)==len(byname)+1 and
            all(n in byname and byname[n][1]==unit for n,unit,*_ in base[1:]),"机械表行名或单位变化")
    return {name:row[2].strip() for name,row in byname.items()}


def values(text,n,key,signed=False):
    tokens=re.split(r"[\s，,;；/]+",text.strip())
    require(len(tokens)==n,f"{key} 须填 {n} 个数")
    out=list(map(float,tokens))
    require(all(math.isfinite(t) and abs(t)<100000 and (signed or t>0) for t in out),key+" 数值无效")
    return out


def positive(x,zero=False):
    return type(x) in (int,float) and math.isfinite(x) and (x>=0 if zero else x>0) and x<100000


def check(folder):
    cfg=read(folder/"session.json")
    blank=read(SHEETS["session.json"])
    require(type(cfg) is dict and cfg.keys()==blank.keys() and type(cfg["schema"]) is int and cfg["schema"]==1,
            "session.json 键名、版本不符")
    rows_=worksheet(folder/"measurement.csv")
    issues={k:[] for k in ("来源","机械初核","装车外廓","质量","电气","双摄")}
    out={"限制":PLAN,"批次":cfg["build_id"],"复核项":issues}
    def mark(cat,test,msg):
        if not test:issues[cat].append(msg)
    def ask(cat,key):
        v=cfg[key]
        require(v is None or type(v) is bool,key+" 须为 true、false 或 null")
        mark(cat,v is True,key+(" 未确认" if v is None else " 未通过"))
    def get(cat,key,n=1,signed=False):
        if not rows_[key]:
            mark(cat,False,key+" 未填")
            return None
        a=values(rows_[key],n,key,signed)
        return a if n>1 else a[0]
    def metric(cat,key,zero=False):
        t=cfg[key]
        if t is not None:require(positive(t,zero),key+" 数值无效")
        mark(cat,t is not None,key+" 未填")
        return t
    def array(cat,key,n,zero=False):
        a=cfg[key]
        require(type(a) is list and len(a)==n and all(x is None or positive(x,zero) for x in a),key+" 格式错误")
        mark(cat,None not in a,key+" 未填齐")
        return a if None not in a else None
    mark("来源",isinstance(cfg["build_id"],str) and bool(cfg["build_id"].strip()),"填写车辆与实装批次")
    mark("来源",cfg["source"]=="measured","未声明实测，禁止作实车依据")
    M="机械初核"
    for flag in ("loaded_on_flat","axle_origin_and_axes_checked","coupon_and_flush_screw_checked","load_bearing_and_under_lock_checked",
                 "m3_hardware_clearance_checked","no_bind_when_rotated"):
        ask(M,flag)
    e=metric(M,"length_error_mm")
    tool=metric(M,"registration_error_mm")
    thickness=metric(M,"deck_thickness_mm")
    if thickness and e:mark(M,abs(thickness-1.5)<=e,"板厚与 light 1.5 mm 不符，重算支撑及螺丝")
    for key,n in (("轮胎满载直径",4),("左右轮中心距",1),("前后轴距",1)):
        result=get(M,key,n)
        if result:out[key]=result
    base=get(M,"底盘最大长宽高",3)
    top=get(M,"上安装面离地高度",4)
    if base and e and all(k in out for k in ("轮胎满载直径","左右轮中心距","前后轴距")):
        wheel=out["轮胎满载直径"]
        mark(M,max(wheel)<=base[2]+2*e,"轮径超出含轮底盘高度，复核单位和量测范围")
        mark(M,out["左右轮中心距"]<=base[1]+2*e,"轮心距超出含轮宽度")
        # Front/rear axle separation plus at least the smaller radius on each axle.
        mark(M,out["前后轴距"]+.5*(min(wheel[:2])+min(wheel[2:]))<=base[0]+3*e,
             "轴距与前后轮半径之和超出含轮长度")
    if top and thickness:
        heights=[140.-thickness-z for z in top]
        out["右前左前左后右后支撑名义mm"]=[round(t,3) for t in heights]
        if e:
            if base:mark(M,base[2]+2*e>=max(top),"底盘最高点低于安装面，检查是否漏量轮胎")
            out["支撑区间mm"]=[[round(v-2*e,4),round(v+2*e,4)] for v in heights]
            mark(M,min(heights)-2*e>=8 and max(heights)+2*e<=30,"支撑超出 8…30 mm CAD 假设")
            mark(M,max(top)-min(top)<=2*e,"四点明显不等高，旧 CAD 只有单一高度，单独调平复测")
    reach=array(M,"swept_front_rear_left_right_mm",4)
    if reach and e:
        out["中柱保守余量mm"]=[round(137.-v-e,3) for v in reach]
        mark(M,max(reach)+e<137,"转动外包络侵入中柱保守边界，需分高度实查")
        if base:
            mark(M,all(abs(reach[2*i]+reach[2*i+1]-base[i])<=3*e for i in range(2)),
                 "四向扫掠之和与底盘长宽不符，统一含轮和线束的边界")
            mark(M,thickness is not None and base[2]+2*e<140-(thickness or 0),
                 "原车最高点与顶板底面净空待查")
    mark(M,bool(rows_["螺纹与下方避让空间"]),"需逐孔记录通孔或螺纹及下方净空")
    stock_g=get(M,"原车带电池质量")
    if stock_g:
        out["原车含电池g仅参考"]=stock_g
        mark(M,stock_g<2500,"原车带电池已触及限重，先复核保留部件与减重")
    polys,fixed=plate()
    holes={}
    for name,(sx,sy) in zip(NAMES,SIGNS):
        q=get(M,name+"承力孔x/y/孔径",3,True)
        if not q:continue
        x,y,dia=q
        require(dia>0,name+"孔径无效")
        holes[name]=(x,y,dia)
        mark(M,sx*x>(e or 0) and sy*y>(e or 0),name+"坐标符号或中心基准不符")
        gap,nearest=clearance((x,y),polys,fixed)
        detail={"孔心实测mm":[x,y],"邻近":nearest}
        out[name]=detail
        if e and tool:
            # Axis uncertainty uses a per-coordinate bound plus net process registration.
            drift=math.sqrt(2)*e+tool
            gap-=4+drift+.0001
            detail["直径8柱剩余径向mm"]=round(gap,4)
            mark(M,gap>0,name+"柱可能压窗、外缘或已有孔，重排加强舌并复核")
            mark(M,dia-e>3 and dia+e<8,name+"孔不适用通孔栈，人工复核 M3 或改接")
            mark(M,min(dia-e,3.4,3.5)-3>2*drift,name+"孔位误差吃掉名义 M3 通孔余量")
            if reach:mark(M,abs(x)+4+2*e<reach[0 if sx>0 else 1] and abs(y)+4+2*e<reach[2 if sy>0 else 3],
                          name+"轴心或支撑超出已知原车边界")
    cross=array(M,"direct_diagonals_mm",2)
    if len(holes)==4:
        diagonals=[math.dist(holes[NAMES[i]][:2],holes[NAMES[i+2]][:2]) for i in range(2)]
        out["实测坐标反算对角mm"]=[round(r,3) for r in diagonals]
        if cross and e:
            errors=[abs(left-right) for left,right in zip(diagonals,cross)]
            out["对角独立测量差绝对值mm"]=[round(t,3) for t in errors]
            mark(M,max(errors)<=(1+2*math.sqrt(2))*e,"对角线独立复测不符，核对原点、顺序、孔心及误差")
        if all(abs(x)==99 and abs(y)==64 for x,y,dia in holes.values()):
            out["示例坐标重合提示"]="恰与 CAD 未确认示意点重合，送审前复核原始读数与车体原点"
        if e and tool:
            min_gap=min(math.dist(v[:2],u[:2]) for i,v in enumerate(holes.values()) for u in list(holes.values())[:i])
            mark(M,min_gap>8+2*(math.sqrt(2)*e+tool),"承力孔柱间距不足")

    B="装车外廓"
    for flag in ("all_states_measured","plate_no_scoop_or_cover"):ask(B,flag)
    gaps=get(B,"推板离地间隙",12)
    size=get(B,"整车最大长宽高",3)
    yaw=metric(B,"start_abs_yaw_max_deg",True)
    center=array(B,"start_center_error_xy_mm",2,True)
    mark(B,e is not None,"未填尺寸误差，不能核外廓")
    if gaps and e:
        out["十二点下缘范围含误差mm"]=[round(min(gaps)-e,3),round(max(gaps)+e,3)]
        mark(B,min(gaps)>e and max(gaps)+e<17,"下缘存在擦地或高过棋侧风险")
        if max(abs(g-3) for g in gaps)>e:issues[B].append("下缘偏离设计目标 3 mm，核查接缝、侧漏与满载挠度")
    if size and e:
        mark(B,max(size)+e<=300,"整车任一边含误差上端超过 300 mm")
        mark(B,min(size[:2])+e>=294,"M294 外廓显著偏小，复核整车测量范围或型号")
        if center and yaw is not None:
            require(yaw<=180,"角度按最短绝对偏角填写")
            X,Y=size[0]+e,size[1]+e
            def span(x,y):
                a=min(math.radians(yaw),math.atan2(y,x))
                return x*math.cos(a)+y*math.sin(a)
            margins=[(300-span(x,y))*.5-center[i] for i,(x,y) in enumerate(((X,Y),(Y,X)))]
            out["发车框XY单侧余量mm"]=[round(q,4) for q in margins]
            mark(B,min(margins)>0,"当前发车偏角与居中误差可能越线，重新摆正")
    mark(B,rows_["急停可触达且动作有效"]=="是","急停可触达且动作有效 未确认为是")
    mass=weigh.read_csv(folder/"称重.csv")
    profile=cfg["mass_profile"]
    require(profile is None or profile in weigh.PROFILES,"未知质量配置")
    mark("质量",bool(profile),"未选实际配置")
    mark("质量",mass["source"]=="measured","缺实称或来源为合成")
    chosen=mass["profiles"].get(profile,{})
    state=chosen.get("whole_screen",NONE)
    mark("质量",state=="BELOW_WITH_MARGIN",state)
    wt=chosen.get("whole_g")
    out["质量核算"]={"配置":profile,"状态":state,"实称g":wt,"含误差上端g":chosen.get("whole_upper_g"),
                     "未称且无CAD分项":chosen.get("missing",[]),"仍用估算":chosen.get("estimated",[])}
    if rows_["整车实装质量"]:
        mark("质量",wt is not None and weigh.D(rows_["整车实装质量"])==wt,"机械表整重与所选实秤不一致")
    # Join duplicates in memory; never backfill electronics tests.
    h=read(folder/"electronics.json")
    expected=read(SHEETS["electronics.json"])
    require(type(h) is dict and h.keys()==expected.keys(),"电气表字段变化")
    for key,v in expected.items():
        require((type(h[key]) is bool if type(v) is bool else h[key] is None or positive(h[key])),key+" 格式有误")
    for key,v in zip((*SIZE_KEYS,"mass_g"),(size or [None]*3)+[wt]):
        if v is None:issues["电气"].append(key+" 缺主表原始值")
        elif h[key] is None:h[key]=float(v)
        else:mark("电气",weigh.D(str(h[key]))==weigh.D(str(v)),key+" 两表不一致")
    waiting=[k for k,v in h.items() if v is None or v is False]
    if waiting:issues["电气"].append("缺值或未通过 "+", ".join(waiting))
    if None not in h.values():
        from hardware_v3.electronics.check_hardware import inspect
        checklist=inspect(h)
        out["电气核验"]=checklist["criteria"]
        mark("电气",checklist["all_screens_pass"],"原电气检查未全通过")
    ask("双摄","d54_same_assembly_confirmed")
    evidence=cfg["d54_directory"]
    if evidence is None:issues["双摄"].append("未提供 D54 标定与同台采集目录")
    else:
        require(isinstance(evidence,str) and bool(evidence.strip()),"D54 路径无效")
        loc=folder/evidence
        require(all((loc/q).is_dir() for q in ("run_raw","lenses","plane")),"D54 需 run_raw、lenses、plane")
        from hardware_v3.field.d54 import Pair
        summary=Pair(loc/"run_raw",loc/"lenses",loc/"plane").summary()
        out["同机采集"]={k:summary[k] for k in ("source","clock","saved_replay_pairs","pairs")}
        mark("双摄",summary["source"]=="pi" and summary["clock"]=="CLOCK_BOOTTIME" and
             summary["saved_replay_pairs"]>0,"无可回放同机实拍或时钟不符")
        mark("双摄",summary["pairs"]["stale_pair_count"]==0,"存在超龄帧对，按原报告复核")
    out["机械送审资料齐备"]=not (issues[M] or issues["来源"])
    out["所列检查未见缺项"]=not any(issues.values())
    return out


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("mode",choices=["init","check"])
    args.add_argument("folder",type=Path)
    a=args.parse_args()
    if a.mode=="init":
        init(a.folder)
        print("空白工作副本已建立",a.folder.resolve())
        return 0
    result=check(a.folder)
    print(json.dumps(result,ensure_ascii=False,default=str,indent=2))
    return 0 if result["所列检查未见缺项"] else 1


if __name__=="__main__":
    if hasattr(sys.stdout,"reconfigure"):sys.stdout.reconfigure(encoding="utf8")
    try:raise SystemExit(main())
    except (OSError,ValueError,KeyError,TypeError,OverflowError,ImportError,ArithmeticError) as err:
        print("资料不可用，停止判断",err)
        raise SystemExit(2)
