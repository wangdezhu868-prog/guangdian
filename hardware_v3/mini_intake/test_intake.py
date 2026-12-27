"""CPU-only regression tests with ephemeral invented measurements. No device commands."""
from __future__ import annotations
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from hardware_v3.mini_intake.intake import (HERE,SHEETS,SIGNS,NAMES,init,check,read,rows,plate,clearance)


class TestArrival(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.loc=Path(tmp.name)/"sample"
        init(self.loc)

    def meta(self,**kw):
        file=self.loc/"session.json"
        q=read(file);q.update(**kw)
        file.write_text(json.dumps(q,ensure_ascii=False,allow_nan=False),encoding="utf8")

    def edit(self,key,value):
        p=self.loc/"measurement.csv"
        src=rows(p)
        row=next(r for r in src if r[0]==key)
        row[2]=str(value)
        with p.open("w",newline="",encoding="utf-8-sig") as f:csv.writer(f).writerows(src)

    def mass(self,value="2490",error="2",source="measured",full="yes"):
        p=self.loc/"称重.csv"
        a=rows(p)
        next(r for r in a if r[0]=="@fixed")[1:5]=[value,error,source,full]
        with p.open("w",newline="",encoding="utf-8-sig") as f:csv.writer(f).writerows(a)

    def fixture(self):
        self.meta(source="measured",build_id="UNIT-TEST-FICTION",mass_profile="fixed",
                  length_error_mm=.05,registration_error_mm=.04,deck_thickness_mm=1.50,
                  swept_front_rear_left_right_mm=[135,135,112.5,112.5],
                  direct_diagonals_mm=[236.381,236.381],axle_origin_and_axes_checked=True,
                  start_abs_yaw_max_deg=.4,start_center_error_xy_mm=[.3,.3],
                  loaded_on_flat=True,coupon_and_flush_screw_checked=True,
                  load_bearing_and_under_lock_checked=True,m3_hardware_clearance_checked=True,
                  no_bind_when_rotated=True,all_states_measured=True,plate_no_scoop_or_cover=True)
        for name,v in {"轮胎满载直径":"75 75 75 75","左右轮中心距":"195","前后轴距":"170",
                       "底盘最大长宽高":"270 225 125","上安装面离地高度":"125 125 125 125",
                       "螺纹与下方避让空间":"四孔通孔，模拟间隙","推板离地间隙":("3 "*12).strip(),
                       "整车最大长宽高":"294 294 253","原车带电池质量":1200,"急停可触达且动作有效":"是"}.items():
            self.edit(name,v)
        for name,(sx,sy) in zip(NAMES,SIGNS):self.edit(name+"承力孔x/y/孔径",f"{100*sx} {63*sy} 3.5")
        self.mass()

    def test_unchanged_blank_unfilled_never_processes(self):
        for n,src in SHEETS.items():self.assertEqual(src.read_bytes(),(self.loc/n).read_bytes())
        with self.assertRaises(FileExistsError):init(self.loc)
        ans=check(self.loc)
        self.assertFalse(ans["机械送审资料齐备"] or ans["所列检查未见缺项"])
        self.assertTrue(all(ans["复核项"].values()))
        self.assertEqual(set(q.name for q in self.loc.iterdir()),set(SHEETS))

    def test_geometry_and_readonly(self):
        self.fixture()
        before={p:p.read_bytes() for p in self.loc.iterdir()}
        r=check(self.loc)
        self.assertTrue(r["机械送审资料齐备"])
        self.assertFalse(r["所列检查未见缺项"])
        self.assertEqual(r["右前左前左后右后支撑名义mm"],[13.5]*4)
        self.assertFalse(r["复核项"]["装车外廓"] or r["复核项"]["质量"])
        self.assertTrue(r["复核项"]["双摄"] and r["复核项"]["电气"])
        self.assertEqual(before,{p:p.read_bytes() for p in self.loc.iterdir()})
        self.meta(source="synthetic")
        self.assertFalse(check(self.loc)["机械送审资料齐备"])

    def test_hole_sign_window_and_existing_bore(self):
        self.fixture()
        p,h=plate()
        self.assertGreater(clearance((99,64),p,h)[0],4.)
        self.assertLess(clearance((70,60),p,h)[0],0.)
        self.assertLess(clearance((112,16),p,h)[0],0.)
        self.assertLess(clearance((150,20),p,h)[0],0.)
        for xyz in ("100 -63 3.5","70 60 3.5","112 16 3.5","101 61 8","101 61 2.8"):
            self.edit("左前承力孔x/y/孔径",xyz)
            self.assertFalse(check(self.loc)["机械送审资料齐备"],xyz)

    def test_compensation_and_clearance(self):
        self.fixture()
        self.meta(registration_error_mm=.15)
        self.assertFalse(check(self.loc)["机械送审资料齐备"])
        self.meta(registration_error_mm=.04)
        self.edit("上安装面离地高度","125 125 125 132")
        self.assertFalse(check(self.loc)["机械送审资料齐备"])
        self.edit("上安装面离地高度","125 125 125 125")
        self.meta(swept_front_rear_left_right_mm=[137,133,112.5,112.5])
        self.assertFalse(check(self.loc)["机械送审资料齐备"])

    def test_invalid_values_and_mixed_units(self):
        self.fixture()
        for xyz in ("100 63 nan","100 63 inf","100 63","100mm 63 3.5"):
            self.edit("左前承力孔x/y/孔径",xyz)
            with self.assertRaises(ValueError):check(self.loc)
        self.edit("左前承力孔x/y/孔径","100 63 3.5")
        self.meta(length_error_mm=True)
        with self.assertRaises(ValueError):check(self.loc)

    def test_independent_diagonal(self):
        self.fixture()
        self.meta(direct_diagonals_mm=[236.38,238.01])
        self.assertFalse(check(self.loc)["机械送审资料齐备"])
        self.meta(direct_diagonals_mm=[236.38,236.38],axle_origin_and_axes_checked=None)
        self.assertFalse(check(self.loc)["机械送审资料齐备"])

    def test_inconsistent_axles(self):
        self.fixture()
        for key,bad,normal in (("前后轴距",215,170),("左右轮中心距",236,195),
                               ("轮胎满载直径","75 75 75 199","75 75 75 75")):
            self.edit(key,bad)
            self.assertFalse(check(self.loc)["机械送审资料齐备"])
            self.edit(key,normal)

    def test_clearance_footprint_and_yaw(self):
        self.fixture()
        self.edit("整车最大长宽高","294 294 300")
        self.assertTrue(check(self.loc)["复核项"]["装车外廓"])
        self.edit("整车最大长宽高","294 294 299.95")
        self.assertFalse(check(self.loc)["复核项"]["装车外廓"])
        self.meta(start_abs_yaw_max_deg=1.1,start_center_error_xy_mm=[.4,.4])
        self.assertLess(min(check(self.loc)["发车框XY单侧余量mm"]),0)
        self.meta(start_abs_yaw_max_deg=0)
        self.edit("推板离地间隙","3 "*11+"0.04")
        self.assertTrue(check(self.loc)["复核项"]["装车外廓"])

    def test_existing_mass_worksheet_strictly_checked(self):
        self.fixture()
        for args in (("2499","1"),("2499",""),("2500","1"),("2410","1","synthetic"),("2310","2","measured","no")):
            self.mass(*args)
            self.assertTrue(check(self.loc)["复核项"]["质量"])
        self.mass("2498","1")
        self.edit("整车实装质量","2480")
        self.assertTrue(check(self.loc)["复核项"]["质量"])

    def test_wiring_and_dimensions_join(self):
        self.fixture()
        p=self.loc/"electronics.json"
        d=read(p)
        for k in d:
            if d[k] is False:d[k]=True
        d.update(laser_max_mw=.5,converter_loaded_min_v=11,converter_max_v=12,motor_branch_peak_a=6,
                 compute_branch_peak_a=2,pack_rated_continuous_a=10,latency_p99_ms=140)
        p.write_text(json.dumps(d),encoding="utf8")
        self.assertFalse(check(self.loc)["复核项"]["电气"])
        d.update(max_length_mm=295,mass_g=2480)
        p.write_text(json.dumps(d),encoding="utf8")
        self.assertEqual(len(check(self.loc)["复核项"]["电气"]),2)
        d.update(max_length_mm=294,mass_g=2490,latency_p99_ms=150)
        p.write_text(json.dumps(d),encoding="utf8")
        self.assertFalse(check(self.loc)["电气核验"]["loop_budget_p99"])

    def test_bind_d54_without_opening_devices(self):
        self.fixture()
        self.meta(d54_directory="cameras",d54_same_assembly_confirmed=True)
        with self.assertRaises(ValueError):check(self.loc)
        for s in ("run_raw","lenses","plane"):(self.loc/"cameras"/s).mkdir(parents=True)
        with patch("hardware_v3.field.d54.Pair") as pair:
            rep=dict(source="pi",clock="CLOCK_BOOTTIME",saved_replay_pairs=1,pairs=dict(stale_pair_count=0))
            pair.return_value.summary.return_value=rep
            self.assertFalse(check(self.loc)["复核项"]["双摄"])
            rep["source"]="synthetic"
            self.assertTrue(check(self.loc)["复核项"]["双摄"])
            rep.update(source="pi",pairs=dict(stale_pair_count=1))
            self.assertTrue(check(self.loc)["复核项"]["双摄"])


if __name__=="__main__":unittest.main()
