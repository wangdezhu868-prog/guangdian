import sys,json,unittest,io
from pathlib import Path
from unittest.mock import patch
from decimal import Decimal as D
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import weigh as w

def row(name,g,err=".5",src="measured",full=""):
    return dict(zip(w.FIELDS,[name,str(g),str(err),src,full,""]))
def whole(name="touch",g="2400",err=".5",full="yes",src="measured"):
    return row("@"+name,g,err,src,full)
def result(*rows,name="touch"):
    return w.process(rows)["profiles"][name]

class Weigh(unittest.TestCase):
    def test_source_and_baseline(self):
        r=w.read_csv(HERE/"称重.csv")
        self.assertEqual(r["source"],"empty")
        self.assertEqual(r["cad_g"]["holders"],D("82.58"))
        for (k,p),g in zip(r["profiles"].items(),("611.412","729.659","806.882","803.326")):
            self.assertEqual(p["subtotal_g"],D(g))
            self.assertEqual(p["remaining_exclusive_g"],D("2500")-D(g))
            self.assertEqual(p["whole_screen"],"NOT_WEIGHED")
            self.assertIn("chassis",p["missing"])
            self.assertEqual("post5" in p["missing"],k=="touch")
            self.assertEqual("lidar" in p["missing"],k in ("std","low"))
    def test_total_never_added(self):
        r=result(whole(),row("chassis+battery",810))
        self.assertEqual(r["subtotal_g"],D("1539.659"))
        self.assertEqual(r["whole_upper_g"],D("2400.5"))
        self.assertEqual(r["whole_screen"],"BELOW_WITH_MARGIN")
    def test_group_replaces_bare_board(self):
        p=result(row("laminate+touch_elec",95))
        self.assertEqual(p["subtotal_g"],D("783.113"))
        self.assertNotIn("laminate",p["estimated"])
        self.assertNotIn("touch_elec",p["missing"])
        q=result(row("frame+holders+fixed_skin",570))
        self.assertEqual(q["subtotal_g"],D("729.659"))
        self.assertTrue(q["nontransferable_groups"])
    def test_reject_duplicate_ambiguous_and_invalid(self):
        rows=[
            [row("chassis+battery",1300),row("battery",90)],
            [row("tower+lower",60)],[row("post5+tower",70)],
            [row("holders+holders",80)],[row("lamiante",42)],
            [whole(),whole()],[whole(full="")],[whole(),row("power",112,src="synthetic")],
            [whole(g="NaN")],[whole(g="-3")],[whole(g="0")],[whole(err="0")],
            [whole(err="Infinity")],[row("battery","900",src="")]]
        for case in rows:
            with self.assertRaises(ValueError):w.process(case)
    def test_strict_limit(self):
        self.assertEqual(result(whole(g="2500"))["whole_screen"],"AT_OR_OVER_LIMIT")
        self.assertEqual(result(whole(g="2499.50"))["whole_screen"],"MARGIN_UNCERTAIN")
        self.assertEqual(result(whole(g="2499.49"))["whole_screen"],"BELOW_WITH_MARGIN")
        self.assertEqual(result(whole(full="no"))["whole_screen"],"INCOMPLETE")
        self.assertEqual(result(whole(err=""))["whole_screen"],"ERROR_UNKNOWN")
        self.assertEqual(result(whole(src="synthetic"))["whole_screen"],"SYNTHETIC_ONLY")
    def test_delta_and_discrepancy(self):
        r=w.process([whole(),whole("std","2490")])
        self.assertEqual(r["whole_deltas"]["touch_to_std"],dict(delta_g=D(90),summed_error_g=D(1)))
        self.assertEqual(result(whole(),row("chassis",2450))["whole_screen"],"RECHECK_DISCREPANCY")
        ids="+".join(sorted(w.PROFILES["touch"]))
        self.assertEqual(result(whole(),row(ids,2290))["whole_screen"],"RECHECK_DISCREPANCY")
        self.assertEqual(result(whole(),row(ids,2399))["whole_screen"],"BELOW_WITH_MARGIN")
    def test_radar_conditional(self):
        a=w.process([whole()])["radar_planning_only"]
        self.assertEqual(a["std"]["radar_plus_hardware_exclusive_g"],D("22.277"))
        self.assertEqual(a["low"]["credit_g"],0)
        b=w.process([whole(),row("post5",5),row("tower+lidar_deck",70)])["radar_planning_only"]
        self.assertEqual(b["std"]["radar_plus_hardware_exclusive_g"],D("33.5"))
        self.assertEqual(b["std"]["estimated_support"],[])
        self.assertFalse(w.process([whole(full="no")])["radar_planning_only"])
    def test_electronics_connection_read_only(self):
        # Boundary test in memory. No measured document is created.
        data=json.loads((w.ROOT/"electronics"/"measured.example.json").read_text(encoding="utf8"))
        sys.path.insert(0,str(w.ROOT.parent))
        from hardware_v3.electronics import check_hardware
        data={k:(1 if not isinstance(v,bool) else True) for k,v in data.items()}
        data.update(mass_g=2400,converter_loaded_min_v=8,converter_max_v=15,pack_rated_continuous_a=4)
        with patch.object(w,"read_csv",return_value=w.process([whole()])),patch.object(sys,"argv",["weigh.py","ref.csv","--hardware","station.json","--profile","touch"]),patch.object(sys,"stdout",new=io.StringIO()) as stream:
            with patch.object(Path,"read_text",return_value=json.dumps(data)):
                w.main()
                self.assertTrue(json.loads(stream.getvalue())["hardware"]["criteria"]["mass_g"])
                data["mass_g"]=2401
            with patch.object(Path,"read_text",return_value=json.dumps(data)):
                with self.assertRaises(ValueError):w.main()

if __name__=="__main__":unittest.main()
