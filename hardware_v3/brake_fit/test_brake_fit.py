import csv,copy,tempfile,unittest,hashlib
from pathlib import Path
import cv2
import numpy as np
from .fit import analyze,ROOT,read,HEAD,vertices
from .dryrun import trial,manual
from .bench import evaluate
from .batch import batch,pack

class TestBrake(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        t=tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(t.cleanup)
        self.dest=Path(t.name)

    def test_original_geometry(self):
        d=read(ROOT/'inspection.json')
        for name,digest in d['hashes'].items():
            f=ROOT/name
            if not f.is_file():f=ROOT.parent/'mechanical/light/step'/name
            self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(),digest)
        self.assertEqual((d['closed_slices'],d['zero_volume_intersections'],len(d['pose_checks'])),(48,28,18))

    def test_four_directions(self):
        for face in HEAD:
            q=analyze(**trial(self.dest/face,face=face,rotate=True))
            self.assertFalse(q['motion_authorized'])
            self.assertEqual(q['source'],'synthetic')
            for key,dt in [('reduce',240.),('zero',200.)]:
                a=q['events'][key]['fit']
                self.assertAlmostEqual(a['equivalent_ms'],dt,places=2)
                self.assertLess(a['interval_ms'][0],dt)
                self.assertGreater(a['interval_ms'][1],dt)
            self.assertAlmostEqual(q['events']['zero']['final_center_mm'],12.,places=3)

    def test_margin_inversion_from_yaw(self):
        plain=analyze(**trial(self.dest/'A'))
        yaw=analyze(**trial(self.dest/'B',angle=2.))
        self.assertGreater(plain['line']['final_tail_min_margin_after_error_mm'],0)
        self.assertLess(yaw['line']['final_tail_min_margin_after_error_mm'],0)
        self.assertIsNone(yaw['line']['first_sustained_sample_after_change_ms'])
        self.assertAlmostEqual(yaw['events']['zero']['final_front_mm'],17.04058,places=3)
        q=evaluate(manual(yaw),yaw)
        self.assertTrue(q['both_overlap'])
        self.assertAlmostEqual(q['measured_face_cw_deg'],2.,places=3)

    def test_too_slow(self):
        q=analyze(**trial(self.dest/'A',one=True,low=12,err=4.))
        self.assertIsNone(q['events']['zero']['fit']['equivalent_ms'])
        self.assertAlmostEqual(q['events']['zero']['final_center_mm'],2.4,places=3)

    def test_dual_clock(self):
        q=analyze(**trial(self.dest/'A',dual=True))
        self.assertGreater(q['reference']['uncertainty_ms'],10)
        interval=q['events']['reduce']['fit']['interval_ms']
        self.assertTrue(interval[0]<240.<interval[1])

    def test_no_extrapolation_of_short_motion(self):
        for f in ('L','R'):
            run=trial(self.dest/f,pulse='turn',face=f)
            q=analyze(**run)
            p=q['events']['pulse']
            self.assertAlmostEqual(p['at_next_tx_or_end']['center_mm'],64.6,places=3)
            self.assertAlmostEqual(p['at_next_tx_or_end']['cross_mm'],9.2 if f=='L' else -9.2,places=3)
            self.assertIsNone(p['fit']['equivalent_ms'])
            self.assertIsNone(p['interpolated_horizons']['600'])
            self.assertAlmostEqual(q['interpolated_from_first_change_through_zero']['600']['center_mm'],114.,places=3)
            with self.assertRaises(ValueError):analyze(**dict(run,pulse=False))
        r=analyze(**trial(self.dest/'cap',pulse='cap',face='F'))
        self.assertAlmostEqual(r['events']['pulse']['at_next_tx_or_end']['center_mm'],211.25,places=3)

    def test_faults(self):
        for case in ('dummy','skip','missing'):
            with self.assertRaises(ValueError):
                analyze(**trial(self.dest/case,**{case:True}))
        basic=trial(self.dest/'wrong')
        with self.assertRaises(ValueError):analyze(**dict(basic,face='R'))
        with self.assertRaises(ValueError):analyze(**dict(basic,line_x=float('nan')))

    def test_manual(self):
        q=analyze(**trial(self.dest/'upright'))
        rows=manual(q)
        self.assertTrue(evaluate(rows,q)['both_overlap'])
        rows[0]['final_pointer_mm']+=3.
        self.assertFalse(evaluate(rows,q)['both_overlap'])
        rows[0]['isolated']='no'
        with self.assertRaises(ValueError):evaluate(rows,q)
        for r in rows:r.update(isolated='yes',source='manual')
        self.assertIsNone(evaluate(rows)['both_overlap'])
        with self.assertRaises(ValueError):evaluate(rows,q)
        with (ROOT/'transfer_blank.csv').open() as f:
            with self.assertRaises(ValueError):evaluate(list(csv.DictReader(f)))

    def test_blank_and_batch(self):
        with self.assertRaises(ValueError):batch(ROOT/'run_sheet.csv')
        fp=self.dest/'sheet.csv'
        with fp.open('w',encoding='utf8',newline='') as f:
            with (ROOT/'run_sheet.csv').open() as src:header=next(csv.reader(src))
            w=csv.DictWriter(f,fieldnames=header);w.writeheader()
            for name,pulse in [('left',None),('switch','turn')]:
                q=trial(self.dest/name,pulse=pulse)
                w.writerow(dict(run_id='SYN-'+name,setup_id='SYN-fixture',face='L',profile='pulse' if pulse else 'two_step',
                     line_x_mm=426.,half_lane_mm=33.5,edge_error_mm=.15,physical_board_is_fixed='yes',
                     course_empty='yes',**{k:str(q[k].relative_to(self.dest)) for k in ('log','settings','lens','body')}))
        result=batch(fp)
        self.assertEqual(len(result['groups']),2)
        with self.assertRaises(ValueError):pack(result['runs']*2)
        other=copy.deepcopy(result['runs']);other[0]['source']='pi'
        with self.assertRaises(ValueError):pack(other)

    def test_bounds_contain_injected_slopes(self):
        rng=np.random.default_rng(6135)
        for n in (7,25,151):
            t=np.linspace(-.5,0,n)
            for _ in range(8):
                v,b=rng.uniform([3,50],[490,890])
                x=v*(t+rng.uniform(-.01,.01,n))+b+rng.uniform(-.8,.8,n)
                poly=vertices(t,x,.8,.01)
                self.assertTrue(poly[:,0].min()<=v<=poly[:,0].max())
                self.assertTrue(poly[:,1].min()<=b<=poly[:,1].max())

if __name__=='__main__': unittest.main()
