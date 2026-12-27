import copy,hashlib,json,tempfile,unittest
from pathlib import Path
import cv2
import numpy as np
from hardware_v3.brake_fit.fit import analyze as previous
from hardware_v3.stop.overhead import detector
from .replay import ROOT,measure,candidates,load,read,replay
from .capture import detect
from .dryrun import trial
from .printout import verify

class ReverseTest(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        tmp=tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.dst=Path(tmp.name)
    def set(self,paths,**fields):
        f=paths['trial']
        d=read(f);d.update(fields)
        f.write_text(json.dumps(d),'utf8')
    def test_signed_axes(self):
        for name in ('+x','-x','+y','-y'):
            log=trial(self.dst/name,axis=name)
            r,rows=replay(**log)
            self.assertEqual(r['legacy_reversal'],measure(rows,name,55))
            self.assertAlmostEqual(r['horizons']['300']['center_mm'],-51.345,places=3)
            self.assertAlmostEqual(r['horizons']['600']['center_mm'],26.4,places=3)
            self.assertAlmostEqual(r['horizons']['300']['front_edge_mm'],-46.304,places=3)
            self.assertAlmostEqual(r['center_response']['reversed_excursion_mm'],56.625,places=3)
            self.assertLess(r['witness']['max_center_error_mm'],.001)
            self.assertEqual(r['motion_authorized'],False)
            self.assertEqual(r['horizons']['300']['center_direction'],'behind')
            self.assertEqual(r['horizons']['600']['center_direction'],'ahead')
    def test_legacy_and_candidates(self):
        paths=trial(self.dst/'q',legacy=True,opposite_only=True)
        q=candidates(load(paths['body'])[1])
        self.assertFalse(q[0]['full_time_coverage'])
        self.assertEqual(next(c['sent_ns'] for c in q if c['full_time_coverage']),read(paths['trial'])['event_sent_ns'])
        p={k:v for k,v in paths.items() if k!='trial'}
        with self.assertRaises(ValueError):previous(**p,face='R',line_x=750.,half_lane=30.,edge_error=.1,pulse=True)
        r,_=replay(**paths)
        self.assertIsNone(r['witness'])
        self.assertEqual(r['center_response']['min_sample_ms'],240.)
        self.assertEqual(r['boundary']['sampled'],'outside')
        self.assertEqual(r['boundary']['corner'],'rear_left')
    def test_pair_mandatory_and_wrong_mount(self):
        log=trial(self.dst/'pair')
        tags=read(log['trial'])['witness']
        self.set(log,witness=None)
        with self.assertRaisesRegex(ValueError,'silently'):replay(**log)
        self.set(log,witness={'7':tags['8'],'8':tags['7'],**{k:v for k,v in tags.items() if k not in ('7','8')}})
        with self.assertRaisesRegex(ValueError,'front-right'):replay(**log)
        tags['7']['height_mm']=260.
        self.set(log,witness=tags)
        with self.assertRaises(ValueError):replay(**log)
    def test_reject_faults(self):
        for name in ('dummy','drop','hole','missing_pair','flex'):
            with self.subTest(case=name):
                with self.assertRaises(ValueError):replay(**trial(self.dst/name,**{name:True}))
    def test_event_causality(self):
        d=trial(self.dst/'event')
        self.set(d,axis='-y')
        with self.assertRaisesRegex(ValueError,'axis'):replay(**d)
        self.set(d,axis='+y',event_sent_ns=1000050000000)
        with self.assertRaisesRegex(ValueError,'heartbeat'):replay(**d)
    def test_unknown(self):
        r,_=replay(**trial(self.dst/'uncertain',prior=-120.))
        self.assertEqual(r['horizons']['300']['center_direction'],'uncertain')
        r,_=replay(**trial(self.dst/'unsupported',nobound=True))
        self.assertIsNone(r['boundary']['conditional_continuous_margin_mm'])
        self.assertEqual(r['horizons']['300']['center_direction'],'no_independent_speed_bound')
        self.assertTrue(r['legacy_reversal']['behind_start_300'])
    def test_optical(self):
        r,_=replay(**trial(self.dst/'dual',dual=True))
        self.assertGreater(r['reference']['uncertainty_ms'],10.)
        self.assertAlmostEqual(r['horizons']['300']['center_mm'],-51.345,delta=1.)
    def test_source_guard(self):
        d=trial(self.dst/'invalid')
        for k,v in [('independent_max_edge_speed_mm_s',10.),('empty_course_confirmed',False),('source','pi')]:
            original=read(d['trial'])
            self.set(d,**{k:v})
            with self.assertRaises(ValueError):replay(**d)
            self.set(d,**original)
    def test_mechanics_and_printed_tags(self):
        verify()
        data=read(ROOT/'inspection.json')
        for k,h in data['sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT/k).read_bytes()).hexdigest(),h)
        plate=read(ROOT/'plate.json')
        self.assertEqual(hashlib.sha256((ROOT/'R01.3mf').read_bytes()).hexdigest(),plate['sha'])
        self.assertTrue(plate['strict'] and plate['warnings']==0 and data['m3_axes']==4)
        pic=cv2.imdecode(np.fromfile(str(ROOT/'layout.png'),np.uint8),0)
        self.assertEqual(set(detect(pic,detector())),{'7','8'})
    def test_history(self):
        h=read(ROOT/'history.json')
        rows=h['rows']
        self.assertEqual(len(rows),h['summary']['n'])
        self.assertEqual(sum(r['center_0_150_300_450_600_mm'][2]<0 for r in rows),17)
        self.assertEqual([sum(r[k]<0 for r in rows) for k in
            ('last_cmd_mm_s','instant_mm_s','previous_150_mm_s','policy_150_mm_s')],[27,34,30,31])

if __name__=='__main__':unittest.main()
