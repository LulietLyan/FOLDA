from hashlib import sha256
from pathlib import Path
import unittest
import sys
from inject import emit


class FrozenSchedule(unittest.TestCase):
    def setUp(self):
        self.source = Path(__file__).resolve().parents[1]/"native"/"schedules.json"
        self.policy = dict(source=sha256(self.source.read_bytes()).hexdigest(),groups=8,workers=4,
                           backend="native",choices={"128":"wave","512":"sync128"})

    def test_emit(self):
        plain = emit(self.source)
        self.assertNotIn('"auto"',plain)
        selected = emit(self.source,self.policy)
        self.assertIn('!std::strcmp(mode,"auto")) return &wave_128;',selected)
        self.assertIn('!std::strcmp(mode,"auto")) return &sync128_512;',selected)
        self.assertIn('!std::strcmp(mode,"joint")) return &joint_512;',selected)

    def test_rebuild_variable_blocks(self):
        p = dict(self.policy,tile=32,slot=65536,
                 choices={"128":"free1","512":"equal0"},
                 partitions={"128":{"free1":[128,384,512]},
                             "512":{"equal0":list(range(128,2049,128))}})
        body = emit(self.source,p)
        self.assertIn('return &free1_128;',body)
        self.assertIn('steps_free1_128,tiles_free1_128,true}',body)
        self.assertIn('steps_equal0_512,tiles_equal0_512,false}',body)
        for change in ({"evil":[512]},{"free1":[1,2]},{"free1":[1,1,512]},
                       {"free1":[True,512]},{"free1":[513]},{"equal1":[512]}):
            with self.assertRaises(ValueError):
                emit(self.source,dict(p,partitions={"128":change}))
        with self.assertRaises(ValueError):
            emit(self.source,dict(p,slot=16384))

    def test_generated_length_and_panel_layout(self):
        policy = dict(self.policy,choices={"157":"bankfree0"},tile=32,slot=65536,
                      partitions={"157":{"bankfree0":[116,372,596,628]}})
        code = emit(self.source,policy)
        self.assertIn('return &bankfree0_157;',code)
        self.assertIn('tiles_bankfree0_157,false,true}',code)
        self.assertNotIn('sync128_157',code)
        for n in ("0157","0","1","513","junk"):
            with self.assertRaises(ValueError):
                emit(self.source,dict(policy,choices={n:"bankfree0"},partitions={n:{"bankfree0":[628]}}))

    def test_target_free_deployment(self):
        sys.path.insert(0,str(self.source.parent))
        try:
            from transfer_export import policy
        finally:
            sys.path.remove(str(self.source.parent))
        profile = dict(tile=16,rates=[[1]*11,[3]*11],tolerance=0.)
        result = policy(profile,lengths=(77,347))
        self.assertEqual(set(result["choices"]),{"77","347"})
        self.assertTrue(all(len(opts)==1 for opts in result["partitions"].values()))
        self.assertEqual(emit(self.source,result).count('"auto"'),2)
        for invalid in ((),(23,23),(1,),(513,)):
            with self.assertRaises(ValueError):
                policy(profile,lengths=invalid)

    def test_survey_uses_last_lane_and_validates_coverage(self):
        sys.path.insert(0,str(self.source.parent))
        try:
            from range_context import choose
        finally:
            sys.path.remove(str(self.source.parent))
        cfg = dict(partitions={"128":{"free1":[512],"free0":[512]}},choices={"128":"free1"})
        samples = [dict(n="128",schedule=k,ns="21",max_error="0",top1="1",backend=backend)
                   for k,backend in (("upstream","library"),("survey","native"))]
        trace = ["SAMPLE 128 free1 1 150 160","SAMPLE 128 free1 0 100 110"]
        trace += [f"SAMPLE 128 free0 {i} 180 200" for i in range(4)]
        config,records = choose(cfg,samples,trace,layers=2)
        self.assertEqual(records["128"],{"free0":[20],"free1":[60]})
        self.assertEqual(config["choices"]["128"],"free0")
        self.assertEqual(cfg["choices"]["128"],"free1")
        for broken in (trace[:-1],trace+[trace[-1]],trace[:1]+trace[:1]+trace[2:],trace[:2]*2):
            with self.assertRaises(ValueError):
                choose(cfg,samples,broken,layers=2)
        with self.assertRaises(ValueError):
            choose(cfg,[samples[0],dict(samples[1],max_error="0.0001")],trace,layers=2)

    def test_stale_or_unsupported(self):
        for change in (dict(groups=7),dict(source="different"),dict(workers=2),
                       dict(backend="blas"),dict(choices={"128":"auto"})):
            with self.assertRaises(ValueError):
                emit(self.source,dict(self.policy,**change))
