import unittest

from folda.dense import calibrate,cooperative


class TilePlans(unittest.TestCase):
    def test_static_balance(self):
        prices = {"cpu1":90,"cpu2":40,"cpu3":24,"sme1":8,"sme2":6,"sme3":5}
        options = cooperative(4,8,prices,4)
        self.assertEqual(options["mix1m"],(4,1,0,24))
        self.assertEqual(options["mix1n"],(4,1,1,24))
        self.assertEqual(options["queue2"],(4,2,3,0))
        self.assertEqual(options["panel"],(4,4,2,0))
        self.assertNotIn("panel",cooperative(2,8,prices,4))
        self.assertFalse(cooperative(1,2,prices,4))
        for name,(p,s,axis,cut) in cooperative(1,4,prices,4).items():
            if name.startswith("mix"):
                self.assertEqual(cut,s)

    def test_no_sme(self):
        def measure(plans):
            return {k:[8,8,9,8] for k in plans}
        name,plans,_ = calibrate(1,2,4,False,measure)
        self.assertEqual(set(plans),{"cpu1","cpu2"})
        self.assertEqual(name,"cpu1")

    def test_warmup_excluded(self):
        def measure(plans):
            return {k:([100,1,2,1] if k=="queue1" else [1,8,8,7]) for k in plans}
        key,_,samples = calibrate(8,8,4,True,measure)
        self.assertEqual(key,"queue1")
        self.assertEqual(len(samples),18)
        with self.assertRaises(ValueError):
            calibrate(8,8,4,True,lambda p:{k:[1] for k in p})


if __name__=="__main__":
    unittest.main()
