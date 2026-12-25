import unittest
from phase_selection_report import Schedule,select,candidates


class GroupScheduleTests(unittest.TestCase):
    def setUp(self):
        self.sync = Schedule("sync128",1,128,140)
        self.pipe = Schedule("joint",2,128,100)
        self.wave = Schedule("wave",2,128,110)
        self.menu = [self.sync,self.pipe,self.wave]

    def test_resource_crossover(self):
        self.assertEqual(select(self.menu,1,4)["choice"],"joint")
        self.assertEqual(select(self.menu,8,4)["choice"],"sync128")
        self.assertEqual(select(self.menu,8,4)["costs"]["joint"]["layer_ns"],400)
        self.assertEqual(select(self.menu,8,4)["costs"]["sync128"]["layer_ns"],280)
        self.assertEqual(select(self.menu,8,4,256)["choice"],"joint")
        self.assertEqual(select(self.menu,1,1)["choice"],"sync128")

    def test_not_fixed(self):
        self.assertEqual(select([self.sync,Schedule("wave",2,128,55)],8,4)["choice"],"wave")
        self.assertEqual(select(self.menu,7,3)["costs"]["sync128"]["waves"],3)
        with self.assertRaises(ValueError):
            select(self.menu,1,1,64)
        with self.assertRaises(ValueError):
            select([self.sync,self.sync],2,4)
        with self.assertRaises(ValueError):
            select([],8,4)
        with self.assertRaises(ValueError):
            select(self.menu,0,4)

    def test_rejects_numerical_failures(self):
        test = dict(plans={s.name:dict(extent=128) for s in self.menu})
        zero = {"native."+s.name:[0.,0.,0.] for s in self.menu}
        post = dict(zero)
        post["native.sync128"] = [1.e-4,0.,0.]
        post["native.wave"] = [0.,float("nan"),0.]
        records = dict(pre=zero,post=post,raw=[dict(times={k:[1]*5+[80,80,90] for k in zero})])
        self.assertEqual(list(candidates(test,records)),[Schedule("joint",2,128,80)])
