"""Check the static restrictions and exact logical coverage on x86 or Arm."""
import unittest
from swiglu import Plan, R, plans, emit

class PlanTests(unittest.TestCase):
    def test_invalid(self):
        for p in [Plan('bad',0),Plan('bad',1000),Plan('bad',8),Plan('bad',rows=-1),
                  Plan('bad',chunk=1),Plan('bad',down='defer'),Plan('bad',down='typo'),
                  Plan('bad',backend='unknown'),Plan('bad',512,backend='MP'),
                  Plan('bad',rows=64,backend='Max')]:
            with self.assertRaises(ValueError):
                p.check()
    def test_cover(self):
        self.assertEqual(emit().count('{"'),len(plans))
        for plan in plans:
            for m in [1,63,64,65,129,512]:
                t=min(plan.rows or m,m)
                rows=[i for base in range(0,m,t) for i in range(base,min(base+t,m))]
                self.assertEqual(rows,list(range(m)))
            cols=[j for h in range(0,R,plan.width) for j in range(h,h+plan.width)]
            self.assertEqual(cols,list(range(R)))
if __name__=='__main__':
    unittest.main()
