"""Tests independent of Torch and the target architecture."""
from itertools import product
from unittest import TestCase, main
from folda.consumer import Region, emit
from folda.spatial import intervals


class RegionTests(TestCase):
    def test_windows(self):
        checked=0
        for l,k,s,p,d in product(range(1,9),range(1,6),range(1,4),range(5),range(1,4)):
            for opad in range(s):
                output=(l-1)*s-2*p+d*(k-1)+opad+1
                if output<=0:
                    continue
                out,parts=intervals(l,k,s,p,d,opad)
                self.assertEqual(output,out)
                pairs=[(i,q) for a,b,c,e in parts for i in range(a,b) for q in range(c,e)]
                self.assertEqual(pairs,[(i,q) for i in range(l) for q in range(k)
                                        if 0<=i*s+q*d-p<out])
                checked+=1
        self.assertGreater(checked,2000)

    def test_edge(self):
        self.assertEqual(intervals(128,3,2,1,1,1),(256,[(0,1,1,3),(1,128,0,3)]))
        self.assertEqual(intervals(2,3,1,0,1,0),(4,[(0,2,0,3)]))

    def test_emit(self):
        code,vec=emit(Region(None,None,None,True,[("-",2.),("*",1.5),("relu",None)]))
        self.assertFalse(vec)
        ops=["vaddq_f32","vsubq_f32","vmulq_f32","vmaxq_f32"]
        self.assertEqual([code.index(o) for o in ops],sorted(code.index(o) for o in ops))
        code,_=emit(Region(None,None,None,None,[],"sum"))
        self.assertIn("contract.h",code)
        self.assertNotIn("sgemm",code)


if __name__=="__main__":
    main()
