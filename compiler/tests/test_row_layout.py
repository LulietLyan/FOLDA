import itertools
import math
import random
import unittest

from folda.row_range import Domain, TICKS
from folda.row_layout import Layout,regular_if_close,shortlist,uncertainty


class JointLayoutTests(unittest.TestCase):
    def test_reduce_and_global_minimum(self):
        rng = random.Random(3031)
        for workers,tile,heads in itertools.product((1,2,3,4),(1,3,4),(1,2)):
            layout = Layout(5,workers,7,4)
            d = Domain(5,heads,tile,19)
            rates = [[rng.randrange(9) for _ in range(11)] for _ in range(2)]
            plans = layout.candidates(d,rates)
            self.assertTrue(plans)
            for p in range(min(2,workers)):
                for bank in (False,True):
                    costs = {}
                    for mask in range(1<<(d.rows-1)):
                        cuts = tuple(j for j in range(1,d.rows) if mask>>(j-1)&1)+(d.rows,)
                        if any((j-i)*d.width(j)>d.slot for i,j in zip((0,)+cuts,cuts)):
                            continue
                        direct = sum(x*y for x,y in zip(rates[p],layout.features(d,p,bank,cuts)))
                        costs[cuts] = direct*TICKS
                        self.assertEqual(costs[cuts],layout.cost(d,p,bank,cuts,rates[p]))
                    subset = [x for x in plans if x["bank"]==bank and x["pipeline"]==p]
                    self.assertEqual(subset[0]["ticks"],min(costs.values()))
                    regular = {d.uniform(h) for h in d.feasible_heights()}
                    self.assertEqual(min(x["ticks"] for x in subset if x["cuts"] in regular),
                                     min(costs[k] for k in regular))
            self.assertEqual(plans[0]["ticks"],min(x["ticks"] for x in plans))

    def test_panel_lifetime_and_team(self):
        layout = Layout(8,4,7,4)
        d = Domain(5,2,3,50)
        # K: 2*7*3, V: 3*5*3, two waves, FP32.
        self.assertEqual(layout.traffic(d,0,True),(64,0,696))
        self.assertEqual(layout.traffic(d,1,False),(96,1120,0))
        for cuts in (d.uniform(1),d.uniform(3),(d.rows,)):
            self.assertEqual(layout.features(d,1,True,cuts)[3],0)
            self.assertGreater(layout.features(d,1,False,cuts)[3],0)
        with self.assertRaises(ValueError):
            layout.reduce(d,1,False,[0]*10+[math.nan])
        with self.assertRaises(ValueError):
            Layout(8,0,7,4)

    def test_uncertainty_does_not_switch_topology(self):
        d = Domain(9,1,3,81)
        a = dict(pipeline=0,bank=True,cuts=(2,6,9),ticks=100)
        b = dict(a,bank=False,cuts=(3,6,9),ticks=101)
        c = dict(a,cuts=(3,6,9),ticks=102)
        tol = uncertainty([(0,.02),(-1,-1.03),(1,1.2)])
        self.assertEqual(shortlist([a,b,c],tol),[a,b])
        self.assertEqual(regular_if_close(d,[a,b,c],tol),c)
        for eps in (0,.001):
            self.assertEqual(shortlist([a,b,c],eps),[a])
            self.assertEqual(regular_if_close(d,[a,b,c],eps),a)
        with self.assertRaises(ValueError):
            uncertainty([])
