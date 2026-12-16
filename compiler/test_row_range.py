"""Independent oracles for integer attention tiling."""
import itertools
import random
import unittest

from folda.row_range import Domain,price,score,optimize,regular,probes,finalists


def reference(d,rates):
    """Explicitly price each legal predecessor without residue grouping."""
    v,rows,a,b,c,pad,tail,edge = price(rates)
    costs = [0]
    parent = [None]
    legal = 0
    for j in range(1,d.rows+1):
        w = min(d.tokens,((j+d.tile*d.heads-1)//(d.tile*d.heads))*d.tile)
        choices = []
        for i in range(j-1,-1,-1):
            h = j-i
            if h*w>d.slot:
                break
            legal += 1
            y = h+(-h)%d.tile
            extra = edge*((i==0)+(j==d.rows))
            choices.append((costs[i]+a+w*(b+(c+extra)*h+pad*y+tail*(y!=h)),i))
        cost,prev = min(choices)
        costs.append(cost)
        parent.append(prev)
    j = d.rows
    cuts = []
    while j:
        cuts.append(j)
        j = parent[j]
    costs[-1] += rows*d.rows+v*sum(1+i//d.heads for i in range(d.rows))
    return costs[-1],tuple(reversed(cuts)),legal


class IntegerPartitions(unittest.TestCase):
    def test_all_partitions(self):
        rng = random.Random(347)
        for n in range(1,12):
            d = Domain(n,1,3,3*n)
            rates = [rng.random() for _ in range(8)]
            possible = []
            for bits in itertools.product((0,1),repeat=n-1):
                cuts = tuple(i+1 for i,b in enumerate(bits) if b)+(n,)
                if all((j-i)*d.width(j)<=d.slot for i,j in zip((0,)+cuts,cuts)):
                    possible.append(score(d,cuts,rates))
            self.assertEqual(optimize(d,rates)["ticks"],min(possible))

    def test_arbitrary_tails_budgets_and_ties(self):
        rng = random.Random(1771)
        for t in (1,2,3,5,8,16,32,64,128):
            for _ in range(25):
                n = rng.randint(1,56)
                d = Domain(n,rng.randint(1,5),t,n*rng.randint(1,n*3)+rng.randrange(n))
                rates = [rng.randrange(4) for _ in range(8)]
                p = optimize(d,rates)
                self.assertEqual((p["ticks"],p["cuts"],p["edges"]),reference(d,rates))
                equal = regular(d,rates)
                heights = [h for h in range(1,d.rows+1)
                           if all((j-i)*d.width(j)<=d.slot for i,j in
                                  zip((0,)+d.uniform(h),d.uniform(h)))]
                self.assertEqual(list(d.feasible_heights()),heights)
                self.assertEqual((equal["ticks"],equal["height"]),
                                 min((score(d,d.uniform(h),rates),h) for h in heights))
                self.assertLessEqual(p["ticks"],equal["ticks"])

    def test_portable_nomination(self):
        # Identical hardware capabilities and calibration yield identical schedules.
        # Only the supplied price vector can change the ordering of execution modes.
        for t in (4,8,16,32,64):
            for heads in (1,3,4,7):
                d = Domain(37,heads,t,900)
                rates = [[0,0,800,50,1,1,1,0],[0,1,80,3,1,3,2,0]]
                self.assertTrue(set(probes(d))<=set(d.feasible_heights()))
                plans = finalists(d,rates)
                self.assertEqual(plans,finalists(d,rates))
                self.assertTrue(2<=len(plans)<=4)
                self.assertEqual({p["pipeline"] for p in plans},{0,1})
                self.assertEqual(len({(p["pipeline"],p["cuts"]) for p in plans}),len(plans))
                swapped = finalists(d,rates[::-1])
                for p in plans:
                    self.assertEqual(p["ticks"],score(d,p["cuts"],rates[p["pipeline"]]))
                    self.assertTrue(any(q["cuts"]==p["cuts"] and q["ticks"]==p["ticks"]
                                        and q["pipeline"]!=p["pipeline"] for q in swapped))

    def test_not_a_grid(self):
        d = Domain(23,3,8,23*7)
        rates = [0,0,1000,40,1,0,0,0]
        p = optimize(d,rates)
        self.assertTrue(any(j%8 for j in p["cuts"][:-1]))
        self.assertLess(p["ticks"],regular(d,rates)["ticks"])

    def test_queue_and_buffer_lifetimes(self):
        for d in (Domain(71,3,8,400),Domain(129,4,32,4097),Domain(11,1,16,121)):
            cuts = optimize(d,[1,2,3,4,5,6,7,8])["cuts"]
            for p in (0,1):
                plan = d.lower(cuts,p)
                self.assertLessEqual(plan["extent"],4*d.slot*(1+p))
                states = [0]*len(cuts)
                active = {}
                for op,i,first,n,base in plan["steps"]:
                    self.assertEqual(op,states[i])
                    states[i] += 1
                    start,rows,lo,hi = plan["tiles"][i]
                    self.assertEqual(n,rows)
                    self.assertGreaterEqual(hi,(start+n-1)//d.heads+1)
                    self.assertLessEqual(hi,d.tokens)
                    top = base+n*hi
                    self.assertLessEqual(top*4,plan["extent"])
                    if not op:
                        self.assertTrue(all(y<=base or top<=x for x,y in active.values()))
                        active[i] = (base,top)
                    self.assertEqual(active[i],(base,top))
                    if op==3:
                        del active[i]
                self.assertEqual(states,[4]*len(cuts))
                self.assertFalse(active)

    def test_invalid_domains(self):
        with self.assertRaises(ValueError):
            Domain(128,4,8,127)
        d = Domain(7,2,3,14)
        for cuts in ((0,14),(1,),(2,2,14),(1,15),(14,),()):
            with self.assertRaises(ValueError):
                d.lower(cuts,True)
        for bad in (float("inf"),float("nan"),-1.):
            with self.assertRaises(ValueError):
                optimize(d,[bad]*8)
