from itertools import product
import random
import unittest
from folda.intervals import cover, live_cover, peak, pipeline_cover, schedule, visible


class Intervals(unittest.TestCase):
    def test_mask(self):
        spans = visible(3,2,128,32)
        self.assertEqual(spans, [(94,126)]*2+[(95,127)]*2+[(96,128)]*2)
        t, = cover(spans,128)
        self.assertEqual((t.lo,t.hi,t.rows,t.area), (64,128,6,1024))
        for bad in [[(4,4)], [(0,129)], [(-1,1)], []]:
            with self.assertRaises(ValueError):
                cover(bad,128)

    def test_optimality_against_all_cuts(self):
        rng = random.Random(15)
        for _ in range(40):
            spans = []
            for _ in range(6):
                l = rng.randrange(190)
                spans.extend([(l,rng.randrange(l+1,257))]*16)
            spans = spans[:-5]
            budget = rng.randrange(2,20)*1024
            penalty = rng.randrange(8192)
            def cost(tiles):
                return sum(t.area+penalty for t in tiles)
            def pipe_cost(tiles):
                cells = [0]+[t.area*64 for t in tiles]+[0]
                wait = 0
                for i,t in enumerate(tiles,1):
                    useful = sum(h-l for l,h in spans[t.start:t.start+t.rows])
                    wait += max(0,192*useful-cells[i-1]-cells[i+1])
                return 2*sum(cells)+128*penalty*len(tiles)+wait
            pipe_choices = []
            choices = []
            for cuts in product((0,1),repeat=5):
                boundaries = [0]+[16*(i+1) for i,c in enumerate(cuts) if c]+[len(spans)]
                if any(b-a>64 for a,b in zip(boundaries,boundaries[1:])):
                    continue
                trial = []
                for a,b in zip(boundaries,boundaries[1:]):
                    t = cover(spans[a:b],256)[0]
                    trial.append(type(t)(a,b-a,t.lo,t.hi))
                if peak(trial)<=budget:
                    choices.append(cost(trial))
                    pipe_choices.append(pipe_cost(trial))
            if choices:
                plan = live_cover(spans,256,64,budget,penalty)
                self.assertEqual(cost(plan), min(choices))
                other = pipeline_cover(spans,256,64,64,budget,penalty)
                self.assertLessEqual(peak(other),budget)
                self.assertEqual(pipe_cost(other),min(pipe_choices))
                self.assertLessEqual(peak(plan),budget)
                self.assertEqual(sum(t.rows for t in plan),len(spans))
            else:
                with self.assertRaises(ValueError):
                    live_cover(spans,256,64,budget,penalty)

    def test_schedule(self):
        for n in (1,2,3,8):
            for pipeline in (False,True):
                live = {}
                pending = None
                output = []
                for action,i,slot in schedule(range(n),pipeline):
                    if action=="score":
                        self.assertNotIn(slot,live)
                        live[slot] = (i,"score")
                    elif action=="softmax":
                        self.assertIsNone(pending)
                        self.assertEqual(live[slot],(i,"score"))
                        pending = i
                    elif action=="join":
                        self.assertEqual(pending,i)
                        pending = None
                        live[slot] = (i,"ready")
                    else:
                        self.assertEqual(live.pop(slot),(i,"ready"))
                        output.append(i)
                self.assertEqual(output,list(range(n)))
                self.assertFalse(live)
                self.assertIsNone(pending)
