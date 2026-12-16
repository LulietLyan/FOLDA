import itertools
import random
import unittest

from folda.pipeline import Piece, materialize, solve


class PipelineTests(unittest.TestCase):
    def test_oracle(self):
        rng = random.Random(781)
        for n in range(1, 7):
            choices = {(i, j): Piece(i, j, rng.randint(1, 6), *(rng.randrange(8) for _ in range(3)))
                       for i in range(n) for j in range(i+1, n+1)}
            plans = []
            for cuts in itertools.product([False, True], repeat=n-1):
                ends = [0]+[i+1 for i, cut in enumerate(cuts) if cut]+[n]
                pieces = [choices[i, j] for i, j in zip(ends, ends[1:])]
                for flags in itertools.product([False, True], repeat=len(pieces)-1):
                    plan = materialize(pieces, (False, *flags))
                    self.check_events(plan)
                    plans.append(plan)
            for cap in range(1, 13):
                for mode in ("joint", "overlap", "serial"):
                    valid = [p.time for p in plans if p.extent <= cap and
                             (mode == "joint" or all(f == (mode == "overlap") for f in p.overlap[1:]))]
                    if valid:
                        self.assertEqual(solve(n, choices.values(), cap, mode=mode).time, min(valid))
                    else:
                        with self.assertRaises(ValueError):
                            solve(n, choices.values(), cap, mode=mode)

    def check_events(self, plan):
        active = {}
        worker = None
        now = peak = 0
        for event, i in plan.events():
            piece = plan.pieces[i]
            if event == "produce":
                lo, hi = plan.offsets[i], plan.offsets[i]+piece.size
                self.assertTrue(0 <= lo < hi <= plan.extent)
                self.assertTrue(all(end <= lo or hi <= start for start, end in active.values()))
                active[i] = lo, hi
                peak = max(peak, sum(b-a for a,b in active.values()))
                now += piece.produce
            elif event == "submit":
                self.assertIsNone(worker)
                worker = i, now+piece.transform
            elif event == "wait":
                self.assertEqual(worker[0], i)
                now = max(now, worker[1])
                worker = None
            else:
                self.assertTrue(worker is None or worker[0] != i)
                now += piece.consume
                del active[i]
        self.assertEqual((now, peak, worker, active), (plan.time, plan.extent, None, {}))

    def test_mixed_beats_both_uniform_policies(self):
        choices = [Piece(0,1,3,1,8,2), Piece(1,2,3,7,2,1), Piece(2,3,5,1,2,1),
                   Piece(2,3,3,7,7,7)]
        plan = solve(3, choices, 6)
        self.assertEqual(plan.overlap, (False, True, False))
        for mode in ("serial","overlap"):
            self.assertLess(plan.time, solve(3, choices, 6, mode=mode).time)

    def test_invalid(self):
        for bad in [Piece(0,1,-1,1,2,3), Piece(0,2,1,1,2,3), Piece(0,1,1,1,-1,1)]:
            with self.assertRaises(ValueError):
                solve(1, [bad], 4)
        with self.assertRaises(ValueError):
            materialize([Piece(1,2,3,1,2,3)], [False])
