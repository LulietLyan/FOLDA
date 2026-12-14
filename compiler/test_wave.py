from itertools import permutations, product
import unittest
from folda.wave import Task, schedule
from folda.row_graph import projections, attention
from folda.intervals import visible
from folda.placement import place


class WaveTest(unittest.TestCase):
    def test_exhaustive(self):
        # All ordered-edge DAGs on four vertices, all async subsets. Compare
        # with an independent enumeration of every valid sequential order.
        edges = [(i, j) for j in range(4) for i in range(j)]
        for flags in product((0, 1), repeat=len(edges)):
            arc = [e for e, keep in zip(edges, flags) if keep]
            legal = {p for p in permutations(range(4))
                     if all(p.index(i) < p.index(j) for i, j in arc)}
            for mask in range(16):
                tasks = [Task(i, 3-i, tuple(u for u, v in arc if v == i),
                              (1+i)*64, bool(mask & (1 << i))) for i in range(4)]
                for ahead in (0, 1, 2):
                    plan = schedule(reversed(tasks), ahead, {2: 1}, compact=True)
                    issue = {v: i for i, (v, wait) in enumerate(plan.steps) if not wait}
                    finish = {v: i for i, (v, _) in enumerate(plan.steps)}
                    self.assertIn(tuple(issue), legal)
                    for u, v in arc:
                        self.assertLess(finish[u], issue[v])
                    expected = {i: (issue[i], max([finish[i]] + [
                        finish[v] for u, v in arc if u == i])) for i in issue}
                    self.assertEqual(plan.ranges, expected)
                    for t in range(len(plan.steps)):
                        address = []
                        for v, (lo, hi) in expected.items():
                            if lo <= t <= hi:
                                a = plan.offsets[v]
                                address.extend(range(a, a+tasks[v].size, 64))
                        self.assertEqual(len(address), len(set(address)))
                        self.assertLess(max(address), plan.extent//64*64)

    def test_project(self):
        unit = 16 * 64 * 4
        for lag, slots in [(0, 1), (1, 2), (2, 3), (3, 4)]:
            p, _ = projections(64, 64, 3, 16, lags=(0, 0, lag))
            self.assertEqual(p.peak, slots * unit)
            self.assertEqual(p.extent, p.peak)
        p, _ = projections(64, 64, 3, 16, reuse=False)
        self.assertEqual((p.peak, p.extent), (unit, 4*unit))
        with self.assertRaises(ValueError):
            projections(64, 64, 3, 16, True, 1, budget=unit)
        p, steps = projections(80, 64, 3, 32, True, 1)
        self.assertEqual([s[0] for s in steps[:6]], [-1, -1, -2, 0, 1, 2])
        self.assertEqual(p.extent, 4*unit)
        self.assertEqual(steps[-1][2], 16)
        with self.assertRaisesRegex(ValueError, "descriptor"):
            projections(64, 64, 3, 16, True, 1, (1, 1, 1))

    def test_attention(self):
        for t, g, k, w in [(1, 3, 64, 0), (127, 4, 256, 76), (371, 1, 512, 0)]:
            spans = visible(t, g, k, w)
            p, tiles, steps, offsets = attention(spans, k, 128, 16, 1)
            old, _ = place(tiles, 16, early=True)
            ops = ["score", "softmax", "join", "value"]
            self.assertEqual([(ops[o], i, r, m) for o, i, r, m in steps], old)
            for (op, i, r, m), (raw, tmp) in zip(steps, offsets):
                self.assertEqual(p.offsets[i, 1, 0], 4*raw)
                if op == 3:
                    size = 16*(tiles[i].hi-tiles[i].lo)
                    self.assertTrue(raw+tiles[i].area <= tmp or tmp+size <= raw)
                    self.assertLessEqual((tmp+size)*4, p.extent)

    def test_invalid(self):
        a = Task("a", 0, size=64)
        b = Task("b", 1, ("a",), 64, inplace=True)
        for graph in ([a, a], [b], [a, b, Task("c", 0, ("a",))],
                      [Task("a", 0, ("b",), 64), b], [a, Task("b", 0, ("a",), 8, inplace=True)]):
            with self.assertRaises(ValueError):
                schedule(graph)

    def test_fit(self):
        from folda.wave import fit
        spans = visible(512, 8, 16384)
        p, *_ = attention(spans, 16384, 128, 16, 1)
        q, *_ = attention(spans, 16384, 128, 16, 1, compact=True)
        self.assertEqual(p.steps, q.steps)
        self.assertGreater(p.extent, q.extent)
        self.assertEqual(q.extent, q.peak)
        def build(b, a):
            return projections(128, 1024, 3, b, vector=True, ahead=a)
        self.assertEqual(fit(build, (16, 32, 64), 32*4096)[:2], (16, 1))
        self.assertEqual(fit(build, (16, 32, 64), 16*4096)[:2], (16, 0))
        with self.assertRaises(ValueError):
            fit(build, (16, 32), 1024)
