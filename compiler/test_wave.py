from itertools import permutations, product
import unittest
from folda.wave import Task, schedule, row_frontier
from folda.row_graph import projections, attention
from folda.intervals import visible
from folda.placement import place


class WaveTest(unittest.TestCase):
    def test_row_frontier(self):
        for rows in range(1, 6):
            bounds = [(first, stop) for stop in range(1, rows+1) for first in range(stop)]
            for left, right in product(bounds, repeat=2):
                reads = [('left', *left), ('right', *right)]
                expected = sorted((name, row) for name, first, stop in reads
                                  for row in range(first, stop))
                for stripe in range(1, rows+2):
                    stream = row_frontier(rows, reads, stripe)
                    full = row_frontier(rows, reads, stripe, partial=False)
                    ready, actual, calls = 0, [], []
                    for key, first, stop in stream:
                        if key is None:
                            self.assertGreater(stop, ready)
                            ready = stop
                        else:
                            self.assertEqual(stop, ready)
                            self.assertLessEqual(stop-first, stripe)
                            actual.extend((key, row) for row in range(first, stop))
                            calls.append((key, first, stop))
                    self.assertEqual(ready, rows)
                    self.assertEqual(sorted(actual), expected)
                    self.assertEqual(full, [(None, 0, rows), *calls])
                    self.assertEqual(len(stream)-len(calls), len({rows, *(call[2] for call in calls)}))

    def test_row_frontier_invalid(self):
        self.assertEqual(row_frontier(7, [], 4), [(None, 0, 7)])
        for read in [(None, 0, 1), ('read', -1, 4), ('read', 1, 1), ('read', 0, 8)]:
            with self.assertRaises(ValueError):
                row_frontier(7, [read], 4)
        with self.assertRaises(ValueError):
            row_frontier(7, [], 0)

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

    def test_direct_consumers(self):
        for tokens, group, window in [(7, 3, 0), (391, 2, 93)]:
            spans = visible(tokens, group, 512, window)
            for stripe in (16, 128):
                for ahead in (0, 1):
                    args = spans, 512, 128, stripe, ahead
                    packed, tiles, steps, _ = attention(*args)
                    plan, direct_tiles, events, offsets = attention(*args, direct=True)
                    self.assertEqual((direct_tiles, events), (tiles, steps))
                    self.assertEqual(plan.ranges, {key: value for key, value in packed.ranges.items()
                                                   if key[1] == 0})
                    self.assertLess(plan.peak, packed.peak)
                    for (_, index, _, _), (raw, dst) in zip(events, offsets):
                        self.assertEqual(raw, dst)
                        self.assertLessEqual(4*(raw+tiles[index].area), plan.extent)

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

    def test_recent_release(self):
        from folda.lifetime import color
        for ends in product(*[range(i, 6) for i in range(5)]):
            ranges = {i: (i, ends[i]) for i in reversed(range(5))}
            peak = max(sum(i <= t <= end for i, end in enumerate(ends)) for t in range(6))
            for recent in (False, True):
                slots = color(ranges, recent=recent)
                self.assertEqual(len(set(slots.values())), peak)
                released = {}
                for i, s in slots.items():
                    free = [a for a, last in released.items() if last < i]
                    if free:
                        expected = min(free, key=lambda a: (-released[a] if recent else 0, a))
                        self.assertEqual(s, expected)
                    else:
                        self.assertNotIn(s, released)
                    released[s] = ends[i]

    def test_early_scores(self):
        from folda.lifetime import color
        spans = visible(448, 8, 16384)
        p, tiles, steps, _ = attention(spans, 16384, 128, 16, 1, advance=range(2, 28, 4))
        ranges = {i: p.ranges[i, 0, 0] for i in range(len(tiles))}
        self.assertEqual([i for op,i,_,_ in steps if op == 0], list(range(28)))
        self.assertEqual([i for i in range(2,28) if ranges[i][0] <= ranges[i-2][1]],
                         list(range(2,28,4)))
        for recent in (False, True):
            slots = color(ranges, recent=recent)
            self.assertEqual(len(set(slots.values())), 3)
            for i in range(2,28):
                if recent:
                    self.assertEqual(slots[i] == slots[i-2], i % 4 != 2)
