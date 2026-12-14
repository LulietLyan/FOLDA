import unittest
from folda.intervals import cover, visible
from folda.placement import place, validate


class PlacementTest(unittest.TestCase):
    def test_tail_and_layout_limit(self):
        for g in (1,4,8):
            for t in (1,13,33,127,128,256,349):
                tiles = cover(visible(t,g,16384),16384,128)
                for opt in ({},{"early":True},{"producer":True},{"stripe":32},
                            {"byte_limit":2**20,"early":True}):
                    ops,slots = place(tiles,**opt)
                    writes = []
                    for op,i,first,rows in ops:
                        if op=="value":
                            tile = tiles[i]
                            writes.extend(range(tile.start+first,tile.start+first+rows))
                            self.assertEqual(first%16,0)
                            if "byte_limit" in opt:
                                self.assertLessEqual(((rows+15)//16*16)*(tile.hi-tile.lo)*4,2**20)
                    self.assertEqual(writes,list(range(t*g)))
                    self.assertLess(max(max(pair) for pair in slots),3 if opt.get("producer") else 2)

    def test_invalid_retiming(self):
        tiles = cover(visible(128,4,1024),1024,128)
        for opts in ({"producer":True,"early":True},{"stripe":13},{"byte_limit":12}):
            with self.assertRaises(ValueError):
                place(tiles,**opts)
        ops,slots = place(tiles,early=True)
        for broken in (ops[:-1],[op for op in ops if op[0]!="join"]):
            with self.assertRaises(ValueError):
                validate(tiles,broken,slots)
        with self.assertRaises(ValueError):
            validate(tiles,ops,[(0,0)]*len(tiles))

    def test_order(self):
        tiles = cover(visible(64,4,512),512,128)
        ops,_ = place(tiles,early=True)
        self.assertEqual([op[:2] for op in ops],[
            ("score",0),("softmax",0),("score",1),("softmax",1),
            ("join",0),("value",0),("join",1),("value",1)])
