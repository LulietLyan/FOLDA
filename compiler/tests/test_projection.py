import unittest
from arm_cpu.driver import compile
from arm_cpu.lowering import SwiGLU


class ProjectionTests(unittest.TestCase):
    op = SwiGLU("unit",128,192)

    def test_tiles(self):
        for kind,tiles,passes in (("sme32",2,12), ("sme64",4,6), ("paired",4,6)):
            for packed in (True,False):
                for loop in ("rows","columns"):
                    src,meta = compile(self.op,options=dict(
                        projection=kind,panel=packed,loop=loop,library="self"))
                    self.assertEqual(meta["stages"],["graph","tiles","cpp"])
                    self.assertEqual(meta["za_tiles"],tiles)
                    self.assertEqual(meta["x_passes"],passes)
                    self.assertEqual(meta["x_stride"],128)
                    self.assertEqual(meta["weight_floats"],2*128*192 if packed else 0)
                    self.assertEqual(src.count("pack_input<D>"),1)
                    self.assertEqual(src.count("svmopa_"),4*tiles*(1 if kind=="paired" else 2))
                    self.assertEqual(src.index("for(int j=")<src.index("for(int i="),loop=="columns")
                    self.assertIn("work+m*R+(i+r)*R+j+",src)
                    self.assertLess(src.index("gate_rows"),src.index("mm_self"))

    def test_padding(self):
        for kind,calls in (("separate",2),("joined",1)):
            src,meta = compile(self.op,options=dict(projection=kind,pad=32,library="accelerate"))
            self.assertEqual(src.count("cblas_sgemm"),calls)
            self.assertEqual(meta["weight_floats"],128*(384+32*calls))
            self.assertIn(f",{384//calls+32},0,",src)

    def test_handoff(self):
        for kind in ("sme64","paired","sme32"):
            for layout in ("reverse","vertical","repack"):
                code,meta=compile(self.op,options=dict(
                    projection=kind,panel=True,handoff=layout))
                self.assertEqual(meta["prepare_down"],"prepare_down<128,192>")
                self.assertEqual(meta["down_weight_floats"],128*192)
                self.assertEqual("svst1_ver_za32" in code,layout=="vertical")
                self.assertEqual("pg,pg,svget4_f32" in code or "pg,pg,svget2_f32" in code,
                                 layout=="reverse")
                self.assertEqual("down64<D,R,true>" in code,layout!="repack")
                self.assertIn("pack_input<D>(valid,x",code)
                self.assertNotIn("mm_accelerate",code)

    def test_index_map(self):
        # For any token row i and channel j the producer and packed down
        # kernel must agree on one physical address, including partial tiles.
        for m in (1,15,16,17,47):
            r=192
            slots=set()
            for i in range(m):
                for j in range(r):
                    address=(i//16)*16*r+(j//16*16+j%16)*16+i%16
                    self.assertEqual(address,((i//16)*r+j)*16+i%16)
                    slots.add(address)
            self.assertEqual(len(slots),m*r)
            self.assertLess(max(slots),(m+15)//16*16*r)

    def test_invalid(self):
        for opts in [dict(panel=1),dict(panel=True),dict(loop="rows"),dict(loop="swap"),
                     dict(pad=-1),dict(pad=1.0),dict(pad=1,library="maxmul"),
                     dict(pad=1,projection="paired"),dict(pad=2**31),dict(handoff="reverse"),
                     dict(handoff="direct",panel=True,projection="paired"),
                     dict(handoff="vertical",library="maxmul",panel=True,projection="sme64")]:
            with self.assertRaises(ValueError):
                compile(self.op,options=opts)


if __name__=="__main__":
    unittest.main()
