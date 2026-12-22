import unittest
from folda import compile, SwiGLU


class DecodeTests(unittest.TestCase):
    op = SwiGLU("test",1024,3072)

    def test_gate_scope(self):
        for label in ("stream","tile"):
            for fuse in (True,False):
                code,meta=compile(self.op, options=dict(vector=label,tasks=8,fuse_gate=fuse))
                self.assertEqual(meta["stages"],["graph","vector","cpp"])
                self.assertEqual(code.count("folda::project<"),1 if fuse else 3)
                self.assertEqual(code.count("gate_rows("),0 if fuse else 1)
                self.assertEqual(code.count("folda::gated<"),int(fuse))
                self.assertIn("if(m!=1)",code)
                self.assertNotIn("prepare",meta)

    def test_weights(self):
        _,a=compile(self.op,options=dict(vector="tile",panel=True,tasks=4))
        _,b=compile(self.op,options=dict(projection="sme64",panel=True,handoff="reverse"))
        for k in ["prepare","prepare_down","weight_floats","down_weight_floats"]:
            self.assertEqual(a[k],b[k])

    def test_blas(self):
        code,_=compile(self.op,options=dict(vector="blas",library="accelerate"))
        self.assertEqual(code.count("folda::gemv("),3)

    def test_switch(self):
        from arm_cpu.switch import dispatch
        _,one=compile(self.op,options=dict(vector="tile",panel=True,tasks=8))
        _,many=compile(SwiGLU("prefill",1024,3072),options=dict(
            projection="sme64",panel=True,handoff="reverse"))
        code,meta=dispatch("switcher",one,many)
        self.assertIn("if(m==1)kernel_test",code)
        self.assertEqual(meta["x_stride"],1024)
        for bad in (dict(one,prepare="other"),dict(one,width=512),dict(one,rows=4)):
            with self.assertRaises(ValueError):
                dispatch("switcher",bad,many)

    def test_invalid(self):
        for options in (dict(vector="bad"),dict(vector="stream",tasks=True),
                        dict(vector="stream",panel=True),dict(vector="tile",pad=4),
                        dict(fuse_gate=True),dict(tasks=4),dict(vector="blas",tasks=2),
                        dict(vector="blas",library="maxmul"),dict(vector="tile",handoff="reverse")):
            with self.assertRaises(ValueError):
                compile(self.op,options=options)
        with self.assertRaises(ValueError):
            compile(SwiGLU("tiny",64,64),options=dict(vector="tile",tasks=4))


if __name__=="__main__":
    unittest.main()
