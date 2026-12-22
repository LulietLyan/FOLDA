import unittest
from arm_cpu.driver import compile
from arm_cpu.backend import CPUTarget
from arm_cpu.lowering import SwiGLU


class CompilerTests(unittest.TestCase):
    op = SwiGLU("example", 1024, 3072)

    def test_stages(self):
        for library in ("self","accelerate","mpgemm","maxmul"):
            for path,count in (("separate",3),("joined",2),("repack",2)):
                code,meta=compile(self.op,options={"projection":path,"library":library})
                self.assertEqual(meta["stages"],["graph","schedule","cpp"])
                self.assertEqual(code.count("mm_"+library+"("),count)
                self.assertEqual(meta["matmuls"],count)
                self.assertEqual("join_weights(" in code,path=="repack")
                self.assertLess(code.index("gate_rows"),code.rindex("mm_"))

    def test_self_is_the_default_native_path(self):
        code, meta = compile(self.op)
        self.assertEqual(meta["library"], "self")
        self.assertEqual(code.count("mm_self("), 3)
        self.assertNotIn("cblas_", code)

    def test_invalid(self):
        for opts in ({"unknown":1},{"library":"not_a_library"},{"projection":"unknown"}):
            with self.assertRaises(ValueError):
                compile(self.op,options=opts)
        for args in [("x", 0, 64),("x",64,67),("x",65536,65536),("a()",64,64)]:
            with self.assertRaises(ValueError):
                compile(SwiGLU(*args))
        with self.assertRaises(ValueError):
            compile(self.op,target=CPUTarget("x86_64","linux"))


if __name__=="__main__":
    unittest.main()
