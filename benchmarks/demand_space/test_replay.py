"""Seeded replay must preserve the graph and both FP32 inputs."""
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import torch
    import numpy
except ImportError:
    torch = None


@unittest.skipUnless(torch is not None, "requires PyTorch and NumPy")
class ReplayTest(unittest.TestCase):
    def test_masks_input_and_timing(self):
        from fixtures import digest, load_inputs
        from run import bench, fx, Readouts
        case = ("two",4,16)
        seed = 123
        with torch.inference_mode(), TemporaryDirectory() as tmp:
            folder = Path(tmp)
            torch.manual_seed(seed)
            gm = fx.symbolic_trace(Readouts(case[2],case[0]).eval())
            state = [v for _,v in sorted(gm.state_dict().items())]
            data = torch.arange(128,dtype=torch.float32).view(2,4,16)/128
            paths = []
            for t in data:
                paths.append(folder/(digest([t])+".f32"))
                paths[-1].write_bytes(t.numpy().tobytes())
            with (folder/"fixtures.csv").open("w",newline="") as f:
                w = csv.writer(f)
                w.writerow(["suite","seed","kind","m","k","coefficients","pilot","input"])
                w.writerow(["vectors",seed,*case,digest(state),*(p.stem for p in paths)])
            actual = load_inputs(folder,gm,seed,case)
            self.assertTrue(torch.equal(actual,data))
            with patch.dict(os.environ,{"FOLDA_FIXTURES":tmp}):
                result = bench(case,seed,True)
                self.assertEqual(len(result["candidates"]),45)
                self.assertEqual(len(result["rounds"]),18)
            paths[1].write_bytes(paths[0].read_bytes())
            with self.assertRaisesRegex(ValueError,"checksum"):
                load_inputs(folder,gm,seed,case)
            gm.fc.bias.zero_()
            with self.assertRaisesRegex(ValueError,"weights"):
                load_inputs(folder,gm,seed,case)


if __name__=="__main__":
    unittest.main()
