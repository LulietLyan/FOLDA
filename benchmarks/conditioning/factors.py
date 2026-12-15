"""Post-hoc comparison against one-GEMM square roots, using fresh weights and inputs."""
import ctypes as ct
import json
from pathlib import Path
import sys

import torch

from heldout import CASES, run
from screen import Call, MODES


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    lib = ct.CDLL(str(Path("kernel.so").resolve()))
    lib.run.argtypes = [ct.POINTER(Call), ct.c_int]
    lib.run.restype = None
    assert lib.single_thread()
    MODES.update(root=6, spectral=6, mixed=7)
    seed = int(sys.argv[1])
    for name, case in CASES.items():
        result = run(lib, name, case, seed)
        with Path("raw", f"{name}-{seed}.json").open("x") as output:
            json.dump(result, output, allow_nan=False, indent=1)
        print(name, seed, result["selected"], [key for key, row in result["methods"].items() if row["valid"]], flush=True)
