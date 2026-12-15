"""Independent probe trial. Both selectors have four quality checks per method."""
import ctypes as ct
import json
from pathlib import Path
import sys

import torch

from conditioning import inverse_probe
from heldout import CASES, run
from screen import Call, Case, MODES


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    lib = ct.CDLL(str(Path("kernel.so").resolve()))
    lib.run.argtypes = [ct.POINTER(Call), ct.c_int]
    lib.run.restype = None
    assert lib.single_thread()
    MODES.update(root=6, spectral=6, mixed=7)
    for key in ("unfused", "unit", "paired32"):
        MODES.pop(key)
    seed = int(sys.argv[1])
    cases = dict(CASES, shift=CASES["fresh"],
                 short=Case(72, 48, 1792, 32, "continuous", 0, 1/64),
                 odd=Case(91, 96, 3073, 56, "continuous", 48, 1/64),
                 transfer=Case(129, 72, 2560, 40, "continuous", 36, 1/64),
                 rare=Case(129, 72, 2560, 40, "continuous", 36, 1/64))
    for name, case in cases.items():
        result = run(lib, name, case, seed, inverse_probe)
        with Path("raw", f"{name}-{seed}.json").open("x") as output:
            json.dump(result, output, allow_nan=False, indent=1)
        print(name, seed, result["policies"], flush=True)
