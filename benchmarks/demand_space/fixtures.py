"""Recreate seeded fixtures separately from timing and compare byte hashes."""
import csv
import hashlib
from pathlib import Path
import sys

import torch


def digest(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_inputs(folder, gm, seed, case):
    kind,m,k = case
    with (folder/"fixtures.csv").open() as f:
        row, = [r for r in csv.DictReader(f) if r["suite"]=="vectors"
                and (r["kind"],int(r["m"]),int(r["k"]),int(r["seed"]))==(kind,m,k,seed)]
    state = [v for _,v in sorted(gm.state_dict().items())]
    if digest(state)!=row["coefficients"]:
        raise ValueError("weights differ from the source run")
    data = torch.empty((2,m,k),dtype=torch.float32)
    for dest,name in zip(data,("pilot","input")):
        path = folder/(row[name]+".f32")
        if path.stat().st_size!=4*m*k:
            raise ValueError("fixture size")
        dest.copy_(torch.from_file(str(path),size=m*k,dtype=torch.float32).view(m,k))
        if digest([dest])!=row[name]:
            raise ValueError("fixture checksum")
    return data


def main(save=None):
    from run import CASES, VECTOR_CASES, Readouts, fx
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["suite","seed","kind","m","k","coefficients","pilot","input"])
    for suite, seeds, cases in (
        ("base", [16519,16573,16603,16649,16703], CASES),
        ("vectors", [17207,17231,17257,17299,17321], VECTOR_CASES),
    ):
        for seed in seeds:
            for kind,m,k in cases:
                torch.manual_seed(seed)
                gm = fx.symbolic_trace(Readouts(k,kind).eval())
                pilot,x = torch.randn(2,m,k)
                state = [v for _,v in sorted(gm.state_dict().items())]
                out.writerow([suite,seed,kind,m,k,digest(state),digest([pilot]),digest([x])])
                if save and suite=="vectors":
                    for t in (pilot,x):
                        path = save/(digest([t])+".f32")
                        if not path.exists():
                            path.write_bytes(t.numpy().tobytes())


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        main(Path(sys.argv[1]) if len(sys.argv)==2 else None)
