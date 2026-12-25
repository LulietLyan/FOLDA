"""On-device test of the loaded Arm plugins, including tails and changing SVL guards."""
from types import SimpleNamespace
from joint_profile import environment, Statistics, operator
import torch


def run(engines):
    torch.manual_seed(691)
    step = 4*getattr(engines,"lanes",8)
    calls = 0
    for q in range(1,9):
        for w in range(1,q+1):
            for m,k in ((3,step+7),(16,step*3)):
                x = torch.randint(-8,9,(m,k)).float()/8
                e = torch.randint(-8,9,(w,k)).double()/8
                e[:,:w] = torch.eye(w,dtype=torch.double)
                d = torch.cat([torch.eye(w,dtype=torch.double),torch.randint(-3,4,(q-w,w)).double()])
                p = torch.cat([d@e,torch.randint(-3,4,(q,1)).double()],dim=1)
                module = Statistics(p,tuple(bool(i%2) for i in range(q)),None).eval()
                proof = SimpleNamespace(width=w,selected=tuple(range(w)),decoder=d.tolist())
                for rule in engines.rules:
                    if not rule.accepts(m,k,q,w):
                        continue
                    fn = operator(module,proof,w,rule.name,engines)
                    torch.testing.assert_close(fn(x),module(x),rtol=0,atol=0)
                    calls+=1
                    if rule.name.startswith("pack"):
                        fn.desc[0,0] *= 2
                        try:
                            fn(x)
                        except RuntimeError:
                            pass
                        else:
                            raise AssertionError("incompatible packing accepted")
    print("verified",calls,"forwards",[k.name for k in engines.rules])


if __name__=="__main__":
    _,engines = environment()
    with torch.inference_mode():
        run(engines)
