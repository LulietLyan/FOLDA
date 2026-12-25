"""On-device scalar-oracle, remainder and descriptor checks for the M4 build."""
import sys

import torch
from folda.demand import Statistics
from folda.demand_groups import ReadoutSearch
from folda.readout_tiles import Kernels, candidates


def run(lib):
    assert set(lib.modes)=={"sme1","sme2","neon1","neon2"}
    checks = 0
    seen = set()
    torch.manual_seed(771)
    def random(m,n):
        return torch.randint(-7,8,(m,n)).double()/8
    def cases():
        for q in range(1,7):
            for r in range(q+1):
                # Odd tail and an odd number of input rows.
                p = random(q,151)
                p[r:] = random(q-r,r) @ p[:r]
                yield p
        for r in range(1,7):
            p = random(6,64)
            p[r:] = random(6-r,r) @ p[:r]
            yield torch.cat([p,0*p,p,random(6,64),p],1)
        # Ten distinct decoder columns fit one row only.
        a = random(1,64)
        blocks = [torch.cat([a,i*a]) for i in range(1,11)]
        yield torch.cat(blocks+blocks,1)
    for p in cases():
        q,k = p.shape
        packed = torch.cat([p,random(q,1)],1)
        mod = Statistics(packed,tuple(i%2==0 for i in range(q)),None).eval()
        s = ReadoutSearch(mod)
        programs = list(candidates(s,lib))
        for key,fn,plan in programs:
            seen.add(key)
            for m in (1,2,5):
                x = random(m,k).float()
                if m==5:
                    x[0,1::2] = -x[0,:k//2*2:2]
                y = fn(x)
                # Small signed dyadics make every input and reference exact.
                ref = mod(x)
                torch.testing.assert_close(y,ref,rtol=0,atol=0)
                checks += 1
            if fn.indexed:
                assert int(fn.desc[0,0])*int(key[-1])<=16
                if q==2:
                    assert fn.desc[0,0]==10 and key.endswith("1")
                saved = fn.desc.clone()
                fn.desc[1,2]=100
                try:
                    fn(x)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("bad descriptor accepted")
                fn.desc.copy_(saved)
            try:
                fn(x.double())
            except ValueError:
                pass
            else:
                raise AssertionError("bad dtype accepted")
    assert seen=={f"{name}.{mode}" for mode in lib.modes for name in ("direct","basis","panels","slots")}
    print(checks,"complete native forwards matched exactly across",len(seen),"modes")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    torch.set_num_threads(1)
    with torch.inference_mode():
        run(Kernels(sys.argv[1]))
