"""M4-only exact regression for all full-block specializations and graph fallback."""
import sys
import torch
from folda.demand import Statistics, compile_demands
from folda.demand_groups import ReadoutSearch
from folda.readout_fixed import FixedKernels, implementations, refine
from folda.readout_tuning import refine_m4


def run(kernels):
    torch.manual_seed(683)
    seen = set()
    count = 0
    for q in range(1,7):
        for r in range(1,q+1):
            x = torch.randint(-10,11,(16,192)).float()/8
            p = torch.randint(-10,11,(q,193)).double()/8
            p[r:,:-1] = torch.randint(-4,5,(q-r,r)).double() @ p[:r,:-1]
            mod = Statistics(p,tuple(i%2==0 for i in range(q)),None).eval()
            search = ReadoutSearch(mod)
            assert search.space.width==r
            old = search.build(((search.full,"basis" if r<q else "direct"),))
            for name,fn in implementations(old,x,kernels):
                torch.testing.assert_close(fn(x),mod(x),rtol=0,atol=0)
                count+=1
                if name.startswith("pack"):
                    seen.add((int(name[-1]),r))
                    try:
                        fn(x[:-1])
                    except RuntimeError:
                        pass
                    else:
                        raise AssertionError("incomplete row block accepted")
    assert seen=={(b,r) for b in (2,4,8) for r in range(1,7) if b*r<=16}
    print(count,"exact forwards including",len(seen),"blocked specializations")

    class Reader(torch.nn.Module):
        def __init__(self,shift):
            super().__init__()
            self.fc = torch.nn.Linear(64,4)
            self.fc.weight.copy_(torch.eye(4,64))
            self.fc.bias.fill_(shift)
            self.shift = shift

        def forward(self,x):
            h = self.fc(x)-self.shift
            return torch.mean(h,dim=1),torch.sum(h,dim=1,keepdim=True)

    for shift in (0,2**24):
        gm = torch.fx.symbolic_trace(Reader(shift).eval())
        graph = compile_demands(gm)
        s = ReadoutSearch(graph.folda_statistics)
        graph.folda_statistics = s.build((((1,),"direct"),((0,),"direct")))
        x = torch.ones(8,64)
        assert refine_m4(graph,x[:-1],gm,kernels=kernels)[0] is graph
        for fn,meta in [refine_m4(graph,x,gm,kernels=kernels),
                        refine(graph,x*0,x,gm,kernels=kernels)]:
            assert (fn is gm)==bool(shift)
            assert meta["status"]==("rejected" if shift else "validated")
            torch.testing.assert_close(fn(x),gm(x),rtol=0,atol=0)
    print("Both policies preserved group order and rejected severe cancellation")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    torch.set_num_threads(1)
    with torch.inference_mode():
        run(FixedKernels(sys.argv[1]))
