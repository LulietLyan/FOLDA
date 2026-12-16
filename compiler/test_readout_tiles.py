"""Certificates and safe eligibility for the local-basis readout lowering."""
from fractions import Fraction
import unittest

try:
    import torch
    from folda.demand import Statistics
    from folda.demand_groups import ReadoutSearch
    from folda.demand_space import factor
    from folda.readout_tiles import Panel, candidates, layouts, pack, route, indexed_pack, tune
except ModuleNotFoundError as e:
    if e.name!="torch":
        raise
    torch = None


def example():
    # Two different directions, a zero panel, then a repeated direction.
    x = torch.arange(1,65,dtype=torch.double)
    a = torch.stack([x,2*x])
    return Statistics(torch.cat([a,-a.flip(0),a*0,a,torch.tensor([[3.],[7.]])],1),
                      (True,False),None).eval()


@unittest.skipUnless(torch is not None,"requires PyTorch")
class TileTest(unittest.TestCase):
    def test_local_certificate(self):
        search = ReadoutSearch(example())
        plans = dict(layouts(search))
        self.assertEqual(set(plans),{"direct","panels"})
        parts = plans["panels"]
        columns,ids = route(parts,2)
        self.assertEqual(ids,((0,),(1,),(),(0,)))
        self.assertEqual(columns,((1,2),(1,Fraction(1,2))))
        desc,data = indexed_pack(search.module,parts,(columns,ids))
        self.assertEqual(desc.shape,(5,8))
        self.assertEqual(data.numel(),2+2*2+3*64)
        # Check the composed measurement and recovery at every input coordinate.
        for p,slots in zip(parts,ids):
            rows = search.module.packed[:,p.start:p.stop].tolist()
            for i,row in enumerate(rows):
                for k,x in enumerate(row):
                    self.assertEqual(x,sum(columns[s][i]*Fraction(rows[j][k])
                                           for s,j in zip(slots,p.rows)))

    def test_coalescing_and_late_pivot(self):
        module = example()
        module.packed[:,64:128] = module.packed[:,:64]
        module.packed[1,255] += 2**-40
        parts = dict(layouts(ReadoutSearch(module)))["panels"]
        self.assertEqual([(p.stop,len(p.rows)) for p in parts],[(128,1),(192,0),(256,2)])
        self.assertIsNone(route(parts,2))
        self.assertEqual(sum(p.macs for p in parts),130+128)

    def test_mask_and_independent(self):
        module = example()
        module.mask_space = factor([[1,0],[0,1]])
        for options in (dict(share=False),dict(proof="masks")):
            self.assertEqual(list(dict(layouts(ReadoutSearch(module,**options)))),["direct"])
        large = Statistics(torch.eye(7,9,dtype=torch.double),(True,)*7,None).eval()
        self.assertEqual(list(candidates(ReadoutSearch(large),object())),[])
        with torch.inference_mode():
            name,fn,_ = tune(ReadoutSearch(module,share=False),None,torch.ones(3,256))
            self.assertEqual(name,"direct")
            self.assertEqual(fn(torch.ones(3,256))[0].shape,(3,1))

    def test_checked_graph(self):
        from folda.readout_tuning import compile_tiled
        class Reader(torch.nn.Module):
            def __init__(self,offset):
                super().__init__()
                self.fc = torch.nn.Linear(4,4)
                self.fc.weight.copy_(torch.eye(4))
                self.fc.bias.fill_(offset)
                self.offset = offset

            def forward(self,x):
                h = self.fc(x)-self.offset
                return torch.sum(h,dim=-1),torch.mean(h,dim=-1,keepdim=True)

        with torch.inference_mode():
            pilot,x = torch.zeros(3,4),torch.ones(3,4)
            gm = torch.fx.symbolic_trace(Reader(0).eval())
            fn,meta = compile_tiled(gm,pilot,x)
            self.assertEqual(meta["status"],"validated")
            self.assertIsNot(fn,gm)
            torch.testing.assert_close(fn(x),gm(x),rtol=0,atol=0)
            with self.assertRaises(ValueError):
                compile_tiled(gm,x,x.clone())
            unstable = torch.fx.symbolic_trace(Reader(2**24).eval())
            fn,meta = compile_tiled(unstable,pilot,x)
            self.assertEqual((meta["status"],meta["fp32"],meta["fp64"]),("rejected",4.,0.))
            self.assertIs(fn,unstable)
            other = torch.fx.symbolic_trace(torch.nn.ReLU().eval())
            self.assertIs(compile_tiled(other,pilot,x)[0],other)

    def test_fixed_layouts(self):
        from types import SimpleNamespace
        from folda.readout_fixed import implementations, Groups
        mod = example()
        kernels = SimpleNamespace(modes={"neon1":1},run=None,blocked=SimpleNamespace(
            modes={"pack2":2,"pack4":4,"pack8":8},run=None))
        with torch.inference_mode():
            s = ReadoutSearch(mod)
            old = s.build((((1,),"direct"),((0,),"direct")))
            options = dict(implementations(old,torch.ones(8,256),kernels))
            self.assertEqual(set(options),{"neon1","pack2","pack4","pack8"})
            self.assertIsInstance(options["pack8"],Groups)
            self.assertEqual(options["pack8"].ids,[(1,),(0,)])
            self.assertEqual(set(dict(implementations(old,torch.ones(3,256),kernels))),{"neon1"})
            mod.packed[1,:-1] = mod.packed[0,:-1]*2
            s = ReadoutSearch(mod)
            old = s.build(((s.full,"basis"),))
            opts = dict(implementations(old,torch.ones(8,256),kernels))
            self.assertEqual(opts["pack2"].packed[-2:].tolist(),[1.,2.])
            self.assertEqual(opts["pack2"].packed[:2].tolist(),[3.,7.])
            self.assertEqual(opts["pack2"].desc.tolist(),[[256,1]])

    def test_resource_rejection(self):
        a = Panel(0,64,(0,),((1,),(1,)))
        b = Panel(64,128,(0,),((1,),(1+Fraction(1,2**80),)))
        self.assertIsNone(route((a,b),2))  # Even though both round to the same FP64.
        many = tuple(Panel(i*64,(i+1)*64,(0,),((1,),(i,))) for i in range(17))
        self.assertIsNone(route(many+(a,),2))
        self.assertIsNone(route((a,Panel(64,73,a.rows,a.decoder)),2))

    def test_zero_and_malformed(self):
        module = example()
        module.packed[:,:-1].zero_()
        parts = dict(layouts(ReadoutSearch(module)))["basis"]
        desc,data = pack(module,parts)
        self.assertEqual(desc.tolist(),[[256,0]])
        self.assertEqual(data.tolist(),[3.,7.])
        with self.assertRaises(ValueError):
            pack(module,[Panel(0,256,(0,),())])
        with self.assertRaises(ValueError):
            list(layouts(ReadoutSearch(module),0))


if __name__=="__main__":
    unittest.main()
