"""Run against the same native.so as the performance study."""
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"compiler"))
from folda.native_linear import NativeLinear


torch.manual_seed(18281)
torch.set_num_threads(1)
with torch.inference_mode():
    for m,k,n,bias in ((33,117,89,True),(256,1024,768,False)):
        layer = torch.nn.Linear(k,n,bias).eval()
        pilot,check,test = torch.randn(3,m,k)
        op = NativeLinear(layer,pilot,check,"dense/native.so")
        expected = layer(test)
        layer.weight.zero_()
        error = (expected-op(test)).abs().max().item()
        assert error<1e-4
        try:
            op(test[:1])
        except ValueError:
            pass
        else:
            raise AssertionError("accepted a changed input shape")
        print(m,k,n,op.stats["selected"],op.stats["fp32"],op.stats["fp64"],error)
