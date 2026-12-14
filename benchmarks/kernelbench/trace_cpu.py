"""CPU specialization for constructors that read device from an FX Proxy."""
import torch


class CPUProxy(torch.fx.Proxy):
    @property
    def device(self):
        return torch.device("cpu")


class CPUTracer(torch.fx.Tracer):
    def proxy(self,node):
        return CPUProxy(node,self)


def trace(model):
    try:
        return torch.fx.symbolic_trace(model)
    except TypeError as exc:
        if "device" not in str(exc) or "Attribute" not in str(exc):
            raise
        return torch.fx.GraphModule(model,CPUTracer().trace(model))
