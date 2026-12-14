"""Static sparse projection followed by a full output-feature mean."""
import torch


class CSRMean:
    """Prepare W^T 1/N in CSR order. All calls take a fresh contiguous X."""
    def __init__(self, weight, native):
        if (weight.ndim!=2 or weight.layout!=torch.sparse_csr or weight.dtype!=torch.float32
                or weight.dense_dim()!=0 or weight.device.type!="cpu" or not 0<max(weight.shape)<2**31 or min(weight.shape)<1):
            raise ValueError("expected positive FP32 CPU CSR dimensions")
        n,self.k=weight.shape
        self.p=torch.zeros(self.k+1,dtype=torch.float64,device="cpu")
        self.p[:self.k].index_add_(0,weight.col_indices().long(),weight.values().detach().double())
        self.p.div_(n)
        self.native=native

    def __call__(self,x):
        if (x.ndim!=2 or x.size(1)!=self.k or not 0<x.size(0)<2**31 or x.device.type!="cpu"
                or x.dtype!=torch.float32 or x.layout!=torch.strided or not x.is_contiguous() or torch.is_grad_enabled()):
            raise ValueError("expected contiguous FP32 CPU inference input")
        y=torch.empty(x.size(0),dtype=torch.float32,device="cpu")
        self.native.dot(x.size(0),self.k,x.data_ptr(),self.p.data_ptr(),y.data_ptr())
        return y
