"""Move spatial averaging through an affine transposed convolution, including cropped edges."""
import hashlib
from itertools import product
from math import prod
import operator
from .consumer import Region,replace


def intervals(length, width, stride, pad, dilation, extra):
    """Group inputs p having the same legal kernel offsets q in 0<=p*s+q*d-pad<O."""
    out=(length-1)*stride-2*pad+dilation*(width-1)+extra+1
    if min(length,width,stride,dilation,out)<=0 or min(pad,extra)<0:
        raise ValueError("invalid transposed convolution")
    cuts={0,length}
    for q in range(width):
        for edge in (0,out):
            p=(edge+pad-q*dilation+stride-1)//stride
            cuts.add(max(0,min(length,p)))
    pieces=[]
    bounds=sorted(cuts)
    for a,b in zip(bounds,bounds[1:]):
        offsets=[q for q in range(width) if 0<=a*stride+q*dilation-pad<out]
        if offsets:
            pieces.append((a,b,min(offsets),max(offsets)+1))
    return out,pieces


def single(node):
    return next(iter(node.users)) if len(node.users)==1 else None


def discover(gm):
    import torch
    from torch import nn
    if gm.training:
        return None
    for node in gm.graph.nodes:
        if node.op!="call_module":
            continue
        fc=gm.get_submodule(node.target)
        if type(fc) not in (nn.ConvTranspose2d,nn.ConvTranspose3d) or fc.groups!=1:
            continue
        if len(node.args)!=1 or node.kwargs or node.args[0].op!="placeholder":
            continue
        dims=len(fc.kernel_size)
        scale=1.
        bn=None
        tail=single(node)
        if (tail is not None and tail.op=="call_function" and tail.target is operator.mul
            and type(tail.args[1]) in (float,int)):
            scale=tail.args[1]
            tail=single(tail)
        if tail is not None and tail.op=="call_module":
            norm=gm.get_submodule(tail.target)
            if type(norm) in (nn.BatchNorm2d,nn.BatchNorm3d):
                if norm.training or not norm.track_running_stats or not norm.affine:
                    continue
                bn=norm
                tail=single(tail)
        if tail is None:
            continue
        if tail.op=="call_function" and tail.target is torch.mean:
            if not (len(tail.args)==1 and set(tail.kwargs)=={"dim","keepdim"}
                    and isinstance(tail.kwargs["dim"],(tuple,list))
                    and tuple(tail.kwargs["dim"])==tuple(range(2,2+dims)) and tail.kwargs["keepdim"]):
                continue
        elif tail.op=="call_module":
            pool=gm.get_submodule(tail.target)
            if type(pool) not in (nn.AdaptiveAvgPool2d,nn.AdaptiveAvgPool3d) or pool.output_size not in (1,(1,)*dims):
                continue
        else:
            continue
        return Region(node,tail,fc.weight,fc.bias,[],"spatial_mean"),fc,scale,bn
    return None


def emit(shape,boxes,channels,n):
    d,h,w=(1,)*(3-len(shape))+tuple(shape)
    lines=[]
    for index,box in enumerate(boxes):
        (z,t),(y,b),(x,r)=[(0,1)]*(3-len(shape))+[pair[:2] for pair in box]
        lines.append(f"""
        {{
            double sum=0.;
            for(int z={z};z<{t};z++) for(int y={y};y<{b};y++){{
                auto p=src+(z*{h}+y)*{w};
                float64x2_t a={{}},b={{}};
                int j={x};
                for(;j+4<={r};j+=4){{
                    auto v=vld1q_f32(p+j);
                    a=vaddq_f64(a,vcvt_f64_f32(vget_low_f32(v)));
                    b=vaddq_f64(b,vcvt_high_f64_f32(v));
                }}
                sum+=vaddvq_f64(vaddq_f64(a,b));
                for(;j<{r};j++)sum+=p[j];
            }}
            sums[{index}]=sum;
        }}
        """)
    return """
struct Spatial {
    const float *x;
    const double *weights,*bias;
    float *y;
    static void run(void* ctx,size_t i){
        auto& job=*static_cast<Spatial*>(ctx);
        constexpr int C=%d,N=%d,S=%d,B=%d;
        double out[N];
        std::copy_n(job.bias,N,out);
        for(int c=0;c<C;c++){
            auto src=job.x+(i*C+c)*S;
            double sums[B];
            %s
            for(int k=0;k<B;k++){
                auto w=job.weights+(c*B+k)*N;
                for(int j=0;j<N;j++)out[j]+=sums[k]*w[j];
            }
        }
        for(int j=0;j<N;j++)job.y[i*N+j]=float(out[j]);
    }
};
extern "C" void spatial(int batch,float* x,double* w,double* b,float* y){
    Spatial job{x,w,b,y};
    dispatch_apply_f(batch,DISPATCH_APPLY_AUTO,&job,Spatial::run);
}
"""%(channels,n,d*h*w,len(boxes),"".join(lines))


def compile_spatial(gm,matched,x,build):
    import torch
    region,fc,scale,bn=matched
    shape=tuple(x.shape[2:])
    c,n=fc.in_channels,fc.out_channels
    if (len(shape)!=len(fc.kernel_size) or x.shape[1]!=c or prod(shape)>=2**31
            or fc.weight.dtype!=torch.float32 or fc.weight.device.type!="cpu"):
        raise ValueError("unsupported static shape or precision")
    axes=[intervals(*args) for args in zip(shape,fc.kernel_size,fc.stride,fc.padding,fc.dilation,fc.output_padding)]
    size=prod(o for o,_ in axes)
    boxes=list(product(*(p for _,p in axes)))
    if not boxes or len(boxes)>128 or n>4096 or prod(fc.kernel_size)*c*n>=2**31:
        raise ValueError("unsupported region count or table size")
    code=emit(shape,boxes,c,n)
    tag="pool_"+hashlib.sha256(code.encode()).hexdigest()[:16]
    lib=build(tag,code,dict(spatial=(1,4)))

    class Spatial(torch.nn.Module):
        def prepare(self):
            gain=torch.full((n,),float(scale),dtype=torch.double)
            bias=fc.bias.double() if fc.bias is not None else torch.zeros_like(gain)
            if bn is not None:
                a=bn.weight.double()/torch.sqrt(bn.running_var.double()+bn.eps)
                self.bias=(bias*gain-bn.running_mean.double())*a+bn.bias.double()
                gain*=a
            else:
                self.bias=bias*gain
            w=fc.weight.double()
            sections=[]
            for box in boxes:
                part=w[(slice(None),slice(None))+tuple(slice(lo,hi) for _,_,lo,hi in box)]
                sections.append(part.flatten(2).sum(2)*(gain/size))
            self.table=torch.stack(sections,dim=1).contiguous()

        def forward(self,x):
            if (torch.is_grad_enabled() or x.dtype!=torch.float32 or x.device.type!="cpu" or
                    not x.is_contiguous() or tuple(x.shape[1:])!=(c,*shape) or not 0<x.size(0)<2**31):
                raise ValueError("invalid spatial input")
            y=torch.empty((x.size(0),n)+(1,)*len(shape),dtype=torch.float32,device="cpu")
            lib.spatial(x.size(0),x.data_ptr(),self.table.data_ptr(),self.bias.data_ptr(),y.data_ptr())
            return y
    module=Spatial()
    return replace(gm,region,module),module,dict(tag=tag,boxes=boxes,volume=size)
