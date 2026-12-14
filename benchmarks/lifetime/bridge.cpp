#define ACCELERATE_NEW_LAPACK
#include "folda/matrix.h"
#include <cstdlib>

using namespace folda;
struct Step { int branch,first,count,slot; };
__arm_new("za") __arm_locally_streaming __attribute__((noinline))
static void pack(int m,int k,float* x,float* tmp,float* gain,float* scale){
    transpose<true>(m,k,x,tmp,gain,scale);
}
extern "C" void forward(int m,int k,int n,int events,int block,Step* plan,float* x,
                        float* gain,float* weights,float* y,float* work){
    if(m<=0 || m%16 || k<=0 || k%64 || n<=0 || n%64 || svcntsw()!=16)std::abort();
    float* scale=work;
    float* base=work+m;
    if(!events){
        normalize({m,k,3*n,x,weights,gain,y,nullptr,nullptr},base,scale);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,m,3*n,k,1,
                    base,k,weights,3*n,0,y,3*n);
        return;
    }
    inverse_rms(m,k,x,scale);
    for(int z=0;z<events;z++){
        auto [branch,a,count,slot]=plan[z];
        auto p=base+slot*block*k;
        if(branch<0)pack(count,k,x+a*k,p,gain,scale+a);
        else product<true,false,true>(count,k,n,k,nullptr,weights+branch*k*n,
                                      y+(branch*m+a)*n,p);
    }
}
