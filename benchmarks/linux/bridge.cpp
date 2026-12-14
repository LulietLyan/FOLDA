#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#include "folda/contract.h"

extern "C" void original(int m,int n,int k,float* x,float* w,float* y){
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,m,n,k,1,x,k,w,k,0,y,n);
}
extern "C" void converted(int m,int k,float* x,double* p,float* y,double* tmp,double* z){
    #pragma omp parallel for schedule(static) if(m>=8)
    for(int i=0;i<m;i++){
        std::size_t start=std::size_t(i)*k;
        for(int h=0;h<k;h++)tmp[start+h]=x[start+h];
    }
    cblas_dgemv(CblasRowMajor,CblasNoTrans,m,k,1,tmp,k,p,1,0,z,1);
    for(int i=0;i<m;i++)y[i]=float(z[i]+p[k]);
}
