#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <chrono>

extern "C" void init() { BLASSetThreading(BLAS_THREADING_SINGLE_THREADED); }

static inline float sum4(const float *row, int d, float mean, bool square) {
    float32x4_t x = vdupq_n_f32(0), y = x;
    for (int j=0; j<d; j+=8) {
        auto left = vld1q_f32(row+j), right = vld1q_f32(row+j+4);
        if (square) {
            left = vsubq_f32(left,vdupq_n_f32(mean));
            right = vsubq_f32(right,vdupq_n_f32(mean));
            x = vfmaq_f32(x,left,left);
            y = vfmaq_f32(y,right,right);
        } else {
            x = vaddq_f32(x,left);
            y = vaddq_f32(y,right);
        }
    }
    return vaddvq_f32(vaddq_f32(x,y));
}

static void dense(int n,int k,int width,const float *x,const float *w,const float *b,float *out) {
    if (!n) return;
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,n,width,k,1,x,k,w,width,0,out,width);
    for(int i=0;i<n;i++)
        for(int j=0;j<width;j++) out[i*width+j]+=b[j];
}

// All variants write the same two contiguous buffers. The input domain is
// prevalidated: word IDs, positions 0..n-1, segment zero, d a multiple of 8.
static void request(void **p, const int *ids, int n,int d,int h,float eps,int mode) {
    auto word=(float*)p[0], pos=(float*)p[1], seg=(float*)p[2], gamma=(float*)p[3], beta=(float*)p[4];
    auto a=(float*)p[5], off=(float*)p[6], w=(float*)p[7], b=(float*)p[8];
    auto tokens=(float*)p[9], positions=(float*)p[10], c=(float*)p[11];
    auto slots=(int*)p[12];
    auto e=(float*)p[13], residual=(float*)p[14], qkv=(float*)p[15];
    auto cold=(float*)p[16], temp=(float*)p[17];
    auto where=(int*)p[18];
    int count=0, width=3*h;
    for (int i=0;i<n;i++) {
        float *row=e+i*d;
        auto u=word+ids[i]*d;
        auto v=pos+i*d;
        for(int j=0;j<d;j++) row[j]=(u[j]+seg[j])+v[j];
        float mean=sum4(row,d,0,false)/d;
        float scale=1.0f/std::sqrt(sum4(row,d,mean,true)/d+eps);
        for(int j=0;j<d;j++) row[j]=((row[j]-mean)*scale)*gamma[j]+beta[j];
        if(mode>=2) {
            int slot=slots[ids[i]];
            if(slot<0) {
                where[count]=i;
                std::memcpy(cold+count*d,row,d*sizeof(float));
                ++count;
            } else {
                auto lhs=tokens+slot*width;
                auto rhs=positions+i*width;
                auto out=qkv+i*width;
                for(int j=0;j<width;j+=4) {
                    auto z=vaddq_f32(vld1q_f32(lhs+j),vld1q_f32(rhs+j));
                    vst1q_f32(out+j,vfmaq_n_f32(vld1q_f32(c+j),z,scale));
                }
            }
        }
    }
    if (a) dense(n,d,h,e,a,off,residual);
    if (mode==0) dense(n,h,width,residual,w,b,qkv);
    if (mode==1) dense(n,d,width,e,w,b,qkv);
    if (count) {
        dense(count,d,width,cold,w,b,temp);
        for(int i=0;i<count;i++) std::memcpy(qkv+where[i]*width,temp+i*width,width*sizeof(float));
    }
}

extern "C" double run(void **p,const int *ids,int n,int d,int h,float eps,int mode,int batch,int reps) {
    using clock=std::chrono::steady_clock;
    auto start=clock::now();
    for (int r=0;r<reps;r++) for (int i=0;i<batch;i++)
        request(p,ids+i*n,n,d,h,eps,mode);
    return std::chrono::duration<double,std::micro>(clock::now()-start).count()/(batch*reps);
}
