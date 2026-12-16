// Fixed Grouped plan, one group per call. Packed order is [K/32, R, 32].
// This specialization requires full blocks. readout_tiles.cpp handles tails.
#include <arm_sme.h>
#include <cstdint>

namespace {
inline __attribute__((always_inline))
svfloat64_t widen(const float *x) __arm_streaming {
    auto pg=svptrue_b64();
    auto u=svld1uw_u64(pg,reinterpret_cast<const uint32_t*>(x));
    return svcvt_f64_f32_x(pg,svreinterpret_f32_u64(u));
}

template<int B,int R>
__arm_new("za") __arm_locally_streaming __attribute__((noinline))
int batch(int m,int k,int q,const float *x,const double *packed,float *y) {
    static_assert(B*R<=16);
    if(svcntd()!=8) return -3;
    const double *encoder=packed+q;
    const double *decoder=encoder+size_t(R)*k;
    for(int first=0;first<m;first+=B) {
        svzero_za();
        for(int h=0;h<k;h+=32) {
            // M4 Clang 21 can reload weights on each unrolled row.
            // Both address orders use this same loop nest.
            #pragma clang loop unroll(full)
            for(int i=0;i<B;++i) {
                const float *a=x+size_t(first+i)*k+h;
                auto v=svcreate4_f64(widen(a),widen(a+8),widen(a+16),widen(a+24));
                #pragma clang loop unroll(full)
                for(int j=0;j<R;++j) {
                    #ifdef FOLDA_ROW_MAJOR
                    auto w=svld1_f64_x4(svptrue_c64(),encoder+size_t(j)*k+h);
                    #else
                    auto w=svld1_f64_x4(svptrue_c64(),encoder+size_t(h)*R+32*j);
                    #endif
                    svmla_za64_f64_vg1x4(i*R+j,v,w);
                }
            }
        }
        auto pg=svptrue_b64();
        for(int i=0;i<B;++i) {
            double z[R];
            #pragma clang loop unroll(full)
            for(int j=0;j<R;++j) {
                auto a=svread_za64_f64_vg1x4(i*R+j);
                auto lo=svadd_f64_x(pg,svget4_f64(a,0),svget4_f64(a,1));
                auto hi=svadd_f64_x(pg,svget4_f64(a,2),svget4_f64(a,3));
                z[j]=svaddv_f64(pg,svadd_f64_x(pg,lo,hi));
            }
            for(int j=0;j<q;++j) {
                double value=0;
                if(R==q) value=z[j];
                else for(int d=0;d<R;++d) value+=decoder[j*R+d]*z[d];
                y[size_t(j)*m+first+i]=float(value+packed[j]);
            }
        }
    }
    return 0;
}
}

extern "C" int folda_has_sme64();
extern "C" int folda_blocked(int b,int m,int k,int q,int panels,int64_t length,
                               const int32_t *desc,const float *x,const double *p,
                               int64_t size,float *y) {
    static const bool available=folda_has_sme64();
    if(!available || panels!=1 || length!=2 || m<1 || k<1 || int64_t(m)*k>=(1LL<<31) ||
       k%32 || q<1 || q>6 || (b!=2 && b!=4 && b!=8) || m%b) return -1;
    const int r=desc[1];
    if(desc[0]!=k || r<1 || r>q || r*b>16 || size!=q+int64_t(r)*k+(q==r?0:q*r))
        return -1;
    #define CASE(B,R) case B*10+R: return batch<B,R>(m,k,q,x,p,y);
    switch(b*10+r) {
        CASE(2,1) CASE(2,2) CASE(2,3) CASE(2,4) CASE(2,5) CASE(2,6)
        CASE(4,1) CASE(4,2) CASE(4,3) CASE(4,4)
        CASE(8,1) CASE(8,2)
    }
    #undef CASE
    return -1;
}
