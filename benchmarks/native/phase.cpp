// One loaded FP32 model. A new context forces an independent graph per switch.
// No callback in the timed prefill. No decode or HTTP requests in this fixture.
#include "llama.h"
#include "ggml.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace {
struct Mode { const char *backend,*schedule; };
using Logits = std::vector<float>;
using Clock = std::chrono::steady_clock;

void check(bool ok) {
    if (!ok) throw std::runtime_error("invalid audit fixture or result");
}

void measure(llama_model *model,int n,std::ofstream &out) {
    const int vocab=151936;
    std::ifstream f(std::to_string(n)+".ids");
    std::vector<llama_token> ids(n);
    for(auto &x:ids) check(bool(f>>x) && x>=0 && x<vocab);
    auto cfg=llama_context_default_params();
    cfg.n_ctx=n+256; cfg.n_batch=512; cfg.n_ubatch=512;
    cfg.type_k=cfg.type_v=GGML_TYPE_F32;
    cfg.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cfg.n_threads=cfg.n_threads_batch=4;
    cfg.offload_kqv=false; cfg.op_offload=false;
#ifdef FOLDA_SURVEY
    std::vector<Mode> order={{"library","upstream"},{"native","survey"}};
#elif defined(FOLDA_RANGE)
    std::vector<Mode> order={{"library","upstream"},{"native","sync128"},{"native","joint"},
                             {"native","wave"},{"native","auto"}};
#include "range_modes.inc"
#elif defined(FOLDA_SELECTION)
    std::vector<Mode> order={{"library","upstream"},{"native","sync128"},{"native","joint"},
                             {"native","wave"},{"native","auto"}};
#else
    std::vector<Mode> order={{"library","upstream"},{"library","sync128"},{"library","joint"},
        {"library","blocked"},{"scalar","joint"},{"native","joint"},{"native","blocked"},{"native","sync128"}};
#endif
    std::mt19937 rng(46217+n);
    Logits ref;
#ifdef FOLDA_SURVEY
    constexpr int repeats=0;
#else
    constexpr int repeats=4;
#endif
    for(int rep=-1;rep<repeats;rep++) {
        if(rep>=0) {
            if(rep%2) std::reverse(order.begin(),order.end());
            else std::shuffle(order.begin(),order.end(),rng);
        }
        for(auto mode:order) {
            check(!setenv("FOLDA_PIPELINE",mode.schedule,1) && !setenv("FOLDA_AUDIT",mode.backend,1));
            std::fprintf(stderr,"AUDIT %d %d %s %s\n",n,rep,mode.backend,mode.schedule);
            auto *ctx=llama_init_from_model(model,cfg);
            check(ctx);
            auto *batch=llama_batch_ext_init(ctx);
            check(batch);
            llama_batch_ext_clear(batch);
            for(int i=0;i<n;i++) {
                int index=llama_batch_ext_add_token(batch,0,ids[i]);
                llama_pos pos=i;
                check(index>=0 && llama_batch_ext_set_pos(batch,index,&pos)
                      && llama_batch_ext_set_output_logits(batch,index,i==n-1));
            }
            rusage pre{},post{};
            check(!getrusage(RUSAGE_SELF,&pre));
            auto start=Clock::now();
            int status=llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch);
            llama_synchronize(ctx);
            auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
            check(!getrusage(RUSAGE_SELF,&post) && status==0);
            auto *z=llama_get_logits_ith(ctx,-1);
            check(z);
            if(ref.empty()) ref.assign(z,z+vocab);
            double err=0;
            for(int i=0;i<vocab;i++) {
                check(std::isfinite(z[i]) && std::isfinite(ref[i]));
                err=std::max(err,std::abs(double(z[i])-ref[i]));
            }
            bool same=std::max_element(ref.begin(),ref.end())-ref.begin()==std::max_element(z,z+vocab)-z;
            out<<n<<","<<rep<<","<<mode.backend<<","<<mode.schedule<<","<<ns<<","
               <<std::setprecision(17)<<err<<","<<same<<","<<post.ru_majflt-pre.ru_majflt<<std::endl;
            llama_batch_ext_free(batch);
            llama_free(ctx);
        }
    }
}
}

int main() {
    llama_backend_init();
    auto m=llama_model_default_params();
    m.n_gpu_layers=0;
    auto *model=llama_model_load_from_file("qwen3-4b-f32.gguf",m);
    check(model && llama_model_n_layer(model)==36 && llama_vocab_n_tokens(llama_model_get_vocab(model))==151936);
#ifdef FOLDA_SURVEY
    std::ofstream out("survey/samples.csv");
#elif defined(FOLDA_RANGE)
    std::ofstream out("range_eval/samples.csv");
#elif defined(FOLDA_SELECTION)
    std::ofstream out("selection/samples.csv");
#else
    std::ofstream out("audit/samples.csv");
#endif
    out<<"n,rep,backend,schedule,ns,max_error,top1,major_faults\n";
    for(int n:{128,512}) measure(model,n,out);
    llama_model_free(model);
    llama_backend_free();
}
