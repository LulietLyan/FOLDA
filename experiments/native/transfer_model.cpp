// Single-sequence, fresh context. Instrument only actual custom node invocations.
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

extern "C" int folda_node_count();
namespace {
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<llama_token>;
long long stamp() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
void check(bool x) { if (!x) throw std::runtime_error("bad transfer fixture"); }

void measure(llama_model *model, int n, int steps, int repeats, std::ofstream &out) {
    const int vocab = 151936;
    std::ifstream file("engine/"+std::to_string(n)+".ids");
    Tokens ids(n),result(steps),reference;
    for (auto &x:ids) check(bool(file>>x) && x>=0 && x<vocab);
    auto cfg=llama_context_default_params();
    cfg.n_ctx=n+256; cfg.n_batch=cfg.n_ubatch=512;
    cfg.type_k=cfg.type_v=GGML_TYPE_F32;
    cfg.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cfg.n_threads=cfg.n_threads_batch=4;
    cfg.offload_kqv=false; cfg.op_offload=false;
    std::vector<std::string> order={"upstream","auto"};
#include "modes.inc"
    std::mt19937 rng(86217+n);
    std::vector<float> logits(steps*vocab),ref;
    for (int rep=-1;rep<repeats;++rep) {
        if (rep>=0) {
            if (rep%2) std::reverse(order.begin(),order.end());
            else std::shuffle(order.begin(),order.end(),rng);
        }
        for (auto &mode:order) {
            check(setenv("FOLDA_PIPELINE",mode.c_str(),1)==0);
            auto *ctx=llama_init_from_model(model,cfg);
            check(ctx);
            auto *batch=llama_batch_ext_init(ctx);
            check(batch);
            auto add=[&](int i,llama_token token,bool output) {
                int j=llama_batch_ext_add_token(batch,0,token);
                llama_pos pos=i;
                check(j>=0 && llama_batch_ext_set_pos(batch,j,&pos) &&
                      llama_batch_ext_set_output_logits(batch,j,output));
            };
            llama_batch_ext_clear(batch);
            for(int i=0;i<n;++i) add(i,ids[i],i==n-1);
            rusage pre{},post{};
            check(!getrusage(RUSAGE_SELF,&pre));
            int before=folda_node_count();
            long long start=stamp(),prefill=0,decode=0;
            for(int j=0;j<steps;++j) {
                if (j) {
                    llama_batch_ext_clear(batch);
                    add(n+j-1,result[j-1],true);
                }
                auto begin=j ? stamp() : start;
                check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0);
                llama_synchronize(ctx);
                if (j) decode+=stamp()-begin;
                else prefill=stamp()-begin;
                auto *z=llama_get_logits_ith(ctx,-1);
                check(z);
                result[j]=std::max_element(z,z+vocab)-z;
                std::copy_n(z,vocab,logits.data()+j*vocab);
            }
            auto elapsed=stamp()-start;
            int nodes=folda_node_count()-before;
            check(!getrusage(RUSAGE_SELF,&post));
            if(ref.empty()) { ref=logits; reference=result; }
            double error=0;
            for(size_t i=0;i<logits.size();++i) {
                if (!std::isfinite(logits[i]) || !std::isfinite(ref[i])) { error=INFINITY; break; }
                error=std::max(error,std::abs(double(logits[i])-ref[i]));
            }
            out<<n<<","<<steps<<","<<rep<<","<<mode<<","<<prefill<<","<<decode<<","<<elapsed
               <<","<<std::setprecision(17)<<error<<","<<(result==reference)<<","<<nodes<<","
               <<post.ru_majflt-pre.ru_majflt<<std::endl;
            llama_batch_ext_free(batch);
            llama_free(ctx);
        }
    }
}
}

int main(int argc,char **argv) {
    check(argc>=5);
    int steps=std::stoi(argv[1]),repeats=std::stoi(argv[2]);
    check((steps==1 || steps==16) && repeats>=2 && !(repeats%2));
    std::ofstream out(argv[3]);
    check(bool(out));
    out<<"n,steps,rep,mode,prefill_ns,decode_ns,total_ns,error,same,nodes,major_faults\n";
    llama_backend_init();
    auto m=llama_model_default_params();
    m.n_gpu_layers=0;
    auto start=stamp();
    auto *model=llama_model_load_from_file("model.gguf",m);
    check(model && llama_model_n_layer(model)==36 && llama_vocab_n_tokens(llama_model_get_vocab(model))==151936);
    std::fprintf(stderr,"LOAD_NS %lld\n",stamp()-start);
    for (int i=4;i<argc;++i) measure(model,std::stoi(argv[i]),steps,repeats,out);
    llama_model_free(model);
    llama_backend_free();
}
