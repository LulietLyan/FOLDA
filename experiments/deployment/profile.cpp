// Diagnostic only. Mid-graph callback boundaries can change GGML scheduling.
#include "llama.h"
#include "ggml.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <stdexcept>
using clock_type = std::chrono::steady_clock;
using row = std::vector<float>;

static int64_t ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now().time_since_epoch()).count();
}
static void require(bool ok, const char *s) { if (!ok) throw std::runtime_error(s); }

struct Profile {
    int64_t anchor=0;
    std::array<int64_t,73> elapsed{};
    int count=0;
    bool trace=false;
    FILE *graph=nullptr;
};
static bool boundary(ggml_tensor *t,bool ask,void *data) {
    auto &r=*static_cast<Profile *>(data);
    const char *name=t->name;
    if (ask) {
        if(r.trace) std::fprintf(r.graph,"%s,%s,%lld,%lld,%lld,%lld\n",name,ggml_op_name(t->op),
              (long long)t->ne[0],(long long)t->ne[1],(long long)t->ne[2],(long long)t->ne[3]);
        return !std::strncmp(name,"ffn_inp-",8) || !std::strncmp(name,"l_out-",6)
            || !std::strcmp(name,"result_output");
    }
    int64_t stamp=ns();
    int i=72,layer=0;
    if (std::sscanf(name,"ffn_inp-%d",&layer)==1) i=layer*2;
    if (std::sscanf(name,"l_out-%d",&layer)==1) i=layer*2+1;
    if(i!=r.count || i<0 || i>72) {
        std::fprintf(stderr,"unexpected callback %d name %s\n",r.count,name);
        return false;
    }
    r.count++;
    r.elapsed[i]=stamp-r.anchor;
    r.anchor=stamp;
    return true;
}

static double maxerr(const row &a,const row &b) {
    require(a.size()==b.size(),"logit shape");
    double e=0;
    for(size_t i=0; i<a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]),"nonfinite");
        e=std::max(e,std::abs(double(a[i])-b[i]));
    }
    return e;
}

int main(int argc,char **argv) {
    require(argc==4,"expected threads, prefix length, repeats");
    int t=std::stoi(argv[1]),n=std::stoi(argv[2]),reps=std::stoi(argv[3]);
    std::string stem="profile/"+std::to_string(t)+"-"+std::to_string(n);
    std::ifstream stream(std::to_string(n)+".ids");
    std::vector<llama_token> ids(n+8);
    for(auto &id:ids) require(bool(stream>>id)&&id>=0&&id<151936,"invalid prompt");
    llama_backend_init();
    auto params=llama_model_default_params();
    params.n_gpu_layers=0;
    const char *path=std::getenv("FOLDA_MODEL");
    auto *model=llama_model_load_from_file(path ? path : "qwen3-4b-f32.gguf",params);
    require(model && llama_model_n_layer(model)==36,"model");
    int vocab=llama_vocab_n_tokens(llama_model_get_vocab(model));
    require(vocab==151936,"unexpected vocabulary");
    Profile profile;
    profile.graph=std::fopen((stem+".graph").c_str(),"w");
    require(profile.graph,"graph file");
    auto cfg=llama_context_default_params();
    cfg.n_ctx=n+256; cfg.n_batch=512; cfg.n_ubatch=512;
    cfg.type_k=cfg.type_v=GGML_TYPE_F32;
    cfg.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cfg.n_threads=cfg.n_threads_batch=t;
    cfg.offload_kqv=false; cfg.op_offload=false;
    auto *plain=llama_init_from_model(model,cfg);
    cfg.cb_eval=boundary; cfg.cb_eval_user_data=&profile;
    auto *probe=llama_init_from_model(model,cfg);
    require(plain&&probe,"context");
    std::vector<row> refs;
    std::ofstream out(stem+".csv");
    out<<"repeat,probe,start,count,ns,error";
    for(int i=0;i<36;i++) out<<",attn"<<i<<",ffn"<<i;
    out<<",head\n";
    for(int rep=-1;rep<reps;rep++) for(int order=0;order<2;order++) {
        bool measure=(rep<0)?order:((order+rep)%2);
        auto *ctx=measure?probe:plain;
        llama_memory_clear(llama_get_memory(ctx),true);
        auto *batch=llama_batch_ext_init(ctx);
        int step=0;
        for(int start=0;start<n+8;) {
            int count=start<n ? std::min(n-start,512):1;
            llama_batch_ext_clear(batch);
            for(int j=0;j<count;j++) {
                int index=llama_batch_ext_add_token(batch,0,ids[start+j]);
                llama_pos pos=start+j;
                require(index>=0 && llama_batch_ext_set_pos(batch,index,&pos)
                         && llama_batch_ext_set_output_logits(batch,index,j==count-1),"batch");
            }
            profile.count=0;
            profile.elapsed.fill(0);
            profile.trace=measure && rep<0 && (start==0 || start==n);
            profile.anchor=ns();
            auto begin=profile.anchor;
            int status=llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch);
            llama_synchronize(ctx);
            auto duration=ns()-begin;
            require(status==0 && (!measure || profile.count==73),"incomplete profile");
            auto *logits=llama_get_logits_ith(ctx,-1);
            require(logits!=nullptr,"logits");
            row actual(logits,logits+vocab);
            if(rep<0 && !measure) {
                refs.push_back(actual);
                if(start+count==n || start+count==n+8) {
                    std::ofstream f(stem+"-"+std::to_string(start+count-n)+".bin",std::ios::binary);
                    f.write(reinterpret_cast<char *>(logits),vocab*sizeof(float));
                    require(bool(f),"save logits");
                }
            }
            double delta=maxerr(actual,refs.at(step));
            out<<rep<<","<<int(measure)<<","<<start<<","<<count<<","<<duration<<","<<delta;
            for(auto v:profile.elapsed) out<<","<<v;
            out<<"\n";
            start+=count; step++;
        }
        out.flush();
        llama_batch_ext_free(batch);
    }
    std::fclose(profile.graph);
    llama_free(plain);
    llama_free(probe);
    llama_model_free(model);
    llama_backend_free();
}
