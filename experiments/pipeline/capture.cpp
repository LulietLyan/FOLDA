// Export one KV group or all eight in group-major, then token-major order.
#include "llama.h"
#include "ggml.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
#include <stdexcept>
#include <string>
#include <cmath>

static void check(bool ok) {
    if (!ok) throw std::runtime_error("unexpected CPU prefill graph");
}
struct Capture { int n; int layer; int count = 0; };
static bool capture(ggml_tensor *t, bool ask, void *opaque) {
    auto &c = *static_cast<Capture *>(opaque);
    std::string tag = "-" + std::to_string(c.layer);
    bool score = t->name == "kq" + tag;
    if (ask) return score || t->name == "kqv" + tag;
#ifdef FOLDA_TRANSFER
    auto strides = [](const ggml_tensor *x) {
        std::printf("STRIDE %s %lld %lld %lld %zu %zu %zu\n",x->name,(long long)x->ne[0],
                    (long long)x->ne[1],(long long)x->ne[2],x->nb[0],x->nb[1],x->nb[2]);
    };
    strides(t); strides(t->src[0]); strides(t->src[1]);
    if (!score) for(auto x:t->src[1]->src) if(x) strides(x);
#endif
    auto dump = [&](const ggml_tensor *a, const char *name, int heads, bool transpose) {
        check(a->type == GGML_TYPE_F32 && a->ne[3] == 1 && a->ne[2] == 8*heads &&
              a->ne[transpose ? 1 : 0] == 128 && a->ne[transpose ? 0 : 1] >= c.n);
        std::string file = "inputs/" + std::to_string(c.n) + tag + "-" + name + ".bin";
        std::ofstream out(file, std::ios::binary);
#ifdef FOLDA_CAPTURE_ALL
        constexpr int groups = 8;
#else
        constexpr int groups = 1;
#endif
        for (int g = 0; g < groups; ++g)
        for (int i = 0; i < c.n; ++i) for (int h = 0; h < heads; ++h) {
            float row[128];
            for (int d = 0; d < 128; ++d) {
                auto p = (const char *)a->data + (g*heads+h)*a->nb[2] + i*a->nb[!transpose] + d*a->nb[transpose];
                std::memcpy(row+d,p,4);
                check(std::isfinite(row[d]));
            }
            out.write((const char *)row, sizeof(row));
        }
        check(bool(out));
        std::printf("%s %lld %lld %lld\n",file.c_str(),(long long)a->ne[0],(long long)a->ne[1],(long long)a->ne[2]);
        ++c.count;
    };
    if (score) {
        dump(t->src[1],"q",4,false);
        dump(t->src[0],"k",1,false);
    } else {
        dump(t->src[0],"v",1,true);
        dump(t,"y",4,false);
    }
    return true;
}

int main() {
    llama_backend_init();
    auto params=llama_model_default_params();
    params.n_gpu_layers=0;
    auto *model=llama_model_load_from_file("qwen3-4b-f32.gguf",params);
    check(model && llama_model_n_layer(model)==36);
#ifdef FOLDA_TRANSFER
    for (int n: {128,157,311,512}) {
#else
    for (int n: {128,512}) {
#endif
        auto cfg=llama_context_default_params();
        cfg.n_ctx=n+256; cfg.n_batch=cfg.n_ubatch=512;
        cfg.type_k=cfg.type_v=GGML_TYPE_F32;
        cfg.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cfg.n_threads=cfg.n_threads_batch=4;
        cfg.offload_kqv=false; cfg.op_offload=false;
        Capture data{n,0};
        cfg.cb_eval=capture; cfg.cb_eval_user_data=&data;
        auto *ctx=llama_init_from_model(model,cfg);
        check(ctx);
        std::ifstream ids(std::to_string(n)+".ids");
        auto *batch=llama_batch_ext_init(ctx);
        for(int i=0;i<n;i++) {
            int id;
            check(bool(ids>>id));
            auto j=llama_batch_ext_add_token(batch,0,id);
            llama_pos pos=i;
            check(j>=0 && llama_batch_ext_set_pos(batch,j,&pos) && llama_batch_ext_set_output_logits(batch,j,i==n-1));
        }
        check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0);
        llama_synchronize(ctx);
        check(data.count==4);
        llama_batch_ext_free(batch);
        llama_free(ctx);
    }
    llama_model_free(model);
    llama_backend_free();
}
