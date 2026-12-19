#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <chrono>

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr,"usage: %s model tokens_csv out_bin kv_type(f16|f32) [n_ctx]\n",argv[0]); return 2; }
    const char * model_path = argv[1];
    std::string csv = argv[2];
    const char * out_path = argv[3];
    std::string kv = argv[4];
    int n_ctx = argc>5 ? atoi(argv[5]) : 2048;
    std::vector<llama_token> tokens;
    size_t pos=0;
    while (pos < csv.size()) {
        size_t next = csv.find(',', pos);
        std::string s = csv.substr(pos, next==std::string::npos ? std::string::npos : next-pos);
        if (!s.empty()) tokens.push_back((llama_token)std::stoi(s));
        if (next==std::string::npos) break;
        pos=next+1;
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.use_extra_bufts = true;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr,"model load failed\n"); return 3; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)n_ctx;
    cp.n_batch = 2048;
    cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.type_k = kv=="f32" ? GGML_TYPE_F32 : GGML_TYPE_F16;
    cp.type_v = kv=="f32" ? GGML_TYPE_F32 : GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    auto t0=std::chrono::steady_clock::now();
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr,"context init failed\n"); return 4; }
    int off = 0;
    while (off < (int)tokens.size()) {
        int len = std::min((int)tokens.size() - off, (int)cp.n_batch);
        llama_batch batch = llama_batch_get_one(tokens.data() + off, len);
        int rc = llama_decode(ctx, batch);
        if (rc != 0) { fprintf(stderr,"decode failed %d at off %d\n",rc,off); return 5; }
        off += len;
    }
    llama_synchronize(ctx);
    auto t1=std::chrono::steady_clock::now();
    const float * logits = llama_get_logits_ith(ctx, -1);
    int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (!logits) { fprintf(stderr,"no logits\n"); return 6; }
    std::vector<float> out(logits, logits+n_vocab);
    FILE * f=fopen(out_path,"wb"); fwrite(out.data(),sizeof(float),out.size(),f); fclose(f);
    int argmax=0; for(int i=1;i<n_vocab;i++) if(out[i]>out[argmax]) argmax=i;
    std::vector<int> idx(n_vocab); for(int i=0;i<n_vocab;i++) idx[i]=i;
    std::partial_sort(idx.begin(),idx.begin()+5,idx.end(),[&](int a,int b){return out[a]>out[b];});
    double ms=std::chrono::duration<double,std::milli>(t1-t0).count();
    printf("{\"engine\":\"llama_cpp_logits\",\"n_tokens\":%zu,\"n_vocab\":%d,\"argmax\":%d,\"top5\":[",tokens.size(),n_vocab,argmax);
    for(int i=0;i<5;i++){ if(i) printf(","); printf("{\"id\":%d,\"logit\":%.9g}",idx[i],out[idx[i]]); }
    printf("],\"decode_ms\":%.4f,\"kv_type\":\"%s\",\"build_commit\":\"%s\"}\n",ms,kv.c_str(),llama_version());
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
