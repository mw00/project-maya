// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Checkpoint-backed component observations through the unchanged public Maya API.
#include "q4_dflash2.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

static std::vector<float> pattern(size_t n, int salt) {
    std::vector<float> v(n);
    for (size_t i=0;i<n;++i) v[i]=float(int((i*37+salt)%257)-128)/256.0f;
    return v;
}
static void save(const std::filesystem::path &p,const std::vector<float>&v) {
    std::ofstream f(p,std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(float));
    if(!f) throw std::runtime_error("output write failed");
}
int main(int argc,char**argv) {
    std::cout << "Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya\n";
    if(argc!=3) return 2;
    auto m=q4::dflash2_model::load(argv[1]);
    std::filesystem::path out(argv[2]);std::filesystem::create_directories(out);
    const auto& c=m->cfg();
    const int H=c.hidden_size, W=int(c.target_layer_ids.size())*H;
    const int KV=c.num_key_value_heads*c.head_dim;
    auto taps=pattern(3*W,11);std::vector<float> projected;
    m->project_context(taps.data(),3,projected);save(out/"taps.f32",taps);save(out/"projected.f32",projected);
    for(int layer:{0,c.num_hidden_layers-1}) {
        for(int pos:{0,31,2047,2048,65535}) {
            std::vector<float> k(KV),v(KV);
            m->context_kv(layer,projected.data(),pos,k.data(),v.data());
            auto stem=std::to_string(layer)+"_"+std::to_string(pos);
            save(out/("k_"+stem+".f32"),k);save(out/("v_"+stem+".f32"),v);
        }
        const int n=2*c.block_size;
        auto x=pattern(n*H,17),z=pattern(n*H,41);
        for(bool mlp:{false,true}) {
            std::vector<float> prepared,coeff,finished;
            m->conv_prepare(layer,mlp,x.data(),n,prepared,coeff);
            m->conv_finish(layer,mlp,z.data(),n,coeff.data(),finished);
            auto stem=std::to_string(layer)+(mlp?"_mlp":"_attn");
            save(out/("x_"+stem+".f32"),x);save(out/("z_"+stem+".f32"),z);
            save(out/("coeff_"+stem+".f32"),coeff);save(out/("prepare_"+stem+".f32"),prepared);
            save(out/("finish_"+stem+".f32"),finished);
        }
    }
    std::cout<<"real checkpoint component observations complete; "<<m->tensor_count()<<" tensors\n";
}
