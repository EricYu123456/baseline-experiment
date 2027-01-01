// Host work for the VM. Model operands and reference outputs stay on the private input disk.
#pragma once
#include "ggml-cpu.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

using T = ggml_tensor;
using Byte = unsigned char;
using Slot = std::vector<Byte>;
inline void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
static bool mla;
static int layers, topk, width;
static FILE *disk;
static void read_bytes(void *p, size_t n) {
    require(fread(p, 1, n, disk)==n, "short input disk");
}
template<class U> static void load(std::vector<U> &v, size_t n) {
    v.resize(n);
    read_bytes(v.data(), n*sizeof(U));
}
static size_t q8(int cols, int rows) { return size_t(cols/32)*34*rows; }

struct Sample {
    int prompt, step, layer, padded;
    int32_t rope[16], fa[16];
    std::vector<float> x, q, k, v, ref;
    Slot kc, vc, mask;
    void read() {
        int h[4];
        read_bytes(h,sizeof(h));
        prompt=h[0]; step=h[1]; layer=h[2]; padded=h[3];
        require(layer>=0 && layer<layers && prompt==layer%3 && padded==1152+step &&
                step%256==128 && step>0 && step<1024,"bad sample");
        read_bytes(rope,sizeof(rope)); read_bytes(fa,sizeof(fa));
        load(x,2048); load(q,mla?3072:4096); load(k,mla?576:512);
        if (!mla) load(v,512);
        load(kc,padded*(mla?1152:1024));
        if (!mla) load(vc,padded*1024);
        load(mask,padded*2); load(ref,mla?8192:4096);
    }
};
struct Weights {
    Slot q,k,v,nq,nk,kb,vb,wo,gate,up,down,sg,su,sd;
    void read(int layer) {
        load(q,q8(2048,mla?3072:4096)); load(k,q8(2048,mla?576:512));
        if (mla) {
            load(nk,512*4); load(kb,q8(128,512*16)); load(vb,q8(512,128*16));
        } else {
            load(v,q8(2048,512)); load(nq,128*4); load(nk,128*4);
        }
        load(wo,q8(mla?2048:4096,2048));
        if (mla && !layer) return;
        for (auto p : {&gate,&up,&down}) load(*p,q8(2048,width*topk));
        if (mla) for (auto p : {&sg,&su,&sd}) load(*p,q8(2048,2816));
    }
};
static std::vector<Sample> samples;
static std::vector<Weights> weights;
static void load_model(const char *name) {
    disk=fopen(name,"rb");
    require(disk,"could not open input disk");
    uint32_t head[4];
    read_bytes(head,sizeof(head));
    mla=head[1]; layers=head[2]; topk=head[3]; width=mla?1408:768;
    require(head[0]==0x31564d41 && layers==(mla?27:48) && topk==(mla?6:8),"model mismatch");
    samples.resize(layers*4);
    for (auto &s:samples) s.read();
    weights.resize(layers);
    for (int i=0;i<layers;i++) weights[i].read(i);
    char end[4]; read_bytes(end,4);
    require(!memcmp(end,"END1",4),"unexpected data length");
    fclose(disk);
}

struct Graph {
    ggml_context *c=ggml_init({768*1024,nullptr,false});
    ggml_cgraph *g=ggml_new_graph_custom(c,256,false);
    ggml_cplan plan{};
    Slot work;
    T *out=nullptr;
    Graph() = default;
    Graph(const Graph &) = delete;
    ~Graph() {ggml_free(c);}
    T *input(void *ptr, ggml_type type, int a, int b=1, int d=1) {
        ggml_set_no_alloc(c,true);
        auto t=ggml_new_tensor_3d(c,type,a,b,d);
        ggml_set_no_alloc(c,false);
        t->data=ptr;
        return t;
    }
    T *mat(Slot &v,int a,int b,int d=1,int offset=0) {
        require(q8(a,b)*(offset+d)<=v.size(),"weight outside tensor");
        return input(v.data()+q8(a,b)*offset,GGML_TYPE_Q8_0,a,b,d);
    }
    T *norm(T *x,Slot &v) {
        return ggml_mul(c,ggml_rms_norm(c,x,1e-6f),input(v.data(),GGML_TYPE_F32,v.size()/4));
    }
    void add(T *t) {ggml_build_forward_expand(g,t); out=t;}
    void prepare(int threads) {
        plan=ggml_graph_plan(g,threads,nullptr);
        work.resize(plan.work_size); plan.work_data=work.data();
    }
    void run() {require(ggml_graph_compute(g,&plan)==GGML_STATUS_SUCCESS,"graph failed");}
};

struct Heads : Graph {
    T *core;
    Heads(Sample &s,Weights &w,int parts,int i,int threads) {
        const int n=s.padded, heads=(mla?16:32)/parts, kv=mla?1:4/parts;
        T *pos=ggml_new_tensor_1d(c,GGML_TYPE_I32,1);
        const int row=1024+s.step-1;
        *(int *)pos->data=row;
        auto rotate=[&](T *x) {
            T *t=ggml_rope_ext(c,x,pos,nullptr,mla?64:128,GGML_ROPE_TYPE_NEOX,2048,10000,1,0,1,32,1);
            memcpy(t->op_params,s.rope,sizeof(s.rope));
            return t;
        };
        auto store=[&](Byte *dst,T *vec) {
            add(ggml_cpy(c,vec,input(dst,GGML_TYPE_F16,ggml_nelements(vec))));
        };
        T *query,*k,*v;
        if (mla) {
            float *base=s.q.data()+i*heads*192;
            auto q=input(base,GGML_TYPE_F32,192,heads);
            auto plain=ggml_view_3d(c,q,128,1,heads,heads*192*4,192*4,0);
            auto latent=ggml_mul_mat(c,mat(w.kb,128,512,heads,i*heads),plain);
            auto pe=rotate(ggml_view_3d(c,q,64,heads,1,192*4,heads*192*4,128*4));
            query=ggml_concat(c,ggml_permute(c,latent,0,2,1,3),pe,0);
            if (i==0) {
                auto key=norm(input(s.k.data(),GGML_TYPE_F32,512),w.nk);
                auto rot=rotate(input(s.k.data()+512,GGML_TYPE_F32,64));
                store(s.kc.data()+row*1152,ggml_concat(c,key,rot,0));
            }
            k=input(s.kc.data(),GGML_TYPE_F16,576,n);
            v=ggml_view_2d(c,k,512,n,1152,0);
        } else {
            query=rotate(norm(input(s.q.data()+128*i*heads,GGML_TYPE_F32,128,heads),w.nq));
            auto key=rotate(norm(input(s.k.data()+128*i*kv,GGML_TYPE_F32,128,kv),w.nk));
            auto val=input(s.v.data()+128*i*kv,GGML_TYPE_F32,128,kv);
            auto cache=[&](Slot &data,T *vec) {
                Byte *p=data.data()+256*i*kv;
                store(p+1024*row,vec);
                auto all=input(data.data(),GGML_TYPE_F16,512,n);
                return ggml_view_3d(c,all,128,n,kv,1024,256,256*i*kv);
            };
            k=cache(s.kc,key);
            v=cache(s.vc,val);
        }
        query=ggml_permute(c,query,0,2,1,3);
        auto mask=input(s.mask.data(),GGML_TYPE_F16,n);
        core=ggml_flash_attn_ext(c,query,k,v,mask,1,0,0);
        memcpy(core->op_params,s.fa,sizeof(s.fa));
        T *y=core;
        if (mla) {
            auto t=ggml_mul_mat(c,mat(w.vb,512,128,heads,i*heads),ggml_permute(c,y,0,2,1,3));
            y=ggml_cont(c,ggml_permute(c,t,0,2,1,3));
        }
        add(y);
        prepare(threads);
    }
    float error(Sample &s,int i) {
        float err=0;
        const int count=ggml_nelements(core);
        for (int j=0;j<count;++j) {
            float diff=std::abs(((float*)core->data)[j]-s.ref[i*count+j]);
            require(std::isfinite(diff),"non-finite attention");
            err=std::max(err,diff);
        }
        return err;
    }
};

struct Experts : Graph {
    Experts(Sample &s,Weights &w,int hot,int threads) {
        T *x=input(s.x.data(),GGML_TYPE_F32,2048);
        if (hot) {
            T *ids=ggml_new_tensor_2d(c,GGML_TYPE_I32,hot,1);
            for (int i=0;i<hot;++i) ((int *)ids->data)[i]=i;
            auto gate=ggml_mul_mat_id(c,mat(w.gate,2048,width,topk),x,ids);
            auto up=ggml_mul_mat_id(c,mat(w.up,2048,width,topk),x,ids);
            add(ggml_mul_mat_id(c,mat(w.down,width,2048,topk),ggml_swiglu_split(c,gate,up),ids));
        }
        if (mla) {
            auto gate=ggml_mul_mat(c,mat(w.sg,2048,2816),x);
            auto up=ggml_mul_mat(c,mat(w.su,2048,2816),x);
            add(ggml_mul_mat(c,mat(w.sd,2816,2048),ggml_swiglu_split(c,gate,up)));
        }
        if (out) prepare(threads);
    }
};
