// Optional paired CPU microbenchmark. Replays only the fused attention operation on
// a sample of live input tensors, never writes back to the inference graph or KV.
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace sampled {
using Clock = std::chrono::steady_clock;
struct Layer {
    ggml_tensor q, k, v, mask, y;
    std::vector<unsigned char> query, mask_data;
    std::vector<float> reference;
    explicit Layer(ggml_tensor * t)
      : q(*t->src[0]), k(*t->src[1]), v(*t->src[2]), mask(*t->src[3]), y(*t),
        query(ggml_nbytes(&q)), mask_data(ggml_nbytes(&mask)), reference(ggml_nelements(t)) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || q.ne[1]!=1 || t->ne[3]!=1 ||
            k.type!=GGML_TYPE_F16 || v.type!=GGML_TYPE_F16) throw std::runtime_error("unexpected attention shape");
        std::memcpy(query.data(), q.data, query.size());
        std::memcpy(mask_data.data(), mask.data, mask_data.size());
        std::memcpy(reference.data(), t->data, ggml_nbytes(t));
        q.data = query.data();
        mask.data = mask_data.data();
    }
};
struct Op {
    ggml_tensor q,k,v,y;
    std::vector<float> output;
    static void slice(ggml_tensor & t, int g, int i) {
        if (t.ne[2]==1) return; // DeepSeek shares one latent over all query heads
        if (t.ne[2]%g) throw std::runtime_error("bad head split");
        t.ne[2] /= g;
        t.data = (char *) t.data + i*t.ne[2]*t.nb[2];
    }
    void setup(Layer & l,int g,int i) {
        q = l.q; k = l.k; v = l.v; y = l.y;
        slice(q,g,i); slice(k,g,i); slice(v,g,i);
        y.ne[1] /= g;
        y.nb[2] = y.nb[3] = y.nb[1]*y.ne[1];
        y.src[0] = &q; y.src[1] = &k; y.src[2] = &v; y.src[3] = &l.mask;
        output.resize(ggml_nelements(&y));
        y.data = output.data();
        y.buffer = nullptr;
    }
};
struct Batch {
    int groups;
    std::vector<Op> ops;
    ggml_context * ctx;
    ggml_cgraph * graph;
    ggml_cplan plan;
    std::vector<uint8_t> work;
    explicit Batch(std::vector<Layer> & layers, int g) : groups(g), ops(layers.size()*g) {
        ctx = ggml_init({1024*1024,nullptr,true});
        graph = ggml_new_graph_custom(ctx,ops.size()+1,false);
        for (size_t i=0;i<ops.size();++i) {
            ops[i].setup(layers[i/g],g,i%g);
            ggml_graph_add_node(graph,&ops[i].y);
        }
        plan = ggml_graph_plan(graph,12,nullptr);
        if (plan.n_threads != 12) throw std::runtime_error("bad thread count");
        work.resize(plan.work_size);
        plan.work_data = work.data();
    }
    ~Batch() { ggml_free(ctx); }
    long run() {
        const auto start = Clock::now();
        auto result = ggml_graph_compute(graph,&plan);
        const auto end = Clock::now();
        if (result!=GGML_STATUS_SUCCESS) throw std::runtime_error("failed group run");
        return std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
    }
    float check(const std::vector<Layer> & layers) const {
        float err=0;
        for (size_t i=0; i<ops.size(); ++i) {
            const auto & out=ops[i].output;
            const auto & ref=layers[i/groups].reference;
            if (out.size()*groups!=ref.size()) throw std::runtime_error("output size");
            for(size_t j=0;j<out.size();++j) {
                auto e=std::fabs(out[j]-ref[(i%groups)*out.size()+j]);
                if (!std::isfinite(e)) throw std::runtime_error("non-finite difference");
                err=std::max(err,e);
            }
        }
        if (err>1e-5f) throw std::runtime_error("group result mismatch");
        return err;
    }
};

bool observe(ggml_tensor * t,bool ask,int count) {
    static int step=0;
    static std::vector<Layer> layers;
    int l=-1;
    if (std::sscanf(t->name,"__fattn__-%d",&l)!=1) throw std::runtime_error("bad layer");
    if (ask) {
        if (!l) ++step;
        return step%64==32;
    }
    if (int(layers.size())!=l) throw std::runtime_error("out of order");
    layers.emplace_back(t);
    if (l+1==count) {
        std::vector<std::unique_ptr<Batch>> batches;
        for (int g: {1,2,4}) {
            batches.emplace_back(new Batch(layers,g));
            batches.back()->run(); // one warm-up per shape
            batches.back()->check(layers);
        }
        // All six orders, balanced for position in the measurement sequence.
        int order[3]={0,1,2}, rep=0;
        do {
            for (int i: order) {
                auto & b=*batches[i];
                auto ns=b.run();
                auto diff=b.check(layers);
                std::printf("%d,%ld,%d,%d,%ld,%.9g\n",step,layers.front().k.ne[1],b.groups,rep,ns,diff);
            }
            ++rep;
        } while (std::next_permutation(order,order+3));
        std::fflush(stdout);
        layers.clear();
    }
    return true;
}
}
