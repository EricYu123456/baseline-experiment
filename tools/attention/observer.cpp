// Standalone Linux timing observer for CPU llama.cpp 927dada6. Link with collect_routes.cpp.
// No split inside attention. The master thread timestamps completed ggml operations only
// AFTER their existing trailing worker barrier, including native worker synchronization.
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Stamp = Clock::time_point;
thread_local Stamp * pending = nullptr;
struct Events {
    std::vector<Stamp> stamps;
    size_t count = 0;
};
bool completed(void * p) {
    auto & ev = *static_cast<Events *>(p);
    if (pending || ev.count == ev.stamps.size()) std::abort();
    pending = &ev.stamps[ev.count++];
    return false;
}

template<class Func> Func next_symbol(const char * name) {
    auto func = reinterpret_cast<Func>(dlsym(RTLD_NEXT, name));
    if (!func) { std::fprintf(stderr, "missing symbol %s\n", name); std::abort(); }
    return func;
}

// Match the sole native fusion in ggml_cpu_try_fuse_ops at the pinned revision.
bool fused(const ggml_cgraph * g, int i) {
    auto * n = g->nodes[i];
    if (n->op != GGML_OP_RMS_NORM || !ggml_can_fuse(g, i, {GGML_OP_RMS_NORM, GGML_OP_MUL})) return false;
    auto * mul = g->nodes[i+1];
    auto * w = mul->src[mul->src[0] == n ? 1 : 0];
    return n->src[0]->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32
           && w->ne[0] == n->ne[0] && w->nb[0] == sizeof(float);
}

void record(ggml_cgraph * g, const Events & ev, Stamp start) {
    static unsigned graph = 0;
    static FILE * out = std::fopen(std::getenv("ATTN_LOG"), "w");
    if (!out) std::abort();
    size_t next = 0;
    Stamp last = start;
    for (int i = 0; i < g->n_nodes; ++i) {
        auto * t = g->nodes[i];
        if (ggml_op_is_empty(t->op) || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
        if (fused(g,i)) t = g->nodes[++i];
        if (next >= ev.count) { std::fprintf(stderr, "missing barrier at %s\n", t->name); std::abort(); }
        auto end = ev.stamps[next++];
        auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - last).count();
        last = end;
        std::fprintf(out,"%u\t%s\t%s\t%s\t%ld\t%ld\t%ld\t%ld\n",graph,ggml_op_name(t->op),
              t->name,t->src[0] ? t->src[0]->name : "-",t->ne[1],t->op == GGML_OP_FLASH_ATTN_EXT ? t->src[1]->ne[1] : 0,t->ne[2],ns);
    }
    if (next != ev.count) {std::fprintf(stderr,"sync count %zu vs %zu\n",next,ev.count); std::abort();}
    ++graph;
}
}

extern "C" void ggml_barrier(ggml_threadpool * pool) {
    static auto real = next_symbol<decltype(&ggml_barrier)>("ggml_barrier");
    real(pool);
    if (pending) {
        *pending = Clock::now();
        pending = nullptr;
    }
}

extern "C" ggml_status ggml_graph_compute(ggml_cgraph * g, ggml_cplan * plan) {
    static auto real = next_symbol<decltype(&ggml_graph_compute)>("ggml_graph_compute");
    if (!std::getenv("ATTN_LOG")) return real(g,plan);
    if (plan->abort_callback || plan->use_ref || std::getenv("GGML_CPU_DISABLE_FUSION")) std::abort();
    Events ev;
    ev.stamps.resize(g->n_nodes);
    auto copy = *plan;
    copy.abort_callback = completed;
    copy.abort_callback_data = &ev;
    auto begin = Clock::now();
    auto status = real(g,&copy);
    if (pending) { std::fprintf(stderr,"missing thread barrier\n"); std::abort(); }
    record(g,ev,begin);
    return status;
}
