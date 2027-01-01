// CPU inference with the public llama.cpp evaluation callback. No engine patches.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef SAMPLE_ATTENTION
#include "attention/groups.hpp"
#endif

#ifdef SNAPSHOT_AIF
#include "vm/snapshot.hpp"
#endif

constexpr int input = 1024, batch_size = 256;

struct Capture {
    int dense, layers, k, experts;
    std::vector<std::vector<uint8_t>> rows;

    static bool callback(ggml_tensor * t, bool ask, void * data) {
#ifdef SNAPSHOT_AIF
        if (snapshot::observe(t, ask, static_cast<Capture *>(data)->dense != 0)) return true;
#endif
#ifdef SAMPLE_ATTENTION
        if (t->op == GGML_OP_FLASH_ATTN_EXT && t->ne[2] == 1) {
            auto * c = static_cast<Capture *>(data);
            return sampled::observe(t, ask, c->layers + c->dense);
        }
#endif
        const std::string prefix = "ffn_moe_topk-";
        const std::string name = t->name;
        if (name.compare(0, prefix.size(), prefix) != 0) return false;
        if (ask) return true;
        auto & c = *static_cast<Capture *>(data);
        int layer = std::stoi(name.substr(prefix.size())) - c.dense;
        if (t->type != GGML_TYPE_I32 || t->ne[0] != c.k || t->ne[2] != 1 || t->ne[3] != 1)
            throw std::runtime_error("unexpected top-k tensor shape");
        auto & dst = c.rows.at(layer);
        // top-k is a view into an argsort tensor. nb[1] can exceed k * sizeof(int).
        std::vector<uint8_t> buf(ggml_nbytes(t));
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
        for (int64_t pos = 0; pos < t->ne[1]; ++pos) {
            bool seen[256]{};
            for (int j = 0; j < c.k; ++j) {
                int32_t id;
                std::memcpy(&id, buf.data() + pos*t->nb[1] + j*t->nb[0], sizeof(id));
                if (id < 0 || id >= c.experts || seen[id]) throw std::runtime_error("bad expert ID");
                seen[id] = true;
                dst.push_back(uint8_t(id));
            }
        }
        return true;
    }
    void check(int n) const {
        for (int l = 0; l < layers; ++l) {
            if (rows[l].size() != size_t(n*k))
                throw std::runtime_error("position count mismatch at layer " + std::to_string(l+dense)
                    + ": saw " + std::to_string(rows[l].size()/k) + ", expected " + std::to_string(n));
        }
    }
};

int main(int argc, char **argv) try {
    if (argc != 7) throw std::runtime_error("usage: collect_routes qwen3|deepseek model.gguf prompt.txt out threads outputs|prefill");
    const bool q = std::string(argv[1]) == "qwen3";
    if (!q && std::string(argv[1]) != "deepseek") throw std::runtime_error("unknown model");
    Capture cap = q ? Capture{0,48,8,128,{}} : Capture{1,26,6,64,{}};
    cap.rows.resize(cap.layers);
    const bool benchmark = std::string(argv[6]) == "prefill";
    int threads = std::stoi(argv[5]), outputs = benchmark ? 1 : std::stoi(argv[6]);
    if (threads < 1 || outputs < 1 || outputs > 1024) throw std::runtime_error("invalid run size");
    std::ifstream prompt(argv[3]);
    std::string question;
    if (!std::getline(prompt, question)) throw std::runtime_error("cannot read prompt");
    std::string context(std::istreambuf_iterator<char>(prompt), {});
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[2], mp);
    if (!model || llama_model_n_layer(model) != cap.dense+cap.layers) throw std::runtime_error("wrong model");
    const auto * vocab = llama_model_get_vocab(model);
    auto tokenize = [&](const std::string & s, bool bos) {
        std::vector<llama_token> ids(s.size()+16);
        int n = llama_tokenize(vocab, s.data(), s.size(), ids.data(), ids.size(), bos, true);
        if (n < 0) throw std::runtime_error("tokenization failed");
        ids.resize(n);
        return ids;
    };
    auto tokens = tokenize((q ? "<|im_start|>user\n" : "User: ") + context, true);
    auto suffix = tokenize("\n\n" + question + (q ? "<|im_end|>\n<|im_start|>assistant\n" : "\n\nAssistant:"), false);
    if (suffix.size() >= input || tokens.size()+suffix.size() < input) throw std::runtime_error("bad prompt length");
    tokens.resize(input-suffix.size());
    tokens.insert(tokens.end(), suffix.begin(), suffix.end());
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = cp.n_ubatch = benchmark ? input : batch_size;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = benchmark ? nullptr : Capture::callback;
    cp.cb_eval_user_data = &cap;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("cannot create context");
    if (benchmark) {
        // Separate warm, last-logit-only CPU reference. Do not time routing instrumentation.
        std::ofstream out(argv[4]);
        for (int i = 0; i <= 3; ++i) {
            llama_memory_clear(llama_get_memory(ctx), true);
            auto start = std::chrono::steady_clock::now();
            if (llama_decode(ctx, llama_batch_get_one(tokens.data(), input)))
                throw std::runtime_error("prefill benchmark failed");
            llama_synchronize(ctx);
            auto elapsed = std::chrono::steady_clock::now() - start;
            auto us = std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
            if (i) out << us << std::endl;
            std::cerr << "prefill " << i << " took " << us << " us\n";
        }
        if (!out) throw std::runtime_error("benchmark write failed");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }
    // Request all prefill logits to keep even the final layer's unselected rows in the graph.
    std::vector<int8_t> all(batch_size, 1);
    for (int i = 0; i < input; i += batch_size) {
        auto batch = llama_batch_get_one(tokens.data()+i, batch_size);
        batch.logits = all.data();
        if (llama_decode(ctx, batch)) throw std::runtime_error("prefill failed");
        llama_synchronize(ctx);
        cap.check(i+batch_size);
        std::cerr << "prefill " << i+batch_size << "\n";
    }
    const int nv = llama_vocab_n_tokens(vocab);
    std::vector<int> stop_ids;
    for (int i = 0; i < nv; ++i) if (llama_vocab_is_eog(vocab, i)) stop_ids.push_back(i);
    int suppressed = 0;
    for (int step = 0; step < outputs; ++step) {
        auto * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) throw std::runtime_error("missing logits");
        auto best = std::max_element(logits, logits+nv);
        if (llama_vocab_is_eog(vocab, best-logits)) {
            ++suppressed;
            for (int id : stop_ids) logits[id] = -INFINITY;
            best = std::max_element(logits, logits+nv);
        }
        if (!std::isfinite(*best)) throw std::runtime_error("invalid logits");
        tokens.push_back(best-logits);
        if (step+1 == outputs) break;  // prefill already predicts the first output
        if (llama_decode(ctx, llama_batch_get_one(&tokens.back(), 1))) throw std::runtime_error("decode failed");
        llama_synchronize(ctx);
        cap.check(input+step+1);
        if ((step+1)%128 == 0) std::cerr << "decode " << step+1 << "\n";
    }
    std::ofstream out(argv[4], std::ios::binary);
    for (int i = 0; i < input+outputs-1; ++i)
        for (const auto & layer : cap.rows)
            out.write(reinterpret_cast<const char *>(layer.data()+i*cap.k), cap.k);
    out.close();
    if (!out) throw std::runtime_error("write failed");
    std::cout << "positions=" << input+outputs-1 << " suppressed_eog=" << suppressed << "\n";
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << "\n";
    return 1;
}
