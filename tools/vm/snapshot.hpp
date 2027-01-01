// Capture one third of the layers per prompt. Never feed emulated outputs back into generation.
#include <cstdio>
#include <cstdlib>

namespace snapshot {
static FILE *fp;
static int step, layer, shard;
static bool active;
static int rope[GGML_MAX_OP_PARAMS / sizeof(int)];
static std::vector<float> query, key, value, hidden;

static void save(const void *ptr, size_t n) {
    if (fwrite(ptr, 1, n, fp) != n) throw std::runtime_error("snapshot write failed");
}

static void collect(std::vector<float> &v, ggml_tensor *t) {
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) throw std::runtime_error("unexpected operand");
    float *p = static_cast<float *>(t->data);
    v.assign(p, p + ggml_nelements(t));
}

static bool observe(ggml_tensor *t, bool ask, bool mla) {
    if (!fp) {
        fp = std::fopen(std::getenv("SNAPSHOT_FILE"), "wb");
        shard = std::atoi(std::getenv("SNAPSHOT_SHARD"));
        if (!fp) throw std::runtime_error("missing output");
    }
    if (ask && t->op == GGML_OP_MUL && t->ne[1] == 1 &&
        std::sscanf(t->name, "attn_norm-%d", &layer) == 1) {
        if (layer == 0) ++step;
        active = step % 256 == 128 && layer % 3 == shard;
        return active;
    }
    if (!active) return false;
    if (t->op == GGML_OP_MUL && std::strncmp(t->name, "attn_norm-", 10) == 0) {
        if (!ask) collect(hidden, t);
        return true;
    }
    if (t->op == GGML_OP_MUL_MAT) {
        std::string s(t->src[0]->name);
        auto *out = s.find(".attn_q.") != s.npos ? &query :
                    s.find(".attn_k.") != s.npos || s.find(".attn_kv_a_mqa.") != s.npos ? &key :
                    s.find(".attn_v.") != s.npos ? &value : nullptr;
        if (!out) return false;
        if (!ask) collect(*out, t);
        return true;
    }
    if (t->op == GGML_OP_ROPE) {
        std::memcpy(rope, t->op_params, sizeof(rope));
        return false;
    }
    if (t->op != GGML_OP_FLASH_ATTN_EXT) return false;
    if (ask) return true;
    auto *k = t->src[1], *v = t->src[2], *mask = t->src[3];
    const int padded = k->ne[1], stride = mla ? 1152 : 1024;
    if (hidden.size()!=2048 || query.size()!=(mla?3072:4096) || key.size()!=(mla?576:512) ||
        value.size()!=(mla?0:512) || padded!=1024+step+128 || k->nb[1]!=size_t(stride) ||
        k->type!=GGML_TYPE_F16 || mask->type!=GGML_TYPE_F16 || t->type!=GGML_TYPE_F32 ||
        !ggml_is_contiguous(t) || ggml_nelements(t)!=(mla?8192:4096) ||
        (mla ? v->data!=k->data : v->nb[1]!=1024)) throw std::runtime_error("unexpected attention layout");
    int head[] = {shard, step, layer, padded};
    save(head, sizeof(head));
    save(rope, sizeof(rope));
    save(t->op_params, GGML_MAX_OP_PARAMS);
    for (auto *p : {&hidden, &query, &key, &value}) if (!p->empty()) save(p->data(), p->size()*4);
    save(k->data, padded*stride);
    if (!mla) save(v->data, padded*stride);
    save(mask->data, padded*2);
    save(t->data, ggml_nbytes(t));
    active = false;
    return true;
}
}
