// mtp-dump: reference data for the MTP block (blk.40) from llama.cpp's CPU backend, driven like
// common/speculative.cpp's draft-mtp (llama.cpp is MIT; only the public API is used).
//
// usage: mtp-dump -m MODEL -o OUTDIR -t ID,ID,... [--depth D] [--threads N]
//   1. target decode of the prompt, every row output, h_nextn of every row        -> tgt_h.bin   [8192, n]
//   2. MTP catch-up: token p with h = h_tgt[p-1] (zeros at p = 0), every row output -> mtp_logits.bin [V, n],
//                                                                                     mtp_h.bin   [8192, n]
//   3. greedy draft of D tokens from id_last = argmax(target logits of the last row), h = h_tgt[n-1],
//      chained through the MTP output row                                          -> drafts.txt "id_last d1 .. dD"
// file layout as tensor-dump ("TDMP" header, f32).
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <cstring>
#include <map>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void write_f32(const fs::path & p, const std::vector<float> & d, int64_t ne0) {
    FILE * f = fopen(p.c_str(), "wb");
    const uint32_t hdr[4] = { 0x504d4454u, 1u, 0u, 4u };
    const int64_t ne[4] = { ne0, (int64_t) (d.size() / ne0), 1, 1 };
    fwrite(hdr, sizeof(hdr), 1, f);
    fwrite(ne, sizeof(ne), 1, f);
    fwrite(d.data(), 4, d.size(), f);
    fclose(f);
}

static int argmax(const float * l, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i) if (l[i] > l[b]) b = i;
    return b;
}

// catch-up graph tensors (names starting with "mtp_" or ending in "-40") -> OUTDIR/catchup/<name>#<occ>.bin
struct cb_state {
    bool on = false;
    fs::path dir;
    std::map<std::string, int> occ;
};
static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    auto & st = *static_cast<cb_state *>(ud);
    const std::string name = t->name;
    const bool want = st.on && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                      (name.rfind("mtp_", 0) == 0 || (name.size() > 3 && name.compare(name.size() - 3, 3, "-40") == 0));
    if (ask || !want) return want;
    std::vector<float> d(ggml_nelements(t));
    ggml_backend_tensor_get(t, d.data(), 0, ggml_nbytes(t));
    const int o = st.occ[name]++;
    FILE * f = fopen((st.dir / (name + "#" + std::to_string(o) + ".bin")).c_str(), "wb");
    const uint32_t hdr[4] = { 0x504d4454u, 1u, 0u, 4u };
    fwrite(hdr, sizeof(hdr), 1, f);
    fwrite(t->ne, sizeof(int64_t), 4, f);
    fwrite(d.data(), 4, d.size(), f);
    fclose(f);
    return true;
}

static void quiet_log(enum ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

int main(int argc, char ** argv) {
    std::string model, outdir, toks_s;
    int depth = 2, threads = 16;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "-m") model = v;
        else if (a == "-o") outdir = v;
        else if (a == "-t") toks_s = v;
        else if (a == "--depth") depth = std::stoi(v);
        else if (a == "--threads") threads = std::stoi(v);
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    std::vector<llama_token> toks;
    for (size_t p = 0; p < toks_s.size();) {
        size_t q = toks_s.find(',', p);
        if (q == std::string::npos) q = toks_s.size();
        toks.push_back(std::stoi(toks_s.substr(p, q - p)));
        p = q + 1;
    }
    const int n = (int) toks.size();
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mtp = true;
    llama_model * mdl = llama_model_load_from_file(model.c_str(), mp);
    if (!mdl) { fprintf(stderr, "load failed\n"); return 1; }
    const int V = llama_vocab_n_tokens(llama_model_get_vocab(mdl));
    const int E = llama_model_n_embd_out(mdl);

    auto cp = llama_context_default_params();
    cp.n_ctx = 512 * ((n + depth + 511) / 512);
    cp.n_batch = cp.n_ubatch = std::max(n, 16);
    cp.n_threads = cp.n_threads_batch = threads;
    cp.no_perf = true;
    llama_context * tgt = llama_init_from_model(mdl, cp);
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cb_state cbs;
    cbs.dir = fs::path(outdir) / "catchup";
    fs::create_directories(cbs.dir);
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &cbs;
    llama_context * dft = llama_init_from_model(mdl, cp);
    if (!tgt || !dft) { fprintf(stderr, "context failed\n"); return 1; }
    llama_set_embeddings_nextn(tgt, true, false);
    llama_set_embeddings_nextn(dft, true, true);
    fs::create_directories(outdir);

    // 1. target
    llama_batch_ext * b = llama_batch_ext_init(tgt);
    for (int k = 0; k < n; ++k) {
        int idx = llama_batch_ext_add_token(b, 0, toks[k]);
        llama_pos pos = k;
        llama_batch_ext_set_pos(b, idx, &pos);
        llama_batch_ext_set_output_logits(b, idx, true);
    }
    if (llama_process(tgt, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "target decode failed\n"); return 1; }
    std::vector<float> h_tgt((size_t) n * E);
    for (int k = 0; k < n; ++k) {
        const float * h = llama_get_embeddings_nextn_ith(tgt, k);
        std::copy(h, h + E, h_tgt.begin() + (size_t) k * E);
    }
    const int id_last = argmax(llama_get_logits_ith(tgt, n - 1), V);
    write_f32(fs::path(outdir) / "tgt_h.bin", h_tgt, E);
    llama_batch_ext_free(b);

    // 2. MTP catch-up over the prompt
    std::vector<float> zeros(E, 0.0f);
    b = llama_batch_ext_init(dft);
    for (int k = 0; k < n; ++k) {
        int idx = llama_batch_ext_add_token(b, 0, toks[k]);
        llama_pos pos = k;
        llama_batch_ext_set_pos(b, idx, &pos);
        const float * h = k == 0 ? zeros.data() : h_tgt.data() + (size_t) (k - 1) * E;
        llama_batch_ext_set_embd_state(b, idx, { h, 1, (size_t) E });
        llama_batch_ext_set_output_logits(b, idx, true);
    }
    cbs.on = true;
    if (llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "mtp catch-up failed\n"); return 1; }
    cbs.on = false;
    std::vector<float> ml((size_t) n * V), mh((size_t) n * E);
    for (int k = 0; k < n; ++k) {
        const float * l = llama_get_logits_ith(dft, k);
        std::copy(l, l + V, ml.begin() + (size_t) k * V);
        const float * h = llama_get_embeddings_nextn_ith(dft, k);
        std::copy(h, h + E, mh.begin() + (size_t) k * E);
    }
    write_f32(fs::path(outdir) / "mtp_logits.bin", ml, V);
    write_f32(fs::path(outdir) / "mtp_h.bin", mh, E);
    llama_batch_ext_free(b);

    // 3. greedy draft chain
    FILE * f = fopen((fs::path(outdir) / "drafts.txt").c_str(), "w");
    fprintf(f, "%d", id_last);
    std::vector<float> h(h_tgt.end() - E, h_tgt.end());
    int tok = id_last;
    for (int i = 0; i < depth; ++i) {
        b = llama_batch_ext_init(dft);
        int idx = llama_batch_ext_add_token(b, 0, tok);
        llama_pos pos = n + i;
        llama_batch_ext_set_pos(b, idx, &pos);
        llama_batch_ext_set_embd_state(b, idx, { h.data(), 1, (size_t) E });
        llama_batch_ext_set_output_logits(b, idx, true);
        if (llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "draft %d failed\n", i); return 1; }
        tok = argmax(llama_get_logits_ith(dft, 0), V);
        const float * ho = llama_get_embeddings_nextn_ith(dft, 0);
        h.assign(ho, ho + E);
        fprintf(f, " %d", tok);
        llama_batch_ext_free(b);
    }
    fprintf(f, "\n");
    fclose(f);
    fprintf(stderr, "%d prompt tokens, drafts written to %s\n", n, outdir.c_str());
    llama_free(dft);
    llama_free(tgt);
    llama_model_free(mdl);
    return 0;
}
