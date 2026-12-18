// dflash-dump: reference data for the DFlash2 drafter from llama.cpp's CPU backend, driven like
// common/speculative.cpp's draft-dflash2 (llama.cpp is MIT; only the public API is used). TODO DF1.
//
// usage: dflash-dump -m MODEL -d DRAFTER -o OUTDIR (-t ID,ID,... | -T FILE) [--threads N] [--rounds R] [--np N]
//   --np N: replay mode, see below in main (acceptance of the drafter on a given text; TODO DF3)
//   1. target decode of the n prompt tokens with the inputs of the drafter's target layers extracted
//                                                    -> feats.bin [n_layers * n_embd, n] (the order of `fc`)
//   2. injection of those features at positions 0 .. n-1 into the drafter's K/V cache
//                                                    -> inject/<graph tensor>#<occ>.bin
//   3. one block [id_last, MASK x 7] at positions n .. n+7, id_last = argmax of the target's last row
//                                                    -> block/<graph tensor>#<occ>.bin,
//                                                       lattice.bin [n_embd_draft, 8], path.txt "id_last d1 .. d7"
//   With --rounds R > 1 the target then decodes id_last and the first proposal, their features are injected
//   and the next block is drafted (round directories r1, r2, ...): the incremental path of a serving loop.
// file layout as tensor-dump ("TDMP" header, f32). Both K/V caches have the default type (fp16), as in
// tensor-dump; the drafter's windowed cache stays fp16 whatever type is asked for.
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void write_f32(const fs::path & p, const float * d, int64_t ne0, int64_t ne1) {
    FILE * f = fopen(p.c_str(), "wb");
    const uint32_t hdr[4] = { 0x504d4454u, 1u, 0u, 4u };
    const int64_t ne[4] = { ne0, ne1, 1, 1 };
    fwrite(hdr, sizeof(hdr), 1, f);
    fwrite(ne, sizeof(ne), 1, f);
    fwrite(d, 4, (size_t) (ne0 * ne1), f);
    fclose(f);
}

static int argmax(const float * l, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i) if (l[i] > l[b]) b = i;
    return b;
}

struct cb_state {
    bool on = false;
    fs::path dir;
    std::map<std::string, int> occ;
};
static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    auto & st = *static_cast<cb_state *>(ud);
    const std::string name = t->name;
    // named graph tensors only (cb() names end in "-<layer>"; leaf and unnamed nodes are skipped)
    static const char * whole[] = { "result_norm", "result_output", "inp_noise_embd", "inp_g_embeddings" };
    bool named = name.find('-') != std::string::npos;
    for (const char * w : whole) named = named || name == w;
    const bool want = st.on && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && named &&
                      name.find(".weight") == std::string::npos &&
                      name.find(' ') == std::string::npos && name.find('(') == std::string::npos;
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
    std::string model, drafter, outdir, toks_s;
    int threads = 16, rounds = 1, np = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "-m") model = v;
        else if (a == "-d") drafter = v;
        else if (a == "-o") outdir = v;
        else if (a == "-t") toks_s = v;
        else if (a == "--threads") threads = std::stoi(v);
        else if (a == "--rounds") rounds = std::stoi(v);
        else if (a == "--np") np = std::stoi(v);
        else if (a == "-T") {
            FILE * tf = fopen(v.c_str(), "r");
            if (!tf) { fprintf(stderr, "cannot read %s\n", v.c_str()); return 2; }
            char buf[4096];
            size_t k;
            while ((k = fread(buf, 1, sizeof(buf), tf)) > 0) toks_s.append(buf, k);
            fclose(tf);
            while (!toks_s.empty() && (toks_s.back() == '\n' || toks_s.back() == ' ')) toks_s.pop_back();
        }
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    std::vector<llama_token> toks;
    for (size_t p = 0; p < toks_s.size();) {
        size_t q = toks_s.find(',', p);
        if (q == std::string::npos) q = toks_s.size();
        toks.push_back(std::stoi(toks_s.substr(p, q - p)));
        p = q + 1;
    }
    int n = (int) toks.size();
    if (model.empty() || drafter.empty() || outdir.empty() || n == 0) {
        fprintf(stderr, "usage: dflash-dump -m MODEL -d DRAFTER -o OUTDIR -t ID,ID,...\n");
        return 2;
    }
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * mdl = llama_model_load_from_file(model.c_str(), mp);
    llama_model * dmd = llama_model_load_from_file(drafter.c_str(), mp);
    if (!mdl || !dmd) { fprintf(stderr, "load failed\n"); return 1; }
    const int V  = llama_vocab_n_tokens(llama_model_get_vocab(mdl));
    const int E  = llama_model_n_embd(mdl);
    const int ED = llama_model_n_embd(dmd);
    const int32_t * lids = llama_model_target_layer_ids(dmd);
    const int NL = (int) llama_model_target_layer_ids_n(dmd);
    const int top_k = llama_model_dflash_selector_top_k(dmd);
    const llama_token mask = llama_vocab_mask(llama_model_get_vocab(dmd));
    const int BLOCK = 8;

    auto cp = llama_context_default_params();
    cp.n_ctx = 512 * ((n + 2 * rounds + BLOCK + 511) / 512);
    cp.n_batch = cp.n_ubatch = std::max(n, 16);
    cp.n_threads = cp.n_threads_batch = threads;
    cp.no_perf = true;
    llama_context * tgt = llama_init_from_model(mdl, cp);
    if (!tgt) { fprintf(stderr, "target context failed\n"); return 1; }
    cb_state cbs;
    cp.cb_eval = cb_eval;
    cp.cb_eval_user_data = &cbs;
    cp.ctx_other = tgt;
    llama_context * dft = llama_init_from_model(dmd, cp);
    if (!dft) { fprintf(stderr, "draft context failed\n"); return 1; }
    for (int k = 0; k < NL; ++k) llama_set_embeddings_layer_inp(tgt, (uint32_t) lids[k], true);
    llama_set_embeddings_nextn(dft, true, false);
    llama_set_causal_attn(dft, true);
    fs::create_directories(outdir);
    fprintf(stderr, "target n_embd %d, drafter n_embd %d, layers %d, top_k %d, mask %d\n", E, ED, NL, top_k, mask);

    if (np > 0) {
        // --np N: the tokens are a prompt of N tokens and the text a run emitted after it. The target decodes
        // all of them once; at every emitted position p the drafter holds the features of the positions
        // before p and drafts [token p, MASK x 7]. Written: replay.txt, one line per position
        // "p m d1 .. d7" with m = the leading proposals equal to the tokens that follow.
        llama_batch_ext * b = llama_batch_ext_init(tgt);
        for (int k = 0; k < n; ++k) {
            int idx = llama_batch_ext_add_token(b, 0, toks[k]);
            llama_pos pos = k;
            llama_batch_ext_set_pos(b, idx, &pos);
            llama_batch_ext_set_output_logits(b, idx, false);
        }
        if (llama_process(tgt, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "target decode failed\n"); return 1; }
        std::vector<float> feats((size_t) n * NL * E);
        for (int k = 0; k < NL; ++k) {
            const float * layer = llama_get_embeddings_layer_inp(tgt, (uint32_t) lids[k]);
            if (!layer) { fprintf(stderr, "layer %d input not extracted\n", lids[k]); return 1; }
            for (int i = 0; i < n; ++i) {
                memcpy(feats.data() + (size_t) i * NL * E + (size_t) k * E, layer + (size_t) i * E, (size_t) E * 4);
            }
        }
        llama_batch_ext_free(b);
        auto inject = [&](int p0, int p1) {
            llama_batch_ext * bi = llama_batch_ext_init(dft);
            for (int i = p0; i < p1; ++i) {
                const llama_pos pos_arr[4] = { i, i, i, 0 };
                int idx = llama_batch_ext_add_embd(bi, 0, { feats.data() + (size_t) i * NL * E, 1, (size_t) NL * E });
                llama_batch_ext_set_pos(bi, idx, pos_arr);
                llama_batch_ext_set_output_logits(bi, idx, false);
            }
            const int rc = llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, bi);
            llama_batch_ext_free(bi);
            return rc == 0;
        };
        if (!inject(0, np)) { fprintf(stderr, "injection failed\n"); return 1; }
        FILE * f = fopen((fs::path(outdir) / "replay.txt").c_str(), "w");
        long sum = 0;
        for (int p = np; p < n; ++p) {
            llama_batch_ext * bb = llama_batch_ext_init(dft);
            for (int i = 0; i < BLOCK; ++i) {
                int idx = llama_batch_ext_add_token(bb, 0, i == 0 ? toks[p] : mask);
                llama_pos pos = p + i;
                llama_batch_ext_set_pos(bb, idx, &pos);
                llama_batch_ext_set_output_logits(bb, idx, false);
            }
            if (llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, bb) != 0) { fprintf(stderr, "block failed\n"); return 1; }
            llama_batch_ext_free(bb);
            const float * lattice = llama_get_embeddings_nextn(dft);
            int pred = 0, m = 0;
            bool run = true;
            std::string line;
            for (int i = 1; i < BLOCK; ++i) {
                const float * row = lattice + (size_t) i * ED;
                pred = argmax(row + top_k + (size_t) pred * top_k, top_k);
                const int d = (int) row[pred];
                line += " " + std::to_string(d);
                run = run && p + i < n && toks[p + i] == d;
                m += run;
            }
            fprintf(f, "%d %d%s\n", p, m, line.c_str());
            sum += m;
            llama_memory_seq_rm(llama_get_memory(dft), 0, p, -1);
            if (!inject(p, p + 1)) { fprintf(stderr, "injection failed\n"); return 1; }
        }
        fclose(f);
        fprintf(stderr, "%d positions, mean accepted prefix %.2f of 7\n", n - np, (double) sum / (n - np));
        return 0;
    }

    int pos0 = 0;      // first position the target has not decoded yet
    for (int r = 0; r < rounds; ++r) {
        const fs::path rd = rounds == 1 ? fs::path(outdir) : fs::path(outdir) / ("r" + std::to_string(r));
        fs::create_directories(rd / "inject");
        fs::create_directories(rd / "block");
        const int m = (int) toks.size() - pos0;

        // 1. target over the new tokens
        llama_batch_ext * b = llama_batch_ext_init(tgt);
        for (int k = 0; k < m; ++k) {
            int idx = llama_batch_ext_add_token(b, 0, toks[pos0 + k]);
            llama_pos pos = pos0 + k;
            llama_batch_ext_set_pos(b, idx, &pos);
            llama_batch_ext_set_output_logits(b, idx, k == m - 1);
        }
        if (llama_process(tgt, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "target decode failed\n"); return 1; }
        std::vector<float> feats((size_t) m * NL * E);
        for (int k = 0; k < NL; ++k) {
            const float * layer = llama_get_embeddings_layer_inp(tgt, (uint32_t) lids[k]);
            if (!layer) { fprintf(stderr, "layer %d input not extracted\n", lids[k]); return 1; }
            for (int i = 0; i < m; ++i) {
                memcpy(feats.data() + (size_t) i * NL * E + (size_t) k * E, layer + (size_t) i * E, (size_t) E * 4);
            }
        }
        const int id_last = argmax(llama_get_logits_ith(tgt, -1), V);
        write_f32(rd / "feats.bin", feats.data(), (int64_t) NL * E, m);
        llama_batch_ext_free(b);

        // 2. injection
        b = llama_batch_ext_init(dft);
        for (int i = 0; i < m; ++i) {
            const llama_pos p = pos0 + i;
            const llama_pos pos_arr[4] = { p, p, p, 0 };
            int idx = llama_batch_ext_add_embd(b, 0, { feats.data() + (size_t) i * NL * E, 1, (size_t) NL * E });
            llama_batch_ext_set_pos(b, idx, pos_arr);
            llama_batch_ext_set_output_logits(b, idx, false);
        }
        cbs.dir = rd / "inject";
        cbs.occ.clear();
        cbs.on = true;
        if (llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "injection failed\n"); return 1; }
        cbs.on = false;
        llama_batch_ext_free(b);
        pos0 += m;

        // 3. the block
        b = llama_batch_ext_init(dft);
        for (int i = 0; i < BLOCK; ++i) {
            int idx = llama_batch_ext_add_token(b, 0, i == 0 ? id_last : mask);
            llama_pos pos = pos0 + i;
            llama_batch_ext_set_pos(b, idx, &pos);
            llama_batch_ext_set_output_logits(b, idx, false);
        }
        cbs.dir = rd / "block";
        cbs.occ.clear();
        cbs.on = true;
        if (llama_process(dft, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "block failed\n"); return 1; }
        cbs.on = false;
        llama_batch_ext_free(b);
        const float * lattice = llama_get_embeddings_nextn(dft);
        if (!lattice) { fprintf(stderr, "no lattice\n"); return 1; }
        write_f32(rd / "lattice.bin", lattice, ED, BLOCK);

        // the greedy walk of common_speculative_impl_draft_dflash2::draft
        FILE * f = fopen((rd / "path.txt").c_str(), "w");
        fprintf(f, "%d", id_last);
        int pred = 0, first = -1;
        for (int i = 1; i < BLOCK; ++i) {
            const float * row = lattice + (size_t) i * ED;
            const float * sc = row + top_k + (size_t) pred * top_k;
            pred = argmax(sc, top_k);
            fprintf(f, " %d", (int) row[pred]);
            if (i == 1) first = (int) row[pred];
        }
        fprintf(f, "\n");
        fclose(f);
        // the block's cells leave the cache (the driver's seq_rm from pos0)
        llama_memory_seq_rm(llama_get_memory(dft), 0, pos0, -1);
        toks.push_back(id_last);
        toks.push_back(first);
        fprintf(stderr, "round %d: %d positions injected, block at %d\n", r, m, pos0);
    }
    llama_free(dft);
    llama_free(tgt);
    llama_model_free(dmd);
    llama_model_free(mdl);
    return 0;
}
