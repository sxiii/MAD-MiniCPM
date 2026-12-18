// tensor-dump: run llama.cpp (CPU) on a given token sequence and write every graph tensor whose name
// matches a regex to disk as f32/i32, plus the logits of every position.
//
// Built against the reference build in ~/llama.cpp-qwen4/build-ref (see build.sh); nothing in that tree is
// modified. Uses only the public llama.h / ggml API (llama.cpp is MIT).
//
// usage: tensor-dump -m MODEL -o OUTDIR -t "id,id,..." [-f REGEX] [-b UBATCH] [--threads N] [--kv f32|f16|q8]
//                    [--ngl N]   (tensor-dump-vk = the same source against the Vulkan build, for --ngl)
//                    [--no-logits] [--gen N] [-T TOKFILE] [--logits-from P] [--tail N]
//   -T TOKFILE: the token ids from a file (separated by commas and/or whitespace) instead of -t
//   --logits-from P: logits.bin holds positions P .. n-1 only (ne[1] = n - P); a deep corpus would not fit otherwise
//   --tail N: the last N tokens (N <= UBATCH) are decoded as a chunk of their own, and tensors are written
//             for that chunk only, to OUTDIR/tail/ (TODO NR3: a deep prompt's indexer scores for its last
//             tokens; every chunk's would be gigabytes)
//   --gen N: after the prompt, decode N tokens greedily one at a time (no tensor dumps for those steps) and
//            write OUTDIR/gen.txt: one line per step "id top1_logit top2_id top2_logit"
//   tokens are decoded in chunks of UBATCH (default: all at once); chunk k writes OUTDIR/c<k>/
//   file name: <tensor name>#<occurrence within the chunk>.bin
//   file layout: "TDMP" u32 version=1, u32 kind (0 = f32, 1 = i32), u32 n_dims=4, i64 ne[4], data (row-major,
//                ne[0] fastest, contiguous even if the graph tensor was a strided view)
//   OUTDIR/logits.bin: same header, kind f32, ne = [n_vocab, n_tokens, 1, 1]
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <regex>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct dump_state {
    std::vector<std::regex> filters;
    fs::path                dir;
    std::map<std::string, int> occ;
    int                     n_written = 0;
    bool                    on = true; // false: this chunk writes nothing (--tail)
};

static bool want(const dump_state & st, const char * name) {
    if (st.filters.empty()) {
        return true;
    }
    for (const auto & r : st.filters) {
        if (std::regex_search(name, r)) {
            return true;
        }
    }
    return false;
}

static void write_header(FILE * f, uint32_t kind, const int64_t ne[4]) {
    const uint32_t hdr[4] = { 0x504d4454u /* "TDMP" */, 1u, kind, 4u };
    fwrite(hdr, sizeof(hdr), 1, f);
    fwrite(ne, sizeof(int64_t), 4, f);
}

static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    auto & st = *static_cast<dump_state *>(ud);
    if (!st.on || !want(st, t->name)) {
        return false;
    }
    if (ask) {
        return true;
    }
    const ggml_type ty = t->type;
    if (ty != GGML_TYPE_F32 && ty != GGML_TYPE_F16 && ty != GGML_TYPE_BF16 && ty != GGML_TYPE_I32) {
        fprintf(stderr, "skip %s: type %s\n", t->name, ggml_type_name(ty));
        return true;
    }
    // copy the full strided extent, then gather into contiguous order
    const size_t ts = ggml_type_size(ty);
    size_t extent = ts;
    for (int i = 0; i < 4; ++i) {
        extent += (size_t) (t->ne[i] - 1) * t->nb[i];
    }
    std::vector<uint8_t> raw(extent);
    ggml_backend_tensor_get(t, raw.data(), 0, extent);

    const int64_t n = ggml_nelements(t);
    std::vector<uint32_t> out(n);
    int64_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
    for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
    for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
    for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
        const uint8_t * p = raw.data() + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
        uint32_t v;
        if (ty == GGML_TYPE_F16) {
            float f = ggml_fp16_to_fp32(*(const ggml_fp16_t *) p);
            memcpy(&v, &f, 4);
        } else if (ty == GGML_TYPE_BF16) {
            uint16_t h;
            memcpy(&h, p, 2);
            v = (uint32_t) h << 16;
        } else {
            memcpy(&v, p, 4);
        }
        out[k++] = v;
    }
    const int o = st.occ[t->name]++;
    const fs::path path = st.dir / (std::string(t->name) + "#" + std::to_string(o) + ".bin");
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        exit(1);
    }
    write_header(f, ty == GGML_TYPE_I32 ? 1u : 0u, t->ne);
    fwrite(out.data(), 4, out.size(), f);
    fclose(f);
    st.n_written++;
    return true;
}

static void quiet_log(enum ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

int main(int argc, char ** argv) {
    std::string model, outdir, toks_s;
    std::vector<std::string> filt;
    int ubatch = 0, threads = 16;
    bool logits = true;
    int ngl = 0; // --ngl N: layers on the GPU (needs a build with a GPU backend: tensor-dump-vk)
    int n_gen = 0;
    int logits_from = 0;
    int tail = 0;
    ggml_type kv = GGML_TYPE_F16;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", a.c_str());
                exit(2);
            }
            return argv[++i];
        };
        if (a == "-m") model = next();
        else if (a == "-o") outdir = next();
        else if (a == "-t") toks_s = next();
        else if (a == "-f") filt.push_back(next());
        else if (a == "-b") ubatch = std::stoi(next());
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--no-logits") logits = false;
        else if (a == "--ngl") ngl = std::stoi(next());
        else if (a == "--gen") n_gen = std::stoi(next());
        else if (a == "--logits-from") logits_from = std::stoi(next());
        else if (a == "--tail") tail = std::stoi(next());
        else if (a == "-T") {
            FILE * tf = fopen(next().c_str(), "rb");
            if (!tf) {
                fprintf(stderr, "cannot open the token file\n");
                return 2;
            }
            char buf[1 << 16];
            size_t k;
            while ((k = fread(buf, 1, sizeof(buf), tf)) > 0) toks_s.append(buf, k);
            fclose(tf);
            for (auto & ch : toks_s) {
                if (ch == ' ' || ch == '\n' || ch == '\t' || ch == '\r') ch = ',';
            }
        }
        else if (a == "--kv") {
            std::string v = next();
            kv = v == "f32" ? GGML_TYPE_F32 : v == "q8" ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        } else {
            fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (model.empty() || outdir.empty() || toks_s.empty()) {
        fprintf(stderr, "usage: tensor-dump -m MODEL -o OUTDIR -t ID,ID,... [-f REGEX]... [-b UBATCH] "
                        "[--threads N] [--kv f32|f16] [--no-logits]\n");
        return 2;
    }
    std::vector<llama_token> toks;
    for (size_t p = 0; p < toks_s.size();) {
        size_t q = toks_s.find(',', p);
        if (q == std::string::npos) q = toks_s.size();
        if (q > p) toks.push_back(std::stoi(toks_s.substr(p, q - p)));
        p = q + 1;
    }
    const int n = (int) toks.size();
    if (ubatch <= 0) ubatch = n;
    if (tail < 0 || tail > std::min(ubatch, n)) {
        fprintf(stderr, "--tail %d: at most UBATCH and the number of tokens\n", tail);
        return 2;
    }
    const int head = n - tail; // tokens in front of the tail chunk

    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    ggml_backend_load_all(); // backends are separate libraries in the Vulkan build
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * mdl = llama_model_load_from_file(model.c_str(), mp);
    if (!mdl) {
        fprintf(stderr, "load failed\n");
        return 1;
    }

    dump_state st;
    for (auto & f : filt) st.filters.emplace_back(f);
    auto cp = llama_context_default_params();
    cp.n_ctx = std::max(512, ((n + n_gen + 255) / 256) * 256);
    cp.n_batch = ubatch;
    cp.n_ubatch = ubatch;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.type_k = kv;
    cp.type_v = kv;
    cp.cb_eval = filt.empty() ? nullptr : cb_eval;
    cp.cb_eval_user_data = &st;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(mdl, cp);
    if (!ctx) {
        fprintf(stderr, "context failed\n");
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mdl));
    std::vector<float> all_logits;

    fs::create_directories(outdir);
    llama_batch b = llama_batch_init(ubatch, 0, 1);
    for (int c = 0, p0 = 0, m = 0; p0 < n; ++c, p0 += m) {
        const bool last = tail > 0 && p0 >= head;
        m = last ? n - p0 : std::min(ubatch, (tail > 0 ? head : n) - p0);
        st.on = tail == 0 || last;
        st.dir = fs::path(outdir) / (last ? std::string("tail") : "c" + std::to_string(c));
        if (st.on) fs::create_directories(st.dir);
        st.occ.clear();
        b.n_tokens = m;
        for (int j = 0; j < m; ++j) {
            b.token[j] = toks[p0 + j];
            b.pos[j] = p0 + j;
            b.n_seq_id[j] = 1;
            b.seq_id[j][0] = 0;
            b.logits[j] = logits ? (p0 + j >= logits_from) : (p0 + j == n - 1);
        }
        if (llama_decode(ctx, b) != 0) {
            fprintf(stderr, "decode failed at chunk %d\n", c);
            return 1;
        }
        for (int j = 0; j < m; ++j) {
            if (b.logits[j]) {
                const float * l = llama_get_logits_ith(ctx, j);
                if (!l) {
                    fprintf(stderr, "no logits for position %d\n", p0 + j);
                    return 1;
                }
                all_logits.insert(all_logits.end(), l, l + n_vocab);
            }
        }
    }
    if (n_gen > 0) {
        st.filters.clear();
        st.filters.emplace_back("^$"); // dump nothing during generation
        FILE * g = fopen((fs::path(outdir) / "gen.txt").c_str(), "w");
        const float * l = llama_get_logits_ith(ctx, -1);
        for (int i = 0; i < n_gen; ++i) {
            int b1 = 0, b2 = -1;
            for (int v = 1; v < n_vocab; ++v) {
                if (l[v] > l[b1]) { b2 = b1; b1 = v; }
                else if (b2 < 0 || l[v] > l[b2]) { b2 = v; }
            }
            fprintf(g, "%d %.6f %d %.6f\n", b1, l[b1], b2, l[b2]);
            b.n_tokens = 1;
            b.token[0] = b1;
            b.pos[0] = n + i;
            b.n_seq_id[0] = 1;
            b.seq_id[0][0] = 0;
            b.logits[0] = 1;
            if (llama_decode(ctx, b) != 0) {
                fprintf(stderr, "decode failed at gen step %d\n", i);
                return 1;
            }
            l = llama_get_logits_ith(ctx, 0);
        }
        fclose(g);
    }
    const int64_t ne[4] = { n_vocab, (int64_t) (all_logits.size() / n_vocab), 1, 1 };
    FILE * f = fopen((fs::path(outdir) / "logits.bin").c_str(), "wb");
    write_header(f, 0u, ne);
    fwrite(all_logits.data(), 4, all_logits.size(), f);
    fclose(f);
    fprintf(stderr, "%d tokens, %d tensors written to %s\n", n, st.n_written, outdir.c_str());
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(mdl);
    return 0;
}
