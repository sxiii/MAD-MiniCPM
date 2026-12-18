// vision-dump's parts that llama.cpp calls back: the tensor dump of the eval callback, the raw-frame video
// decoder, the position hook. Included once, by vision-dump.cpp.
#pragma once

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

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
};

static void write_header(FILE * f, uint32_t kind, const int64_t ne[4]) {
    const uint32_t hdr[4] = { 0x504d4454u /* "TDMP" */, 1u, kind, 4u };
    fwrite(hdr, sizeof(hdr), 1, f);
    fwrite(ne, sizeof(int64_t), 4, f);
}

static void write_file(const fs::path & path, uint32_t kind, const int64_t ne[4], const void * data, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        exit(1);
    }
    write_header(f, kind, ne);
    fwrite(data, 4, n, f);
    fclose(f);
}

static bool cb_eval(struct ggml_tensor * t, bool ask, void * ud) {
    auto & st = *static_cast<dump_state *>(ud);
    bool want = false;
    for (const auto & r : st.filters) {
        want = want || std::regex_search(t->name, r);
    }
    if (!want) {
        return false;
    }
    if (ask) {
        return true;
    }
    const ggml_type ty = t->type;
    if (ty != GGML_TYPE_F32 && ty != GGML_TYPE_F16 && ty != GGML_TYPE_I32) {
        fprintf(stderr, "skip %s: type %s\n", t->name, ggml_type_name(ty));
        return true;
    }
    const size_t ts = ggml_type_size(ty);
    size_t extent = ts;
    for (int i = 0; i < 4; ++i) {
        extent += (size_t) (t->ne[i] - 1) * t->nb[i];
    }
    std::vector<uint8_t> raw(extent);
    ggml_backend_tensor_get(t, raw.data(), 0, extent);
    std::vector<uint32_t> out(ggml_nelements(t));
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
        } else {
            memcpy(&v, p, 4);
        }
        out[k++] = v;
    }
    const int o = st.occ[t->name]++;
    write_file(st.dir / (std::string(t->name) + "#" + std::to_string(o) + ".bin"), ty == GGML_TYPE_I32 ? 1u : 0u,
               t->ne, out.data(), out.size());
    st.n_written++;
    return true;
}

static void quiet_log(enum ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

// the raw clip as a mtmd video decoder: frames in order, no scaling
struct raw_clip {
    const std::vector<unsigned char> * rgb = nullptr;
    uint32_t w = 0, h = 0;
    int32_t  n = 0, next = 0;
    float    fps = 0.0f;
};

static void * raw_open(void * ud, const char *, const unsigned char *, size_t, mtmd_helper_video_stream_info * info) {
    auto * c = static_cast<raw_clip *>(ud);
    c->next = 0;
    info->width = c->w;
    info->height = c->h;
    info->fps = c->fps;
    info->n_frames = c->n;
    info->duration = (float) c->n / c->fps;
    return c;
}

static bool raw_start(void * state, uint32_t width, uint32_t height, float, bool * fps_picked) {
    auto * c = static_cast<raw_clip *>(state);
    if (fps_picked) *fps_picked = false; // the helper picks frames by index
    if (width != c->w || height != c->h) {
        fprintf(stderr, "mtmd asks for %u x %u frames, the clip has %u x %u: this decoder does not scale\n", width, height,
                c->w, c->h);
        return false;
    }
    return true;
}

static bool raw_read(void * state, unsigned char * rgb, uint32_t width, uint32_t height) {
    auto * c = static_cast<raw_clip *>(state);
    if (c->next >= c->n || width != c->w || height != c->h) {
        return false;
    }
    const size_t sz = (size_t) c->w * c->h * 3;
    if (rgb) {
        memcpy(rgb, c->rgb->data() + (size_t) c->next * sz, sz);
    }
    c->next++;
    return true;
}

static void raw_close(void *) {}

static int32_t keep_pos(const struct mtmd_helper_embd_batch * b, void * ud) {
    auto & pos = *static_cast<std::vector<int32_t> *>(ud);
    for (int i = 0; i < b->n_tokens; ++i) {
        for (int s = 0; s < 4; ++s) {
            pos.push_back(s < b->n_pos ? b->pos[i + s * b->n_tokens] : 0);
        }
    }
    return 0;
}
