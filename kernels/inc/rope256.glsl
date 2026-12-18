// RoPE of the DSpark drafter (phase 4): FULL-HEAD NeoX over 256 dims — 128 pairs (m, m + 128),
// theta_m = pos · s^m on the f32 ladder (s = base^(-2/256) computed on the host), cos/sin evaluated
// in f64 and rounded once to f32 — the same contract as `rope.glsl` (which covers the target's
// 64-dim interleaved-M-RoPE). llama.cpp classifies the drafter MROPE (degenerate sections
// [128, 0, 0, 0]) but with no rope.dimension_count its n_dims is the head dim, every section reads
// the temporal position, so the rotation is exactly this plain full-head NeoX.
//
// Shared names are suffixed `_256` so a kernel may include both rope helpers.

const double R256_TWO_PI_HI = 6.283185307179586LF;
const double R256_TWO_PI_LO = 2.4492935982947064e-16LF;

void sincos_f64_256(float th, out float s, out float c) {
    double x = double(th);
    double k = floor(x / R256_TWO_PI_HI + 0.5LF);
    double r = (x - k * R256_TWO_PI_HI) - k * R256_TWO_PI_LO; // |r| <= pi (+ tiny)
    double r2 = r * r;
    double ts = r, ss = r, tc = 1.0LF, sc = 1.0LF;
    [[unroll]] for (int n = 1; n <= 14; n++) {
        ts *= -r2 / double((2 * n) * (2 * n + 1));
        tc *= -r2 / double((2 * n - 1) * (2 * n));
        ss += ts;
        sc += tc;
    }
    s = float(ss);
    c = float(sc);
}

shared float rope256_c[128];
shared float rope256_s[128];
shared float rope256_red[8];
shared float rope256_xs[256];

// Fills rope256_c / rope256_s for position `pos` (256 threads; contains a barrier).
void rope256_table(uint pos, float scale) {
    uint m = gl_LocalInvocationIndex;
    if (m < 128u) {
        float th = float(pos);
        for (uint i = 0u; i < m; i++) th *= scale;
        float s, c;
        sincos_f64_256(th, s, c);
        rope256_c[m] = c;
        rope256_s[m] = s;
    }
    barrier();
}

// rms_norm(x) · gamma over one 256-dim head (one value per thread), then the full-head NeoX
// rotation. Two barriers inside; all threads of the workgroup must call together.
float norm_rope256(float x, float gamma, float eps) {
    uint i = gl_LocalInvocationIndex;
    float ss = subgroupAdd(x * x);
    if (subgroupElect()) rope256_red[gl_SubgroupID] = ss;
    barrier();
    float tot = 0.0;
    for (uint g = 0u; g < 8u; g++) tot += rope256_red[g];
    float y = x * (1.0 / sqrt(tot / 256.0 + eps)) * gamma;
    rope256_xs[i] = y;
    barrier();
    uint m = i < 128u ? i : i - 128u;
    float c = rope256_c[m];
    float s = rope256_s[m];
    float r = i < 128u ? y * c - rope256_xs[i + 128u] * s : rope256_xs[i - 128u] * s + y * c;
    barrier();
    return r;
}