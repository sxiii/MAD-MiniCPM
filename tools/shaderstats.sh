#!/usr/bin/env bash
# What RADV's compiler makes of a kernel at a given shape, without the card (TODO K6): compiles the GLSL,
# builds the pipeline on RADV's null winsys (`RADV_FORCE_FAMILY=navi31`, no hardware is opened) and prints
# one line per case from `RADV_DEBUG=shaderstats,nocache` (a cached pipeline prints nothing).
#   tools/shaderstats.sh                       the window's mat-vec kernels at their shipped shapes, 1–4 columns
#   tools/shaderstats.sh <kernel> <wave> [spec constants …]      one case (kernel = kernels/<kernel>.comp)
#   tools/shaderstats.sh window [columns …]    every kernel of a verify window in the form the window runs it
#                                              (TODO P1): the routed experts as 1-column products, the narrow
#                                              Q8_0 shapes at 4 columns; default columns 1 2 3 4
#   SHADERSTATS_ASM=dir                        also write the assembly of every case to dir/
#   SHADERSTATS_DEF="-DNAME=1 …"               extra glslangValidator defines
# Columns: VGPRs the wave allocates, waves per SIMD that leaves (1,536 wave32 VGPRs, at most 16), spilled
# VGPRs, scratch bytes, instructions, bytes of workgroup-shared memory. A shape that spills is rejected.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/shaderstats.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
cargo build --offline --release -q -p gpu --example shaderstats
bin=target/release/examples/shaderstats
one() {
    local k=$1 wave=$2
    shift 2
    # shellcheck disable=SC2086
    [[ -f $tmp/$k.spv ]] || glslangValidator --target-env vulkan1.3 -V -Ikernels/inc ${SHADERSTATS_DEF:-} \
        "kernels/$k.comp" -o "$tmp/$k.spv" > "$tmp/glslang.log" 2>&1 || { cat "$tmp/glslang.log" >&2; exit 1; }
    local dbg=shaderstats
    [[ -n ${SHADERSTATS_ASM:-} ]] && dbg=shaders,shaderstats
    RADV_FORCE_FAMILY=navi31 RADV_DEBUG=$dbg,nocache "$bin" "$tmp/$k.spv" "$wave" "$@" > "$tmp/out" 2>&1 ||
        { cat "$tmp/out" >&2; exit 1; }
    if [[ -n ${SHADERSTATS_ASM:-} ]]; then
        mkdir -p "$SHADERSTATS_ASM"
        cp "$tmp/out" "$SHADERSTATS_ASM/$k-w$wave$(printf -- '-%s' "$@").txt"
    fi
    awk -v name="$k" -v spec="$*" -v wave="$wave" -F': ' '
        /^VGPRs/ { v = $2 } /^Spilled VGPRs/ { sv = $2 } /^Scratch size/ { sc = $2 }
        /^Subgroups per SIMD/ { w = $2 } /^Instructions/ { n = $2 } /^LDS size/ { l = $2 }
        /^Spilled SGPRs/ { ss = $2 }
        END { printf "%-14s wave%s %-14s %5d %6d %8d %8d %6d %6d%s\n", name, wave, spec, v, w, sv, sc, n, l,
              (sv + ss + sc > 0 ? "  SPILLS" : "") }' "$tmp/out"
}
echo "kernel         wave   spec           VGPRs  waves  spilled  scratch  instr    LDS"
if [[ ${1:-} == window ]]; then
    shift
    echo "-- any column count"
    for k in embed ple_mix_win gdn_conv_win gdn_delta_win gdn_gnorm attn_score attn_topk attn_combine \
        moe_route swiglu moe_combine hc_combine sample_pen sample_topk sample_pick; do
        one "$k" 32
    done
    one attn_prep 32 1         # Q8_0 K/V (serving); 0 = F16
    one attn_prep 32 0
    one attn_sparse 32 1
    one attn_sparse 32 0
    one mvr_iq4_xs 32 1        # routed gate / up: every slot is a 1-column product (MVR_DEDUP=0)
    one mvr_q4_k 32 1          # routed down
    for c in ${*:-1 2 3 4}; do
        echo "-- $c column(s); skeleton spec = LPR WG UNROLL NCOL [VLPR]"
        one hc_down_q8_0 32 32 "$c" 4
        one hc_up_q6_k 32 16 "$c"
        one hc_up_q8_0 32 8 "$c"       # output_hc
        one mvd_q5_k 32 "$c"           # GDN qkvz
        one mvd_q8_0 32 "$c" 256       # ssm_out, attn_output
        one mv_q6_k 32 32 256 0 "$c"   # LM head
        if ((c >= 4)); then            # Shapes::DEFAULT.narrow (matvec/rows.rs)
            one mv_q8_0 32 4 256 0 "$c" 16   # attn_q
            one mv_q8_0 32 8 64 0 "$c" 32    # shared gate / up, attn_k / v
            one mv_q8_0 32 4 256 0 "$c" 8    # shared down (K 512)
            one mv_q8_0 32 32 64 0 "$c"      # beta_alpha (64 rows: no narrow rule)
        else
            one mv_q8_0 32 16 256 0 "$c"     # attn_q
            one mv_q8_0 32 32 64 0 "$c"      # shared gate / up, attn_k / v, beta_alpha
            one mv_q8_0 32 8 64 0 "$c"       # shared down
        fi
        one mv_f32 32 32 64 1 "$c"     # router, shared-expert gate logit
        one mv_bf16 32 32 64 1 "$c"    # indexer q / k
    done
    exit 0
fi
if (($# > 0)); then
    one "$@"
    exit 0
fi
for c in 1 2 3 4; do
    echo "-- $c column(s); skeleton spec = LPR WG UNROLL NCOL"
    one mvr_iq4_xs 32 "$c"     # routed gate / up
    one mvr_q4_k 32 "$c"       # routed down
    one hc_down_q8_0 32 32 "$c" 4
    one hc_up_q6_k 32 16 "$c"
    one mvd_q5_k 32 "$c"       # GDN qkvz
    one mvd_q8_0 32 "$c" 256   # ssm_out, attn_output
    one mv_q6_k 32 32 256 0 "$c"   # LM head
    one mv_q8_0 32 16 256 0 "$c"   # attn_q (8192 rows)
    one mv_q8_0 32 32 64 0 "$c"    # shared gate / up, attn_k / v, beta_alpha
    one mv_q8_0 32 8 64 0 "$c"     # shared down (K 512)
    one mv_f32 32 32 64 1 "$c"     # router, shared-expert gate logit
    one mv_bf16 32 32 64 1 "$c"    # indexer q / k
done
