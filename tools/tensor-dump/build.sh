#!/bin/sh
# Builds the tensor-dump oracles against a llama.cpp checkout (read-only use of its public API).
# LLAMA_CPP defaults to ~/ai-models/llama.cpp; the reference build (build-ref) is preferred when
# present, else the main build (build).
set -e
L="${LLAMA_CPP:-$HOME/ai-models/llama.cpp}"
B="$L/build-ref/bin"; [ -d "$B" ] || B="$L/build/bin"
cd "$(dirname "$0")"
cxx() { # cxx <src> <outdir-bin> [extra -I...]
  src="$1"; out="$2"; shift 2
  clang++ -O2 -std=c++17 -Wno-deprecated-declarations "$@" \
    -I"$L/include" -I"$L/ggml/include" "$src" \
    -L"$B" -lllama -lggml -lggml-base -Wl,-rpath,"$B" -o "$out"
}
cxx tensor-dump.cpp tensor-dump
cxx mtp-dump.cpp mtp-dump
cxx dflash-dump.cpp dflash-dump
# the DSpark drafter oracle: target feature extraction + inject + block dumps (parity for phase 4)
cxx dspark-dump.cpp dspark-dump
# the same tool against the Vulkan build (the server's libraries, read-only use): logits of the GPU backend
clang++ -O2 -std=c++17 -Wno-deprecated-declarations \
  -I"$L/include" -I"$L/ggml/include" tensor-dump.cpp \
  -L"$L/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$L/build/bin" \
  -o tensor-dump-vk
# the vision oracle (TODO V2): mtmd on the reference build
cxx vision-dump.cpp vision-dump -I"$L/tools/mtmd" -lmtmd
echo built "$(pwd)/tensor-dump" "$(pwd)/mtp-dump" "$(pwd)/dspark-dump" "$(pwd)/vision-dump"