#!/bin/sh
# Vision oracle dumps (TODO V2): llama.cpp's mtmd on the CPU for the test images of images.py.
# CPU only; the text model is mapped, not copied. Output: refs/vision/<case>/ (gitignored).
set -e
cd "$(dirname "$0")/../.."
D="$HOME/ai-models/qwen4/UD-IQ4_XS"
M="$D/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
P="$HOME/ai-models/UD-IQ4_XS/mmproj-BF16.gguf"
R=refs/vision
V=tools/tensor-dump/vision-dump
python3 -I tools/vision/images.py $R/img
size() { python3 -I -c "from PIL import Image; import sys; print(*Image.open(sys.argv[1]).size)" "$1"; }
run() { # name, case, extra args
  n=$1; c=$2; shift 2
  $V -m "$M" --mmproj "$P" -o $R/$n --image $R/img/$c.rgb $(size $R/img/$c.png) "$@"
}
T='-f ^inp_raw$ -f ^patch_bias$ -f ^inp_pos_emb$ -f ^ln1-0$ -f ^Qcur_rope-0$ -f ^attn_out-0$ -f ^layer_out-'
# tower only, f32 attention: the oracle of the CPU reference
run sq768 sq768 --no-llm $T
run wide1000 wide1000 --no-llm $T
run tall300 tall300 --no-llm $T
run hd1920 hd1920 --no-llm --min-tokens 1024 --max-tokens 1024
# tower + language model
run small100 small100 $T
# the same with the language model's graph tensors (crates/reference/tests/vit_llm.rs)
run small100-lf small100 --lf '^(l_last|hc_combine)-[0-9]+$' --lf '^(Qcur|Kcur|indexer_pool_k_new|indexer_q)-3$' \
  --lf '^(model.input_embed|hc_init|ple_embd)$'
run wide1000-llm wide1000
# as served (flash attention in the tower): the distance llama.cpp has to itself
run small100-fa small100 --fa
run wide1000-fa wide1000 --fa
