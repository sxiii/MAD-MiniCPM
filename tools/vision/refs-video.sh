#!/bin/sh
# Video oracle dumps (TODO AV3): llama.cpp's mtmd video path on the CPU for the clips of clips.py.
# CPU only; the text model is mapped, not copied. Output: refs/video/<case>/ (gitignored).
# The frames reach mtmd through its decoder interface (vision-dump --video), not through ffmpeg.
set -e
cd "$(dirname "$0")/../.."
D="$HOME/ai-models/qwen4/UD-IQ4_XS"
M="$D/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
P="$HOME/ai-models/UD-IQ4_XS/mmproj-BF16.gguf"
R=refs/video
V=tools/tensor-dump/vision-dump
python3 -I tools/vision/clips.py $R/clip
run() { # name, clip, extra args
  n=$1; c=$2; shift 2
  $V -m "$M" --mmproj "$P" -o $R/$n --video $R/clip/$c.rgb $(cat $R/clip/$c.txt) "$@"
}
Q='<|im_start|>user\n<__media__>Describe this video.<|im_end|>\n<|im_start|>assistant\n'
Q=$(printf "$Q")
T='-f ^inp_raw$ -f ^patch_bias$ -f ^inp_pos_emb$ -f ^layer_out-'
# tower only, f32 attention: the oracle of the CPU reference (every pair's tensors, #k = pair k)
run pairs3-v pairs3 --no-llm $T
run odd5-v odd5 --no-llm $T
# tower + language model: sequence, positions, logits
run pairs3 pairs3 -p "$Q"
run odd5 odd5 -p "$Q"
run limit768 limit768 -p "$Q"
run big4 big4 -p "$Q"
# the same with the language model's graph tensors, per chunk (crates/reference/tests/video.rs)
run pairs3-lf pairs3 -p "$Q" --lf '^(l_last|hc_combine)-[0-9]+$' --lf '^(Qcur|Kcur|indexer_pool_k_new|indexer_q)-3$' \
  --lf '^(model.input_embed|hc_init|ple_embd)$'
# the upstream processor's form: the template's <|vision_start|> ... <|vision_end|> stays around the whole video
W=$(printf '<|im_start|>user\n<|vision_start|><__media__><|vision_end|>Describe this video.<|im_end|>\n<|im_start|>assistant\n')
run pairs3-outer pairs3 -p "$W"
run big4-outer big4 -p "$W"
# as served (flash attention in the tower)
run pairs3-fa pairs3 -p "$Q" --fa
run big4-fa big4 -p "$Q" --fa
