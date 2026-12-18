#!/bin/sh
# References of TODO 9.1b from llama.cpp: refs/q91b/<corpus>/<system>/logits.bin + `from` (first position in it).
#   refs.sh cpu   llama.cpp CPU backend, F16 K/V (system lcpu); no GPU
#   refs.sh vk    llama.cpp Vulkan backend, Q8_0 K/V, ub 512 = the deployed route's arithmetic (system lvk);
#                 needs the card free (`llm down`)
# The text corpus reuses refs/q91 and refs/q91vk (made the same way on 2026-12-07).
set -e
cd "$(dirname "$0")/../.."
M="$HOME/ai-models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
R=refs/q91b
case "$1" in
  cpu) BIN=tools/tensor-dump/tensor-dump;    SYS=lcpu; EXTRA="--kv f16 --threads 16"; OLD=refs/q91 ;;
  vk)  BIN=tools/tensor-dump/tensor-dump-vk; SYS=lvk;  EXTRA="--kv q8 --ngl 99";      OLD=refs/q91vk ;;
  *) echo "usage: refs.sh cpu|vk" >&2; exit 2 ;;
esac
mkdir -p $R/text/$SYS
ln -sf "$(pwd)/$OLD/logits.bin" $R/text/$SYS/logits.bin
echo 0 > $R/text/$SYS/from
for spec in code:0 agent:0 long:18432; do
  c=${spec%%:*}; from=${spec##*:}
  mkdir -p $R/$c/$SYS
  t0=$(date +%s)
  $BIN -m "$M" -o $R/$c/$SYS -T $R/$c.tok -b 512 --logits-from $from $EXTRA 2>&1 | tail -1
  echo $from > $R/$c/$SYS/from
  echo "$c $SYS: $(( $(date +%s) - t0 )) s, $(du -h $R/$c/$SYS/logits.bin | cut -f1)"
done
