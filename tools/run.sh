#!/bin/sh
# works from anywhere: the repo root is one level up from tools/
cd "$(dirname "$0")/.." || exit 1
export AMD_ENGINE_MODEL=$HOME/ai-models/qwen4/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
target/release/amd-engine info
target/release/amd-engine-server --port 8090 --ctx 131072
