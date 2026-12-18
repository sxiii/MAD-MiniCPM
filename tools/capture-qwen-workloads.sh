#!/usr/bin/env bash
# Capture real Qwen Code requests as replayable workloads (TODO B3a). No GPU, no model.
#
#   tools/capture-qwen-workloads.sh [WORKDIR]
#
# Copies bench/workloads/qwen-session/project (a small Python module with one planted bug) to
# WORKDIR/project, points Qwen Code at tools/workload-capture.py through a project-level
# .qwen/settings.json (the provider entry of ~/.qwen/settings.json with its baseUrl moved to the mock,
# because the provider's baseUrl wins over --openai-base-url), and runs one headless task with
# --approval-mode yolo. The mock answers the main turns from qwen-session/script.json (run the tests,
# read the file, edit, run again, summary); Qwen Code executes those tools for real, so the tool
# results in the history are real. Every request lands in WORKDIR/requests; three of them are copied to
# bench/workloads/ with the sampling of bench/PROTOCOL.md stripped down to what the runner overrides:
#   qwen-toolcall.json  request 1: system prompt + tools + task, the model must answer with a tool call
#   qwen-patch.json     request 3: after the test output and the file, the model must write the edit
#   qwen-memory.json    the managed-memory subagent Qwen Code runs after the answer (thinking on)
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
work=${1:-$(mktemp -d)}
port=8097
src=$repo/bench/workloads/qwen-session
rm -rf "$work/project" "$work/requests"
mkdir -p "$work"
cp -r "$src/project" "$work/project"
sed "s#@PROJECT@#$work/project#g" "$src/script.json" > "$work/script.json"
mkdir -p "$work/project/.qwen"
python3 - "$work/project/.qwen/settings.json" "$port" <<'EOF'
import json, os, sys
s = json.load(open(os.path.expanduser("~/.qwen/settings.json")))
url = f"http://127.0.0.1:{sys.argv[2]}/v1"
p = {"model": {"name": s["model"]["name"], "baseUrl": url}, "modelProviders": s["modelProviders"]}
for e in p["modelProviders"]["openai"]:
    e["baseUrl"] = url
json.dump(p, open(sys.argv[1], "w"), indent=1)
EOF

python3 "$repo/tools/workload-capture.py" "$work/requests" "$work/script.json" "$port" > "$work/capture.log" 2>&1 &
mock=$!
trap 'kill $mock 2>/dev/null' EXIT
sleep 1
kill -0 $mock 2>/dev/null || { cat "$work/capture.log"; echo "mock did not start (port $port busy?)"; exit 1; }
(cd "$work/project" && QWEN_CODE_SUPPRESS_YOLO_WARNING=1 timeout 300 qwen --chat-recording false \
    --approval-mode yolo \
    "Two tests in test_inventory.py fail. Find the bug in inventory.py, fix it, and run the tests again.")
cat "$work/capture.log"
(cd "$work/project" && python3 -m unittest 2>&1 | tail -1)

python3 - "$work/requests" "$repo/bench/workloads" "$(qwen --version)" <<'EOF'
import glob, json, os, sys
req, out, version = sys.argv[1], sys.argv[2], sys.argv[3]
files = sorted(glob.glob(os.path.join(req, "*.json")))
main = [f for f in files if f.endswith("-main.json")]
memory = [f for f in main if "memory extraction" in json.load(open(f))["messages"][0]["content"]]
task = [f for f in main if f not in memory]
pick = {"qwen-toolcall": task[0], "qwen-patch": task[2], "qwen-memory": memory[0]}
for name, f in pick.items():
    b = json.load(open(f))
    b["_workload"] = {"source": f"Qwen Code {version}, tools/capture-qwen-workloads.sh, {os.path.basename(f)}",
                      "client_max_tokens": b.get("max_tokens")}
    json.dump(b, open(os.path.join(out, f"{name}.json"), "w"), indent=1, ensure_ascii=False)
    open(os.path.join(out, f"{name}.json"), "a").write("\n")
    print(f"{name}.json <- {os.path.basename(f)}: {len(b['messages'])} messages, {len(b.get('tools') or [])} tools")
EOF
# Qwen Code keeps a per-project folder (empty memory index) for the temporary workdir: remove it
rm -rf "$HOME/.qwen/projects/$(printf %s "$work/project" | tr / -)"
rm -rf "$HOME/.qwen/projects/$(printf %s "$work/project" | tr / -)"-*
