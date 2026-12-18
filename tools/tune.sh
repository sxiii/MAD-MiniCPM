#!/usr/bin/env bash
# Run from the repository root or from an unpacked --bundle on the test host.
set -eu
cd "$(dirname "$0")/.."
exec python3 -u tools/tune/runner.py "$@"
