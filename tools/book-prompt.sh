#!/usr/bin/env bash
# Send the first slice of a big book (PDF or text) to the engine in ONE request — no client
# chunking (the server takes AMD_ENGINE_BODY_LIMIT_MB, default 128 MiB). A 1M-token context
# holds ≈ 3.5 MB of text and the template + system message eat into it: the default slice is
# 3.0 MB, measured to stay under 1,048,576 tokens with room for those (3.2 MB did not).
# PDFs are extracted with pdftotext.
#
#   tools/book-prompt.sh BOOK.pdf [URL] [MAX_BYTES]
#
# URL defaults to http://127.0.0.1:18090 (run-qwen4-online-1m.sh's port). The answer and
# timings go to stdout; the slice is kept at /tmp for a repeat run.
set -Eeuo pipefail

BOOK="${1:?usage: book-prompt.sh BOOK.pdf [URL] [MAX_BYTES]}"
URL="${2:-http://127.0.0.1:18090}"
MAX_BYTES="${3:-2500000}"
SLICE="/tmp/book-prompt-$$.txt"
BODY="/tmp/book-prompt-$$.json"

case "$BOOK" in
    *.pdf)
        command -v pdftotext >/dev/null || { echo "pdftotext (poppler) is required for PDFs" >&2; exit 1; }
        pdftotext -enc UTF-8 -q "$BOOK" "$SLICE"
        ;;
    *.txt)
        cp "$BOOK" "$SLICE"
        ;;
    *)
        echo "not a .pdf or .txt: $BOOK" >&2; exit 1
        ;;
esac

BYTES=$(wc -c <"$SLICE")
[ "$BYTES" -gt 0 ] || { echo "extracted no text from $BOOK" >&2; exit 1; }
if [ "$BYTES" -gt "$MAX_BYTES" ]; then
    head -c "$MAX_BYTES" "$SLICE" >"$SLICE.cut" && mv "$SLICE.cut" "$SLICE"
    BYTES=$MAX_BYTES
fi
echo "slice: $BYTES bytes of text (whole book: $(wc -c <"$BOOK") bytes)" >&2

# Ask the server how many tokens the slice is first, when it is up: a refusal here is the
# clean exceed_context_size_error path, better than a GPU round.
TOKENS=$(jq -Rs '{content: .}' <"$SLICE" | curl -sf -m 120 -H 'content-type: application/json' \
    --data-binary @- "$URL/tokenize" 2>/dev/null | jq -r '.tokens | length' 2>/dev/null || true)
[ -n "${TOKENS:-}" ] && echo "slice tokens: $TOKENS" >&2

jq -Rs '{model: "qwen4", messages: [{role: "user", content: .}], stream: false}' \
    <"$SLICE" >"$BODY"
echo "body: $(wc -c <"$BODY") bytes → $URL/v1/chat/completions (one request)" >&2

time curl -sS -m 7200 -H 'content-type: application/json' --data-binary @"$BODY" \
    "$URL/v1/chat/completions" | jq .
echo "slice kept at $SLICE; body at $BODY (delete when done)" >&2
