#!/usr/bin/env bash
# Downloads BrailleQwen-2B (about 5.4 GB) at a fixed revision, outside the repository, and
# checks the weights' hash. Safe to run again: it resumes and skips finished files.
set -euo pipefail
REPO=ai4bharat/BrailleQwen-2B
REV=eb4acaebb027b7c4aa9e73a6e62cb6c7755898d0
SHA256=f525727ead20a6af2d619394648f0e4d2b6788fe4203eb1dc3d89dba0cba0374
OUT="${OUT:-$(cd "$(dirname "$0")/../../.." && pwd)/retrain/systems/brailleqwen/model}"
mkdir -p "$OUT"
# a stalled transfer (under 10 kB/s for a minute) is abandoned and tried again
RETRY=(--retry 10 --retry-all-errors --speed-limit 10000 --speed-time 60)
for F in README.md chat_template.jinja config.json generation_config.json processor_config.json \
         tokenizer.json tokenizer_config.json; do
    curl -fsSL "${RETRY[@]}" "https://huggingface.co/$REPO/resolve/$REV/$F" -o "$OUT/$F"
done
W="$OUT/model.safetensors"
SIZE=5443677680
size() { if [ -e "$1" ]; then wc -c < "$1"; else echo 0; fi; }
if [ ! -e "$W" ]; then
    # Retried by this loop, not by curl --retry: curl's own retries go back to where that run
    # started and throw away what arrived since. Each new run resumes from the file's end.
    for TRY in $(seq 1 100); do
        [ "$(size "$W.part")" -ge "$SIZE" ] && break
        echo "attempt $TRY: resuming at $(size "$W.part") of $SIZE bytes"
        curl -fL --speed-limit 10000 --speed-time 60 -C - \
            "https://huggingface.co/$REPO/resolve/$REV/model.safetensors" -o "$W.part" || sleep 5
    done
    echo "$SHA256  $W.part" | shasum -a 256 -c -
    mv "$W.part" "$W"
fi
echo "$SHA256  $W" | shasum -a 256 -c -
echo "$REV" > "$OUT/revision.txt"
echo "model in $OUT"
