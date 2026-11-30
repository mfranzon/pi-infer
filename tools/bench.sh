#!/usr/bin/env bash
# tools/bench.sh [host] [model.pim]
#
# dllama's single-node benchmark (pi-engine `pi/bench.sh`), so the numbers compare directly: greedy, the raw
# prompt tests/data/bench-prompt.txt (= pi-engine pi/prompt.txt) after <|startoftext|>, 600 positions in all,
# no stop at the end of a turn. dllama 1 node (q40, 4 threads): Evaluation 10.96 tok/s, Prediction 9.58 tok/s.
#
# With a host, the working copy is synced to ~/pi-infer there and built first; the model path is relative to
# it (default models/lfm3-1.7b-q4.pim). Also prints the board's throttling flags, which explain slow runs.
set -euo pipefail
cd "$(dirname "$0")/.."
host=${1:-}
model=${2:-models/lfm3-1.7b-q4.pim}
run='./build/pim-run "$0" "$(cat tests/data/bench-prompt.txt)" --steps 600 --greedy | tail -7; vcgencmd get_throttled 2>/dev/null || true'
if [ -z "$host" ]; then
    make -s build/pim-run
    bash -c "$run" "$model"
else
    rsync -a --exclude build --exclude models --exclude .git ./ "$host:pi-infer/"
    ssh "$host" "cd ~/pi-infer && make -s -j4 build/pim-run && bash -c $(printf %q "$run") $(printf %q "$model")"
fi
