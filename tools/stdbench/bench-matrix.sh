#!/bin/bash
# bench-matrix.sh -- run stdbench.py over every hardware combination this host can build.
# The GPU indices below are examples for a 3-GPU box where nvidia-smi lists
# 0=Ampere peer, 1=Blackwell, 2=Blackwell; adjust them to your own card order.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${BASALT_PY:-python3}"
SB="${BASALT_STDBENCH:-$HERE/stdbench.py}"
LOG="${BASALT_LOGDIR:-$HERE/logs}/std-matrix.log"
BIN="${BASALT_BIN:-$REPO/bin/basalt}"
CFG="${BASALT_CFG_MULTI:-$HERE/std.json}"
mkdir -p "$(dirname "$LOG")"
: > "$LOG"
run() { # $1=gpus  $2=label
  "$PY" "$SB" "$2" 18083 "$1" >> "$LOG" 2>&1
}
# positive combinations, main (Blackwell) first
run "1"     solo-5070
run "2"     solo-5060
run "1,2"   2blackwell
run "1,0"   oneplusone
run "2,0"   oneplusone-5060
run "1,2,0" 3card
# negative: an sm_86 card as main must be refused with the arch message
NEG="${BASALT_LOGDIR:-$HERE/logs}/std-neg.log"
"$BIN" serve --config "$CFG" --python "$PY" --gpu 0 > "$NEG" 2>&1 &
NP=$!
for i in $(seq 1 20); do grep -qE 'main card must be sm_120|is sm_86' "$NEG" && break; sleep 3; done
kill -9 $NP 2>/dev/null
pkill -9 -f serve.server 2>/dev/null
grep -oE 'main card must be sm_120' "$NEG" >/dev/null && echo "neg-3080main: REFUSED-OK" >> "$LOG" || echo "neg-3080main: NOT-REFUSED" >> "$LOG"
echo "MATRIX_DONE $(date -u)" >> "$LOG"
