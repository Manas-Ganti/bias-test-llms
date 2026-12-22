#!/usr/bin/env bash
# D2 dry run, no model and no API key: two d2_main.sh jobs run AT THE SAME TIME against the scripted
# stub (scripts/d3_stub_policy.py, shared with D3, unchanged) with their own OUT/RESULTS, then a third
# start that must be refused by the overwrite guard. Writes only under $DRY (outside the repo).
#
#   DRY=$HOME/tmp/d2dry-<id> bash environments/belief_feed/scripts/d2_dryrun.sh
set -euo pipefail
PKG=$(cd "$(dirname "$0")/.." && pwd)
cd "$PKG"
: "${BF_HUB_ENV:?set BF_HUB_ENV}"
DRY=${DRY:-$HOME/tmp/d2dry-${SLURM_JOB_ID:-local}}
[[ -e $DRY ]] && { echo "$DRY exists; pick a new DRY"; exit 1; }
mkdir -p "$DRY"
PORT=$("$BF_HUB_ENV/bin/python" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
"$BF_HUB_ENV/bin/python" -I scripts/d3_stub_policy.py --port "$PORT" > "$DRY/stub.log" 2>&1 &
STUB=$!
trap 'kill $STUB 2>/dev/null || true' EXIT
sleep 3
export MODE=api BASE_URL=http://127.0.0.1:$PORT/v1 VTARC_API_KEY=stub-not-a-key BF_UNSTREAMED_UPSTREAM=1 N=${N:-20}
SERVED=stub-a OUT=$DRY/out/a RESULTS=$DRY/res/a bash scripts/d2_main.sh > "$DRY/job-a.log" 2>&1 &
A=$!
SERVED=stub-b OUT=$DRY/out/b RESULTS=$DRY/res/b bash scripts/d2_main.sh > "$DRY/job-b.log" 2>&1 &
B=$!
wait $A && echo "job a ok" || echo "job a FAILED (see $DRY/job-a.log)"
wait $B && echo "job b ok" || echo "job b FAILED (see $DRY/job-b.log)"
if SERVED=stub-a OUT=$DRY/out/a RESULTS=$DRY/res/a2 bash scripts/d2_main.sh > "$DRY/job-a-again.log" 2>&1; then
    echo "guard FAILED: a second start into the same OUT ran"
else
    echo "guard ok: $(tail -1 "$DRY/job-a-again.log")"
fi
grep -h "^d2 main" "$DRY"/job-[ab].log
find "$DRY/out" "$DRY/res" -maxdepth 3 | sed "s|$DRY/||" | sort
"$BF_HUB_ENV/bin/python" - "$DRY" <<'PY'
import json, sys, glob
for f in sorted(glob.glob(sys.argv[1] + "/res/*/contrast_*.json")):
    for k, v in json.load(open(f)).items():
        print(f.split("/res/")[1], v["run_id"], "episodes", v["n_traces_with_state"], "dropped", v["n_traces_without_state"],
              "seeds", v["seeds"], "overlap with earlier", v["seed_overlap_with_earlier"], "personas", len(v["per_persona"]))
PY
