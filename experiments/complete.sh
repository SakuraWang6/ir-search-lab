#!/bin/bash
# Runs the remaining GPU stages serially after teacher collection and R1.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
py=.venv/bin/python
mkdir -p .local/logs
run() {
  local name="$1"; shift
  echo "$(date '+%F %T') begin $name"
  if "$@" >>".local/logs/$name.log" 2>&1; then
    echo "$(date '+%F %T') done $name"
  else
    tail -24 ".local/logs/$name.log"; return 1
  fi
}
dev() {
  local mode="$1" out="output/dev_$1"
  if [[ -f "$out/metrics.json" ]]; then
    run "check_$mode" "$py" tests/verify_experiments.py "$out"
  elif [[ -f "$out/run_info.json" ]]; then
    run "$mode" bash run.sh dev "$out" "$mode" --resume
  else
    run "$mode" bash run.sh dev "$out" "$mode"
  fi
}
for m in q1 q2 r0 r1; do
  run "check_$m" "$py" tests/verify_experiments.py "output/dev_$m"
done
run check_teacher "$py" tests/verify_experiments.py output/train_teacher
if [[ ! -f output/policy_data/summary.json ]]; then
  run curate "$py" -m training.curate output/train_teacher output/policy_data
fi
if [[ ! -f output/policy_fit/summary.json ]]; then
  run fit "$py" -m training.fit_policy output/policy_data output/policy_fit
fi
dev a0
dev a1
run verify_training "$py" tests/verify_training.py --a1 output/dev_a1
dev p1
dev p2
run dense "$py" -m src.dense
for m in p3 q3 r2 r3 r4; do dev "$m"; done
dirs=()
for m in r0 q1 q2 p1 p2 p3 q3 r1 r2 r3 r4 a0 a1; do
  dirs+=("output/dev_$m")
  run "verify_$m" "$py" tests/verify_experiments.py "output/dev_$m" --baseline output/dev_r0
done
run recall "$py" experiments/recall.py "${dirs[@]}" --save output/recall.json
"$py" experiments/compare_runs.py "${dirs[@]}" > output/comparison.json
echo "All dev runs complete. Select a frozen configuration before test."
