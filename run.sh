#!/bin/bash
# Course pipeline entry point. All online inference uses local files only.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
course="$PWD/.local/course"
split="${1:-dev}"
out="${2:-output/${split}_baseline}"
mode="${3:-baseline}"
case "$split" in train|dev|test) ;; *) echo "Expected train, dev or test" >&2; exit 2;; esac
py="${PYTHON:-.venv/bin/python}"
if [[ "$mode" == baseline ]]; then py="${PYTHON:-python3}"; fi
if [[ ! -f "$course/run.py" ]]; then "$py" prepare.py; fi
if [[ ! -f .local/bm25.sqlite ]]; then "$py" -m src.index; fi
args=(--method-type retrieval)
case "$mode" in
  baseline) ;;
  reader) args+=(--model-label mlx-community/Qwen2.5-1.5B-Instruct-4bit);;
  p1|p2|p3|r0|q1|q2|q3|r1|r2|r3|r4|teacher|a0|a1)
    if [[ ! -f .local/passages.jsonl ]]; then "$py" -m src.passages; fi
    if [[ ! -f .local/passages.sqlite ]]; then "$py" -m src.sparse; fi
    case "$mode" in p3|q3|r2|r3|r4) "$py" -m src.dense;; esac
    shift 3
    if [[ "$mode" == a1 ]]; then
      set -- --adapter "${ADAPTER:-output/policy_fit/adapter}" "$@"
    fi
    exec "$py" -m src.batch "$split" "$out" "$mode" "$@";;
  *) echo "Unknown method: $mode" >&2; exit 2;;
esac
"$py" "$course/run.py" --split "$split" --agent src.solution \
  --method-label "bm25-windows-$mode-v1" --output "$out" "${args[@]}"
"$py" "$course/check_results.py" --split "$split" --run-dir "$out" --submission
if [[ "$split" != test ]]; then
  "$py" "$course/evaluate.py" --split "$split" --run-dir "$out"
fi
