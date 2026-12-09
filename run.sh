#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
course="$PWD/.local/course"
py="${PYTHON:-python3}"
split="${1:-dev}"
out="${2:-output/${split}_baseline}"
mode="${3:-baseline}"
case "$split" in train|dev|test) ;; *) echo "Expected train, dev or test" >&2; exit 2;; esac
args=(--method-type retrieval)
case "$mode" in
  baseline) ;;
  reader) args+=(--model-label mlx-community/Qwen2.5-1.5B-Instruct-4bit);;
  *) echo "Expected baseline or reader" >&2; exit 2;;
esac
if [[ ! -f "$course/run.py" ]]; then "$py" prepare.py; fi
if [[ ! -f .local/bm25.sqlite ]]; then "$py" -m src.index; fi
"$py" "$course/run.py" --split "$split" --agent src.solution \
  --method-label "bm25-windows-$mode-v1" --output "$out" "${args[@]}"
"$py" "$course/check_results.py" --split "$split" --run-dir "$out" --submission
if [[ "$split" != test ]]; then
  "$py" "$course/evaluate.py" --split "$split" --run-dir "$out"
fi
