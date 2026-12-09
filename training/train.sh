#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
.venv/bin/python -m training.curate output/train_teacher output/policy_data
.venv/bin/python -m training.fit_policy output/policy_data output/policy_fit
