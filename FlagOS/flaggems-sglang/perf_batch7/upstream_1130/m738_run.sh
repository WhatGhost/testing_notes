#!/usr/bin/env bash
# Upstream 738aced follow-up on GPUs 0-3, each job only if its GPU is idle.
set -u
W=$(cat /tmp/fgs-m738.path)
cd "$W" || exit 1
PY=/opt/venv/bin/python3
state() { /tmp/idle_gpus.sh 2>&1 | grep "^HIP $1 "; }
idle() { state "$1" | grep -q " idle$"; }
job() {
  local g=$1 cores=$2 out=$3; shift 3
  if ! idle "$g"; then echo "GPU $g busy, skipped: $*" > "$out"; return; fi
  ( HIP_VISIBLE_DEVICES=$g TRITON_CACHE_DIR=/tmp/triton_cache_m738_$g timeout 3600 taskset -c "$cores" "$@" > "$out" 2>&1
    echo "rc=$?" >> "$out" ) &
}
job 0 0-7,64-71 /tmp/gdn_reg_out.txt $PY -u /tmp/gdn_reg.py
job 1 8-15,72-79 /tmp/kp_survey_out.txt $PY -u /tmp/kp_survey.py
job 2 16-23,80-87 /tmp/m738_ut_out.txt $PY -m pytest -q -p no:cacheprovider \
  tests/test_kpool_assemble_softmax_rotate_write_cache.py tests/test_chunk_gated_delta_rule_fwd.py
job 3 24-31,88-95 /tmp/kp_harness_out.txt $PY -m pytest -q -s -p no:cacheprovider \
  benchmark/test_kpool_assemble_softmax_rotate_write_cache.py --level comprehensive --mode kernel --warmup 1000 --iter 100
wait
echo done
