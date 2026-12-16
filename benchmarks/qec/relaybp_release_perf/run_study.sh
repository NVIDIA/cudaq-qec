#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Relay-BP study end to end on one GPU: venvs -> inputs -> one bench run per cudaq-qec version -> charts/tables.
#
#   WORK=/scratch/relay_bp_study ./run_study.sh
#
# Env (all optional except WORK):
#   WORK          working directory (venvs, inputs, results); created if missing
#   TAG           results subdirectory name (default: <hostname>_<date>)
#   VERSIONS      "0.8.1 0.9.0 0.9.1"
#   CODES         "144_12_12 288_12_18"
#   PS            "0.001 0.002 0.003"
#   MODES         "serial batched"
#   CASES         "sampled hard": sampled shots at every p, and the hard syndrome [1, 0, 0, ...] with the
#                 priors of the largest p (every shot runs the whole iteration budget)
#   BATCH_SIZE    override both codes' batch (default: 32768 for 144_12_12, 8192 for 288_12_18)
#   NUM_BATCHES   timed batches per point (default 10; one more batch is used for warm-up)
#   SERIAL_SHOTS  timed decode() calls per point (default 5000)
#   BENCH_ARGS    extra bench_relay.py arguments (e.g. "--no-repeatable")
#   RELAY_DIR     existing trmue/relay checkout (default: cloned into $WORK/inputs/relay)
#   CUDA_FLAVOR, PYTHON   see setup_envs.sh
# The GPU is whatever CUDA_VISIBLE_DEVICES selects (first visible device).
# A second run with the same TAG adds to that result set: rows are appended, and the report keeps the
# newest row of every point (e.g. TAG=<tag> CASES=hard adds the hard syndrome to an earlier run).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${WORK:?set WORK to a writable directory}"
export WORK
TAG=${TAG:-$(hostname -s)_$(date +%Y%m%d-%H%M%S)}
VERSIONS=${VERSIONS:-"0.8.1 0.9.0 0.9.1"}
CODES=${CODES:-"144_12_12 288_12_18"}
PS=${PS:-"0.001 0.002 0.003"}
MODES=${MODES:-"serial batched"}
CASES=${CASES:-"sampled hard"}
NUM_BATCHES=${NUM_BATCHES:-10}
SERIAL_SHOTS=${SERIAL_SHOTS:-5000}
BS_ARG=(); [ -n "${BATCH_SIZE:-}" ] && BS_ARG=(--batch-size "$BATCH_SIZE")
RELAY_ARG=(); [ -n "${RELAY_DIR:-}" ] && RELAY_ARG=(--relay-dir "$RELAY_DIR")
OUT=$WORK/results/$TAG
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1

echo "=== $(date -Is) setup venvs"
VERSIONS="$VERSIONS" "$HERE/setup_envs.sh"

echo "=== $(date -Is) inputs"
# shellcheck disable=SC2086
"$WORK/venvs/prep/bin/python" "$HERE/prep_inputs.py" --out "$WORK/inputs" --codes $CODES --ps $PS \
    --num-batches "$NUM_BATCHES" "${BS_ARG[@]}" "${RELAY_ARG[@]}"

{ echo "tag: $TAG"; echo "host: $(hostname)"; echo "date: $(date -Is)";
  nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,clocks.max.sm --format=csv,noheader 2>/dev/null || true
  echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"; echo "versions: $VERSIONS"; echo "codes: $CODES"; echo "ps: $PS"
  echo "modes: $MODES"; echo "cases: $CASES"
  echo "num_batches: $NUM_BATCHES serial_shots: $SERIAL_SHOTS batch_size: ${BATCH_SIZE:-default}"
  echo "bench_args: ${BENCH_ARGS:-}"; echo; } >> "$OUT/run_info.txt"

for v in $VERSIONS; do
  echo "=== $(date -Is) cudaq-qec $v"
  # shellcheck disable=SC2086
  "$WORK/venvs/qec-$v/bin/python" "$HERE/bench_relay.py" --inputs "$WORK/inputs" --out "$OUT/qec-$v.jsonl" \
      --codes $CODES --ps $PS --modes $MODES --cases $CASES --num-batches "$NUM_BATCHES" \
      --serial-shots "$SERIAL_SHOTS" "${BS_ARG[@]}" --tag "$TAG" ${BENCH_ARGS:-} 2>&1 | tee -a "$OUT/qec-$v.log" \
    || echo "!!! cudaq-qec $v exited non-zero (see $OUT/qec-$v.log); continuing"
done

echo "=== $(date -Is) report"
"$WORK/venvs/prep/bin/python" "$HERE/plot_study.py" --results "$OUT" --out "$OUT/report" \
  || echo "!!! report failed; rerun: $WORK/venvs/prep/bin/python $HERE/plot_study.py --results $OUT --out $OUT/report"
echo "=== $(date -Is) done: $OUT"
