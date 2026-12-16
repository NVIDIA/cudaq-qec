#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Create the venvs of the Relay-BP study under $WORK/venvs (idempotent; a venv is rebuilt only if incomplete):
#   prep        stim + ldpc (inputs), matplotlib (charts)
#   qec-<ver>   one released cudaq-qec wheel per version, from PyPI
# Env: WORK (required), VERSIONS ("0.8.1 0.9.0 0.9.1"), CUDA_FLAVOR (cu13 | cu12, default cu13),
#      PYTHON (python3; 3.11-3.13, the wheels are cp311-cp313).
set -euo pipefail
: "${WORK:?set WORK to a writable directory}"
VERSIONS=${VERSIONS:-"0.8.1 0.9.0 0.9.1"}
CUDA_FLAVOR=${CUDA_FLAVOR:-cu13}
PY=${PYTHON:-python3}
mkdir -p "$WORK/venvs"

mkvenv() {
  local dir=$1; shift
  if [ -f "$dir/.complete" ]; then echo "# venv ok: $dir"; return; fi
  echo "# building venv $dir: $*"
  rm -rf "$dir"
  "$PY" -m venv "$dir"
  "$dir/bin/python" -m pip install -q --upgrade pip
  "$dir/bin/python" -m pip install -q "$@"
  "$dir/bin/python" -m pip freeze > "$dir/requirements.lock"
  touch "$dir/.complete"
}

# stim/ldpc are pinned: the sampled shots depend on the stim version.
mkvenv "$WORK/venvs/prep" "stim==1.16.0" "ldpc==2.4.1" numpy scipy matplotlib
for v in $VERSIONS; do
  mkvenv "$WORK/venvs/qec-$v" "cudaq-qec-$CUDA_FLAVOR==$v" numpy scipy
done
for v in $VERSIONS; do
  "$WORK/venvs/qec-$v/bin/python" -c "import cudaq_qec as q; print('# qec-$v imports cudaq_qec', q.__version__)"
done
