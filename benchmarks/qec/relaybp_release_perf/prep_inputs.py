#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inputs for the Relay-BP study: check matrix H, observable matrix O, priors and sampled shots.

For every (code, p) it reads the IBM bivariate-bicycle memory_Z circuit from https://github.com/trmue/relay
(tests/testdata/bicycle_bivariate, d noisy rounds + 1 perfect round, uniform circuit noise of strength p),
builds the full circuit DEM (joint XYZ: every detector, undecomposed hyperedges allowed) and turns it into
H / O / priors with ldpc's detector_error_model_to_check_matrices, as in the RelayBP-0.7 timing scripts.
It then samples a fixed pool of shots (detectors + true observable flips) with a seeded stim sampler, so every
cudaq-qec version decodes exactly the same syndromes.

Pool layout used by bench_relay.py: shots [0, B) warm up decode_batch(); shots [k*B, (k+1)*B) for k = 1..K are
the timed batches; serial decode() warms up on the first shots of [0, B) and times the first shots of [B, 2B).

Output: <out>/<code>_p<p>_n<pool>_seed<seed>.npz (skipped when it already exists).
Needs: stim, ldpc, numpy, scipy (the "prep" venv of setup_envs.sh).
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import scipy.sparse as sp
import stim
from ldpc.ckt_noise.dem_matrices import detector_error_model_to_check_matrices

RELAY_URL = "https://github.com/trmue/relay"
# trmue/relay commit behind results/gb200 (its circuits are recorded by sha256 in every input file).
RELAY_COMMIT = "d185194ba0cb4101ced4340d82b2ee6d42f225f0"
DEFAULT_BATCH = {"144_12_12": 32768, "288_12_18": 8192}


def ensure_relay(relay_dir):
    if not os.path.isdir(relay_dir):
        print(f"# cloning {RELAY_URL} into {relay_dir} at {RELAY_COMMIT[:9]}",
              file=sys.stderr)
        subprocess.run(["git", "clone", "-q", RELAY_URL, relay_dir], check=True)
        subprocess.run(["git", "-C", relay_dir, "checkout", "-q", RELAY_COMMIT],
                       check=True)
    elif relay_commit(relay_dir) != RELAY_COMMIT:
        print(
            f"# note: {relay_dir} is at {relay_commit(relay_dir)[:9]}, "
            f"results/gb200 used {RELAY_COMMIT[:9]}",
            file=sys.stderr)
    return relay_dir


def relay_commit(relay_dir):
    try:
        return subprocess.run(["git", "-C", relay_dir, "rev-parse", "HEAD"],
                              capture_output=True,
                              text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def find_circuit(relay_dir, code, p):
    d = os.path.join(relay_dir, "tests", "testdata", "bicycle_bivariate")
    pattern = os.path.join(
        d,
        f"circuit=bicycle_bivariate_{code}_memory_Z,*,error_rate={p:g},*.stim")
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        raise SystemExit(
            f"expected one memory_Z circuit for {code} p={p:g} under {d}, found {len(hits)}"
        )
    return hits[0]


def input_name(code, p, pool, seed):
    return f"{code}_p{p:g}_n{pool}_seed{seed}.npz"


def shot_seed(code, p, seed):
    """Independent, reproducible sampler seed per (code, p)."""
    h = hashlib.sha256(f"{code}|{p:g}|{seed}".encode()).digest()
    return int.from_bytes(h[:8], "little") >> 1


def build(relay_dir, code, p, pool, seed, out_dir):
    path = os.path.join(out_dir, input_name(code, p, pool, seed))
    if os.path.exists(path):
        print(f"# exists: {path}", file=sys.stderr)
        return path
    cpath = find_circuit(relay_dir, code, p)
    t0 = time.time()
    circuit = stim.Circuit.from_file(cpath)
    dem = circuit.detector_error_model()
    cm = detector_error_model_to_check_matrices(
        dem, allow_undecomposed_hyperedges=True)
    H = sp.csr_matrix(cm.check_matrix, dtype=np.uint8)
    H.sort_indices()
    O = np.asarray(sp.csr_matrix(cm.observables_matrix).todense(),
                   dtype=np.uint8)
    priors = np.asarray(cm.priors, dtype=np.float64)
    nd, no = circuit.num_detectors, circuit.num_observables
    assert H.shape == (nd, len(priors)) and O.shape == (no, len(priors)), (
        H.shape, O.shape, len(priors))
    t1 = time.time()
    sampler = circuit.compile_detector_sampler(seed=shot_seed(code, p, seed))
    dets, obs = sampler.sample(pool, separate_observables=True, bit_packed=True)
    t2 = time.time()
    with open(cpath, "rb") as f:
        csha = hashlib.sha256(f.read()).hexdigest()
    meta = dict(code=code,
                p=p,
                pool=pool,
                seed=seed,
                sampler_seed=shot_seed(code, p, seed),
                circuit=os.path.basename(cpath),
                circuit_sha256=csha,
                relay_commit=relay_commit(relay_dir),
                num_detectors=nd,
                num_observables=no,
                num_columns=int(H.shape[1]),
                nnz=int(H.nnz),
                stim=stim.__version__,
                numpy=np.__version__,
                ldpc=__import__("importlib.metadata").metadata.version("ldpc"),
                dem_to_matrices_s=round(t1 - t0, 2),
                sample_s=round(t2 - t1, 2))
    os.makedirs(out_dir, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp.npz"  # unique: two jobs may build the same input at once
    np.savez(tmp,
             H_indptr=H.indptr.astype(np.int64),
             H_indices=H.indices.astype(np.int32),
             H_shape=np.array(H.shape, np.int64),
             O=O,
             priors=priors,
             num_detectors=np.int64(nd),
             num_observables=np.int64(no),
             dets_packed=np.asarray(dets, np.uint8),
             obs_packed=np.asarray(obs, np.uint8),
             meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)
    print(
        f"# wrote {path}: H {H.shape} nnz {H.nnz}, {no} observables, {pool} shots "
        f"(DEM {t1 - t0:.1f}s, sampling {t2 - t1:.1f}s)",
        file=sys.stderr)
    return path


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out",
                    required=True,
                    help="directory for the .npz inputs")
    ap.add_argument(
        "--relay-dir",
        default=os.environ.get("RELAY_DIR", ""),
        help="trmue/relay checkout (cloned into <out>/relay when missing)")
    ap.add_argument("--codes", nargs="+", default=list(DEFAULT_BATCH))
    ap.add_argument("--ps",
                    nargs="+",
                    type=float,
                    default=[0.001, 0.002, 0.003])
    ap.add_argument("--batch-size",
                    type=int,
                    default=0,
                    help="override the per-code batch (32768 / 8192)")
    ap.add_argument("--num-batches",
                    type=int,
                    default=10,
                    help="timed batches; the pool holds one more for warm-up")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    relay_dir = ensure_relay(a.relay_dir or os.path.join(a.out, "relay"))
    for code in a.codes:
        B = a.batch_size or DEFAULT_BATCH[code]
        for p in a.ps:
            build(relay_dir, code, p, (a.num_batches + 1) * B, a.seed, a.out)


if __name__ == "__main__":
    main()
