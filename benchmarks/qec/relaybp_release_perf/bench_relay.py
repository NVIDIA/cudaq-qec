#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Relay-BP throughput of the installed cudaq-qec version, serial decode() and batched decode_batch().

Run once per version, each in its own venv (setup_envs.sh), on the inputs written by prep_inputs.py.

Decoder (defaults follow arXiv 2506.01779, Relay-BP-1): nv-qldpc-decoder, sequential relay (composition=1,
bp_method=3), first leg pre_iter=80 iterations at gamma0=0.125, then up to num_sets=300 relay legs of
max_iterations=60, stopping_criterion FirstConv (stop at the first solution, S=1), gamma_dist [-0.24, 0.66]
(gross) / [-0.161, 0.815] (two-gross), fp32, repeatable=True with clip_value=200 (--no-repeatable turns
it off). The decoder returns observable flips, not error frames: O is passed in, and from
0.9.0 on also output="observables" (0.8.1 returns observables whenever O is given).

Timed region: only the decode() / decode_batch() call, measured with time.perf_counter() around it. That
includes the Python binding work for the input and for building the returned result objects; syndrome
unpacking and the bookkeeping afterwards are outside it.

Metrics per (code, p, mode): decodes/s = shots / timed seconds; iterations/s = sum of per-shot num_iter /
timed seconds; us/iter = 1e6 / iterations/s (wall time per BP iteration of one shot; for a batch this is the
throughput-equivalent per-iteration cost). Also the per-shot iteration distribution, convergence rate and
logical error rate against the true observables (a correctness check across versions).

Two cases per code. "sampled": the shots drawn from the circuit at each p. "hard": the syndrome
[1, 0, 0, ...] in every shot, as in benchmarks/qec/decoder_timing. It matches no low-weight error, so
Relay-BP spends its whole iteration budget on every shot and us/iter is the time per iteration with
nothing else in the way. Same decoder and settings, with the priors of --hard-p; the decoder is warmed up
on sampled shots. There are no true observables for it, so no logical error rate.

Output: one JSON object per line (appended to --out).
"""
import argparse
import gc
import importlib.metadata as md
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time

import numpy as np
import scipy.sparse as sp

import cudaq_qec as qec

GAMMA = {"144_12_12": (-0.24, 0.66), "288_12_18": (-0.161, 0.815)}
DEFAULT_BATCH = {"144_12_12": 32768, "288_12_18": 8192}
VERSION_FULL = str(
    qec.__version__
)  # e.g. "CUDA-Q QEC 0.9.1 (https://github.com/NVIDIA/cudaqx <sha>)"
_m = re.search(r"(\d+)\.(\d+)\.(\d+)", VERSION_FULL)
VT = tuple(int(x) for x in _m.groups()) if _m else (0, 0, 0)
VERSION = _m.group(0) if _m else VERSION_FULL


def wheel():
    for name in ("cudaq-qec-cu13", "cudaq-qec-cu12", "cudaq-qec"):
        try:
            return f"{name}=={md.version(name)}"
        except md.PackageNotFoundError:
            pass
    return "unknown"


def gpu_info():
    try:
        q = "name,driver_version,compute_cap,memory.total,clocks.max.sm"
        dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0] or "0"
        return subprocess.run([
            "nvidia-smi", "-i", dev, f"--query-gpu={q}", "--format=csv,noheader"
        ],
                              capture_output=True,
                              text=True,
                              timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable ({e})"


def input_path(d, code, p, pool, seed):
    return os.path.join(d, f"{code}_p{p:g}_n{pool}_seed{seed}.npz")


def load(path):
    z = np.load(path, allow_pickle=False)
    shape = tuple(int(x) for x in z["H_shape"])
    H = sp.csr_matrix(
        (np.ones(len(z["H_indices"]), np.uint8), z["H_indices"], z["H_indptr"]),
        shape=shape)
    nd, no = int(z["num_detectors"]), int(z["num_observables"])
    dets = np.unpackbits(z["dets_packed"], axis=1, count=nd, bitorder="little")
    obs = np.unpackbits(z["obs_packed"], axis=1, count=no, bitorder="little")
    return H, np.ascontiguousarray(z["O"]), np.asarray(
        z["priors"]), dets, obs, json.loads(str(z["meta"]))


def settings(a, code):
    return dict(pre_iter=a.pre_iter,
                iters_per_leg=a.iters_per_leg,
                num_legs=a.num_legs,
                stopping=a.stopping,
                gamma0=a.gamma0,
                gamma_dist=list(GAMMA[code]),
                proc_float=a.proc_float,
                clip_value=a.clip,
                repeatable=a.repeatable,
                output=a.output,
                bp_method=3,
                composition=1,
                use_sparsity=True)


def make_decoder(H, O, priors, code, a, bp_batch_size=None):
    kw = dict(error_rate_vec=priors,
              max_iterations=a.iters_per_leg,
              use_sparsity=True,
              bp_method=3,
              composition=1,
              proc_float=a.proc_float,
              gamma0=a.gamma0,
              gamma_dist=list(GAMMA[code]),
              srelay_config={
                  "pre_iter": a.pre_iter,
                  "num_sets": a.num_legs,
                  "stopping_criterion": a.stopping
              },
              opt_results={"num_iter": True})
    if a.clip > 0:
        kw["clip_value"] = float(a.clip)
    if a.repeatable:
        kw["repeatable"] = True
    if a.output == "observables":
        kw["O"] = O
        if VT >= (0, 9, 0):
            kw["output"] = "observables"
    if bp_batch_size:
        kw["bp_batch_size"] = int(bp_batch_size)
    return qec.get_decoder("nv-qldpc-decoder",
                           H.toarray() if a.dense_h else H, **kw)


def take(r, no):
    """(num_iter, converged, predicted observable flips) of one result; checks the result is in observables."""
    res = np.asarray(r.result)
    if res.shape[0] != no:
        raise SystemExit(
            f"result has {res.shape[0]} entries, expected {no} observables: this version did not "
            f"return observables; refusing to time error-frame output")
    return int(r.opt_results["num_iter"]), bool(
        r.converged), (res > 0.5).astype(np.uint8)


def summarize(row, elapsed, iters, conv, pred, true_obs):
    shots = len(iters)
    total = int(iters.sum())
    errs = None if true_obs is None else int(
        np.any(pred != true_obs, axis=1).sum())
    row.update(shots=shots,
               elapsed_s=elapsed,
               decodes_per_s=shots / elapsed,
               total_iters=total,
               iters_per_s=total / elapsed,
               us_per_iter=1e6 * elapsed / total if total else None,
               mean_iters=float(iters.mean()),
               median_iters=float(np.median(iters)),
               p99_iters=float(np.percentile(iters, 99)),
               max_iters=int(iters.max()),
               converged_frac=float(conv.mean()),
               logical_errors=errs,
               ler=None if errs is None else errs / shots)
    return row


def hard_shots(n, nd):
    """n copies of the hard syndrome [1, 0, 0, ...]."""
    S = np.zeros((n, nd), np.uint8)
    S[:, 0] = 1
    return S


def run_serial(H, O, priors, dets, obs, code, p, B, a, base, hard=False):
    t0 = time.perf_counter()
    dec = make_decoder(H, O, priors, code, a)
    build_s = time.perf_counter() - t0
    no = O.shape[0]
    for i in range(a.serial_warmup):
        take(dec.decode(np.ascontiguousarray(dets[i])), no)
    S = hard_shots(a.hard_serial_shots,
                   dets.shape[1]) if hard else dets[B:B + a.serial_shots]
    n = len(S)
    lat = np.empty(n)
    iters = np.empty(n, np.int64)
    conv = np.empty(n, bool)
    pred = np.empty((n, no), np.uint8)
    start = time.perf_counter()
    done = n
    for i in range(n):
        s = np.ascontiguousarray(S[i])
        t0 = time.perf_counter()
        r = dec.decode(s)
        t1 = time.perf_counter()
        lat[i] = t1 - t0
        iters[i], conv[i], pred[i] = take(r, no)
        if a.serial_max_seconds and t1 - start > a.serial_max_seconds:
            done = i + 1
            break
    lat, iters, conv, pred = lat[:done], iters[:done], conv[:done], pred[:done]
    row = dict(base,
               mode="serial",
               batch_size=1,
               bp_batch_size=None,
               build_s=build_s,
               truncated_by_time=done < n)
    summarize(row, float(lat.sum()), iters, conv, pred,
              None if hard else obs[B:B + done])
    ms = 1e3 * lat
    row.update(lat_ms_mean=float(ms.mean()),
               lat_ms_p50=float(np.percentile(ms, 50)),
               lat_ms_p90=float(np.percentile(ms, 90)),
               lat_ms_p99=float(np.percentile(ms, 99)),
               lat_ms_max=float(ms.max()))
    del dec
    gc.collect()
    return row, pred


def run_batched(H,
                O,
                priors,
                dets,
                obs,
                code,
                p,
                B,
                a,
                base,
                serial_pred,
                hard=False):
    no = O.shape[0]
    tries, errors = [], []
    sizes = [a.bp_batch_size] if a.bp_batch_size else [B, B // 2, B // 4]
    dec = None
    W = np.ascontiguousarray(dets[:B])
    for bsz in sizes:
        try:
            t0 = time.perf_counter()
            dec = make_decoder(H, O, priors, code, a, bsz)
            build_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            dec.decode_batch(W)
            warm_s = time.perf_counter() - t0
            break
        except Exception as e:  # noqa: BLE001  (e.g. device memory for bp_batch_size)
            errors.append(
                f"bp_batch_size={bsz}: {type(e).__name__}: {str(e)[:300]}")
            print(f"# {code} p={p:g}: {errors[-1]}",
                  file=sys.stderr,
                  flush=True)
            dec = None
            gc.collect()
    if dec is None:
        return dict(base,
                    mode="batched",
                    batch_size=B,
                    failed=True,
                    errors=errors)
    K = a.hard_batches if hard else len(dets) // B - 1
    Hb = hard_shots(B, dets.shape[1]) if hard else None
    batch_s, batch_max_iters, iters, conv, pred = [], [], [], [], []
    for k in range(1, K + 1):
        Sk = Hb if hard else np.ascontiguousarray(dets[k * B:(k + 1) * B])
        t0 = time.perf_counter()
        rs = dec.decode_batch(Sk)
        t1 = time.perf_counter()
        batch_s.append(t1 - t0)
        first = len(iters)
        for r in rs:
            i, c, o = take(r, no)
            iters.append(i)
            conv.append(c)
            pred.append(o)
        batch_max_iters.append(max(iters[first:]))
    iters, conv, pred = np.array(iters, np.int64), np.array(conv), np.array(
        pred, np.uint8)
    row = dict(base,
               mode="batched",
               batch_size=B,
               bp_batch_size=bsz,
               build_s=build_s,
               warmup_s=warm_s,
               batch_s=batch_s,
               batch_max_iters=batch_max_iters,
               num_batches=K,
               errors=errors)
    summarize(row, float(sum(batch_s)), iters, conv, pred,
              None if hard else obs[B:(K + 1) * B])
    if serial_pred is not None:
        m = len(serial_pred)
        row["serial_batched_same_obs"] = float(
            np.all(pred[:m] == serial_pred, axis=1).mean())
    del dec
    gc.collect()
    return row


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True, help="JSONL file (appended)")
    ap.add_argument("--codes", nargs="+", default=list(DEFAULT_BATCH))
    ap.add_argument("--ps",
                    nargs="+",
                    type=float,
                    default=[0.001, 0.002, 0.003])
    ap.add_argument("--modes",
                    nargs="+",
                    default=["serial", "batched"],
                    choices=["serial", "batched"])
    ap.add_argument("--batch-size",
                    type=int,
                    default=0,
                    help="override the per-code batch (32768 / 8192)")
    ap.add_argument(
        "--bp-batch-size",
        type=int,
        default=0,
        help=
        "fixed bp_batch_size (default: the batch size, halved up to twice if it does not fit)"
    )
    ap.add_argument("--num-batches", type=int, default=10)
    ap.add_argument("--cases",
                    nargs="+",
                    default=["sampled", "hard"],
                    choices=["sampled", "hard"],
                    help="sampled shots at every p, and/or the hard syndrome")
    ap.add_argument(
        "--hard-p",
        type=float,
        default=0.0,
        help="p whose priors the hard case uses (default: the largest of --ps)")
    ap.add_argument("--hard-serial-shots",
                    type=int,
                    default=10,
                    help="timed decode() calls of the hard syndrome")
    ap.add_argument("--hard-batches",
                    type=int,
                    default=1,
                    help="timed decode_batch() calls of the hard syndrome")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--serial-shots", type=int, default=5000)
    ap.add_argument("--serial-warmup", type=int, default=20)
    ap.add_argument("--serial-max-seconds",
                    type=float,
                    default=600.0,
                    help="stop the serial loop early (0 = off)")
    ap.add_argument("--pre-iter", type=int, default=80)
    ap.add_argument("--iters-per-leg", type=int, default=60)
    ap.add_argument("--num-legs", type=int, default=300)
    ap.add_argument("--stopping",
                    default="FirstConv",
                    choices=["FirstConv", "All"])
    ap.add_argument("--gamma0", type=float, default=0.125)
    ap.add_argument("--proc-float", default="fp32", choices=["fp32", "fp64"])
    ap.add_argument("--clip", type=float, default=200.0)
    ap.add_argument("--no-repeatable", dest="repeatable", action="store_false")
    ap.add_argument("--output", default="observables", choices=["observables"])
    ap.add_argument("--dense-h",
                    action="store_true",
                    help="pass H as a dense array instead of scipy CSR")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    env = dict(version=VERSION,
               version_full=VERSION_FULL,
               wheel=wheel(),
               host=socket.gethostname(),
               gpu=gpu_info(),
               python=platform.python_version(),
               numpy=np.__version__,
               machine=platform.machine(),
               cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    print(f"# {VERSION_FULL} ({env['wheel']}) on {env['gpu']}",
          file=sys.stderr,
          flush=True)
    hard_p = a.hard_p or max(a.ps)
    if "hard" in a.cases and hard_p not in a.ps:
        raise SystemExit(f"--hard-p {hard_p:g} is not one of --ps")
    for code in a.codes:
        B = a.batch_size or DEFAULT_BATCH[code]
        for p in a.ps:
            cases = [c for c in a.cases if c == "sampled" or p == hard_p]
            if not cases:
                continue
            path = input_path(a.inputs, code, p, (a.num_batches + 1) * B,
                              a.seed)
            H, O, priors, dets, obs, meta = load(path)
            for case in cases:
                hard = case == "hard"
                base = dict(tag=a.tag,
                            code=code,
                            p=p,
                            case=case,
                            settings=settings(a, code),
                            env=env,
                            input=meta,
                            started=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
                what = "hard syndrome" if hard else f"p={p:g}"
                serial_pred = None
                for mode in a.modes:
                    if mode == "serial":
                        row, serial_pred = run_serial(H, O, priors, dets, obs,
                                                      code, p, B, a, base, hard)
                    else:
                        row = run_batched(H, O, priors, dets, obs, code, p, B,
                                          a, base, serial_pred, hard)
                    with open(a.out, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    if row.get("failed"):
                        print(
                            f"{VERSION} {code} {what} {mode}: FAILED {row['errors']}",
                            flush=True)
                        continue
                    ler = "n/a" if row["ler"] is None else f"{row['ler']:.2e}"
                    print(
                        f"{VERSION} {code} {what} {mode:7s} B={row['batch_size']:>5} shots={row['shots']:>6} "
                        f"{row['decodes_per_s']:>10.1f} dec/s {row['us_per_iter']:>8.3f} us/iter "
                        f"mean_it={row['mean_iters']:.1f} conv={row['converged_frac']:.4f} "
                        f"LER={ler}",
                        flush=True)


if __name__ == "__main__":
    main()
