# Relay-BP performance across cudaq-qec releases

Reproduces the data and figures of the Relay BP release performance guide
(`docs/sphinx/performance/nv_qldpc_relay_bp_release_perf_user_guide.rst`). The scripts time the
`nv-qldpc-decoder` in Relay-BP mode for the released cudaq-qec 0.8.1, 0.9.0 and 0.9.1 wheels, serial
`decode()` and batched `decode_batch()`, on one GPU. The guide has the results and what changed in each
release.

**Requirements:** a Linux machine with an NVIDIA GPU, Python 3.11-3.13 and access to pip and GitHub. The
scripts install the wheels from PyPI, so only paths change between machines.

## Run

```bash
WORK=/path/with/space/relaybp_work ./run_study.sh
```

`run_study.sh` does four things, each skipped when already done:

1. `setup_envs.sh` builds venvs under `$WORK/venvs`: `prep` (stim, ldpc, matplotlib) and `qec-<version>`
   (the `cudaq-qec-cu13` wheel of that version; `CUDA_FLAVOR=cu12` for a CUDA 12 driver).
2. `prep_inputs.py` writes `$WORK/inputs/*.npz`: H, O and priors of each circuit and a fixed pool of
   sampled shots, so every version decodes the same syndromes.
3. `bench_relay.py` runs once per version in its venv and appends to
   `$WORK/results/$TAG/qec-<version>.jsonl`.
4. `plot_study.py` writes `$WORK/results/$TAG/report/`: the three charts, `report.md` and `summary.csv`.

The GPU is the first one `CUDA_VISIBLE_DEVICES` selects. A full run with the defaults takes about 3.5
hours on GB200 once the venvs exist: 45 minutes for the sampled shots and the rest for the hard syndrome,
where one batch of 0.8.1 or 0.9.0 runs 30-40 minutes. A quick check of the whole chain takes a few
minutes:

```bash
WORK=... TAG=smoke PS=0.003 BATCH_SIZE=1024 NUM_BATCHES=1 SERIAL_SHOTS=20 BENCH_ARGS="--num-legs 20" ./run_study.sh
```

Twenty legs instead of 300 keep the hard-syndrome case short there. `CASES=sampled` or `CASES=hard` runs
one of the two cases, and a later run with the same `TAG` adds its rows to that result set.
`CASES=hard BENCH_ARGS="--num-legs 50"` takes about a sixth of the time of the full hard-syndrome run; at
batch 1024 it gave the same us/iter as 300 legs within 1 %. Other knobs are listed at the top of
`run_study.sh` (`VERSIONS`, `CODES`, `PS`, `MODES`, `BENCH_ARGS`).
On a Slurm cluster with pyxis, `slurm_pyxis.sbatch` runs the same inside the NGC PyTorch container; its
header shows the submit command.

## Recorded results and the figures of the guide

`results/gb200/` and `results/rubin/` hold the records behind the guide, one directory per GPU:
`qec-<version>.jsonl` with the raw rows, `report.md` with every table, `summary.csv` with the same rows as
one flat table, and `run_info.txt` with the jobs.

`plot_study.py --results <dir> --out <dir>` redraws the charts and tables from any set of
`qec-<version>.jsonl` files. With several result sets it draws them in the same charts, one cluster of
bars per set. The figures of the guide come from:

```bash
python plot_study.py --results results/gb200 results/rubin --labels GB200 Rubin \
    --out ../../../assets/docs --prefix relaybp_release_
```

It writes `relaybp_release_headline_p0.003.png`, `relaybp_release_decodes_per_s.png` and
`relaybp_release_us_per_iter.png`.

## What is measured

- Machines: one GPU of a GB200 node (`NVIDIA GB200`, driver 580.126.20, inside
  `nvcr.io/nvidia/pytorch:26.04-py3`) and one GPU of a Rubin node (`NVIDIA VR NVL72`, driver 620.69, host
  Python 3.12.3, no container). Both use the `cudaq-qec-cu13` wheels from PyPI. `run_info.txt` in each
  result directory lists the jobs. On Rubin four jobs ran at the same time, one per GPU of the node.
- Circuits: IBM bivariate-bicycle memory_Z circuits from https://github.com/trmue/relay, gross
  `[[144,12,12]]` (12 noisy rounds) and two-gross `[[288,12,18]]` (18 noisy rounds), each followed by one
  perfect round, uniform circuit noise p = 0.001, 0.002, 0.003.
- Decoding problem: the full circuit DEM, all detectors at once (joint XYZ), 1728 x 67752 (gross) and
  5184 x 206352 (two-gross). H, O and priors come from `ldpc`'s `detector_error_model_to_check_matrices`.
- Decoder settings follow Relay-BP-1 in arXiv 2506.01779: first leg 80 iterations at gamma0 = 0.125, then up
  to 300 relay legs of 60 iterations each, stop at the first solution (`FirstConv`), gammas drawn from
  [-0.24, 0.66] (gross) and [-0.161, 0.815] (two-gross), min-sum with disordered memory (`bp_method=3`,
  `composition=1`), fp32, `repeatable=True` with `clip_value=200`.
- Output: observable flips, not error frames. The decoder gets `O`, and from 0.9.0 on also
  `output="observables"` (0.8.1 returns observables whenever `O` is given). The script checks the result
  length and refuses to time error-frame output.
- Serial: `decode()` on 5000 shots per point after 20 warm-up calls.
- Batched: `decode_batch()` on 32,768 shots (gross) or 8,192 shots (two-gross) per call, `bp_batch_size`
  equal to the batch; one warm-up batch, then 10 timed batches. If the decoder does not fit in GPU memory at
  that `bp_batch_size`, it is halved (up to twice) and the row records the value used.
- Hard syndrome: a second case per code decodes `[1, 0, 0, ...]` (only detector 0 set) in every shot, the
  syndrome `benchmarks/qec/decoder_timing` uses. No shot converges on it in any of the three versions, so
  each one runs all 80 + 300 x 60 = 18,080 iterations. Decoder, settings and batch sizes stay the same,
  with the priors of p = 0.003. `decode()` is timed on 10 calls and `decode_batch()` on one batch, after
  the same warm-up on sampled shots. us/iter is then the time per iteration with every shot busy to the
  end. This case has no logical error rate.
- Timed region: the `decode()` / `decode_batch()` call itself, wall clock from Python. It includes the
  Python binding work on the input and on the returned result objects.
- Metrics: decodes/s; iterations/s = sum of per-shot BP iterations / time; us/iter = 1e6 / iterations/s.
  Also the iteration distribution, the convergence rate and the logical error rate, which checks that the
  versions decode alike.

## Run-to-run behaviour

These checks were made on GB200.

- With `repeatable=True` a rerun gives the same per-shot iteration counts. A second run of the same
  configuration on another node reproduced batched decodes/s within 2 % and serial within 9 %.
- Batch times in 0.8.1 and 0.9.0 vary with the slowest shot of each batch. A shot that never converges runs
  all 18,080 iterations, and the call returns only after it. Ten timed batches average this out, and
  `batch_max_iters` in the JSONL shows the slowest shot of each batch.
- With `--no-repeatable` 0.9.1 batched is unchanged (within 1 %). 0.8.1 serial gets 6-27 % faster, and
  0.8.1 / 0.9.0 batched move by -27 % to +50 % because other shots become the slow ones.
- The hard-syndrome us/iter does not depend on the priors or on the length of the budget. With the priors
  of p = 0.001 the serial value changed by less than 1 %, and at batch 1024 a budget of 50 legs gave the
  same value as 300 legs within 1 %.
- It does depend on the batch size in 0.8.1 and 0.9.0: at batch 1024 they need 4.4 us (gross) and 14.2-14.3
  us (two-gross) per iteration, about 10 % more than at the full batch. 0.9.1 is the same at both sizes
  within 1.2 %.
