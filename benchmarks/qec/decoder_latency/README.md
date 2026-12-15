# QEC decoder latency benchmark

`benchmark-qec-decoder` measures latency, throughput, and logical error rate
for registered CUDA-QX QEC decoders. It generates Stim rotated-surface-code
Z-memory circuits and can sweep code distance, round count, physical noise,
decoder parameters, and concurrent decoder instances.

The benchmark supports two execution modes:

- `batch`: times one `decode()` call per shot.
- `stream`: enqueues detector rounds individually and reports both total
  decoder work and the latency from the final round through observable
  correction readout.

Each mode can run a decoder directly, through a synchronous one-node task
graph, through an async-streaming task graph, or through a `parallel_window`
graph, synchronous or async, that decodes the shot in overlapping windows.

Task-graph benchmark rows use the graph's `streaming` node kind, which
forwards each chunk to the inner decoder's native streaming API. This keeps
incremental decoders such as NV-Fusion comparable with their direct rows;
`single_window` would instead defer a full-shot `decode()` to the tail.

## Build

Configure CUDA-QX from the repository root. The benchmark does not require the
unit-test suite:

```bash
cmake -G Ninja -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCUDAQ_INSTALL_DIR=/usr/local/cudaq \
  -DCUDAQ_DIR=/usr/local/cudaq/lib/cmake/cudaq \
  -DCUDAQX_ENABLE_LIBS=qec \
  -DCUDAQX_INCLUDE_TESTS=OFF \
  -DCUDAQX_BINDINGS_PYTHON=OFF

cmake --build build --target benchmark-qec-decoder -j$(nproc)
```

The executable is written to:

```text
build/benchmarks/qec/decoder_latency/benchmark-qec-decoder
```

NV-Fusion is enabled by default and requires access to its private dependency.
Pass `-DCUDAQ_QEC_BUILD_FUSION_DECODER=OFF` when it is not needed.

## Example

Run from the build directory:

```bash
./benchmarks/qec/decoder_latency/benchmark-qec-decoder \
  --decoders pymatching,nv-fusion-decoder \
  --executions decoder,task-graph,task-graph-async \
  --distances 5,7,13 \
  --rounds 100,1000,10000 \
  --mode stream \
  --round_interval_us 1 \
  --shots 1000 \
  --csv
```

Use `--help` for all sweep, decoder-parameter, output, and CPU-affinity
options. Repeated `--param KEY=VALUE` arguments are converted according to the
selected decoder's registered parameter schema.

To compare synchronous and asynchronous task-graph streaming with PyMatching:

```bash
./benchmarks/qec/decoder_latency/benchmark-qec-decoder \
  --decoders pymatching \
  --executions task-graph,task-graph-async \
  --mode stream
```

To compare PyMatching with and without correlated matching on the same shots:

```bash
./benchmarks/qec/decoder_latency/benchmark-qec-decoder \
  --decoders pymatching,pymatching-correlated \
  --distances 5,7,13
```

## Workload and sweep behavior

The benchmark generates a Stim `rotated_memory_z` circuit for every requested
distance, round count, and noise value. The noise value is applied to
after-Clifford depolarization, reset flips, measurement flips, and inter-round
data depolarization. Stim uses a fixed random seed so decoders at the same
sweep point receive the same sampled shots.

The sweep is the Cartesian product of:

- `--decoders NAME[,NAME,...]` (default: `pymatching`)
- `--distance N` or `--distances N[,N,...]` (default: 5)
- `--rounds N[,N,...]` (default: the distance)
- `--noise P` or `--noises P[,P,...]` (default: 0.001)
- `--decoder_instances N[,N,...]` (default: 1)
- `--executions E[,E,...]` (`decoder`, `task-graph`, `task-graph-async`,
  `parallel-window`, `parallel-window-async`, `sliding-window`,
  `sliding-window-async`, `guard-window`, or `guard-window-async`;
  default: `decoder`)

Option names accept either hyphens or underscores.

`--async_queue_capacity N` controls the bounded queue used by each async instance: how many rounds the producer may run ahead of the graph. By default the graph sizes it, as `task_graph_options::async_queue_capacity` of 0 does: 32, or for windowed rows `max_in_flight + 1` window periods of a layer. A windowed graph that falls behind admits the rounds queued behind it together, up to one first-layer period (3d rounds by default) at a time, so a deep queue lets it catch up in batches; a shallow one caps those batches. A graph that falls behind returns FINAL's result only after draining its queue, so a deeper queue trades tail latency for throughput. Passing zero here differs from the library's 0: it reserves one slot per detector round in the shot.

`--async_num_workers N` sets how many pool threads run an async graph's fires. The default, 0, lets the graph size its pool: for a windowed graph, every copy that may fire at once plus one.

`--dedicate_async_coordinator` reserves the last CPU in each pinned instance
block for the task graph's coordinator and removes it from the producer and
decoder-worker mask. It therefore requires at least two pinned CPUs per
instance. `--async_spin_pause_iters N` controls how long that coordinator
spins for the next paced round before parking. Its default is zero, matching
`task_graph_options` and realtime YAML; zero disables spinning.

For `nv-fusion-decoder`, an explicit
`CUDAQ_QEC_NV_FUSION_WORKER_AFFINITY` overrides the worker mask inherited from
the re-pinned instance thread. Exclude the reserved coordinator CPU from that
environment mask as well; this option pins only the coordinator itself.

Distances must be odd and at least 3. Each circuit shot contains one more
detector round than the requested stabilizer-round count because final data
readout contributes a detector round.

`--warmup N` controls untimed shots (default: 20), and `--shots N` controls
timed shots **per decoder instance** (default: 500). Increasing the instance
count therefore increases the total samples and work; it does not divide a
fixed shot pool.

## Parallel-window rows

`parallel-window` and `parallel-window-async` decode each shot through one `parallel_window` node, with the named decoder in every window. The node's model is the circuit's DEM split into one chunk per measurement round by the realtime app examples' chunker (`libs/qec/unittests/realtime/app_examples/utils/dem_chunks_from_rounds.h`), which carries each round's measurement-to-detector rows. It merges the columns Stim's decomposition splits, and finds the repeating bulk round, so the shot needs enough rounds for its middle round to repeat: Stim's first two rounds and its last two differ from the bulk, so `--rounds 5` or more. A shorter point skips its windowed rows with an error and runs the rest.

The window layout defaults to the app examples': each window commits `d` rounds with `d` buffer rounds on each side, and the first-layer windows are `3d` rounds apart. Override it with:

- `--commit_rounds N` (default: the distance)
- `--buffer_rounds N` (default: the distance)
- `--gap_rounds N` (default: three times the distance)
- `--fixed_length`: state `num_rounds` in the windows' model, so every shot has the row's `--rounds` and each window is decoded on the round that completes it. By default the model has no `num_rounds` and the graph takes shots of any length, holding a window until the rounds after it show the shot goes on. This applies to the sliding-window and guard-window rows too.
- `--max_in_flight N`: copies of each window layer that may decode at once (default 4). Only async rows use it, and not the sequential sliding-window ones: a synchronous row decodes one window at a time whatever its value, and sequential sliding-window rows always build one copy.
- `--predecoder NAME`: a decoder that runs first on every parallel window and returns the faults it finds; the row's decoder then decodes only what it leaves (default: none). Sliding-window and guard-window rows ignore it.
- `--pattern_param PATH=VALUE` (repeatable): any parameter of the `parallel_window` pattern, typed as the pattern's schema declares it. A dotted path names a parameter inside a nested section, such as a predecoder's own parameters. It is applied last, so it overrides the layout options above and `--predecoder`; a parameter the schema does not have is refused before any row runs. Sliding-window and guard-window rows ignore it.

The run summary prints, for each distance, the `parallel_window` parameters the rows are built with once these overrides are applied, predecoder and its parameters included, so a run's configuration can be read back from its output.

`--predecoder NAME` is short for `--pattern_param predecoder=NAME --pattern_param residual_from=parity_check`. Everything else about a predecoder goes through `--pattern_param`. For example, pymatching as the predecoder needs a merge strategy of its own:

```bash
./benchmarks/qec/decoder_latency/benchmark-qec-decoder \
  --decoders pymatching \
  --executions parallel-window-async \
  --distances 7 --rounds 100 \
  --mode stream --round_interval_us 1 \
  --predecoder pymatching \
  --pattern_param predecoder_params.merge_strategy=smallest_weight
```

A TensorRT engine that returns observables and residual detectors takes one input shape, so each layer names its own engine and only the windows of a shot's interior are predecoded:

```bash
./benchmarks/qec/decoder_latency/benchmark-qec-decoder \
  --decoders pymatching \
  --executions parallel-window-async \
  --distances 7 --rounds 100 \
  --mode stream --round_interval_us 1 \
  --pattern_param predecoder=trt_decoder \
  --pattern_param residual_from=model \
  --pattern_param predecoder_variants=bulk \
  --pattern_param predecoder_params_a.onnx_load_path=layer_a.onnx \
  --pattern_param predecoder_params_a.engine_output_format=observables_and_residual_detectors \
  --pattern_param predecoder_params_b.onnx_load_path=layer_b.onnx \
  --pattern_param predecoder_params_b.engine_output_format=observables_and_residual_detectors
```

For example, to compare windowed decoding with monolithic pymatching on long shots:

```bash
./benchmarks/qec/decoder_latency/benchmark-qec-decoder \
  --decoders pymatching \
  --executions task-graph-async,parallel-window-async \
  --distances 5,11 --rounds 1000 \
  --mode stream --round_interval_us 1 \
  --shots 1000 --csv
```

A window decodes to error mechanisms, so pymatching in a window needs a merge strategy for parallel edges; windowed rows default it to `independent`, the strategy the monolithic row's observable output uses, unless `--param merge_strategy=...` is given, so the rows' logical error rates compare like for like. A window's decoder is built from that window's model alone. It is given no `detector_round`, and `--source chunks` is refused for windowed rows, since they always build from their own chunks. As with the other graph rows, `--output errors` is refused. The logical error rate should stay close to the monolithic row's at the same point; windows that commit too few rounds or buffer too few lose accuracy at their seams.

## Sliding-window rows

`sliding-window` and `sliding-window-async` decode each shot through a sequential sliding window over the same per-round chunks, written out as an `ingest` node and one `decode_window` node: each window commits `--commit_rounds` rounds (default: the distance), buffers `--buffer_rounds` after them (default: the distance), and receives the previous window's committed flips on its first rounds. The windows therefore decode one after another: to keep up, each must finish within `--commit_rounds` round intervals, which `--round_interval_us` paces. `--gap_rounds` and `--max_in_flight` do not apply: the window decoder has one copy, since a second could never run. Compare them with the parallel-window rows at the same layout:

```bash
./benchmarks/qec/decoder_latency/benchmark-qec-decoder \
  --decoders pymatching \
  --executions parallel-window-async,sliding-window-async \
  --distances 5,11 --rounds 1000 \
  --mode stream --round_interval_us 1 \
  --shots 1000 --csv
```

`guard-window` and `guard-window-async` decode through a guard sliding window, also written out as `ingest` and one `decode_window` node: each window commits `--commit_rounds` rounds between `--buffer_rounds` on each side, with an open input at the model's largest prior and nothing passed between windows, so up to `--max_in_flight` windows decode at once. The first round of each commit zone has no finalizing window, so the layer declares `soundness_class: unchecked_seams`. Compare the layouts' logical error rates against the monolithic `decoder` row:

```bash
./benchmarks/qec/decoder_latency/benchmark-qec-decoder \
  --decoders pymatching \
  --executions decoder,parallel-window,sliding-window,guard-window \
  --distances 3,5,7 --rounds 60 --noises 0.002,0.004,0.006 \
  --buffer_rounds 3 --mode batch --shots 10000 --csv
```

The notes on merge strategy, `--source` and `--output` above apply to these rows too.

## Decoder options

Use a repeatable `--param KEY=VALUE` to pass decoder-specific settings:

```bash
--param num_threads=8 --param block_leaf_size=50
```

Values are converted using the selected decoder's registered schema. Boolean,
integer, floating-point, and string parameters are supported. A key absent
from a decoder's schema is skipped for that decoder, allowing one command to
compare decoders with different option sets.

The benchmark supplies `H`, `O`, the per-error priors, and (for streaming) the
measurement map together through `decoder_init`. It explicitly requests
observable output by default, so batch results can be compared directly with
the sampled logical outcomes; the presence of `O` does not select that output
basis. `--output errors` requests error-mechanism output instead: batch
`decode()` then returns one entry per `H` column, and the logical error rate is
scored from the observables those columns flip. Streaming reads observable
corrections in either case. The benchmark also supplies temporal detector-round
information to NV-Fusion.

`--output errors` with `pymatching` needs an explicit merge strategy:

```bash
--output errors --param merge_strategy=independent
```

Error-mechanism output has to map each result index back to a distinct `H`
column, so the wrapper leaves pymatching's `disallow` merge strategy in place
and a model with two error mechanisms on the same detector pair is rejected
(`Edge (i, j) already exists in the graph`). Observable output does not need
that mapping, so it defaults to `independent` and merges them. Passing
`independent` explicitly merges parallel edges and reports the first column of
each, which leaves the logical error rate unchanged for a surface-code memory
experiment because the merged mechanisms flip the same observables.

`--source chunks` builds every decoder from the same model as per-round DEM
chunks instead, the form a realtime configuration's `dem_chunks` takes:
`decoder_init::from_dem_chunks` for a decoder that declared it reads chunks
natively (`register_decoder_native_model_source`), such as NV-Fusion, and
`decoder_init::from_dem_chunks_closed` for any other. Each column belongs to
the round of its lowest detector. Columns with the same detectors and
observables within a round are merged, because Stim's decomposition repeats
only every two rounds. The rounds that match the middle round form the
repeating phase. Every round is padded to the bulk's detector count, since
chunks have one width per round and Stim's first and last rounds are
narrower; the padding detectors never fire. NV-Fusion is given no
`detector_round` here, so it builds from the chunks. Use this to measure the
chunk path against the default `--source matrices`.

NV-Fusion's `rolling_error_output` and `rolling_error_margin` are not in its
realtime YAML schema, so the benchmark forwards them to NV-Fusion by name.
Compare rolling error output, a narrower cut margin, and finite error output
with:

```bash
--output errors
--output errors --param rolling_error_margin=1
--output errors --param rolling_error_output=false
```

`--block_leaf_size N` is a convenience option for decoders whose schema
supports that parameter. Omitting it lets the decoder select its own schedule.

When `--param num_threads=0` is used with multiple instances, the benchmark
replaces zero with a per-instance share of the available CPUs. It reserves
CPUs for the instance thread so the decoder's worker pool does not contend
with the thread driving its fork-join work. Explicit nonzero thread counts are
forwarded unchanged.

## Correlated matching

`pymatching-correlated` is the one `--decoders` name that is not a plugin. It
builds the `pymatching` plugin with `enable_correlations=true` and reports its
rows under its own name and id, so listing it beside `pymatching` puts the two
in one table.

Every other decoder is built from the decomposed detector error model, in
which Stim has split each error mechanism into graphlike components.
Correlated matching needs the mechanisms whole, so `pymatching-correlated` is
built from the same circuit's undecomposed model. Both models describe the same
circuit and the two decoders are timed on the same sampled shots, so the
latency and `LER` columns compare directly.

- It works with every `--executions` value, both `--output` forms and both
  `--source` forms.
- A `--param merge_strategy=...` is not forwarded to it. Correlated matching
  merges parallel edges independently and accepts no other strategy, so the
  value applies to the `pymatching` rows only.
- A correlated decode runs two matching passes, so expect its latency to be
  more than twice that of `pymatching`.

Passing `--param enable_correlations=true` to plain `pymatching` is not a
substitute: on the decomposed model there is nothing left to correlate, so it
pays for the second pass and decodes exactly as before.

## What is timed

Select `--mode batch`, `--mode stream`, or `--mode both` (the default).

In batch mode:

- The stopwatch wraps only `decode()`.
- Observable comparison and logical-error bookkeeping are outside the timed
  region.
- Reported p50, p90, and p99 values are per-shot decode latencies.

In streaming mode:

- The syndrome is enqueued one detector round at a time.
- Each `enqueue_syndrome()` call is timed separately.
- Per-shot decoder work is the sum of those calls plus correction readout.
- Streaming tail latency covers the final round's enqueue and
  `get_obs_corrections()`. This is the response time after the final syndrome
  round arrives.
- CSV output also reports the FINAL enqueue and correction-readout portions
  separately. Their sum is the end-to-end tail sample.
- Pacing waits are excluded from decoder-work and tail-latency samples.
- The `reset_decoder()` call before each shot is timed on its own and is in
  neither sample. For an asynchronous graph it includes the wait for the
  previous shot's session to release the graph.

For task-graph executions, the final detector round is submitted as `FINAL`.
Consequently, `task-graph-async` tail latency includes waiting for all queued
rounds, final graph flush, and correction readout. Earlier async enqueues
measure queue submission and any bounded-queue backpressure.

`--round_interval_us T` paces detector rounds with a busy-wait. Pacing models a
real-time arrival rate, but it also occupies the instance's CPU between rounds.
Without this option, rounds are enqueued as quickly as possible.

An unpaced synchronous graph performs all round bookkeeping inline and will
normally have higher peak throughput. Async streaming is intended to overlap
that bookkeeping and decoding with real round arrival; compare the executions
at the intended `--round_interval_us`. The async queue must be large enough to
absorb temporary producer/coordinator skew, or queue-full waits dominate the
result.

By default a paced tail starts when the producer reaches FINAL. An execution that decodes inside its enqueue calls, such as a synchronous graph or a direct decoder, can fall behind its pacing, so it reaches FINAL late and its tail leaves that lateness out. `--tail_from_schedule` starts the tail when FINAL was due instead, which compares synchronous and asynchronous executions fairly: the FINAL-enqueue component then includes how late the producer was, and BULK enqueue time after FINAL was due counts in the tail only, not also in the per-round work, so `latency_*` does not count it twice. It has no effect without `--round_interval_us`.

The `rounds/s` value uses a separate wall-clock interval around each
instance's complete timed shot loop. It includes pacing, decoder reset, and
bookkeeping, while excluding decoder construction, warmup, and thread
creation. Rates are computed per instance and then summed. Consequently, a
paced run is capped near `1e6 / T` rounds/s per instance and measures whether
the decoders keep up, not their unconstrained peak throughput.

## Concurrent instances and CPU placement

Each value passed to `--decoder_instances` creates that many independent
decoder objects and drives them concurrently. A start gate ensures no
instance begins its timed region before all instances have completed decoder
construction and warmup. Latency samples are pooled across instances, while
throughput is the sum of their independently measured rates.

Each decoder is constructed and driven by the same instance thread. This
preserves decoder implementations that bind their construction thread to a
CUDA device.

Instances are unpinned by default. `--pin_instances` divides the CPUs in the
process's current affinity mask into non-overlapping, equal-sized blocks for
each row. Any remainder is left idle. The instance pins itself before decoder
construction, so worker threads created by the decoder inherit its CPU block.

Manual placement is also available:

- `--instance_core_base N`: first CPU assigned to instance zero.
- `--instance_core_width W`: consecutive CPUs available to each instance.
- `--instance_core_stride S`: distance between instance starting CPUs;
  defaults to the width.

Do not combine automatic and manual placement. Ensure the width can
accommodate the decoder's internal worker count, and inspect the host's CPU,
core, SMT, and NUMA topology before assuming adjacent CPU IDs are independent
physical cores.

For low-latency asynchronous measurements, combine pinned instances with
`--dedicate_async_coordinator`. The coordinator then cannot be preempted by
the busy-waiting producer or a decoder worker in the same instance block.

## Output

The human-readable report includes decoder, distance, rounds, instances,
shots, noise, latency percentiles, detector rounds per second, and logical
error rate. Streaming output has a separate table for final-round tail
latency, followed by a decomposition table showing FINAL-enqueue and
correction-readout p50/p99 values and the reset's p50, p99 and maximum.
Completed tables are printed after the
requested point list finishes.
While the sweep runs, progress for each point is printed immediately to
standard error, including its ordinal, configuration, and elapsed wall time.
CSV and table output on standard output therefore remains machine-readable.

`--csv` additionally emits rows prefixed with `csv,` for machine parsing. The
CSV columns are:

```text
csv,mode,execution,round_interval_us,async_queue_capacity,coordinator_affinity,
async_spin_pause_iters,async_workers,id,decoder,d,rounds,det_rounds,instances,
shots,total_shots,noise,latency_min,p50,p90,p99,latency_max,tail_min,tail_p50,
tail_p99,tail_max,final_enqueue_min,final_enqueue_p50,final_enqueue_p99,
final_enqueue_max,correction_readout_min,correction_readout_p50,
correction_readout_p99,correction_readout_max,rounds_s,ler,reset_p50,reset_p99,
reset_max
```

`async_queue_capacity` is the queue the row's graph used, as it sized it when
`--async_queue_capacity` is not given; 0 for a row without an async graph.
`async_workers` is likewise the pool threads that ran the graph's fires,
without its coordinator, as it sized the pool when `--async_num_workers` is
not given; 0 for a row without an async graph.

Minimum and maximum samples are labeled ``min`` and ``max`` rather than p0 and
p100. This distinguishes observed extrema from percentile estimates and makes
their sensitivity to sample count explicit.

For a reproducible async-tail comparison, hold circuit, shot count, instance
count, affinity, queue capacity, and round cadence fixed:

```bash
benchmark-qec-decoder \
  --decoders nv-fusion-decoder \
  --executions task-graph,task-graph-async \
  --mode stream --rounds 1000 --shots 5000 --warmup 50 \
  --round_interval_us <QPU-round-period> \
  --pin_instances --dedicate_async_coordinator \
  --async_spin_pause_iters 0 \
  --param num_threads=0 --csv
```

Use `tail_p50` and `tail_p99` as the primary response metrics. The decomposed
columns distinguish coordinator/FINAL delay from correction readout, while
`rounds_s` verifies that the decoder keeps up with the requested cadence. An
unpaced run remains useful as a throughput regression, but it is not an
equivalent async-tail workload because queued work may move into FINAL.

Percentile resolution is limited by the sample count. With 1,000 timed shots
per instance, p99 is approximately the tenth-slowest sample; use more shots
or repeated runs for stable extreme-tail claims.

## Supported decoders

The benchmark accepts any name resolved by the C++ decoder registry, but a
registered decoder is not necessarily compatible with the benchmark's current
surface-code matrix input and flat parameter interface.

The following decoders are supported directly:

- `pymatching`: the default CPU comparison decoder.
- `pymatching-correlated`: `pymatching` with `enable_correlations`. See
  [Correlated matching](#correlated-matching).
- `nv-fusion-decoder`: supports batch and native real-time streaming
  measurements. The CMake option `CUDAQ_QEC_BUILD_FUSION_DECODER` must be
  enabled.

The CMake target explicitly builds these decoder plugins when they are
available. Additional registered plugins must be built separately or added as
target dependencies before the benchmark can discover them.

## Decoders requiring additional work

The following registered decoders are not currently supported as turnkey
benchmark selections:

- `chromobius`: requires a color-code detector error model. Supporting it
  requires a color-code workload and a benchmark construction path that passes
  a serialized DEM instead of the generated surface-code parity-check matrix.
- `trt_decoder`: requires an ONNX model or TensorRT engine whose input and
  output dimensions match the workload. It also needs an explicit CMake target
  dependency and a documented model-specific benchmark configuration.
- `sliding_window`: requires an inner decoder and nested
  `inner_decoder_params`. The current `--param KEY=VALUE` interface cannot
  construct that discriminated nested parameter map; add structured
  configuration-file or nested-parameter support.
- `single_error_lut` and `multi_error_lut`: registry construction is possible,
  but lookup-table growth makes the generated sweep impractical beyond very
  small codes. Supporting meaningful comparisons requires constrained
  distance/round validation and decoder-appropriate defaults.
- `single_error_lut_example`: this is an example plugin rather than a
  production performance target. It would need an explicit build dependency
  and the same small-workload restrictions as the LUT decoders.

When adding another decoder, verify all of the following:

1. Its plugin target is built before `benchmark-qec-decoder`.
2. It accepts the generated `H`, `O`, and error-rate vector, or the benchmark
   provides the decoder's required DEM/model input.
3. Required parameters can be represented by the CLI.
4. Its result represents the same observables used for logical-error checks.
5. Streaming mode either has a meaningful real-time implementation or is
   clearly documented as using the base-class batch-at-boundary behavior.
