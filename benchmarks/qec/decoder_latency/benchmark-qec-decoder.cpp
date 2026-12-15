/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// General-purpose latency and throughput benchmark for any registered
// CUDA-QX QEC decoder plugin.  Generates rotated surface-code memory circuits
// and sweeps over distances, round counts, and noise rates, running both the
// batch decode() and streaming enqueue_syndrome() paths for each named decoder.
// Results are printed in a single flat table that includes every sweep
// dimension and a per-decoder integer ID.
//
// A sweep point can also be run on several concurrent decoder instances
// (--decoder_instances): each instance is an independent decoder driven by its
// own thread, which is how a real deployment decodes several logical qubits at
// once.  Latency percentiles are pooled over all instances of a point, so they
// describe the machine while every instance is loaded; rounds/s sums the rate
// each instance held over its own window.  --shots counts timed shots *per
// instance*, so --decoder_instances 1 reproduces the single-decoder numbers
// exactly and higher counts add work rather than dividing it.
//
// Run with --help for the available knobs.
//
// Examples, where <decoder> is any name the plugin registry resolves, or
// pymatching-correlated: pymatching with enable_correlations, on the model
// with its correlated error mechanisms left whole. Listing it beside
// pymatching compares the two on the same shots:
//   benchmark-qec-decoder --decoders pymatching,pymatching-correlated
//   benchmark-qec-decoder --decoders <decoder>,<decoder>
//   benchmark-qec-decoder \
//     --decoders <decoder>,<decoder> \
//     --distances 3,5,7,9 --rounds 5,10 --noises 0.001,0.005 \
//     --param num_threads=4
//   benchmark-qec-decoder --decoders <decoder> --decoder_instances 1,2,4,8
//   benchmark-qec-decoder --decoders <decoder> \
//     --decoder_instances 1,2,4,8 --pin_instances
//   benchmark-qec-decoder --decoders <decoder> --param num_threads=4 \
//     --decoder_instances 4 --instance_core_base 8 --instance_core_width 4
//
//   benchmark-qec-decoder --decoders pymatching --mode stream \
//     --executions parallel-window-async \
//     --pattern_param predecoder=pymatching \
//     --pattern_param residual_from=parity_check \
//     --pattern_param predecoder_params.merge_strategy=smallest_weight
//
// Values for --param are auto-typed: "true"/"false" -> bool,
// digits -> uint64, decimal -> double, otherwise -> string. Values for
// --pattern_param take the type the parallel_window pattern's schema declares
// for them; a dotted path names a parameter inside a nested section.

#include "benchmark_instance_pool.h"
#include "stim.h"
#include "utils/dem_chunks_from_rounds.h"
#include "cudaq/qec/decoder.h"
#include "cudaq/qec/decoder_config_schema.h"
#include "cudaq/qec/decoding_task_graph.h"
#include "cudaq/qec/extended_dem.h"
#include "cudaq/qec/sparse_binary_matrix.h"
#include <algorithm>
#include <any>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using clock_type = std::chrono::steady_clock;
using index_type = cudaq::qec::sparse_binary_matrix::index_type;
using cudaq::qec::benchmark::allowed_cpus;
using cudaq::qec::benchmark::concat_instance_samples;
using cudaq::qec::benchmark::core_layout;
using cudaq::qec::benchmark::divide_cpus;
using cudaq::qec::benchmark::effective_stride;
using cudaq::qec::benchmark::first_instance_error;
using cudaq::qec::benchmark::instance_pool_result;
using cudaq::qec::benchmark::instance_result;
using cudaq::qec::benchmark::instance_sample_kind;
using cudaq::qec::benchmark::instance_shot_offset;
using cudaq::qec::benchmark::instance_work;
using cudaq::qec::benchmark::pin_current_thread;
using cudaq::qec::benchmark::resolve_instance_cpus;
using cudaq::qec::benchmark::run_instances;
using cudaq::qec::benchmark::sum_instance_results;
using cudaq::qec::benchmark::worker_threads_per_instance;

enum class execution_kind {
  decoder,
  task_graph,
  task_graph_async,
  parallel_window,
  parallel_window_async,
  sliding_window,
  sliding_window_async,
  guard_window,
  guard_window_async
};

// Render one execution selector in row names and configuration output.
std::string execution_name(execution_kind kind) {
  switch (kind) {
  case execution_kind::decoder:
    return "decoder";
  case execution_kind::task_graph:
    return "task-graph";
  case execution_kind::task_graph_async:
    return "task-graph-async";
  case execution_kind::parallel_window:
    return "parallel-window";
  case execution_kind::parallel_window_async:
    return "parallel-window-async";
  case execution_kind::sliding_window:
    return "sliding-window";
  case execution_kind::sliding_window_async:
    return "sliding-window-async";
  case execution_kind::guard_window:
    return "guard-window";
  case execution_kind::guard_window_async:
    return "guard-window-async";
  }
  return "unknown";
}

// Whether @p kind runs its graph on the asynchronous executor.
bool is_async(execution_kind kind) {
  return kind == execution_kind::task_graph_async ||
         kind == execution_kind::parallel_window_async ||
         kind == execution_kind::sliding_window_async ||
         kind == execution_kind::guard_window_async;
}

// Whether @p kind decodes through a sequential sliding window.
bool is_sliding(execution_kind kind) {
  return kind == execution_kind::sliding_window ||
         kind == execution_kind::sliding_window_async;
}

// Whether @p kind decodes through a guard sliding window.
bool is_guard(execution_kind kind) {
  return kind == execution_kind::guard_window ||
         kind == execution_kind::guard_window_async;
}

// Whether @p kind decodes in windows over per-round chunks.
bool is_windowed(execution_kind kind) {
  return kind == execution_kind::parallel_window ||
         kind == execution_kind::parallel_window_async || is_sliding(kind) ||
         is_guard(kind);
}

// A --decoders entry: the label its rows carry, the plugin that decodes them
// and whether it runs correlated matching.
struct decoder_entry {
  std::string label;
  std::string plugin;
  bool correlated = false;
};

// The one --decoders label that is not a plugin name. It builds pymatching
// with enable_correlations, which splits each error mechanism that fires more
// than two detectors itself, so it is given the undecomposed model.
const char *const correlated_pymatching = "pymatching-correlated";

decoder_entry resolve_decoder(const std::string &label) {
  if (label == correlated_pymatching)
    return {label, "pymatching", true};
  return {label, label, false};
}

// ── Options
// ───────────────────────────────────────────────────────────────────

struct options {
  std::vector<std::size_t> distances = {5};
  // Empty rounds_list means "use distance" for each configuration.
  std::vector<std::size_t> rounds_list;
  std::vector<double> noises;
  // Timed shots per decoder instance, so the instance count scales total work
  // rather than splitting a fixed pool.
  std::size_t shots = 500;
  std::size_t warmup = 20;
  std::vector<std::string> decoders;
  // Concurrent decoder instances per sweep point. Empty means one instance.
  std::vector<std::size_t> instances_list;
  // CPU placement for the instances. A negative base disables pinning,
  // matching the core_pinning convention in realtime/pipeline.h.
  core_layout cores;
  // Divide the available CPUs among each row's instances instead of taking a
  // hand-written base/width/stride.
  bool auto_pin = false;
  // 0 = unset: the key is withheld so the decoder picks its own schedule.
  // Otherwise forwarded as uint64 to decoders whose schema lists
  // block_leaf_size.
  std::size_t block_leaf_size = 0;
  std::chrono::nanoseconds round_interval{0};
  bool run_batch = true;
  bool run_stream = true;
  std::vector<execution_kind> executions = {execution_kind::decoder};
  // Zero selects one complete shot's detector-round count per sweep point;
  // unset lets the graph size its queue.
  std::optional<std::size_t> async_queue_capacity;
  bool dedicate_async_coordinator = false;
  std::size_t async_spin_pause_iters = 0;
  // Pool threads running an async graph's fires. 0 lets the graph size its
  // pool (task_graph_options::async_num_workers unset).
  std::size_t async_num_workers = 0;
  // Window layout. 0 = unset: d committed and d buffer rounds per window,
  // and parallel-window gaps of 3d rounds, as the realtime app examples use.
  std::size_t commit_rounds = 0;
  std::size_t buffer_rounds = 0;
  std::size_t gap_rounds = 0;
  // Copies of each window layer that may decode at once. 4, as the
  // pattern's accuracy test streams with; only async rows use more than 1,
  // and not the sequential sliding-window ones.
  std::size_t max_in_flight = 4;
  // A decoder that runs first on every parallel window; empty for none. It
  // returns fault columns, and the window's decoder decodes what it leaves.
  std::string predecoder;
  // --pattern_param values, PATH -> text: parameters of the parallel_window
  // pattern, applied after the layout options and --predecoder.
  std::map<std::string, std::string> pattern_params;
  // Windowed rows: state num_rounds in the model, so every shot has the
  // row's rounds. Unset, the model takes shots of any length.
  bool fixed_length = false;
  // Result form every decoder is built with. Streaming reads observable
  // corrections either way.
  cudaq::qec::decode_result_type output =
      cudaq::qec::decode_result_type::observables;
  // The model form every decoder is built from. `--source chunks` selects
  // dem_chunks; the CLI keeps the shorter spelling.
  cudaq::qec::decoder_model_source source =
      cudaq::qec::decoder_model_source::matrices;
  bool emit_csv = false;
  // Paced streaming: time the tail from when FINAL was due, not from when
  // the producer reached it.
  bool tail_from_schedule = false;
  std::vector<std::pair<std::string, std::string>> extra_params;
};

// CPU placement for a row running @p instances instances.
//
// Automatic placement depends on the instance count, so it cannot be resolved
// once at startup: a --decoder_instances 1,2,4 sweep divides the machine three
// different ways.
core_layout layout_for(const options &opts, std::size_t instances) {
  if (!opts.auto_pin)
    return opts.cores;
  return divide_cpus(instances, allowed_cpus());
}

void print_usage(const char *argv0) {
  std::cout
      << "Usage: " << argv0 << " [options]\n"
      << "  --decoders NAME[,...]      plugins to compare (default: "
         "pymatching).\n"
      << "                             pymatching-correlated is pymatching\n"
      << "                             with enable_correlations, on the\n"
      << "                             undecomposed model\n"
      << "  --distance N               single distance (default 5)\n"
      << "  --distances N[,N,...]      distances to sweep\n"
      << "  --rounds N[,N,...]         round counts to sweep "
         "(default=distance)\n"
      << "  --noise P                  single noise value (default 0.001)\n"
      << "  --noises P[,P,...]         noise values to sweep\n"
      << "  --shots N                  timed shots per instance (default "
         "500)\n"
      << "  --warmup N                 untimed warmup shots (default 20)\n"
      << "  --decoder_instances N[,...]\n"
      << "                             concurrent whole decoders per point,\n"
      << "                             one thread each (default 1)\n"
      << "  --pin_instances            pin instances, dividing the available\n"
      << "                             CPUs evenly among each row's\n"
      << "                             instances (default: unpinned)\n"
      << "  --instance_core_base N     place instances by hand: instance i on\n"
      << "                             CPU N+i*stride\n"
      << "  --instance_core_width W    CPUs per instance (default 1). Its\n"
      << "                             decoder's own threads inherit the\n"
      << "                             mask, so match a threaded decoder\n"
      << "  --instance_core_stride S   CPUs between instances (default: same\n"
      << "                             as width). Use 2 to skip SMT siblings\n"
      << "  --block_leaf_size N        brickwall leaf height; omit to let the\n"
      << "                             decoder choose its own schedule\n"
      << "  --round_interval_us T      pace streaming rounds by T "
         "microseconds\n"
      << "  --tail_from_schedule       paced streaming: time the tail from\n"
      << "                             when FINAL was due, charging a\n"
      << "                             producer that fell behind its pacing\n"
      << "  --mode M                   batch, stream, or both (default both)\n"
      << "  --executions E[,...]       decoder, task-graph, "
         "task-graph-async,\n"
      << "                             parallel-window,\n"
      << "                             parallel-window-async, sliding-window,\n"
      << "                             sliding-window-async, guard-window,\n"
      << "                             or guard-window-async (default "
         "decoder)\n"
      << "  --async_queue_capacity N   rounds an async graph's producer may "
         "queue ahead\n"
      << "                             (default: the graph sizes it; 0\n"
      << "                             reserves one shot)\n"
      << "  --dedicate_async_coordinator\n"
      << "                             reserve the last CPU in each pinned "
         "instance block\n"
      << "  --async_spin_pause_iters N active coordinator pauses before "
         "parking "
         "(default 0)\n"
      << "  --async_num_workers N      pool threads running an async graph's\n"
      << "                             fires (default 0: the graph sizes "
         "its pool)\n"
      << "  --output F                 observables or errors (default\n"
      << "                             observables). errors times decode()\n"
      << "                             returning H columns, scored by O*e;\n"
      << "                             streaming still reads observables\n"
      << "  --source S                 matrices or chunks (default\n"
      << "                             matrices). chunks builds decoders from\n"
      << "                             per-round DEM chunks of the same "
         "model,\n"
      << "                             padded to one detector width per round\n"
      << "  --commit_rounds N          rounds each window commits, and a\n"
      << "                             sliding window's step (default:\n"
      << "                             distance)\n"
      << "  --buffer_rounds N          window buffer rounds: on each side of\n"
      << "                             a parallel or guard window, after a\n"
      << "                             sequential one (default: distance)\n"
      << "  --gap_rounds N             parallel-window rounds between A\n"
      << "                             windows (default: 3 * distance)\n"
      << "  --max_in_flight N          window copies of each layer\n"
      << "                             (default 4; async rows only, and\n"
      << "                             not the sequential sliding-window)\n"
      << "  --predecoder NAME          decoder that runs first on every\n"
      << "                             parallel window, returning the faults\n"
      << "                             it finds (default: none)\n"
      << "  --pattern_param PATH=VALUE any parallel_window parameter, typed\n"
      << "                             by the pattern's schema; a.b names b\n"
      << "                             in section a (repeatable; overrides\n"
      << "                             the layout options and --predecoder)\n"
      << "  --fixed_length             windowed rows: state num_rounds in\n"
      << "                             the model, so every shot has the\n"
      << "                             row's rounds and a window is decoded\n"
      << "                             on its last round (default: shots of\n"
      << "                             any length)\n"
      << "  --param KEY=VALUE          extra param forwarded to all decoders\n"
      << "                             (repeatable; auto-typed)\n"
      << "  --csv                      emit machine-readable CSV rows\n"
      << "  --help                     show this message\n";
}

// ── Argument parsing
// ──────────────────────────────────────────────────────────

std::vector<std::string> split_csv_str(const std::string &text) {
  std::vector<std::string> out;
  std::size_t pos = 0;
  while (pos <= text.size()) {
    const auto comma = text.find(',', pos);
    const auto piece = text.substr(pos, comma - pos);
    if (!piece.empty())
      out.push_back(piece);
    if (comma == std::string::npos)
      break;
    pos = comma + 1;
  }
  return out;
}

std::vector<std::size_t> parse_size_list(const std::string &text) {
  std::vector<std::size_t> out;
  for (const auto &s : split_csv_str(text))
    out.push_back(static_cast<std::size_t>(std::stoull(s)));
  return out;
}

std::vector<double> parse_double_list(const std::string &text) {
  std::vector<double> out;
  for (const auto &s : split_csv_str(text))
    out.push_back(std::stod(s));
  return out;
}

// Parse and validate the execution modes requested for each benchmark point.
std::vector<execution_kind> parse_executions(const std::string &text) {
  std::vector<execution_kind> out;
  for (std::string value : split_csv_str(text)) {
    std::replace(value.begin(), value.end(), '_', '-');
    if (value == "decoder")
      out.push_back(execution_kind::decoder);
    else if (value == "task-graph")
      out.push_back(execution_kind::task_graph);
    else if (value == "task-graph-async")
      out.push_back(execution_kind::task_graph_async);
    else if (value == "parallel-window")
      out.push_back(execution_kind::parallel_window);
    else if (value == "parallel-window-async")
      out.push_back(execution_kind::parallel_window_async);
    else if (value == "sliding-window")
      out.push_back(execution_kind::sliding_window);
    else if (value == "sliding-window-async")
      out.push_back(execution_kind::sliding_window_async);
    else if (value == "guard-window")
      out.push_back(execution_kind::guard_window);
    else if (value == "guard-window-async")
      out.push_back(execution_kind::guard_window_async);
    else
      throw std::invalid_argument(
          "--executions entries must be decoder, task-graph, "
          "task-graph-async, parallel-window, parallel-window-async, "
          "sliding-window, sliding-window-async, guard-window, "
          "guard-window-async");
  }
  return out;
}

bool parse_args(int argc, char **argv, options &opts, int &exit_code) {
  // No value of this CLI starts with "--", so a token that does is the next
  // option rather than this one's value. Catching that here turns
  // "--shots --csv" into an error instead of a std::stoull throw, and stops a
  // misspelled valueless flag from swallowing the option after it.
  auto need_value = [&](int i) -> bool {
    if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0)
      return true;
    std::cerr << "error: " << argv[i]
              << " requires a value (run --help to list the options)\n";
    exit_code = 1;
    return false;
  };

  for (int i = 1; i < argc; ++i) {
    // Accept either spelling of an option name: every flag here is written
    // with underscores, but the binary itself is hyphenated, which makes
    // --pin-instances an easy slip for --pin_instances.
    std::string arg = argv[i];
    if (arg.rfind("--", 0) == 0)
      std::replace(arg.begin() + 2, arg.end(), '-', '_');

    if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      exit_code = 0;
      return false;
    }
    if (arg == "--csv") {
      opts.emit_csv = true;
      continue;
    }
    if (arg == "--pin_instances") {
      opts.auto_pin = true;
      continue;
    }
    if (arg == "--tail_from_schedule") {
      opts.tail_from_schedule = true;
      continue;
    }
    if (arg == "--fixed_length") {
      opts.fixed_length = true;
      continue;
    }
    if (arg == "--dedicate_async_coordinator") {
      opts.dedicate_async_coordinator = true;
      continue;
    }
    if (!need_value(i))
      return false;
    const char *const typed = argv[i];
    const std::string val = argv[++i];

    if (arg == "--decoders")
      opts.decoders = split_csv_str(val);
    else if (arg == "--distance") {
      opts.distances.clear();
      opts.distances.push_back(std::stoull(val));
    } else if (arg == "--distances")
      opts.distances = parse_size_list(val);
    else if (arg == "--rounds")
      opts.rounds_list = parse_size_list(val);
    else if (arg == "--noise") {
      opts.noises.clear();
      opts.noises.push_back(std::stod(val));
    } else if (arg == "--noises")
      opts.noises = parse_double_list(val);
    else if (arg == "--shots")
      opts.shots = std::stoull(val);
    else if (arg == "--warmup")
      opts.warmup = std::stoull(val);
    else if (arg == "--decoder_instances")
      opts.instances_list = parse_size_list(val);
    else if (arg == "--instance_core_base")
      opts.cores.base = std::stoi(val);
    else if (arg == "--instance_core_width")
      opts.cores.width = std::stoull(val);
    else if (arg == "--instance_core_stride")
      opts.cores.stride = std::stoull(val);
    else if (arg == "--block_leaf_size")
      opts.block_leaf_size = std::stoull(val);
    else if (arg == "--round_interval_us")
      opts.round_interval = std::chrono::nanoseconds(
          static_cast<int64_t>(std::llround(std::stod(val) * 1e3)));
    else if (arg == "--mode") {
      opts.run_batch = val == "batch" || val == "both";
      opts.run_stream = val == "stream" || val == "both";
      if (!opts.run_batch && !opts.run_stream) {
        std::cerr << "error: --mode must be batch, stream, or both\n";
        exit_code = 1;
        return false;
      }
    } else if (arg == "--executions") {
      try {
        opts.executions = parse_executions(val);
      } catch (const std::invalid_argument &error) {
        std::cerr << "error: " << error.what() << "\n";
        exit_code = 1;
        return false;
      }
    } else if (arg == "--async_queue_capacity") {
      opts.async_queue_capacity = std::stoull(val);
    } else if (arg == "--async_spin_pause_iters") {
      opts.async_spin_pause_iters = std::stoull(val);
    } else if (arg == "--async_num_workers") {
      opts.async_num_workers = std::stoull(val);
    } else if (arg == "--commit_rounds") {
      opts.commit_rounds = std::stoull(val);
    } else if (arg == "--buffer_rounds") {
      opts.buffer_rounds = std::stoull(val);
    } else if (arg == "--gap_rounds") {
      opts.gap_rounds = std::stoull(val);
    } else if (arg == "--max_in_flight") {
      opts.max_in_flight = std::stoull(val);
    } else if (arg == "--predecoder") {
      opts.predecoder = val;
    } else if (arg == "--output") {
      if (val == "observables") {
        opts.output = cudaq::qec::decode_result_type::observables;
      } else if (val == "errors") {
        opts.output = cudaq::qec::decode_result_type::errors;
      } else {
        std::cerr << "error: --output must be observables or errors\n";
        exit_code = 1;
        return false;
      }
    } else if (arg == "--source") {
      if (val == "matrices") {
        opts.source = cudaq::qec::decoder_model_source::matrices;
      } else if (val == "chunks") {
        opts.source = cudaq::qec::decoder_model_source::dem_chunks;
      } else {
        std::cerr << "error: --source must be matrices or chunks\n";
        exit_code = 1;
        return false;
      }
    } else if (arg == "--param") {
      const auto eq = val.find('=');
      if (eq == std::string::npos) {
        std::cerr << "error: --param requires KEY=VALUE format\n";
        exit_code = 1;
        return false;
      }
      opts.extra_params.push_back({val.substr(0, eq), val.substr(eq + 1)});
    } else if (arg == "--pattern_param") {
      const auto eq = val.find('=');
      if (eq == std::string::npos || eq == 0) {
        std::cerr << "error: --pattern_param requires PATH=VALUE format\n";
        exit_code = 1;
        return false;
      }
      if (!opts.pattern_params.emplace(val.substr(0, eq), val.substr(eq + 1))
               .second) {
        std::cerr << "error: --pattern_param " << val.substr(0, eq)
                  << " is given twice\n";
        exit_code = 1;
        return false;
      }
    } else {
      std::cerr << "error: unknown option " << typed << "\n";
      print_usage(argv[0]);
      exit_code = 1;
      return false;
    }
  } // end - for(i)

  if (opts.decoders.empty())
    opts.decoders.push_back("pymatching");
  if (opts.noises.empty())
    opts.noises.push_back(0.001);

  if (opts.distances.empty()) {
    std::cerr << "error: --distances needs at least one value\n";
    exit_code = 1;
    return false;
  }
  for (auto d : opts.distances) {
    if (d < 3 || d % 2 == 0) {
      std::cerr << "error: all distances must be odd and >= 3\n";
      exit_code = 1;
      return false;
    }
  }
  if (opts.decoders.empty()) {
    std::cerr << "error: --decoders needs at least one name\n";
    exit_code = 1;
    return false;
  }
  if (opts.shots == 0) {
    std::cerr << "error: --shots must be positive\n";
    exit_code = 1;
    return false;
  }
  if (opts.executions.empty()) {
    std::cerr << "error: --executions needs at least one value\n";
    exit_code = 1;
    return false;
  }
  if (opts.output == cudaq::qec::decode_result_type::errors &&
      std::any_of(
          opts.executions.begin(), opts.executions.end(),
          [](execution_kind e) { return e != execution_kind::decoder; })) {
    std::cerr << "error: --output errors applies to --executions decoder "
                 "only; a task-graph node reads observables from its inner "
                 "decoder\n";
    exit_code = 1;
    return false;
  }
  if (opts.source == cudaq::qec::decoder_model_source::dem_chunks &&
      std::any_of(opts.executions.begin(), opts.executions.end(),
                  is_windowed)) {
    std::cerr << "error: --source chunks does not apply to windowed "
                 "executions, which build their windows from their own "
                 "per-round chunks\n";
    exit_code = 1;
    return false;
  }
  if (opts.max_in_flight == 0) {
    std::cerr << "error: --max_in_flight must be positive\n";
    exit_code = 1;
    return false;
  }
  if (opts.instances_list.empty())
    opts.instances_list.push_back(1);
  for (auto n : opts.instances_list) {
    if (n == 0) {
      std::cerr << "error: --decoder_instances values must be positive\n";
      exit_code = 1;
      return false;
    }
  }
  // --pin_instances computes the placement, so a hand-written one alongside it
  // would be silently ignored.
  if (opts.auto_pin &&
      (opts.cores.base >= 0 || opts.cores.width > 1 || opts.cores.stride > 0)) {
    std::cerr << "error: --pin_instances places instances automatically; drop "
                 "it to use --instance_core_base/_width/_stride\n";
    exit_code = 1;
    return false;
  }
  // Width and stride only mean something next to a base; accepting them alone
  // would silently discard the placement the user asked for.
  if (opts.cores.base < 0 && (opts.cores.width > 1 || opts.cores.stride > 0)) {
    std::cerr << "error: --instance_core_width and --instance_core_stride "
                 "need --instance_core_base\n";
    exit_code = 1;
    return false;
  }
  if (opts.dedicate_async_coordinator && !opts.auto_pin &&
      opts.cores.base < 0) {
    std::cerr << "error: --dedicate_async_coordinator requires pinned "
                 "instances\n";
    exit_code = 1;
    return false;
  }
  // Reject an unhonorable pin now: the widest instance count decides how many
  // CPUs the run needs, and finding out mid-sweep would throw away every point
  // measured so far.
  try {
    for (const std::size_t n : opts.instances_list) {
      const auto layout = layout_for(opts, n);
      const auto block = resolve_instance_cpus(
          n - 1, layout, std::thread::hardware_concurrency());
      if (opts.dedicate_async_coordinator && block.count < 2)
        throw std::runtime_error(
            "--dedicate_async_coordinator needs at least two CPUs per "
            "instance");
    }
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << "\n";
    exit_code = 1;
    return false;
  }
  if (opts.noises.empty()) {
    std::cerr << "error: --noises needs at least one value\n";
    exit_code = 1;
    return false;
  }
  for (auto n : opts.noises) {
    if (n <= 0.0 || n >= 1.0) {
      std::cerr << "error: noise values must be in (0, 1)\n";
      exit_code = 1;
      return false;
    }
  }
  return true;
} // end - parse_args()

// ── Circuit / DEM helpers
// ─────────────────────────────────────────────────────

struct benchmark_data {
  stim::Circuit circuit;
  stim::DetectorErrorModel dem;
  // Batch decode() takes detectors by contract, so both views are kept: the
  // folded detectors it decodes, and the raw measurement records the
  // streaming path enqueues for the decoder to fold itself.
  std::vector<std::vector<cudaq::qec::float_t>> soft_syndromes;
  std::vector<std::vector<uint8_t>> hard_syndromes;
  std::vector<std::vector<uint8_t>> hard_measurements;
  std::vector<uint64_t> observable_masks;
  // Detector d XORs measurement records measurement_map[d]; the column count
  // is circuit.count_measurements().
  std::vector<std::vector<std::uint32_t>> measurement_map;
  // Measurements each round contributes, in order. Not uniform: the final
  // data readout measures every data qubit, where a round measures ancillas.
  std::vector<std::size_t> round_widths;
};

// Defined below, beside the other detector-round helpers.
std::vector<int32_t> detector_round_map(const stim::Circuit &circuit);

// Resolve each DETECTOR's `rec[-k]` targets to absolute measurement indices,
// and the OBSERVABLE_INCLUDE records alongside them.
//
// Flattening expands REPEAT blocks, so a running measurement count over the
// flattened operations is enough: a record target's value() is its offset
// back from the count at that point.
struct circuit_records {
  std::vector<std::vector<std::uint32_t>> detector_to_measurements;
  std::vector<std::uint32_t> observable_measurements;
};

circuit_records records_of(const stim::Circuit &circuit) {
  circuit_records out;
  std::uint64_t seen = 0;
  out.detector_to_measurements.reserve(circuit.count_detectors());
  circuit.flattened().for_each_operation(
      [&](const stim::CircuitInstruction &op) {
        if (op.gate_type == stim::GateType::DETECTOR) {
          std::vector<std::uint32_t> rows;
          for (const auto target : op.targets)
            if (target.is_measurement_record_target())
              rows.push_back(static_cast<std::uint32_t>(
                  seen + static_cast<std::int64_t>(target.value())));
          out.detector_to_measurements.push_back(std::move(rows));
        } else if (op.gate_type == stim::GateType::OBSERVABLE_INCLUDE) {
          for (const auto target : op.targets)
            if (target.is_measurement_record_target())
              out.observable_measurements.push_back(static_cast<std::uint32_t>(
                  seen + static_cast<std::int64_t>(target.value())));
        } else {
          seen += op.count_measurement_results();
        }
      });
  return out;
} // end - records_of()

// Measurements per round, read off the measurement records each round's
// detectors touch: a round owns every record above what the rounds before it
// owned. The last entry is the data readout, which is wider than a round.
std::vector<std::size_t>
measurements_per_round(const circuit_records &records,
                       const std::vector<int32_t> &detector_rounds,
                       std::size_t total_measurements) {
  const auto rounds = static_cast<std::size_t>(*std::max_element(
                          detector_rounds.begin(), detector_rounds.end())) +
                      1;
  // Highest measurement record any detector of round r reads.
  std::vector<std::size_t> high(rounds, 0);
  for (std::size_t d = 0; d < detector_rounds.size(); ++d) {
    const auto r = static_cast<std::size_t>(detector_rounds[d]);
    for (const auto rec : records.detector_to_measurements[d])
      high[r] = std::max<std::size_t>(high[r], rec + 1);
  }
  for (std::size_t r = 1; r < rounds; ++r)
    high[r] = std::max(high[r], high[r - 1]);
  // Every remaining record belongs to the final readout.
  high.back() = std::max(high.back(), total_measurements);

  std::vector<std::size_t> widths(rounds, 0);
  std::size_t previous = 0;
  for (std::size_t r = 0; r < rounds; ++r) {
    widths[r] = high[r] - previous;
    previous = high[r];
  }
  return widths;
} // end - measurements_per_round()

// The circuit's detector error model: with @p decompose_errors every error
// mechanism split into graphlike components, as uncorrelated matching needs,
// and without it each mechanism whole, as correlated matching needs.
stim::DetectorErrorModel circuit_dem(const stim::Circuit &circuit,
                                     bool decompose_errors) {
  return stim::ErrorAnalyzer::circuit_to_detector_error_model(
      circuit, decompose_errors, /*fold_loops=*/true,
      /*allow_gauge_detectors=*/false,
      /*approximate_disjoint_errors_threshold=*/0,
      /*ignore_decomposition_failures=*/false,
      /*block_decomposition_from_introducing_remnant_edges=*/false);
}

benchmark_data generate_data(const options &opts, std::size_t distance,
                             std::size_t rounds, double noise) {
  stim::CircuitGenParameters gen(rounds, distance, "rotated_memory_z");
  gen.after_clifford_depolarization = noise;
  gen.after_reset_flip_probability = noise;
  gen.before_measure_flip_probability = noise;
  gen.before_round_data_depolarization = noise;

  benchmark_data data;
  data.circuit = stim::generate_surface_code_circuit(gen).circuit;

  const std::size_t total = opts.warmup + opts.shots;
  std::mt19937_64 rng(0);
  // Sample the measurement record, not detection events: the decoder is
  // handed what the hardware emits and folds it into detectors itself, which
  // is the work the decoding server's decoders do on every arriving round.
  const auto reference =
      stim::TableauSimulator<stim::MAX_BITWORD_WIDTH>::reference_sample_circuit(
          data.circuit);
  const auto measurements =
      stim::sample_batch_measurements<stim::MAX_BITWORD_WIDTH>(
          data.circuit, reference, total, rng, /*transposed=*/false);

  const auto records = records_of(data.circuit);
  data.measurement_map = records.detector_to_measurements;
  data.round_widths = measurements_per_round(
      records, detector_round_map(data.circuit),
      static_cast<std::size_t>(data.circuit.count_measurements()));

  const std::size_t nm =
      static_cast<std::size_t>(data.circuit.count_measurements());
  const std::size_t nd = data.measurement_map.size();
  data.soft_syndromes.resize(total);
  data.hard_syndromes.resize(total);
  data.hard_measurements.resize(total);
  data.observable_masks.assign(total, 0);
  for (std::size_t s = 0; s < total; ++s) {
    data.hard_measurements[s].assign(nm, 0);
    for (std::size_t m = 0; m < nm; ++m)
      if (measurements[m][s])
        data.hard_measurements[s][m] = 1;
    // Fold to detectors for the batch path, the same XOR the streaming
    // decoder performs through D.
    data.soft_syndromes[s].assign(nd, 0.0);
    data.hard_syndromes[s].assign(nd, 0);
    for (std::size_t d = 0; d < nd; ++d) {
      std::uint8_t parity = 0;
      for (const auto rec : data.measurement_map[d])
        parity ^= data.hard_measurements[s][rec];
      data.soft_syndromes[s][d] = parity ? 1.0 : 0.0;
      data.hard_syndromes[s][d] = parity;
    }
    // One logical observable for a memory experiment, read off the same
    // records the circuit's OBSERVABLE_INCLUDE names.
    std::uint8_t parity = 0;
    for (const auto rec : records.observable_measurements)
      parity ^= static_cast<std::uint8_t>(measurements[rec][s]);
    if (parity)
      data.observable_masks[s] ^= uint64_t{1};
  }

  data.dem = circuit_dem(data.circuit, /*decompose_errors=*/true);
  return data;
} // end - generate_data()

struct dem_matrices {
  cudaq::qec::sparse_binary_matrix H;
  cudaqx::tensor<uint8_t> O;
  std::vector<double> priors;
  // Observables each H column flips, as a mask of the first 64. With chunks
  // set, the columns are the chunks', in the order they close to.
  std::vector<uint64_t> column_obs;
  // The same model as per-round chunks, for --source chunks.
  std::optional<cudaq::qec::dem_chunks_spec> chunks;
  // The model as one chunk per measurement round, with its D, for
  // windowed rows.
  std::optional<cudaq::qec::dem_chunks_spec> window_chunks;
};

// Extract H, O, and priors from a DEM without depending on PyMatching
// internals.  Stim's decompose_errors=true splits hyperedges into graphlike
// components separated by ^ (is_separator()) targets; each component becomes
// one column of H with 1 or 2 non-zero rows.  An undecomposed DEM has no
// separators, so each error mechanism is one column, however many detectors
// it fires.
dem_matrices make_matrices(const stim::DetectorErrorModel &dem) {
  struct edge {
    double p = 0.0;
    std::vector<std::size_t> detectors;
    std::vector<std::size_t> observables;
  };

  std::vector<edge> edges;
  const stim::DetectorErrorModel flat = dem.flattened();
  for (const stim::DemInstruction &ins : flat.instructions) {
    if (ins.type != stim::DemInstructionType::DEM_ERROR)
      continue;
    const double p = ins.arg_data[0];
    edge cur;
    cur.p = p;
    for (const stim::DemTarget &t : ins.target_data) {
      if (t.is_separator()) {
        edges.push_back(cur);
        cur = edge{};
        cur.p = p;
      } else if (t.is_relative_detector_id()) {
        cur.detectors.push_back(static_cast<std::size_t>(t.val()));
      } else if (t.is_observable_id()) {
        cur.observables.push_back(static_cast<std::size_t>(t.val()));
      }
    }
    edges.push_back(cur);
  }

  const std::size_t nd = dem.count_detectors();
  const std::size_t no = dem.count_observables();
  const std::size_t ne = edges.size();

  dem_matrices m;
  m.priors.assign(ne, 0.0);
  m.O = cudaqx::tensor<uint8_t>({no, ne});
  m.column_obs.assign(ne, 0);
  std::vector<std::vector<index_type>> H_nested(ne);
  for (std::size_t col = 0; col < ne; ++col) {
    m.priors[col] = edges[col].p;
    for (auto det : edges[col].detectors)
      H_nested[col].push_back(static_cast<index_type>(det));
    for (auto o : edges[col].observables) {
      m.O.at({o, col}) = 1;
      if (o < 64)
        m.column_obs[col] |= uint64_t{1} << o;
    }
  }
  m.H = cudaq::qec::sparse_binary_matrix::from_nested_csc(
      static_cast<index_type>(nd), static_cast<index_type>(ne), H_nested);
  return m;
} // end - make_matrices()

std::vector<int32_t> detector_round_map(const stim::Circuit &circuit) {
  std::set<uint64_t> all;
  for (uint64_t d = 0; d < circuit.count_detectors(); ++d)
    all.insert(d);
  std::vector<int32_t> dr(circuit.count_detectors(), 0);
  for (const auto &e : circuit.get_detector_coordinates(all)) {
    if (!e.second.empty())
      dr[e.first] = static_cast<int32_t>(std::llround(e.second.back()));
  }
  return dr;
}

// Give every detector round the widest round's width, renumbering detector d
// of round r to r * width + d, in every model's matrices, the sampled
// syndromes and @p dr. Chunked models carry one detector width per round, and
// Stim's first and last rounds hold fewer detectors than the bulk; the added
// detectors flip with no fault, so they never fire.
void pad_rounds(const std::vector<dem_matrices *> &models, benchmark_data &data,
                std::vector<int32_t> &dr) {
  if (!std::is_sorted(dr.begin(), dr.end()))
    throw std::runtime_error("--source chunks needs detectors numbered round "
                             "by round");
  const std::size_t num_rounds = static_cast<std::size_t>(dr.back()) + 1;
  std::vector<std::size_t> first(num_rounds, dr.size());
  for (std::size_t det = dr.size(); det-- > 0;)
    first[static_cast<std::size_t>(dr[det])] = det;
  std::size_t width = 0;
  for (std::size_t r = 0; r < num_rounds; ++r)
    width = std::max(width, (r + 1 < num_rounds ? first[r + 1] : dr.size()) -
                                first[r]);
  std::vector<index_type> padded(dr.size());
  for (std::size_t det = 0; det < dr.size(); ++det) {
    const auto r = static_cast<std::size_t>(dr[det]);
    padded[det] = static_cast<index_type>(r * width + det - first[r]);
  }
  const std::size_t nd = num_rounds * width;

  for (auto *m : models) {
    auto columns = m->H.to_nested_csc();
    for (auto &column : columns)
      for (auto &det : column)
        det = padded[det];
    m->H = cudaq::qec::sparse_binary_matrix::from_nested_csc(
        static_cast<index_type>(nd), static_cast<index_type>(columns.size()),
        columns);
  }
  for (std::size_t s = 0; s < data.soft_syndromes.size(); ++s) {
    std::vector<cudaq::qec::float_t> soft(nd, 0.0);
    std::vector<uint8_t> hard(nd, 0);
    for (std::size_t det = 0; det < dr.size(); ++det) {
      soft[padded[det]] = data.soft_syndromes[s][det];
      hard[padded[det]] = data.hard_syndromes[s][det];
    }
    data.soft_syndromes[s] = std::move(soft);
    data.hard_syndromes[s] = std::move(hard);
  }
  // D follows the detectors into their padded positions. A padding detector
  // reads no measurement, so its row stays empty and it never fires.
  std::vector<std::vector<std::uint32_t>> remapped(nd);
  for (std::size_t det = 0; det < dr.size(); ++det)
    remapped[padded[det]] = std::move(data.measurement_map[det]);
  data.measurement_map = std::move(remapped);
  dr.resize(nd);
  for (std::size_t det = 0; det < nd; ++det)
    dr[det] = static_cast<int32_t>(det / width);
} // end - pad_rounds()

// Split the matrices into one DEM chunk per detector round and record them in
// m.chunks. A column belongs to the round of its lowest detector, and must
// reach no further than the next round. The rounds equal to the middle round,
// up to a shift, are the repeating bulk; every round before and after it is a
// phase of its own. Closing the chunks numbers detectors as @p dr does.
void add_chunks(dem_matrices &m, const std::vector<int32_t> &dr) {
  using namespace cudaq::qec;
  struct fault {
    double p = 0.0;
    std::vector<int64_t> rows, next_rows;
    uint64_t obs = 0;
    auto key() const { return std::tie(rows, next_rows, obs); }
  };
  if (!std::is_sorted(dr.begin(), dr.end()))
    throw std::runtime_error("--source chunks needs detectors numbered round "
                             "by round");
  const std::size_t num_rounds = static_cast<std::size_t>(dr.back()) + 1;
  std::vector<int64_t> first(num_rounds + 1, static_cast<int64_t>(dr.size()));
  for (std::size_t det = dr.size(); det-- > 0;)
    first[static_cast<std::size_t>(dr[det])] = static_cast<int64_t>(det);
  const auto width = [&](std::size_t r) {
    return r < num_rounds ? first[r + 1] - first[r] : int64_t{0};
  };

  std::vector<std::vector<fault>> rounds(num_rounds);
  const auto columns = m.H.to_nested_csc();
  for (std::size_t col = 0; col < columns.size(); ++col) {
    if (columns[col].empty())
      throw std::runtime_error("--source chunks needs every column to flip a "
                               "detector");
    std::vector<int64_t> dets(columns[col].begin(), columns[col].end());
    std::sort(dets.begin(), dets.end());
    const auto r = static_cast<std::size_t>(dr[dets.front()]);
    fault f;
    f.p = m.priors[col];
    f.obs = m.column_obs[col];
    for (const int64_t det : dets) {
      const auto at = static_cast<std::size_t>(dr[det]);
      if (at > r + 1)
        throw std::runtime_error("--source chunks needs every column within "
                                 "two consecutive rounds");
      (at == r ? f.rows : f.next_rows).push_back(det - first[at]);
    }
    rounds[r].push_back(std::move(f));
  }
  // Stim's decomposition repeats every two rounds: alternate rounds split a
  // mechanism into columns with the same detectors and observables. Merging
  // them leaves one model per round, up to rounding in the merged rates.
  for (auto &faults : rounds) {
    std::sort(faults.begin(), faults.end(),
              [](const fault &a, const fault &b) { return a.key() < b.key(); });
    std::vector<fault> merged;
    for (auto &f : faults) {
      if (!merged.empty() && merged.back().key() == f.key()) {
        double &p = merged.back().p;
        p = p * (1 - f.p) + f.p * (1 - p);
      } else {
        merged.push_back(std::move(f));
      }
    }
    faults = std::move(merged);
  }

  const auto same = [&](std::size_t a, std::size_t b) {
    if (width(a) != width(b) || width(a + 1) != width(b + 1) ||
        rounds[a].size() != rounds[b].size())
      return false;
    for (std::size_t i = 0; i < rounds[a].size(); ++i) {
      const fault &x = rounds[a][i], &y = rounds[b][i];
      if (x.key() != y.key() || std::abs(x.p - y.p) > 1e-9 * std::max(x.p, y.p))
        return false;
    }
    return true;
  };
  const std::size_t middle = num_rounds / 2;
  std::size_t bulk_first = middle, bulk_last = middle;
  while (bulk_first > 0 && same(bulk_first - 1, middle))
    --bulk_first;
  while (bulk_last + 1 < num_rounds && same(bulk_last + 1, middle))
    ++bulk_last;

  const std::size_t no = m.O.shape()[0];
  const auto chunk_of = [&](std::size_t r) {
    const auto &faults = rounds[r];
    const auto seam_rows = [&](int64_t rows, bool next) {
      std::vector<std::vector<int64_t>> by_row(static_cast<std::size_t>(rows));
      for (std::size_t i = 0; i < faults.size(); ++i)
        for (const int64_t row : next ? faults[i].next_rows : faults[i].rows)
          by_row[static_cast<std::size_t>(row)].push_back(
              static_cast<int64_t>(i));
      std::vector<int64_t> sparse;
      for (const auto &row : by_row) {
        sparse.insert(sparse.end(), row.begin(), row.end());
        sparse.push_back(-1);
      }
      return sparse;
    };
    dem_chunk_spec spec;
    spec.num_faults = faults.size();
    for (const auto &f : faults)
      spec.error_rates.push_back(f.p);
    spec.seam_specs.push_back(
        {seam_name::prev_round, {seam_rows(width(r), false), {}}});
    if (r + 1 < num_rounds)
      spec.seam_specs.push_back(
          {seam_name::next_round, {seam_rows(width(r + 1), true), {}}});
    for (std::size_t o = 0; o < no; ++o) {
      for (std::size_t i = 0; i < faults.size(); ++i)
        if (o < 64 && (faults[i].obs >> o & 1))
          spec.O_sparse.push_back(static_cast<int64_t>(i));
      spec.O_sparse.push_back(-1);
    }
    return spec;
  };

  dem_chunks_spec spec;
  spec.seam = {seam_name::next_round, seam_name::prev_round};
  spec.num_rounds = num_rounds;
  std::vector<phase_id> chain;
  const auto add_phase = [&](const std::string &name, std::size_t r) {
    const phase_id id = phase_id::from_name(name);
    spec.phases.push_back({id, chunk_of(r)});
    chain.push_back(id);
  };
  for (std::size_t r = 0; r < bulk_first; ++r)
    add_phase("before" + std::to_string(r), r);
  add_phase("bulk", middle);
  for (std::size_t r = bulk_last + 1; r < num_rounds; ++r)
    add_phase("after" + std::to_string(r - bulk_last - 1), r);
  for (std::size_t i = 0; i + 1 < chain.size(); ++i)
    spec.connections.push_back({chain[i], chain[i + 1]});
  spec.connections.push_back({chain[bulk_first], chain[bulk_first]});

  m.column_obs.clear();
  for (const auto &faults : rounds)
    for (const auto &f : faults)
      m.column_obs.push_back(f.obs);
  m.chunks = std::move(spec);
} // end - add_chunks()

// O as CSR rows for a graph node: one row per observable, naming the fault
// columns that flip it. Built from column_obs rather than m.O so the columns
// are the ones the decoder was built with, which --source chunks reorders.
std::vector<std::vector<std::uint32_t>>
observable_rows_of(const dem_matrices &m) {
  std::vector<std::vector<std::uint32_t>> rows(m.O.shape()[0]);
  for (std::size_t col = 0; col < m.column_obs.size(); ++col)
    for (std::size_t o = 0; o < rows.size() && o < 64; ++o)
      if (m.column_obs[col] >> o & 1)
        rows[o].push_back(static_cast<std::uint32_t>(col));
  return rows;
}

// Set @p m's window_chunks: the unpadded model as one chunk per measurement
// round, by the realtime app examples' chunker. A rotated_memory_z round
// measures every ancilla, d^2 - 1 of them, and the readout every data qubit;
// round_widths cannot say so, since Stim's first round holds only Z
// detectors and so reads only part of its round. The model keeps its
// num_rounds only with @p fixed_length: without it a windowed graph takes
// shots of any length.
void add_window_chunks(dem_matrices &m, const benchmark_data &data,
                       std::size_t distance, std::size_t rounds,
                       bool fixed_length) {
  const std::size_t num_data = distance * distance;
  const std::size_t per_round = num_data - 1;
  const auto total =
      static_cast<std::size_t>(data.circuit.count_measurements());
  std::vector<std::int64_t> h_sparse, d_sparse;
  if (total != rounds * per_round + num_data)
    throw std::runtime_error("windowed execution expected " +
                             std::to_string(rounds * per_round + num_data) +
                             " measurements, d^2 - 1 per round and d^2 at "
                             "readout, but the circuit has " +
                             std::to_string(total));
  for (const auto &row : m.H.to_nested_csr()) {
    h_sparse.insert(h_sparse.end(), row.begin(), row.end());
    h_sparse.push_back(-1);
  }
  for (const auto &row : data.measurement_map) {
    d_sparse.insert(d_sparse.end(), row.begin(), row.end());
    d_sparse.push_back(-1);
  }
  m.window_chunks =
      dem_chunks_from_rounds(h_sparse, cudaq::qec::pcm_to_sparse_vec(m.O),
                             m.priors, d_sparse, rounds, per_round, num_data);
  if (!fixed_length)
    m.window_chunks->num_rounds.reset();
} // end - add_window_chunks()

// The model's measurement-to-detector map: one row per detector, naming the
// measurement records it XORs. The decoder folds arriving rounds through this
// on the streaming path, which is why the benchmark supplies the real map
// rather than an identity standing in for pre-folded detectors.
cudaq::qec::sparse_binary_matrix
measurement_map_of(const benchmark_data &data) {
  return cudaq::qec::sparse_binary_matrix::from_nested_csr(
      static_cast<std::uint32_t>(data.measurement_map.size()),
      static_cast<std::uint32_t>(data.circuit.count_measurements()),
      data.measurement_map);
}

// ── Parameter helpers
// ─────────────────────────────────────────────────────────

void insert_typed(cudaqx::heterogeneous_map &m, const std::string &key,
                  const std::string &val) {
  if (val == "true") {
    m.insert(key, true);
    return;
  }
  if (val == "false") {
    m.insert(key, false);
    return;
  }
  try {
    std::size_t pos = 0;
    const uint64_t u = std::stoull(val, &pos);
    if (pos == val.size()) {
      m.insert(key, u);
      return;
    }
  } catch (...) {
  }
  try {
    std::size_t pos = 0;
    const double d = std::stod(val, &pos);
    if (pos == val.size()) {
      m.insert(key, d);
      return;
    }
  } catch (...) {
  }
  m.insert(key, val);
}

// Refuse a --pattern_param value: @p path was given @p text where
// @p expected is wanted.
[[noreturn]] void reject_pattern_param(const std::string &path,
                                       const std::string &text,
                                       const std::string &expected) {
  throw std::invalid_argument("--pattern_param " + path + "=" + text +
                              ": expected " + expected);
}

// Insert @p text under @p spec's key in @p params as the kind stores it.
// @p path names the parameter in a message.
// Throws std::invalid_argument for text the kind cannot hold, for a list
// kind, and for a section, which has no value of its own.
void insert_as_kind(cudaqx::heterogeneous_map &params,
                    const cudaq::qec::decoding::config::param_spec &spec,
                    const std::string &path, const std::string &text) {
  namespace cfg = cudaq::qec::decoding::config;
  std::size_t used = 0;
  switch (spec.kind) {
  case cfg::param_kind::boolean:
    if (text != "true" && text != "false")
      reject_pattern_param(path, text, "true or false");
    params.insert(spec.key, text == "true");
    return;
  case cfg::param_kind::string:
    params.insert(spec.key, text);
    return;
  case cfg::param_kind::int32:
  case cfg::param_kind::uint64:
  case cfg::param_kind::f64:
    break;
  case cfg::param_kind::subschema:
  case cfg::param_kind::discriminated:
    reject_pattern_param(
        path, text, "a parameter inside this section, as " + path + ".NAME");
  default:
    reject_pattern_param(path, text,
                         "a single value; list parameters are not supported");
  } // end - switch(kind)
  // std::stoull would read a negative number as a large one.
  if (spec.kind == cfg::param_kind::uint64 && text.starts_with('-'))
    reject_pattern_param(path, text, "an unsigned integer");
  try {
    if (spec.kind == cfg::param_kind::int32)
      params.insert(spec.key, std::stoi(text, &used));
    else if (spec.kind == cfg::param_kind::uint64)
      params.insert(spec.key,
                    static_cast<std::size_t>(std::stoull(text, &used)));
    else
      params.insert(spec.key, std::stod(text, &used));
  } catch (const std::logic_error &) {
    // Not a number, or out of the kind's range.
    used = text.size() + 1;
  }
  if (used != text.size())
    reject_pattern_param(path, text, "a number");
} // end - insert_as_kind()

// Set @p leaves, PATH -> text, in @p params as @p schema types them. A path
// a.b sets b in section a, whose own schema types it: the one its entry
// names or, for a discriminated section, the one registered under the value
// of its discriminator, which is read from @p params and so may be set by
// another leaf or by the caller. A section replaces one already present.
// With no schema, values are auto-typed as --param's are.
// @p prefix is the path of @p params itself, for messages.
// Throws std::invalid_argument for a parameter the schema does not have, a
// section named as a value or a value as a section, and a discriminated
// section whose discriminator is not set.
void set_schema_params(
    cudaqx::heterogeneous_map &params,
    const cudaq::qec::decoding::config::decoder_schema *schema,
    const std::map<std::string, std::string> &leaves,
    const std::string &prefix = {}) {
  namespace cfg = cudaq::qec::decoding::config;
  std::map<std::string, std::map<std::string, std::string>> sections;
  const auto spec_of = [schema, &prefix](const std::string &key) {
    const auto found =
        std::find_if(schema->params.begin(), schema->params.end(),
                     [&key](const cfg::param_spec &s) { return s.key == key; });
    if (found == schema->params.end())
      throw std::invalid_argument("--pattern_param: " + schema->name +
                                  " has no parameter '" + prefix + key + "'");
    return *found;
  };
  // Values first, so a section may precede its discriminator on the command
  // line.
  for (const auto &[path, text] : leaves) {
    const auto dot = path.find('.');
    if (dot != std::string::npos)
      sections[path.substr(0, dot)].emplace(path.substr(dot + 1), text);
    else if (schema)
      insert_as_kind(params, spec_of(path), prefix + path, text);
    else
      insert_typed(params, path, text);
  }
  for (const auto &[key, children] : sections) {
    cudaqx::heterogeneous_map section;
    std::string schema_name;
    if (!schema)
      throw std::invalid_argument("--pattern_param " + prefix + key +
                                  ".*: no schema describes this section");
    const auto spec = spec_of(key);
    if (spec.kind == cfg::param_kind::subschema) {
      schema_name = spec.subschema;
    } else if (spec.kind == cfg::param_kind::discriminated) {
      if (!params.contains(spec.discriminator))
        throw std::invalid_argument("--pattern_param " + prefix + key +
                                    ".* needs " + prefix + spec.discriminator);
      schema_name = spec.discriminator_prefix +
                    params.get<std::string>(spec.discriminator);
    } else {
      throw std::invalid_argument("--pattern_param " + prefix + key +
                                  " is a value, not a section");
    }
    set_schema_params(section, cfg::find_decoder_schema(schema_name), children,
                      prefix + key + ".");
    params.insert(key, section);
  } // end - for(section)
} // end - set_schema_params()

// True for a --param value that means numeric zero, the sentinel decoders use
// for "size this yourself".
bool spells_zero(const std::string &val) {
  return !val.empty() && val.find_first_not_of('0') == std::string::npos;
}

// Whether the user asked a decoder to size its thread pool from the machine.
bool wants_machine_sized_threads(const options &opts) {
  for (const auto &kv : opts.extra_params)
    if (kv.first == "num_threads" && spells_zero(kv.second))
      return true;
  return false;
}

// Thread count to substitute for a num_threads=0 request on a row running
// @p instances instances, or 0 to leave the request untouched.
std::size_t auto_thread_share(const options &opts, std::size_t instances,
                              execution_kind execution) {
  core_layout layout = layout_for(opts, instances);
  if (opts.dedicate_async_coordinator && is_async(execution) &&
      layout.base >= 0 && layout.width > 1)
    --layout.width;

  // A single unpinned instance genuinely does have the machine to itself, so
  // defer to the decoder's own sentinel handling and keep its numbers intact.
  if (instances <= 1 && layout.base < 0)
    return 0;
  // Short of the instance's whole share: the substituted pool has to leave the
  // instance thread a CPU, the way a decoder's own sentinel path does.
  return worker_threads_per_instance(instances, layout,
                                     std::thread::hardware_concurrency());
}

// Build a params map tailored to one decoder, in tiers:
//
//   detector_round -- vector<int32_t> has no corresponding param_kind so it
//                 cannot appear in any schema.  nv-fusion-decoder reads it
//                 directly, while decoders with strict schema validation
//                 reject unknown keys. Passed only to nv-fusion-decoder by
//                 name; add other decoder names here if a future decoder also
//                 needs temporal round information.  Withheld when @p dr is
//                 empty: chunks carry their rounds, and nv-fusion-decoder
//                 prefers the param over them.
//
//   rolling_error_output, rolling_error_margin -- nv-fusion-decoder
//                 construction knobs that the realtime YAML schema leaves
//                 out, since YAML always decodes to observables. Forwarded to
//                 nv-fusion-decoder by name.
//
//   num_threads -- a request of 0 ("size yourself from the machine") is
//                 rewritten to the caller's auto_threads, since a decoder
//                 resolves that sentinel with no idea how many other
//                 instances are running. 0 for auto_threads leaves it alone.
//
//   Schema-gated -- decoder-specific knobs and user --param values are
//                 included only when the decoder's registered schema
//                 explicitly lists them.  This silently skips a knob for every
//                 decoder that does not declare it, without warnings or
//                 validation failures.
//
//   Correlated -- a pymatching-correlated row gets enable_correlations, and
//                 not a merge_strategy typed for the uncorrelated rows:
//                 correlated matching merges independently and refuses any
//                 other strategy.
cudaqx::heterogeneous_map build_decoder_params(
    const decoder_entry &entry, const std::vector<int32_t> &dr,
    std::size_t block_leaf,
    const std::vector<std::pair<std::string, std::string>> &extra,
    std::size_t auto_threads) {
  const std::string &name = entry.plugin;
  const auto *schema = cudaq::qec::decoding::config::find_decoder_schema(name);

  auto in_schema = [&](const std::string &key) -> bool {
    if (!schema)
      return true; // no schema: accept all keys
    for (const auto &ps : schema->params)
      if (ps.key == key)
        return true;
    return false;
  };

  cudaqx::heterogeneous_map p;

  // ── detector_round (name-gated) ────────────────────────────────────────────
  if (name == "nv-fusion-decoder" && !dr.empty())
    p.insert("detector_round", dr);

  // ── Schema-gated ──────────────────────────────────────────────────────────
  // Zero means no leaf height was requested: omit the key entirely so the
  // decoder applies its own automatic schedule.
  if (block_leaf != 0 && in_schema("block_leaf_size"))
    p.insert("block_leaf_size", static_cast<std::size_t>(block_leaf));

  // User --param values: use the schema's param_kind to pick the correct
  // storage type.  This matters because on Linux x86-64 uint64_t
  // (unsigned long long) and std::size_t (unsigned long) are distinct types
  // in std::any, so a uint64 schema key stored as uint64_t would fail the
  // any_cast<std::size_t> inside the decoder and silently fall back to its
  // default value.  Decoders with no schema fall back to insert_typed.
  for (const auto &kv : extra) {
    const std::string &key = kv.first;
    // num_threads=0 asks the decoder to size itself from the machine, which it
    // does without knowing another instance exists: every instance of a row
    // would build a whole-machine pool.  Substituting this row's share keeps
    // the total near one thread per CPU.  Any explicit count is passed through
    // untouched, which is also the way to opt out.
    const std::string val =
        (auto_threads > 0 && key == "num_threads" && spells_zero(kv.second))
            ? std::to_string(auto_threads)
            : kv.second;
    if (name == "nv-fusion-decoder" && key == "rolling_error_output") {
      p.insert(key, val == "true");
      continue;
    }
    if (name == "nv-fusion-decoder" && key == "rolling_error_margin") {
      p.insert(key, static_cast<uint64_t>(std::stoull(val)));
      continue;
    }
    if (!in_schema(key) || (entry.correlated && key == "merge_strategy"))
      continue;

    bool inserted = false;
    if (schema) {
      for (const auto &ps : schema->params) {
        if (ps.key != key)
          continue;
        namespace cfg = cudaq::qec::decoding::config;
        switch (ps.kind) {
        case cfg::param_kind::boolean:
          p.insert(key, val == "true");
          break;
        case cfg::param_kind::int32:
          p.insert(key, static_cast<int>(std::stoi(val)));
          break;
        case cfg::param_kind::uint64:
          p.insert(key, static_cast<std::size_t>(std::stoull(val)));
          break;
        case cfg::param_kind::f64:
          p.insert(key, std::stod(val));
          break;
        case cfg::param_kind::string:
          p.insert(key, val);
          break;
        default:
          insert_typed(p, key, val);
          break;
        }
        inserted = true;
        break;
      }
    }
    if (!inserted)
      insert_typed(p, key, val);
  }

  if (entry.correlated)
    p.insert("enable_correlations", true);
  return p;
} // end - build_decoder_params()

// ── Timing
// ────────────────────────────────────────────────────────────────────

struct latency_stats {
  double p50 = 0.0;
  double p90 = 0.0;
  double p99 = 0.0;
  double mean = 0.0;
  double min = 0.0;
  double max = 0.0;
};

double percentile(const std::vector<double> &sorted, double p) {
  if (sorted.empty())
    return 0.0;
  const double pos = (p / 100.0) * static_cast<double>(sorted.size() - 1);
  const auto lo = static_cast<std::size_t>(pos);
  const auto hi = std::min(lo + 1, sorted.size() - 1);
  return sorted[lo] * (1.0 - (pos - static_cast<double>(lo))) +
         sorted[hi] * (pos - static_cast<double>(lo));
}

latency_stats summarize(std::vector<double> v) {
  latency_stats s;
  if (v.empty())
    return s;
  std::sort(v.begin(), v.end());
  double sum = 0.0;
  for (auto x : v)
    sum += x;
  s.mean = sum / static_cast<double>(v.size());
  s.p50 = percentile(v, 50.0);
  s.p90 = percentile(v, 90.0);
  s.p99 = percentile(v, 99.0);
  s.min = v.front();
  s.max = v.back();
  return s;
}

double elapsed_us(clock_type::time_point a, clock_type::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}

// One point of the sweep: everything that identifies a row of the report.
struct sweep_point {
  int decoder_id = 0;
  // The plugin that decodes the row, and whether it runs correlated matching.
  std::string decoder_name;
  bool correlated = false;
  std::string name;
  execution_kind execution = execution_kind::decoder;
  std::size_t distance = 0;
  std::size_t rounds = 0;
  double noise = 0.0;
  std::size_t instances = 1;
};

// Which decode path a point is measured on.
enum class bench_mode {
  batch,  ///< decode() on a whole syndrome at once
  stream, ///< enqueue_syndrome() round by round
};

struct measurement {
  int decoder_id = 0;
  std::string name;
  execution_kind execution = execution_kind::decoder;
  std::size_t distance = 0;
  std::size_t rounds = 0;
  double noise = 0.0;
  std::size_t instances = 1;
  // Timed shots per instance; total_shots is the sum over instances and is
  // what the logical error rate divides by.
  std::size_t shots = 0;
  std::size_t total_shots = 0;
  // Detector rounds in one shot, which is the number of rounds the streaming
  // path enqueues and the batch path decodes at once.  Stim emits one final
  // round from the data readout, so this is `rounds` + 1 rather than `rounds`.
  std::size_t rounds_per_shot = 0;
  latency_stats latency;
  latency_stats tail;
  latency_stats final_enqueue;
  latency_stats correction_readout;
  // reset_decoder() before each shot, outside the shot's latency.
  latency_stats reset;
  // Detector rounds per second: the rate each instance of the point held over
  // its own timed window, summed.
  double throughput = 0.0;
  std::size_t logical_errors = 0;
  // Rounds an async graph's producer may queue ahead, as the graph sized
  // it; 0 for a row without an async graph.
  std::size_t queue_capacity = 0;
  // Pool threads running an async graph's fires, as the graph sized the
  // pool; 0 for a row without an async graph.
  std::size_t async_workers = 0;
};

uint64_t mask_from_result(const cudaq::qec::decoder_result &r) {
  uint64_t mask = 0;
  for (std::size_t i = 0; i < r.result.size() && i < 64; ++i)
    if (cudaq::qec::convert_soft_to_hard(r.result[i]))
      mask ^= uint64_t{1} << i;
  return mask;
}

// Observables flipped by the H columns an error-output result selects.
uint64_t mask_from_errors(const cudaq::qec::decoder_result &r,
                          const std::vector<uint64_t> &column_obs) {
  uint64_t mask = 0;
  for (std::size_t i = 0; i < r.result.size() && i < column_obs.size(); ++i)
    if (cudaq::qec::convert_soft_to_hard(r.result[i]))
      mask ^= column_obs[i];
  return mask;
}

uint64_t mask_from_corrections(const uint8_t *corr, std::size_t n) {
  uint64_t mask = 0;
  for (std::size_t i = 0; i < n && i < 64; ++i)
    if (corr[i])
      mask ^= uint64_t{1} << i;
  return mask;
}

// Pack a graph's logical outcome into the benchmark's comparison
// representation.
uint64_t mask_from_outcome(const cudaq::qec::logical_outcome &outcome) {
  uint64_t mask = 0;
  for (std::size_t i = 0; i < outcome.bits.size() && i < 64; ++i)
    if (outcome.bits[i])
      mask ^= uint64_t{1} << i;
  return mask;
}

// A benchmark row drives either a decoder directly or the same decoder hosted
// by a one-node task graph. Keeping that distinction behind one facade makes
// the timed loops identical across execution modes.
class benchmark_target {
public:
  // Own a directly driven decoder target.
  explicit benchmark_target(std::unique_ptr<cudaq::qec::decoder> decoder)
      : decoder_(std::move(decoder)) {}
  // Own a task graph target using the same timed facade.
  explicit benchmark_target(
      std::unique_ptr<cudaq::qec::decoding_task_graph> graph)
      : graph_(std::move(graph)) {}

  // Execute one complete shot and normalize its observable result. A direct
  // decoder takes the folded detectors; a graph takes the raw measurement
  // record and folds it through its own D. @p error_column_obs is set when the
  // decoder was built for error output, and maps its H columns to observables.
  uint64_t decode(const std::vector<cudaq::qec::float_t> &soft,
                  const std::vector<uint8_t> &hard_measurements,
                  const std::vector<uint64_t> *error_column_obs) {
    if (decoder_) {
      auto decoded = decoder_->decode(soft);
      return error_column_obs ? mask_from_errors(decoded, *error_column_obs)
                              : mask_from_result(decoded);
    }
    cudaq::qec::measurement_results measurements;
    measurements.bits = hard_measurements;
    return mask_from_outcome(graph_->run(measurements));
  }

  // Start a clean shot on either target representation.
  void reset() {
    if (decoder_)
      decoder_->reset_decoder();
    else
      graph_->reset_decoder();
  }

  // Forward one streaming round, preserving FINAL only for graph execution.
  void enqueue(const uint8_t *syndrome, std::size_t size, bool final) {
    if (decoder_) {
      decoder_->enqueue_syndrome(syndrome, size);
      return;
    }
    graph_->enqueue_syndrome(syndrome, size,
                             final ? cudaq::qec::round_type::FINAL
                                   : cudaq::qec::round_type::BULK);
  }

  // The async queue's capacity as the graph sized it; 0 without one.
  std::size_t queue_capacity() const {
    return graph_ ? graph_->async_queue_capacity() : 0;
  }

  // The async pool's workers as the graph sized it, without the
  // coordinator; 0 without one.
  std::size_t async_workers() const {
    const std::size_t threads = graph_ ? graph_->async_thread_count() : 0;
    return threads == 0 ? 0 : threads - 1;
  }

  // Pack the target's current observable corrections for comparison.
  uint64_t corrections() const {
    if (decoder_)
      return mask_from_corrections(decoder_->get_obs_corrections(),
                                   decoder_->get_num_observables());
    return mask_from_corrections(graph_->get_obs_corrections(),
                                 graph_->get_num_observables());
  }

private:
  std::unique_ptr<cudaq::qec::decoder> decoder_;
  std::unique_ptr<cudaq::qec::decoding_task_graph> graph_;
};

// Shot an instance decodes on its i-th timed iteration.  Instances enter the
// shared pool at different points and wrap, so concurrent instances are never
// decoding the same syndrome in lockstep while still covering the same shots.
std::size_t timed_shot(const options &opts, std::size_t offset, std::size_t i) {
  return opts.warmup + (offset + i) % opts.shots;
}

// Observable map for scoring batch results, or null when the decoder already
// returns observables.
const std::vector<uint64_t> *error_scoring(const options &opts,
                                           const dem_matrices &matrices) {
  return opts.output == cudaq::qec::decode_result_type::errors
             ? &matrices.column_obs
             : nullptr;
}

void warmup_batch(benchmark_target &target, const benchmark_data &data,
                  const dem_matrices &matrices, const options &opts) {
  const auto *column_obs = error_scoring(opts, matrices);
  for (std::size_t s = 0; s < opts.warmup; ++s)
    (void)target.decode(data.soft_syndromes[s], data.hard_measurements[s],
                        column_obs);
}

// Timed batch loop for one instance.  Only the decode() call is inside the
// stopwatch; the observable comparison that follows is bookkeeping.
void run_batch_instance(benchmark_target &target, const benchmark_data &data,
                        const dem_matrices &matrices, const options &opts,
                        std::size_t offset, instance_result &out) {
  const auto *column_obs = error_scoring(opts, matrices);
  out.shots = opts.shots;
  out.shot_us.reserve(opts.shots);
  for (std::size_t i = 0; i < opts.shots; ++i) {
    const std::size_t shot = timed_shot(opts, offset, i);
    const auto t0 = clock_type::now();
    const uint64_t decoded = target.decode(
        data.soft_syndromes[shot], data.hard_measurements[shot], column_obs);
    out.shot_us.push_back(elapsed_us(t0, clock_type::now()));
    if (decoded != data.observable_masks[shot])
      ++out.logical_errors;
  }
} // end - run_batch_instance()

void spin_until(clock_type::time_point t) {
  while (clock_type::now() < t) {
  }
}

// One streaming shot: enqueue every round, then read the corrections out.
// Reports in-decoder work (sum of the enqueue calls, excluding any pacing
// spin) and the tail (final round plus corrections readout) separately, and
// returns the predicted observable mask.
uint64_t stream_shot(benchmark_target &target, const benchmark_data &data,
                     const options &opts,
                     const std::vector<std::size_t> &round_widths,
                     std::size_t shot, double *shot_us, double *tail_us,
                     double *final_enqueue_us = nullptr,
                     double *correction_readout_us = nullptr,
                     double *reset_us = nullptr) {
  const std::vector<uint8_t> &syn = data.hard_measurements[shot];
  const bool scheduled_tail =
      opts.tail_from_schedule && opts.round_interval.count() > 0;
  double work = 0.0;
  std::size_t offset = 0;

  // The reset stays outside the shot's latency, and is reported on its own:
  // an asynchronous graph waits here for the last shot's session to end.
  const auto reset_start = clock_type::now();
  target.reset();
  const auto shot_start = clock_type::now();
  if (reset_us)
    *reset_us = elapsed_us(reset_start, shot_start);
  const auto final_due =
      shot_start +
      static_cast<int64_t>(round_widths.size() - 1) * opts.round_interval;
  // A scheduled tail starts when FINAL was due, so BULK work after then
  // counts in the tail only, not twice.
  const auto work_end =
      scheduled_tail ? final_due : clock_type::time_point::max();
  for (std::size_t r = 0; r + 1 < round_widths.size(); ++r) {
    if (opts.round_interval.count() > 0)
      spin_until(shot_start + static_cast<int64_t>(r) * opts.round_interval);
    const auto rs = clock_type::now();
    target.enqueue(syn.data() + offset, round_widths[r], /*final=*/false);
    work += elapsed_us(std::min(rs, work_end),
                       std::min(clock_type::now(), work_end));
    offset += round_widths[r];
  }
  if (opts.round_interval.count() > 0)
    spin_until(final_due);
  // From when FINAL was due, a producer that fell behind its pacing (a
  // synchronous graph decoding inline) is charged for its lateness.
  const auto tail_start = scheduled_tail
                              ? std::min(final_due, clock_type::now())
                              : clock_type::now();
  target.enqueue(syn.data() + offset, round_widths.back(), /*final=*/true);
  const auto enqueue_done = clock_type::now();
  const uint64_t corrections = target.corrections();
  const auto readout_done = clock_type::now();
  const double tail = elapsed_us(tail_start, readout_done);

  if (shot_us)
    *shot_us = work + tail;
  if (tail_us)
    *tail_us = tail;
  if (final_enqueue_us)
    *final_enqueue_us = elapsed_us(tail_start, enqueue_done);
  if (correction_readout_us)
    *correction_readout_us = elapsed_us(enqueue_done, readout_done);
  return corrections;
} // end - stream_shot()

void warmup_stream(benchmark_target &target, const benchmark_data &data,
                   const options &opts,
                   const std::vector<std::size_t> &round_widths) {
  for (std::size_t s = 0; s < opts.warmup; ++s)
    (void)stream_shot(target, data, opts, round_widths, s, nullptr, nullptr);
}

// Timed streaming loop for one instance.
void run_stream_instance(benchmark_target &target, const benchmark_data &data,
                         const options &opts,
                         const std::vector<std::size_t> &round_widths,
                         std::size_t offset, instance_result &out) {
  double shot_us = 0.0;
  double tail_us = 0.0;
  double final_enqueue_us = 0.0;
  double correction_readout_us = 0.0;
  double reset_us = 0.0;

  out.shots = opts.shots;
  out.shot_us.reserve(opts.shots);
  out.tail_us.reserve(opts.shots);
  out.final_enqueue_us.reserve(opts.shots);
  out.correction_readout_us.reserve(opts.shots);
  out.reset_us.reserve(opts.shots);
  for (std::size_t i = 0; i < opts.shots; ++i) {
    const std::size_t shot = timed_shot(opts, offset, i);
    const uint64_t predicted =
        stream_shot(target, data, opts, round_widths, shot, &shot_us, &tail_us,
                    &final_enqueue_us, &correction_readout_us, &reset_us);
    out.shot_us.push_back(shot_us);
    out.tail_us.push_back(tail_us);
    out.final_enqueue_us.push_back(final_enqueue_us);
    out.correction_readout_us.push_back(correction_readout_us);
    out.reset_us.push_back(reset_us);
    if (predicted != data.observable_masks[shot])
      ++out.logical_errors;
  }
} // end - run_stream_instance()

// Fold every instance of a point into the single row the report prints.  The
// percentiles come from the pooled samples on purpose: a percentile taken from
// one instance says nothing about the instances contending with it.
measurement pool_measurement(const instance_pool_result &pool,
                             const options &opts, const sweep_point &point,
                             std::size_t rounds_per_shot) {
  measurement result;
  const auto totals = sum_instance_results(pool.instances);
  auto shot_us =
      concat_instance_samples(pool.instances, instance_sample_kind::shot);
  auto tail_us =
      concat_instance_samples(pool.instances, instance_sample_kind::tail);
  auto final_enqueue_us = concat_instance_samples(
      pool.instances, instance_sample_kind::final_enqueue);
  auto correction_readout_us = concat_instance_samples(
      pool.instances, instance_sample_kind::correction_readout);
  auto reset_us =
      concat_instance_samples(pool.instances, instance_sample_kind::reset);

  result.decoder_id = point.decoder_id;
  result.name = point.name;
  result.execution = point.execution;
  result.distance = point.distance;
  result.rounds = point.rounds;
  result.noise = point.noise;
  result.instances = point.instances;
  result.shots = opts.shots;
  result.total_shots = totals.shots;
  result.rounds_per_shot = rounds_per_shot;
  result.logical_errors = totals.logical_errors;
  result.latency = summarize(std::move(shot_us));
  // Batch mode records no tail samples; mirror the decode latency so a row
  // can be printed against either column.
  result.tail =
      tail_us.empty() ? result.latency : summarize(std::move(tail_us));
  result.final_enqueue = final_enqueue_us.empty()
                             ? latency_stats{}
                             : summarize(std::move(final_enqueue_us));
  result.correction_readout = correction_readout_us.empty()
                                  ? latency_stats{}
                                  : summarize(std::move(correction_readout_us));
  result.reset =
      reset_us.empty() ? latency_stats{} : summarize(std::move(reset_us));
  // Rounds retired per second, each instance rated over its own timed window
  // and the rates then summed.  Rating them separately is what keeps an
  // instance that finishes early from being charged for the time it spent
  // waiting on the slowest one, which a single shared window would fold into
  // the denominator of every instance.  A window holds everything the shot
  // loop does, pacing spins included, so under --round_interval_us this
  // reports the paced round rate the decoders sustained rather than the rate
  // they are capable of.
  result.throughput = 0.0;
  for (const auto &instance : pool.instances) {
    if (instance.wall_us <= 0.0)
      continue;
    result.throughput += static_cast<double>(instance.shots * rounds_per_shot) *
                         1e6 / instance.wall_us;
  }
  return result;
} // end - pool_measurement()

// The executor options of a graph row: async rows queue @p round_widths'
// rounds when the capacity is 0, and may pin the coordinator.
cudaq::qec::task_graph_options
graph_options_for(const options &opts, const sweep_point &point,
                  const std::vector<std::size_t> &round_widths,
                  int coordinator_cpu) {
  cudaq::qec::task_graph_options graph_options;
  graph_options.async_streaming = is_async(point.execution);
  if (opts.async_queue_capacity)
    graph_options.async_queue_capacity = *opts.async_queue_capacity == 0
                                             ? round_widths.size()
                                             : *opts.async_queue_capacity;
  graph_options.async_coordinator_cpu = coordinator_cpu;
  graph_options.async_spin_pause_iters = opts.async_spin_pause_iters;
  if (opts.async_num_workers != 0)
    graph_options.async_num_workers = opts.async_num_workers;
  return graph_options;
}

// A sequential sliding window over the per-round chunks, written out: ingest
// cuts windows that commit c rounds and buffer b after them, one every c
// rounds, and window k receives window k - 1's committed flips on its
// first rounds, so the windows decode one after another. One copy of the
// decoder serves them; more would sit unused and slow the graph.
std::unique_ptr<cudaq::qec::decoding_task_graph> make_sliding_graph(
    const dem_matrices &matrices, const std::string &decoder_type,
    const cudaqx::heterogeneous_map &params, std::size_t c, std::size_t b,
    const cudaq::qec::task_graph_options &graph_options) {
  namespace exp = cudaq::qec::experimental;
  const auto rounds = [](std::size_t n) { return static_cast<int64_t>(n); };
  std::vector<cudaq::qec::task_graph_node_config> nodes(2);
  exp::window_request request;
  request.period = rounds(c);
  request.commit = exp::round_range{0, rounds(c)};
  request.buffers = {{rounds(c), rounds(c + b)}};
  request.input = {exp::port_disposition::closed, std::nullopt};
  request.output = {exp::port_disposition::open, std::nullopt};
  request.sends = {{"forward", std::nullopt, {}}};
  nodes[0].id = "ingest";
  nodes[0].kind = "ingest";
  nodes[0].dem = *matrices.window_chunks;
  nodes[0].windows = {{"W", request, ""}};
  nodes[1].id = "W";
  nodes[1].kind = "decode_window";
  nodes[1].decoder_type = decoder_type;
  nodes[1].params = params;
  nodes[1].node_params.insert("num_receives", std::size_t{1});
  nodes[1].max_in_flight = 1;
  return cudaq::qec::decoding_task_graph::from_topology(
      std::move(nodes),
      {{"measurements", "output", "ingest", "input"},
       {"ingest", "W", "W", "input"},
       {"W", "forward", "W", "receive_0", -1},
       {"W", "output", "output", "input"}},
      graph_options);
} // end - make_sliding_graph()

// The parallel_window node's parameters at distance @p d: the layout
// options, where an unset one takes the app examples' d committed rounds,
// d buffer rounds or gaps of 3d, then --predecoder, then --pattern_param,
// which overrides both. The graph and the run summary both read them here.
// Throws std::invalid_argument for a --pattern_param the schema refuses.
cudaqx::heterogeneous_map parallel_window_params(const options &opts,
                                                 std::size_t d) {
  const auto or_default = [](std::size_t value, std::size_t fallback) {
    return value != 0 ? value : fallback;
  };
  cudaqx::heterogeneous_map params{
      {"commit_rounds", or_default(opts.commit_rounds, d)},
      {"buffer_rounds", or_default(opts.buffer_rounds, d)},
      {"gap_rounds", or_default(opts.gap_rounds, 3 * d)},
      {"output", std::string("corrections")}};
  if (!opts.predecoder.empty()) {
    params.insert("predecoder", opts.predecoder);
    params.insert("residual_from", std::string("parity_check"));
  }
  // Last, so that they override the layout options and --predecoder.
  set_schema_params(
      params, cudaq::qec::task_graph_node_params_schema("parallel_window"),
      opts.pattern_params);
  return params;
} // end - parallel_window_params()

// @p params as KEY=VALUE pairs sorted by key, a section as KEY={...}, for
// the run summary. A value of a type no parameter here takes prints as ?.
std::string describe_params(const cudaqx::heterogeneous_map &params) {
  std::vector<std::pair<std::string, const std::any *>> entries;
  std::string out;
  for (const auto &[key, value] : params)
    entries.emplace_back(key, &value);
  std::sort(entries.begin(), entries.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });
  for (const auto &[key, value] : entries) {
    std::string text = "?";
    if (const auto *s = std::any_cast<std::string>(value)) {
      text = *s;
    } else if (const auto *b = std::any_cast<bool>(value)) {
      text = *b ? "true" : "false";
    } else if (const auto *u = std::any_cast<std::size_t>(value)) {
      text = std::to_string(*u);
    } else if (const auto *i = std::any_cast<int>(value)) {
      text = std::to_string(*i);
    } else if (const auto *f = std::any_cast<double>(value)) {
      std::ostringstream os;
      os << *f;
      text = os.str();
    } else if (const auto *m =
                   std::any_cast<cudaqx::heterogeneous_map>(value)) {
      text = "{" + describe_params(*m) + "}";
    }
    out += (out.empty() ? "" : " ") + key + "=" + text;
  } // end - for(entry)
  return out;
} // end - describe_params()

// A guard sliding window over the per-round chunks, written out: windows
// commit c rounds between b buffer rounds on each side, one every c rounds,
// with an open input at @p prior and no sends, so they decode independently;
// the first round of each commit zone has no finalizer, so the layer declares
// unchecked seams.
std::unique_ptr<cudaq::qec::decoding_task_graph>
make_guard_graph(const dem_matrices &matrices, const std::string &decoder_type,
                 const cudaqx::heterogeneous_map &params, std::size_t c,
                 std::size_t b, double prior, std::size_t max_in_flight,
                 const cudaq::qec::task_graph_options &graph_options) {
  namespace exp = cudaq::qec::experimental;
  const auto rounds = [](std::size_t n) { return static_cast<int64_t>(n); };
  std::vector<cudaq::qec::task_graph_node_config> nodes(2);
  exp::window_request request;
  request.period = rounds(c);
  request.commit = exp::round_range{0, rounds(c)};
  request.buffers = {{-rounds(b), 0}, {rounds(c), rounds(c + b)}};
  request.input = {exp::port_disposition::open, prior};
  request.output = {exp::port_disposition::open, std::nullopt};
  request.soundness = exp::soundness_class::unchecked_seams;
  nodes[0].id = "ingest";
  nodes[0].kind = "ingest";
  nodes[0].dem = *matrices.window_chunks;
  nodes[0].windows = {{"W", request, ""}};
  nodes[1].id = "W";
  nodes[1].kind = "decode_window";
  nodes[1].decoder_type = decoder_type;
  nodes[1].params = params;
  nodes[1].max_in_flight = max_in_flight;
  return cudaq::qec::decoding_task_graph::from_topology(
      std::move(nodes),
      {{"measurements", "output", "ingest", "input"},
       {"ingest", "W", "W", "input"},
       {"W", "output", "output", "input"}},
      graph_options);
} // end - make_guard_graph()

// One parallel_window node over the per-round chunks, or the sliding window
// a sliding-window or guard-window row names, decoding each window with the
// point's decoder and reporting observable corrections. An unset layout
// takes the app examples' d committed rounds, d buffer rounds, and gaps of
// 3d; --pattern_param applies to the parallel_window node only.
std::unique_ptr<cudaq::qec::decoding_task_graph>
make_window_graph(const options &opts, const dem_matrices &matrices,
                  const cudaqx::heterogeneous_map &dec_params,
                  const sweep_point &point,
                  const cudaq::qec::task_graph_options &graph_options) {
  const std::size_t d = point.distance;
  const auto or_default = [](std::size_t value, std::size_t fallback) {
    return value != 0 ? value : fallback;
  };
  std::vector<cudaq::qec::task_graph_node_config> nodes(1);
  auto &node = nodes.front();
  node.id = "pw";
  node.kind = "parallel_window";
  node.dem = *matrices.window_chunks;
  node.decoder_type = point.decoder_name;
  node.params = dec_params;
  // A window decodes to errors, whose columns pymatching's default
  // `disallow` strategy rejects when two share a detector pair. Merge them
  // as `independent`, the monolithic row's default for observable output,
  // so the rows' logical error rates compare like for like. It is also the
  // only strategy correlated matching takes.
  if (point.decoder_name == "pymatching" &&
      !node.params.contains("merge_strategy"))
    node.params.insert("merge_strategy", std::string("independent"));
  // A synchronous graph builds one copy of each layer whatever it is asked.
  node.max_in_flight = is_async(point.execution) ? opts.max_in_flight : 1;
  if (is_sliding(point.execution))
    return make_sliding_graph(matrices, node.decoder_type, node.params,
                              or_default(opts.commit_rounds, d),
                              or_default(opts.buffer_rounds, d), graph_options);
  // The open input's prior: the model's largest, as the pattern's default
  // takes the largest among the faults crossing a seam.
  if (is_guard(point.execution)) {
    if (matrices.priors.empty())
      throw std::runtime_error(
          "guard-window execution needs a model with at least one fault");
    return make_guard_graph(
        matrices, node.decoder_type, node.params,
        or_default(opts.commit_rounds, d), or_default(opts.buffer_rounds, d),
        *std::max_element(matrices.priors.begin(), matrices.priors.end()),
        node.max_in_flight, graph_options);
  }
  node.node_params = parallel_window_params(opts, d);
  return cudaq::qec::decoding_task_graph::from_topology(
      std::move(nodes),
      {{"measurements", "output", "pw", "input"},
       {"pw", "output", "output", "input"}},
      graph_options);
} // end - make_window_graph()

// Run one sweep point across its decoder instances and return the pooled row.
//
// Every instance builds its own decoder inside its own thread rather than
// being handed one: decoder construction persistently pins the constructing
// thread to the decoder's CUDA device, and the library's rule is that the
// thread that builds a decoder is the thread that drives it.
measurement run_point(const options &opts, const benchmark_data &data,
                      const dem_matrices &matrices,
                      const cudaqx::heterogeneous_map &dec_params,
                      const std::vector<std::size_t> &round_widths,
                      bench_mode mode, const sweep_point &point) {
  std::vector<std::unique_ptr<benchmark_target>> targets(point.instances);
  instance_work work;
  const auto warm = [&](benchmark_target &target) {
    if (mode == bench_mode::stream)
      warmup_stream(target, data, opts, round_widths);
    else
      warmup_batch(target, data, matrices, opts);
  };

  work.setup = [&](std::size_t instance) {
    int coordinator_cpu = -1;
    if (is_async(point.execution) && opts.dedicate_async_coordinator) {
      const auto block =
          resolve_instance_cpus(instance, layout_for(opts, point.instances),
                                std::thread::hardware_concurrency());
      coordinator_cpu = block.first + static_cast<int>(block.count) - 1;
      const std::string pin_error =
          pin_current_thread({block.first, block.count - 1});
      if (!pin_error.empty())
        throw std::runtime_error(
            "failed to reserve the async coordinator CPU: " + pin_error);
    }
    if (is_windowed(point.execution)) {
      targets[instance] = std::make_unique<benchmark_target>(make_window_graph(
          opts, matrices, dec_params, point,
          graph_options_for(opts, point, round_widths, coordinator_cpu)));
      warm(*targets[instance]);
      return;
    }
    std::optional<cudaq::qec::sparse_binary_matrix> D;
    // A graph node folds the measurement record through its own D before
    // calling decode(), so the inner decoder does not use D for that
    // operation. It still receives reset_decoder(), however, and
    // streaming-capable decoders such as NV-Fusion initialize their realtime
    // state there and require a valid measurement map.
    if (mode == bench_mode::stream ||
        point.execution != execution_kind::decoder)
      D = measurement_map_of(data);
    auto inputs = [&] {
      if (!matrices.chunks)
        return cudaq::qec::decoder_init(
            matrices.H, cudaq::qec::sparse_binary_matrix(matrices.O),
            matrices.priors, std::move(D));
      return cudaq::qec::decoder_needs_model_matrices(point.decoder_name,
                                                      opts.source)
                 ? cudaq::qec::decoder_init::from_dem_chunks_closed(
                       *matrices.chunks, std::move(D))
                 : cudaq::qec::decoder_init::from_dem_chunks(*matrices.chunks,
                                                             std::move(D));
    }();
    // parse_args has already rejected --output errors for a graph row, whose
    // streaming node reads observables from its inner decoder.
    auto dec = cudaq::qec::decoder::get(point.decoder_name, std::move(inputs),
                                        opts.output, dec_params);
    // Stamp the sweep's id on the decoder so any [DecoderStats] line it logs
    // carries the same ID the table rows report.  Every instance of a point
    // shares that id, matching the one pooled row the point produces.
    dec->set_decoder_id(static_cast<uint32_t>(point.decoder_id));
    if (point.execution == execution_kind::decoder) {
      targets[instance] = std::make_unique<benchmark_target>(std::move(dec));
    } else {
      cudaq::qec::task_graph_node_config node;
      node.id = "streaming";
      node.kind = "streaming";
      // The graph infers D's width from the highest measurement any row
      // names, while the inner decoder was sized to the whole record. The
      // streaming node rejects a mismatch, so say why before it does.
      const std::size_t num_measurements =
          static_cast<std::size_t>(data.circuit.count_measurements());
      std::size_t referenced = 0;
      for (const auto &row : data.measurement_map)
        for (const auto rec : row)
          referenced = std::max<std::size_t>(referenced, rec + 1);
      if (referenced != num_measurements)
        throw std::runtime_error(
            "task-graph execution needs every measurement read by a detector: "
            "the circuit has " +
            std::to_string(num_measurements) + " but detectors reach " +
            std::to_string(referenced));
      node.d_sparse = data.measurement_map;
      node.o_sparse = observable_rows_of(matrices);
      // Flat D does not encode round boundaries. Use the largest observed
      // round width when it tiles the measurement record; otherwise use their
      // GCD as the graph's common round unit. Async queue records still
      // preserve the benchmark caller's complete per-round enqueue boundaries.
      const std::size_t max_round =
          *std::max_element(round_widths.begin(), round_widths.end());
      std::size_t native_chunk = max_round;
      if (num_measurements % native_chunk != 0) {
        native_chunk = 0;
        for (const auto width : round_widths)
          native_chunk = std::gcd(native_chunk, width);
      }
      node.node_params.insert("num_syndromes_per_round", native_chunk);
      node.decoder_instance = std::move(dec);
      std::vector<cudaq::qec::task_graph_node_config> nodes;
      nodes.push_back(std::move(node));
      targets[instance] = std::make_unique<benchmark_target>(
          cudaq::qec::decoding_task_graph::from_topology(
              std::move(nodes), {},
              graph_options_for(opts, point, round_widths, coordinator_cpu)));
    }

    warm(*targets[instance]);
  }; // end - work.setup

  work.run = [&](std::size_t instance, instance_result &out) {
    const std::size_t offset =
        instance_shot_offset(instance, point.instances, opts.shots);
    if (mode == bench_mode::stream)
      run_stream_instance(*targets[instance], data, opts, round_widths, offset,
                          out);
    else
      run_batch_instance(*targets[instance], data, matrices, opts, offset, out);
  };

  const instance_pool_result pool =
      run_instances(point.instances, layout_for(opts, point.instances), work);
  const std::string failure = first_instance_error(pool.instances);
  if (!failure.empty())
    throw std::runtime_error(failure);
  measurement row = pool_measurement(pool, opts, point, round_widths.size());
  // Every instance's graph is built alike, so the first one's queue and
  // pool are theirs.
  const bool built = !targets.empty() && targets[0];
  row.queue_capacity = built ? targets[0]->queue_capacity() : 0;
  row.async_workers = built ? targets[0]->async_workers() : 0;
  return row;
} // end - run_point()

// ── Output
// ────────────────────────────────────────────────────────────────────

// Column widths for the flat results table.
constexpr int col_w_id = 4;
constexpr int col_w_decoder_min = 30;
constexpr int col_w_d = 4;
constexpr int col_w_rounds = 8;
constexpr int col_w_instances = 11;
constexpr int col_w_shots = 11; // timed shots per instance
constexpr int col_w_noise = 11;
// 11 so the widest latency heading ("decode p50", 10 characters) still leaves
// a separating space; anything narrower runs it into the noise column.
constexpr int col_w_lat = 11;
// 13 because a round rate is the shot rate times the rounds in a shot, so the
// integer here runs several digits longer than a shots/s figure would.
constexpr int col_w_tput = 13; // rounds/s summed over instances
constexpr int col_w_ler = 12;
// Divider width. The decoder name is printed with a two-space gutter, hence
// the + 2; deriving the total keeps it correct as columns come and go.
int table_width(int decoder_width) {
  return col_w_id + decoder_width + 2 + col_w_d + col_w_rounds +
         col_w_instances + col_w_shots + col_w_noise + 5 * col_w_lat +
         col_w_tput + col_w_ler;
}

int decoder_column_width(const std::vector<measurement> &rows) {
  std::size_t width = col_w_decoder_min;
  for (const auto &row : rows)
    width = std::max(width, row.name.size());
  return static_cast<int>(width);
}

// The logical error rate divides by the shots of every instance, so a row must
// carry the total alongside the per-instance count.
double logical_error_rate(const measurement &row) {
  if (row.total_shots == 0)
    return 0.0;
  return static_cast<double>(row.logical_errors) /
         static_cast<double>(row.total_shots);
}

// CPU placement in one phrase, for the configuration header.
std::string describe_pinning(const core_layout &cores) {
  const std::size_t width = cores.width > 0 ? cores.width : 1;
  const std::size_t stride = effective_stride(cores);
  std::string text;

  if (cores.base < 0)
    return "none";
  text = "CPU " + std::to_string(cores.base) + "+";
  if (stride != 1)
    text += std::to_string(stride) + "*";
  text += "instance";
  if (width > 1)
    text += ", " + std::to_string(width) + " CPUs each";
  return text;
}

// Automatic placement differs per row, so report each instance count's blocks
// rather than a single layout the run never actually uses.
std::string describe_auto_pinning(const options &opts) {
  const auto cpus = allowed_cpus();
  std::string text = "auto over ";

  if (cpus.empty())
    return "auto (no CPU list available)";
  text += std::to_string(cpus.size()) + " CPUs (" +
          std::to_string(cpus.front()) + "-" + std::to_string(cpus.back()) +
          "):";
  for (const std::size_t n : opts.instances_list) {
    const core_layout layout = layout_for(opts, n);
    text += "  " + std::to_string(n) + " inst: ";
    text += layout.base < 0 ? std::string("unpinned")
                            : std::to_string(layout.width) + " CPUs each";
  }
  return text;
}

void print_table_header(const std::string &title, const std::string &lat_col,
                        int decoder_width) {
  std::cout << "\n" << title << "\n";
  // The round rate divides by a count no column carries, and one no reader
  // would guess from the rounds column, so spell the convention out.
  std::cout << "rounds/s: detector rounds retired per second, summed over "
               "instances; a shot carries rounds+1 of them\n";
  std::cout << std::right << std::setw(col_w_id) << "id" << std::left
            << std::setw(decoder_width + 2) << "  decoder" << std::right
            << std::setw(col_w_d) << "d" << std::setw(col_w_rounds) << "rounds"
            << std::setw(col_w_instances) << "instances"
            << std::setw(col_w_shots) << "shots/inst" << std::setw(col_w_noise)
            << "noise" << std::setw(col_w_lat) << (lat_col + " min")
            << std::setw(col_w_lat) << "p50" << std::setw(col_w_lat) << "p90"
            << std::setw(col_w_lat) << "p99" << std::setw(col_w_lat) << "max"
            << std::setw(col_w_tput) << "rounds/s" << std::setw(col_w_ler)
            << "LER"
            << "\n";
  std::cout << std::string(table_width(decoder_width), '-') << "\n";
}

void print_table_row(const measurement &row, bool use_tail, int decoder_width) {
  const auto &lat = use_tail ? row.tail : row.latency;
  std::cout << std::right << std::fixed << std::setw(col_w_id) << row.decoder_id
            << "  " << std::left << std::setw(decoder_width) << row.name
            << std::right << std::setw(col_w_d) << row.distance
            << std::setw(col_w_rounds) << row.rounds
            << std::setw(col_w_instances) << row.instances
            << std::setw(col_w_shots) << row.shots << std::setw(col_w_noise)
            << std::scientific << std::setprecision(2) << row.noise
            << std::fixed << std::setprecision(2) << std::setw(col_w_lat)
            << lat.min << std::setw(col_w_lat) << lat.p50
            << std::setw(col_w_lat) << lat.p90 << std::setw(col_w_lat)
            << lat.p99 << std::setw(col_w_lat) << lat.max
            << std::setprecision(0) << std::setw(col_w_tput) << row.throughput
            << std::setprecision(4) << std::setw(col_w_ler)
            << logical_error_rate(row) << "\n";
}

void print_tail_decomposition(const std::vector<measurement> &rows,
                              int decoder_width) {
  constexpr int component_width = 18;
  const int width = col_w_id + decoder_width + 2 + 7 * component_width;
  std::cout << "\nstreaming tail decomposition -- microseconds, pooled over "
               "instances\n"
            << std::right << std::setw(col_w_id) << "id" << std::left
            << std::setw(decoder_width + 2) << "  decoder" << std::right
            << std::setw(component_width) << "FINAL enqueue p50"
            << std::setw(component_width) << "FINAL enqueue p99"
            << std::setw(component_width) << "readout p50"
            << std::setw(component_width) << "readout p99"
            << std::setw(component_width) << "reset p50"
            << std::setw(component_width) << "reset p99"
            << std::setw(component_width) << "reset max"
            << "\n"
            << std::string(width, '-') << "\n";
  for (const auto &row : rows)
    std::cout << std::right << std::fixed << std::setw(col_w_id)
              << row.decoder_id << "  " << std::left << std::setw(decoder_width)
              << row.name << std::right << std::setprecision(2)
              << std::setw(component_width) << row.final_enqueue.p50
              << std::setw(component_width) << row.final_enqueue.p99
              << std::setw(component_width) << row.correction_readout.p50
              << std::setw(component_width) << row.correction_readout.p99
              << std::setw(component_width) << row.reset.p50
              << std::setw(component_width) << row.reset.p99
              << std::setw(component_width) << row.reset.max << "\n";
}

void print_csv_row(const options &opts, const std::string &mode,
                   const measurement &row) {
  const double round_interval_us =
      static_cast<double>(opts.round_interval.count()) / 1e3;
  const bool asynchronous = is_async(row.execution);
  // The interval is whole nanoseconds: three decimals of a microsecond, set
  // here so the column does not take the format the last output left.
  std::cout << "csv," << mode << "," << execution_name(row.execution) << ","
            << std::fixed << std::setprecision(3) << round_interval_us << ","
            << row.queue_capacity << ","
            << (asynchronous ? opts.dedicate_async_coordinator ? "dedicated"
                                                               : "inherited"
                             : "none")
            << "," << (asynchronous ? opts.async_spin_pause_iters : 0) << ","
            << row.async_workers << "," << row.decoder_id << "," << row.name
            << "," << row.distance << "," << row.rounds << ","
            << row.rounds_per_shot << "," << row.instances << "," << row.shots
            << "," << row.total_shots << "," << std::scientific
            << std::setprecision(2) << row.noise << "," << std::fixed
            << std::setprecision(3) << row.latency.min << "," << row.latency.p50
            << "," << row.latency.p90 << "," << row.latency.p99 << ","
            << row.latency.max << "," << row.tail.min << "," << row.tail.p50
            << "," << row.tail.p99 << "," << row.tail.max << ","
            << row.final_enqueue.min << "," << row.final_enqueue.p50 << ","
            << row.final_enqueue.p99 << "," << row.final_enqueue.max << ","
            << row.correction_readout.min << "," << row.correction_readout.p50
            << "," << row.correction_readout.p99 << ","
            << row.correction_readout.max << "," << std::setprecision(1)
            << row.throughput << "," << std::setprecision(4)
            << logical_error_rate(row) << "," << std::setprecision(3)
            << row.reset.p50 << "," << row.reset.p99 << "," << row.reset.max
            << "\n";
}

} // namespace

int main(int argc, char **argv) {
  options opts;
  int exit_code = 0;
  if (!parse_args(argc, argv, opts, exit_code))
    return exit_code;

  // Print configuration summary.
  std::cout << std::defaultfloat << "benchmark-qec-decoder"
            << "  shots=" << opts.shots << " (warmup " << opts.warmup << ")"
            << "  hardware_concurrency=" << std::thread::hardware_concurrency()
            << "\n"
            << "decoders:  ";
  for (std::size_t i = 0; i < opts.decoders.size(); ++i)
    std::cout << (i ? ", " : "") << "[" << i << "] " << opts.decoders[i];
  std::cout << "\nexecutions:";
  for (const auto execution : opts.executions)
    std::cout << " " << execution_name(execution);
  std::cout
      << "\nasync queue="
      << (!opts.async_queue_capacity ? std::string("graph default")
          : *opts.async_queue_capacity == 0
              ? std::string("one shot")
              : std::to_string(*opts.async_queue_capacity) + " records")
      << "  coordinator="
      << (opts.dedicate_async_coordinator ? "dedicated CPU" : "inherited")
      << "  coordinator spin=" << opts.async_spin_pause_iters << " pauses"
      << "  workers="
      << (opts.async_num_workers == 0 ? std::string("graph default")
                                      : std::to_string(opts.async_num_workers))
      << "\n"
      << "round pacing="
      << (opts.round_interval.count() > 0
              ? std::to_string(
                    static_cast<double>(opts.round_interval.count()) / 1e3) +
                    " us per round"
              : std::string("none"))
      << "  output="
      << (opts.output == cudaq::qec::decode_result_type::errors ? "errors"
                                                                : "observables")
      << "  source="
      << (opts.source == cudaq::qec::decoder_model_source::dem_chunks
              ? "chunks"
              : "matrices")
      << "\n";
  // Windows as their graphs are built: a parallel window's parameters after
  // --pattern_param, which a sliding or guard window does not take.
  const auto rounds_or_d = [](std::size_t value) {
    return value != 0 ? std::to_string(value) : std::string("d");
  };
  if (std::any_of(opts.executions.begin(), opts.executions.end(), is_sliding))
    std::cout << "sliding windows: commit=" << rounds_or_d(opts.commit_rounds)
              << "  buffer=" << rounds_or_d(opts.buffer_rounds) << "\n";
  if (std::any_of(opts.executions.begin(), opts.executions.end(), is_guard))
    std::cout << "guard windows: commit=" << rounds_or_d(opts.commit_rounds)
              << "  buffer=" << rounds_or_d(opts.buffer_rounds)
              << "  max_in_flight=" << opts.max_in_flight << " (async)\n";
  if (std::any_of(opts.executions.begin(), opts.executions.end(), is_windowed))
    std::cout << "windowed shot length: "
              << (opts.fixed_length ? "fixed" : "any") << "\n";
  if (std::any_of(opts.executions.begin(), opts.executions.end(),
                  [](execution_kind e) {
                    return is_windowed(e) && !is_sliding(e) && !is_guard(e);
                  })) {
    std::cout << "parallel windows: max_in_flight=" << opts.max_in_flight
              << " (async)\n";
    // Described before printing, so a refused --pattern_param fails the run
    // here rather than partway through a line or the sweep.
    try {
      for (const auto d : opts.distances) {
        const auto described = describe_params(parallel_window_params(opts, d));
        std::cout << "  d=" << d << ": " << described << "\n";
      }
    } catch (const std::invalid_argument &e) {
      std::cerr << "error: " << e.what() << "\n";
      return 1;
    }
  } // end - if(parallel windows)
  std::cout << "instances: ";
  for (std::size_t i = 0; i < opts.instances_list.size(); ++i)
    std::cout << (i ? ", " : "") << opts.instances_list[i];
  std::cout << "  pinning="
            << (opts.auto_pin ? describe_auto_pinning(opts)
                              : describe_pinning(opts.cores))
            << "\n";

  // Rewriting a value the user typed is only acceptable if the run says so.
  if (wants_machine_sized_threads(opts)) {
    for (const auto execution : opts.executions) {
      std::cout << "num_threads=0 (" << execution_name(execution) << ") ->";
      for (const std::size_t n : opts.instances_list) {
        const std::size_t share = auto_thread_share(opts, n, execution);
        std::cout << "  " << n << " inst: "
                  << (share == 0 ? std::string("decoder default")
                                 : std::to_string(share) + " threads");
      }
      std::cout << "\n";
    }
  }

  // Oversubscription turns decode latency into scheduler noise, which is easy
  // to mistake for a decoder regression, so say so up front.
  const unsigned num_cpus = std::thread::hardware_concurrency();
  const std::size_t widest =
      *std::max_element(opts.instances_list.begin(), opts.instances_list.end());
  if (num_cpus > 0 && widest > num_cpus)
    std::cerr << "warning: " << widest << " decoder instances on " << num_cpus
              << " CPUs oversubscribes the machine; latencies will include "
                 "scheduling delay\n";
  // A stride under the width is legitimate for contention studies, but it is
  // also an easy typo, and it quietly undoes the isolation pinning is for.
  if (opts.cores.base >= 0 && effective_stride(opts.cores) < opts.cores.width)
    std::cerr << "warning: stride " << effective_stride(opts.cores)
              << " is narrower than width " << opts.cores.width
              << ", so instances share CPUs\n";

  std::vector<decoder_entry> entries;
  for (const auto &label : opts.decoders)
    entries.push_back(resolve_decoder(label));
  const bool any_correlated =
      std::any_of(entries.begin(), entries.end(),
                  [](const decoder_entry &entry) { return entry.correlated; });

  // Accumulate all rows first so each mode's table is printed contiguously.
  std::vector<measurement> batch_rows, stream_rows;
  const std::size_t mode_count = static_cast<std::size_t>(opts.run_batch) +
                                 static_cast<std::size_t>(opts.run_stream);
  const std::size_t rounds_count =
      opts.rounds_list.empty() ? 1 : opts.rounds_list.size();
  const std::size_t total_points = opts.distances.size() * rounds_count *
                                   opts.noises.size() * opts.decoders.size() *
                                   opts.executions.size() *
                                   opts.instances_list.size() * mode_count;
  std::size_t point_number = 0;

  // Keep stdout stable for tables and CSV consumers while making long sweeps
  // visibly advance on stderr. Each point includes construction and warmup, so
  // announce it before run_point() rather than only printing after completion.
  const auto run_and_record =
      [&](const benchmark_data &data, const dem_matrices &matrices,
          const cudaqx::heterogeneous_map &dec_params,
          const std::vector<std::size_t> &round_widths, bench_mode mode,
          const sweep_point &point, std::vector<measurement> &rows) {
        const char *mode_name = mode == bench_mode::batch ? "batch" : "stream";
        ++point_number;
        std::cerr << "[" << point_number << "/" << total_points << "] running "
                  << mode_name << " " << point.name << " d=" << point.distance
                  << " rounds=" << point.rounds << " noise=" << point.noise
                  << " instances=" << point.instances << " ..." << std::flush;
        const auto started = clock_type::now();
        rows.push_back(run_point(opts, data, matrices, dec_params, round_widths,
                                 mode, point));
        const double elapsed_seconds =
            std::chrono::duration<double>(clock_type::now() - started).count();
        std::cerr << " done (" << std::fixed << std::setprecision(2)
                  << elapsed_seconds << " s)\n"
                  << std::defaultfloat;
      }; // end - run_and_record()

  // Outer sweep: distances × rounds × noises.
  for (const std::size_t distance : opts.distances) {
    // Effective rounds list: use the distance itself when none specified.
    std::vector<std::size_t> effective_rounds;
    if (opts.rounds_list.empty())
      effective_rounds.push_back(distance);
    else
      effective_rounds = opts.rounds_list;

    for (const std::size_t rounds : effective_rounds) {
      // 0 = unset: let the decoder choose rather than imposing a schedule.
      const std::size_t block_leaf = opts.block_leaf_size;

      for (const double noise : opts.noises) {
        auto data = generate_data(opts, distance, rounds, noise);
        // The decomposed model, which every decoder but correlated matching
        // decodes, and beside it the undecomposed one when a row needs it.
        // Both describe the same circuit, so they share the sampled shots.
        std::vector<dem_matrices> models;
        models.push_back(make_matrices(data.dem));
        if (any_correlated)
          models.push_back(make_matrices(
              circuit_dem(data.circuit, /*decompose_errors=*/false)));
        auto dr = detector_round_map(data.circuit);
        if (opts.source == cudaq::qec::decoder_model_source::dem_chunks) {
          std::vector<dem_matrices *> to_pad;
          for (auto &model : models)
            to_pad.push_back(&model);
          pad_rounds(to_pad, data, dr);
          for (auto &model : models)
            add_chunks(model, dr);
        }
        // A model the chunker cannot split, such as a shot too short to
        // repeat a round, skips its windowed rows only.
        std::vector<std::string> window_errors(models.size());
        if (std::any_of(opts.executions.begin(), opts.executions.end(),
                        is_windowed)) {
          for (std::size_t i = 0; i < models.size(); ++i) {
            try {
              add_window_chunks(models[i], data, distance, rounds,
                                opts.fixed_length);
            } catch (const std::exception &e) {
              window_errors[i] = e.what();
            }
          }
        }
        const auto &round_widths = data.round_widths;

        for (int id = 0; id < static_cast<int>(entries.size()); ++id) {
          const auto &entry = entries[static_cast<std::size_t>(id)];
          const auto &name = entry.label;
          const auto &matrices = models[entry.correlated ? 1 : 0];
          const auto &window_error = window_errors[entry.correlated ? 1 : 0];
          const std::vector<int32_t> param_dr =
              matrices.chunks ? std::vector<int32_t>{} : dr;
          try {
            for (const auto execution : opts.executions) {
              if (is_windowed(execution) && !window_error.empty()) {
                std::cerr << "error: " << execution_name(execution)
                          << " skipped (d=" << distance << " r=" << rounds
                          << "): " << window_error << "\n";
                continue;
              }
              // Instance count innermost: consecutive rows then form the
              // scaling curve for one execution at one configuration.
              for (const std::size_t instances : opts.instances_list) {
                // Rebuilt per row because a machine-sized thread request
                // resolves against this row's instance count.
                // A window's decoder sees only its window's rounds, so the
                // shot's detector rounds do not describe its model.
                const cudaqx::heterogeneous_map dec_params =
                    build_decoder_params(
                        entry,
                        is_windowed(execution) ? std::vector<int32_t>{}
                                               : param_dr,
                        block_leaf, opts.extra_params,
                        auto_thread_share(opts, instances, execution));
                sweep_point point;
                point.decoder_id = id;
                point.decoder_name = entry.plugin;
                point.correlated = entry.correlated;
                point.execution = execution;
                point.name = execution == execution_kind::decoder
                                 ? name
                                 : name + "/" + execution_name(execution);
                point.distance = distance;
                point.rounds = rounds;
                point.noise = noise;
                point.instances = instances;

                if (opts.run_batch)
                  run_and_record(data, matrices, dec_params, round_widths,
                                 bench_mode::batch, point, batch_rows);
                if (opts.run_stream)
                  run_and_record(data, matrices, dec_params, round_widths,
                                 bench_mode::stream, point, stream_rows);
              } // end - for(instances)
            } // end - for(execution)
          } catch (const std::exception &e) {
            std::cerr << "error: decoder [" << id << "] " << name
                      << " (d=" << distance << " r=" << rounds << " p=" << noise
                      << "): " << e.what() << "\n";
            return 1;
          }
        } // end - for(id)
      } // end - for(noise)
    } // end - for(rounds)
  } // end - for(distance)

  // Print batch table (all configs, then all stream configs). Latencies are
  // pooled over the instances of a row and rounds/s is summed over them.
  if (!batch_rows.empty()) {
    const int decoder_width = decoder_column_width(batch_rows);
    print_table_header("batch decode() -- latencies in microseconds, pooled "
                       "over instances",
                       "decode", decoder_width);
    for (const auto &row : batch_rows)
      print_table_row(row, /*use_tail=*/false, decoder_width);
  }
  if (!stream_rows.empty()) {
    const int decoder_width = decoder_column_width(stream_rows);
    print_table_header("streaming: last round + corrections -- latencies in "
                       "microseconds, pooled over instances",
                       "tail", decoder_width);
    for (const auto &row : stream_rows)
      print_table_row(row, /*use_tail=*/true, decoder_width);
    print_tail_decomposition(stream_rows, decoder_width);
  }

  // CSV output (interleaved batch then stream to keep mode grouping).
  if (opts.emit_csv) {
    std::cout << "csv,mode,execution,round_interval_us,async_queue_capacity,"
                 "coordinator_affinity,async_spin_pause_iters,async_workers,id,"
                 "decoder,d,rounds,det_rounds,instances,shots,total_shots,"
                 "noise,latency_min,p50,p90,p99,latency_max,tail_min,tail_p50,"
                 "tail_p99,tail_max,final_enqueue_min,final_enqueue_p50,"
                 "final_enqueue_p99,final_enqueue_max,correction_readout_min,"
                 "correction_readout_p50,correction_readout_p99,"
                 "correction_readout_max,rounds_s,ler,reset_p50,reset_p99,"
                 "reset_max\n";
    for (const auto &row : batch_rows)
      print_csv_row(opts, "batch", row);
    for (const auto &row : stream_rows)
      print_csv_row(opts, "stream", row);
  }

  std::cout << std::defaultfloat;
  return 0;
}
