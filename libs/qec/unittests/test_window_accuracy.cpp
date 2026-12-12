/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Circuit-level accuracy of the window layouts against monolithic matching.
// A Stim surface-code memory experiment gives a decomposed detector error
// model; the app examples' chunker splits it into per-round dem_chunks, and
// the parallel window, the sequential sliding window and the guard sliding
// window each decode the same sampled measurement records with pymatching.
// Their logical error rates must stay near monolithic pymatching's on the
// whole model.

#include "stim.h"
#include "utils/dem_chunks_from_rounds.h"
#include "cudaq/qec/decoder.h"
#include "cudaq/qec/decoding_task_graph.h"
#include "cudaq/qec/pcm_utils.h"
#include "cudaq/qec/window_request.h"

#include <algorithm>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace cudaq::qec;
namespace xp = cudaq::qec::experimental;

namespace {

// A sampled memory experiment: its model as matrices and as per-round
// chunks, and each shot's measurement record and logical observable.
struct memory_experiment {
  sparse_binary_matrix H;
  sparse_binary_matrix O;
  std::vector<double> priors;
  dem_chunks_spec chunks;
  std::vector<std::vector<std::uint32_t>> detector_to_measurements;
  std::vector<std::vector<std::uint8_t>> measurements;
  std::vector<std::uint8_t> observables;
};

// The measurement records each detector reads, and those the observable
// reads, from the circuit's DETECTOR and OBSERVABLE_INCLUDE instructions.
void read_records(const stim::Circuit &circuit, memory_experiment &out,
                  std::vector<std::uint32_t> &observable) {
  std::uint64_t seen = 0;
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
              observable.push_back(static_cast<std::uint32_t>(
                  seen + static_cast<std::int64_t>(target.value())));
        } else {
          seen += op.count_measurement_results();
        }
      });
} // end - read_records()

// H, O and priors of a decomposed DEM: each graphlike component of an error
// is one column, with the error's probability.
void read_matrices(const stim::DetectorErrorModel &dem,
                   memory_experiment &out) {
  std::vector<std::vector<std::uint32_t>> h_columns;
  std::vector<std::vector<std::uint32_t>> o_columns;
  for (const auto &ins : dem.flattened().instructions) {
    if (ins.type != stim::DemInstructionType::DEM_ERROR)
      continue;
    h_columns.emplace_back();
    o_columns.emplace_back();
    out.priors.push_back(ins.arg_data[0]);
    for (const auto &t : ins.target_data) {
      if (t.is_separator()) {
        h_columns.emplace_back();
        o_columns.emplace_back();
        out.priors.push_back(ins.arg_data[0]);
      } else if (t.is_relative_detector_id()) {
        h_columns.back().push_back(static_cast<std::uint32_t>(t.val()));
      } else if (t.is_observable_id()) {
        o_columns.back().push_back(static_cast<std::uint32_t>(t.val()));
      }
    } // end - for(t)
  } // end - for(ins)
  const auto columns = static_cast<std::uint32_t>(h_columns.size());
  out.H = sparse_binary_matrix::from_nested_csc(
      static_cast<std::uint32_t>(dem.count_detectors()), columns, h_columns);
  out.O = sparse_binary_matrix::from_nested_csc(
      static_cast<std::uint32_t>(dem.count_observables()), columns, o_columns);
} // end - read_matrices()

// A Z-basis rotated surface-code memory experiment of @p distance and
// @p rounds rounds with every Stim noise channel at @p noise, sampled
// @p shots times from a fixed seed.
memory_experiment sample_memory(std::size_t distance, std::size_t rounds,
                                double noise, std::size_t shots) {
  memory_experiment out;
  std::vector<std::uint32_t> observable;
  stim::CircuitGenParameters gen(rounds, distance, "rotated_memory_z");
  gen.after_clifford_depolarization = noise;
  gen.after_reset_flip_probability = noise;
  gen.before_measure_flip_probability = noise;
  gen.before_round_data_depolarization = noise;
  const auto circuit = stim::generate_surface_code_circuit(gen).circuit;
  read_records(circuit, out, observable);
  read_matrices(stim::ErrorAnalyzer::circuit_to_detector_error_model(
                    circuit, /*decompose_errors=*/true, /*fold_loops=*/true,
                    /*allow_gauge_detectors=*/false,
                    /*approximate_disjoint_errors_threshold=*/0,
                    /*ignore_decomposition_failures=*/false,
                    /*block_decomposition_from_introducing_remnant_edges=*/
                    false),
                out);

  // d^2 - 1 checks a round, then the d^2 data qubits at readout.
  const std::size_t num_data = distance * distance;
  std::vector<std::int64_t> h_sparse;
  std::vector<std::int64_t> d_sparse;
  for (const auto &row : out.H.to_nested_csr()) {
    h_sparse.insert(h_sparse.end(), row.begin(), row.end());
    h_sparse.push_back(-1);
  }
  for (const auto &row : out.detector_to_measurements) {
    d_sparse.insert(d_sparse.end(), row.begin(), row.end());
    d_sparse.push_back(-1);
  }
  out.chunks =
      dem_chunks_from_rounds(h_sparse, pcm_to_sparse_vec(out.O), out.priors,
                             d_sparse, rounds, num_data - 1, num_data);

  // A fixed seed and a fixed 64-bit word, so the gate's rates are the same
  // on every host: Stim's batch sampler draws by SIMD word.
  std::mt19937_64 rng(0);
  const auto reference =
      stim::TableauSimulator<64>::reference_sample_circuit(circuit);
  const auto sampled = stim::sample_batch_measurements<64>(
      circuit, reference, shots, rng, /*transposed=*/false);
  const auto num_measurements =
      static_cast<std::size_t>(circuit.count_measurements());
  out.measurements.assign(shots,
                          std::vector<std::uint8_t>(num_measurements, 0));
  out.observables.assign(shots, 0);
  for (std::size_t s = 0; s < shots; ++s) {
    for (std::size_t m = 0; m < num_measurements; ++m)
      out.measurements[s][m] = sampled[m][s] ? 1 : 0;
    for (const auto rec : observable)
      out.observables[s] ^= out.measurements[s][rec];
  }
  return out;
} // end - sample_memory()

// Pymatching's parameters, for every decoder here. The Stim model has many
// duplicate columns on an edge, which the chunker merges as independent when
// it builds the layouts' chunks. `independent` weighs the unmerged model the
// same way, so the layouts, the sliding_window decoder and monolithic
// matching decode one model; `smallest_weight` would keep one column's prior
// of each edge where the columns are not merged.
cudaqx::heterogeneous_map pymatching_params() {
  return {{"merge_strategy", std::string("independent")}};
}

// Monolithic pymatching's logical error rate on the whole model.
double monolithic_error_rate(const memory_experiment &e) {
  auto dec =
      decoder::get("pymatching", decoder_init(e.H, e.O, e.priors),
                   decoder_output_request(decode_result_type::observables),
                   pymatching_params());
  std::size_t errors = 0;
  std::vector<cudaq::qec::float_t> syndrome(e.detector_to_measurements.size(),
                                            0);
  for (std::size_t s = 0; s < e.measurements.size(); ++s) {
    for (std::size_t d = 0; d < syndrome.size(); ++d) {
      std::uint8_t parity = 0;
      for (const auto rec : e.detector_to_measurements[d])
        parity ^= e.measurements[s][rec];
      syndrome[d] = parity;
    }
    const auto decoded = dec->decode(syndrome);
    const std::uint8_t flip = decoded.result.at(0) > 0.5 ? 1 : 0;
    errors += flip != e.observables[s];
  }
  return static_cast<double>(errors) /
         static_cast<double>(e.measurements.size());
} // end - monolithic_error_rate()

// A graph's logical error rate, decoding each shot's measurement record.
double graph_error_rate(decoding_task_graph &graph,
                        const memory_experiment &e) {
  std::size_t errors = 0;
  for (std::size_t s = 0; s < e.measurements.size(); ++s) {
    measurement_results m;
    m.bits = e.measurements[s];
    const auto outcome = graph.run(m);
    errors += outcome.bits.at(0) != e.observables[s];
  }
  return static_cast<double>(errors) /
         static_cast<double>(e.measurements.size());
} // end - graph_error_rate()

// The parallel_window pattern with its default zones: commit d, buffer d
// and gap 3d rounds.
std::unique_ptr<decoding_task_graph> parallel_window(const memory_experiment &e,
                                                     std::size_t d) {
  std::vector<task_graph_node_config> nodes(1);
  nodes[0].id = "pw";
  nodes[0].kind = "parallel_window";
  nodes[0].dem = e.chunks;
  nodes[0].decoder_type = "pymatching";
  nodes[0].params = pymatching_params();
  nodes[0].node_params =
      cudaqx::heterogeneous_map{{"commit_rounds", d},
                                {"buffer_rounds", d},
                                {"gap_rounds", 3 * d},
                                {"output", std::string("corrections")}};
  return decoding_task_graph::from_topology(
      std::move(nodes), {{"measurements", "output", "pw", "input"},
                         {"pw", "output", "output", "input"}});
} // end - parallel_window()

// One window layer W over ingest, as the docs' sliding-window examples
// write it: @p request gives W's windows, and @p forward chains each window
// to the next.
std::unique_ptr<decoding_task_graph>
sliding_layer(const memory_experiment &e, const xp::window_request &request,
              bool forward) {
  std::vector<task_graph_node_config> nodes(2);
  nodes[0].id = "ingest";
  nodes[0].kind = "ingest";
  nodes[0].dem = e.chunks;
  nodes[0].windows = {{"W", request, ""}};
  nodes[1].id = "W";
  nodes[1].kind = "decode_window";
  nodes[1].decoder_type = "pymatching";
  nodes[1].params = pymatching_params();
  std::vector<task_graph_edge> edges{
      {"measurements", "output", "ingest", "input"},
      {"ingest", "W", "W", "input"},
      {"W", "output", "output", "input"}};
  if (forward) {
    nodes[1].node_params.insert("num_receives", std::size_t{1});
    edges.push_back({"W", "forward", "W", "receive_0", -1});
  }
  return decoding_task_graph::from_topology(std::move(nodes), std::move(edges));
} // end - sliding_layer()

// A sequential sliding window: commit @p c rounds, read @p b after them,
// and receive the previous window's forward corrections.
std::unique_ptr<decoding_task_graph>
sequential_window(const memory_experiment &e, std::int64_t c, std::int64_t b) {
  xp::window_request w;
  w.period = c;
  w.commit = xp::round_range{0, c};
  w.buffers = {{c, c + b}};
  w.input = {xp::port_disposition::closed, std::nullopt};
  w.output = {xp::port_disposition::open, std::nullopt};
  w.sends = {{"forward", std::nullopt, {}}};
  return sliding_layer(e, w, /*forward=*/true);
} // end - sequential_window()

// A guard sliding window: commit @p c rounds between @p b rounds on each
// side, with an open input at @p prior and unchecked seams.
std::unique_ptr<decoding_task_graph> guard_window(const memory_experiment &e,
                                                  std::int64_t c,
                                                  std::int64_t b,
                                                  double prior) {
  xp::window_request w;
  w.period = c;
  w.commit = xp::round_range{0, c};
  w.buffers = {{-b, 0}, {c, c + b}};
  w.input = {xp::port_disposition::open, prior};
  w.output = {xp::port_disposition::open, std::nullopt};
  w.soundness = xp::soundness_class::unchecked_seams;
  return sliding_layer(e, w, /*forward=*/false);
} // end - guard_window()

// Each shot's observable flip as the sliding_window decoder predicts it: a
// window of @p c + @p b detector layers stepping @p c, on the whole model
// with its columns sorted by round. A memory experiment's first and last
// detector layers hold half a round's detectors.
std::vector<std::uint8_t> decoder_flips(const memory_experiment &e,
                                        std::size_t distance, std::size_t c,
                                        std::size_t b) {
  const auto m = static_cast<std::uint32_t>(distance * distance - 1);
  const auto h_csc = e.H.to_nested_csc();
  const auto o_csc = e.O.to_nested_csc();
  const auto order = get_sorted_pcm_column_indices(h_csc, m, m / 2);
  std::vector<std::vector<std::uint32_t>> h_sorted;
  std::vector<std::vector<std::uint32_t>> o_sorted;
  std::vector<double> priors;
  std::vector<std::uint8_t> flips;
  std::vector<cudaq::qec::float_t> syndrome(e.detector_to_measurements.size(),
                                            0);
  for (const auto col : order) {
    h_sorted.push_back(h_csc[col]);
    o_sorted.push_back(o_csc[col]);
    priors.push_back(e.priors[col]);
  }
  const auto columns = static_cast<std::uint32_t>(order.size());
  auto dec =
      decoder::get("sliding_window",
                   decoder_init(sparse_binary_matrix::from_nested_csc(
                                    e.H.num_rows(), columns, h_sorted),
                                sparse_binary_matrix::from_nested_csc(
                                    e.O.num_rows(), columns, o_sorted),
                                priors),
                   decoder_output_request(decode_result_type::observables),
                   cudaqx::heterogeneous_map{
                       {"window_size", c + b},
                       {"step_size", c},
                       {"num_syndromes_per_round", std::size_t{m}},
                       {"num_boundary_syndromes", std::size_t{m / 2}},
                       {"inner_decoder_name", std::string("pymatching")},
                       {"inner_decoder_params", pymatching_params()}});
  for (std::size_t s = 0; s < e.measurements.size(); ++s) {
    for (std::size_t d = 0; d < syndrome.size(); ++d) {
      std::uint8_t parity = 0;
      for (const auto rec : e.detector_to_measurements[d])
        parity ^= e.measurements[s][rec];
      syndrome[d] = parity;
    }
    flips.push_back(dec->decode(syndrome).result.at(0) > 0.5 ? 1 : 0);
  }
  return flips;
} // end - decoder_flips()

// Each shot's observable flip as a graph predicts it.
std::vector<std::uint8_t> graph_flips(decoding_task_graph &graph,
                                      const memory_experiment &e) {
  std::vector<std::uint8_t> flips;
  for (std::size_t s = 0; s < e.measurements.size(); ++s) {
    measurement_results m;
    m.bits = e.measurements[s];
    flips.push_back(graph.run(m).bits.at(0));
  }
  return flips;
}

} // namespace

// The sliding_window decoder and the sequential layout are the same method:
// the decoder's default straddle flags are a closed input receiving the
// previous window's forward corrections and an open output. Both predict
// the same observable flip on every shot, for a window of d rounds stepping
// one and of 2d rounds stepping d.
TEST(WindowAccuracy, SequentialLayoutDecodesAsTheSlidingWindowDecoder) {
  constexpr double noise = 0.004; // as the gate above
  constexpr std::size_t shots = 4000;
  for (const std::size_t d : {std::size_t{3}, std::size_t{5}}) {
    for (const std::size_t c : {std::size_t{1}, d}) {
      const std::size_t b = c == 1 ? d - 1 : d;
      // The decoder's windows must tile its detector layers, one more than
      // the rounds: (layers - window) is a multiple of the step.
      std::size_t rounds = 6 * d;
      std::size_t differ = 0;
      while ((rounds + 1 - c - b) % c != 0)
        --rounds;
      SCOPED_TRACE("d " + std::to_string(d) + ", commit " + std::to_string(c) +
                   ", buffer " + std::to_string(b) + ", " +
                   std::to_string(rounds) + " rounds");
      const auto e = sample_memory(d, rounds, noise, shots);
      const auto from_decoder = decoder_flips(e, d, c, b);
      const auto from_layout =
          graph_flips(*sequential_window(e, static_cast<std::int64_t>(c),
                                         static_cast<std::int64_t>(b)),
                      e);
      for (std::size_t s = 0; s < shots; ++s)
        differ += from_decoder[s] != from_layout[s];
      EXPECT_EQ(differ, 0u) << "shots the two decode differently";
    } // end - for(c)
  } // end - for(d)
} // end - TEST(SequentialLayoutDecodesAsTheSlidingWindowDecoder)

// Each layout, with buffers of d rounds, decodes circuit-level memory shots
// of six window periods within a tolerance of monolithic matching. Windows
// that see too little context miss it: with one-round buffers the guard
// window's rate at d = 5 is about 0.06 above monolithic.
TEST(WindowAccuracy, CircuitLevelLayoutsMatchMonolithicMatching) {
  constexpr double noise = 0.004; // below threshold, so rates fall with d
  constexpr std::size_t shots = 4000;
  // 12 shots in 4000: four times the layouts' largest measured gap to
  // monolithic (0.00075, at d = 5), well below a starved window's.
  constexpr double tolerance = 0.003;
  for (const std::size_t d : {std::size_t{3}, std::size_t{5}}) {
    const std::size_t rounds = 6 * d;
    const auto c = static_cast<std::int64_t>(d);
    SCOPED_TRACE("d " + std::to_string(d) + ", " + std::to_string(rounds) +
                 " rounds");
    const auto e = sample_memory(d, rounds, noise, shots);
    const double monolithic = monolithic_error_rate(e);
    // The open input's prior the benchmark's guard-window rows use: the
    // model's largest.
    const double guard_prior =
        *std::max_element(e.priors.begin(), e.priors.end());
    EXPECT_NEAR(graph_error_rate(*parallel_window(e, d), e), monolithic,
                tolerance)
        << "parallel window";
    EXPECT_NEAR(graph_error_rate(*sequential_window(e, c, c), e), monolithic,
                tolerance)
        << "sequential window";
    EXPECT_NEAR(graph_error_rate(*guard_window(e, c, c, guard_prior), e),
                monolithic, tolerance)
        << "guard window";
  } // end - for(d)
} // end - TEST(WindowAccuracy, CircuitLevelLayoutsMatchMonolithicMatching)
