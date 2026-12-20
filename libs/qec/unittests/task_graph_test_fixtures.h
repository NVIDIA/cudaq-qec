/* -*- C++ -*-
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Test fixtures shared by the DEM, task-graph and window unit tests: small
// dem_chunks_spec memory experiments with a repeating phase, so a test can
// expand them to any number of rounds, a phenomenological memory over any
// CSS code, and the window requests of the parallel-window and
// sliding-window layouts.

#pragma once

#include "cudaq/qec/extended_dem.h"
#include "cudaq/qec/sparse_binary_matrix.h"
#include "cudaq/qec/window_request.h"
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cudaq::qec {

/// Detectors per round of the rep-5 fixtures.
constexpr uint32_t rep5_checks = 4;

/// Rep-5 memory experiment as init, bulk and final phases. Fault columns
/// 0..4 are the five data qubits and 5..8 the four measurement errors; the
/// final phase measures destructively, so it has only the five data columns.
inline dem_chunks_spec rep5_spec(uint64_t num_rounds = 5) {
  dem_chunks_spec spec;
  const auto make = [](uint64_t nf, std::vector<std::int64_t> h,
                       std::vector<std::int64_t> o, double rate) {
    dem_chunk_spec s;
    s.num_faults = nf;
    s.H_sparse = std::move(h);
    s.O_sparse = std::move(o);
    s.error_rates.assign(nf, rate);
    return s;
  };
  spec.seam = {seam_name::next_round, seam_name::prev_round};
  spec.connections = {{phase_name::dem_init, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_final}};
  spec.num_rounds = num_rounds;
  spec.phases = {
      {phase_name::dem_init,
       make(9, {0, 1, 5, -1, 1, 2, 6, -1, 2, 3, 7, -1, 3, 4, 8, -1}, {0, -1},
            0.02)},
      {phase_name::dem_bulk,
       make(9, {0, 1, 5, -1, 1, 2, 6, -1, 2, 3, 7, -1, 3, 4, 8, -1}, {0, -1},
            0.02)},
      {phase_name::dem_final,
       make(5, {0, 1, -1, 1, 2, -1, 2, 3, -1, 3, 4, -1}, {0, -1}, 0.02)}};
  return spec;
} // end - rep5_spec()

/// rep5_spec with a mid-circuit readout phase, a copy of bulk: bulk repeats
/// and may hand over to readout and back any number of times before final.
/// A phase graph rather than a chain, so it sets no num_rounds.
inline dem_chunks_spec readout_graph_spec() {
  const auto readout = phase_id::from_name("readout");
  auto spec = rep5_spec();
  spec.num_rounds.reset();
  spec.phases.push_back({readout, spec.get_phase(phase_name::dem_bulk)});
  spec.connections = {{phase_name::dem_init, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_bulk},
                      {phase_name::dem_bulk, readout},
                      {readout, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_final}};
  return spec;
}

/// Four timelike faults per round, one per detector; fault 0 flips
/// @p observable. With @p explicit_d, every phase carries D_sparse over 4
/// measurements a round.
inline dem_chunks_spec arbitrary_memory_spec(std::size_t rounds,
                                             bool explicit_d = false,
                                             std::size_t observable = 0) {
  auto spec = rep5_spec(rounds);
  for (auto &phase : spec.phases) {
    phase.spec.num_faults = 4;
    phase.spec.O_sparse = {static_cast<std::int64_t>(observable), -1};
    phase.spec.H_sparse = {0, -1, 1, -1, 2, -1, 3, -1};
    phase.spec.error_rates.assign(4, 0.02);
    if (explicit_d) {
      phase.spec.num_measurements = 4;
      for (std::int64_t k = 0; k < 4; ++k) {
        if (phase.id != phase_name::dem_init)
          phase.spec.D_sparse.push_back(k);
        phase.spec.D_sparse.push_back(phase.id == phase_name::dem_init ? k
                                                                       : 4 + k);
        phase.spec.D_sparse.push_back(-1);
      }
    }
  } // end - for(phase)
  return spec;
} // end - arbitrary_memory_spec()

/// arbitrary_memory_spec with explicit D and @p tail_count suffix phases.
inline dem_chunks_spec multi_terminal_memory_spec(std::size_t rounds,
                                                  std::size_t tail_count) {
  auto spec = arbitrary_memory_spec(rounds, true);
  auto previous = spec.repeating_phase();
  const auto final = spec.phases.back().id;
  for (std::size_t i = 0; i + 1 < tail_count; ++i) {
    const auto id = phase_id::from_name("terminal" + std::to_string(i));
    auto phase = spec.phases.back().spec;
    // Different observable ownership makes treating this as bulk detectable.
    phase.O_sparse = {1, -1};
    phase.error_rates.assign(4, 0.03);
    spec.phases.push_back({id, std::move(phase)});
    for (auto &connection : spec.connections)
      if (connection.from_phase == previous && connection.to_phase == final)
        connection.to_phase = id;
    spec.connections.push_back({id, final});
    previous = id;
  } // end - for(i)
  return spec;
} // end - multi_terminal_memory_spec()

/// arbitrary_memory_spec with explicit D, two observables and three prefix
/// rounds. Observable 0 is flipped only in rounds 0-2 (fault 1) and read
/// mid-circuit by measurement 1 of round 2. Observable 1, flipped in every
/// round (fault 0), is read at the end by measurements 0 and 2.
inline dem_chunks_spec mid_readout_spec(std::size_t rounds) {
  auto spec = arbitrary_memory_spec(rounds, true);
  const auto ramp = phase_id::from_name("ramp");
  const auto mid = phase_id::from_name("mid_readout");
  dem_chunk_spec bulk;
  for (auto &phase : spec.phases) {
    // Both observables flip before the mid-circuit readout, only 1 after.
    phase.spec.O_sparse = phase.id == phase_name::dem_init
                              ? std::vector<std::int64_t>{1, -1, 0, -1}
                              : std::vector<std::int64_t>{-1, 0, -1};
    if (phase.id == phase_name::dem_bulk)
      bulk = phase.spec;
    if (phase.id == phase_name::dem_final)
      phase.spec.m2o_sparse = {-1, 0, 2, -1};
  }
  bulk.O_sparse = {1, -1, 0, -1};
  spec.phases.push_back({ramp, bulk});
  bulk.m2o_sparse = {1, -1, -1};
  spec.phases.push_back({mid, bulk});
  spec.connections = {{phase_name::dem_init, ramp},
                      {ramp, mid},
                      {mid, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_final}};
  return spec;
} // end - mid_readout_spec()

/// Phenomenological memory over a CSS code's Z checks @p hz, with logicals
/// @p lz. Each round, every data qubit may flip (rate @p p_data), touching its
/// checks in that round, and every check measurement may fail (rate
/// @p p_meas), touching that check in that round and the next. The final
/// readout round has data faults only.
inline dem_chunks_spec
phenomenological_memory_spec(const sparse_binary_matrix &hz,
                             const sparse_binary_matrix &lz, double p_data,
                             double p_meas) {
  const auto checks = hz.to_nested_csr();
  const auto logicals = lz.to_nested_csr();
  const auto n = static_cast<std::int64_t>(hz.num_cols());
  const auto m = static_cast<std::int64_t>(checks.size());
  dem_chunks_spec spec;
  dem_chunk_spec bulk;
  dem_chunk_spec readout;
  std::vector<std::int64_t> bulk_rows;
  std::vector<std::int64_t> next_rows;
  std::vector<std::int64_t> readout_rows;
  std::vector<std::int64_t> observables;
  for (std::int64_t i = 0; i < m; ++i) {
    readout_rows.insert(readout_rows.end(), checks[i].begin(), checks[i].end());
    readout_rows.push_back(-1);
    bulk_rows.insert(bulk_rows.end(), checks[i].begin(), checks[i].end());
    bulk_rows.insert(bulk_rows.end(), {n + i, -1});
    next_rows.insert(next_rows.end(), {n + i, -1});
  }
  for (const auto &row : logicals) {
    observables.insert(observables.end(), row.begin(), row.end());
    observables.push_back(-1);
  }
  bulk.num_faults = n + m;
  bulk.error_rates.assign(n, p_data);
  bulk.error_rates.resize(n + m, p_meas);
  bulk.O_sparse = observables;
  bulk.seam_specs = {{seam_name::prev_round, {bulk_rows, {}}},
                     {seam_name::next_round, {next_rows, {}}}};
  readout.num_faults = n;
  readout.error_rates.assign(n, p_data);
  readout.O_sparse = observables;
  readout.seam_specs = {{seam_name::prev_round, {readout_rows, {}}}};
  spec.seam = {seam_name::next_round, seam_name::prev_round};
  spec.phases = {{phase_name::dem_bulk, bulk},
                 {phase_name::dem_final, readout}};
  spec.connections = {{phase_name::dem_bulk, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_final}};
  return spec;
} // end - phenomenological_memory_spec()

/// A model of one round: the two checks of a three-qubit repetition code,
/// measured once. Faults 0-2 flip data qubits 0-2; observable 0 reads data
/// qubit 0. One phase, no connections.
inline dem_chunks_spec one_round_spec() {
  dem_chunks_spec spec;
  dem_chunk_spec shot;
  shot.num_faults = 3;
  shot.seam_specs = {{seam_name::prev_round, {{0, 1, -1, 1, 2, -1}, {}}}};
  shot.O_sparse = {0, -1};
  shot.error_rates = {0.01, 0.02, 0.03};
  shot.D_sparse = {0, -1, 1, -1};
  shot.num_measurements = 2;
  spec.phases = {{phase_id::from_name("shot"), shot}};
  spec.seam = {seam_name::next_round, seam_name::prev_round};
  return spec;
} // end - one_round_spec()

/// Every fault touches its own round only: the outgoing seam band is empty.
inline dem_chunks_spec single_round_spec() {
  auto spec = arbitrary_memory_spec(5);
  for (auto &phase : spec.phases) {
    phase.spec.seam_specs = {{seam_name::prev_round, {phase.spec.H_sparse, {}}},
                             {seam_name::next_round, {{-1, -1, -1, -1}, {}}}};
    phase.spec.H_sparse.clear();
  }
  return spec;
}

/// single_round_spec with a fifth fault that flips only the next round's
/// detector 0: it reaches the next round without touching its own.
inline dem_chunks_spec next_only_spec() {
  auto spec = single_round_spec();
  for (auto &phase : spec.phases) {
    phase.spec.num_faults = 5;
    phase.spec.error_rates.assign(5, 0.02);
    phase.spec.seam_specs[1].spec.H_sparse = {4, -1, -1, -1, -1};
  }
  return spec;
}

/// The parallel-window layers: A[k] buffers b rounds on each side of c_a
/// commit rounds, and B[k] is the c_b-round gap before A[k].
struct layered_requests {
  experimental::window_request a;
  experimental::window_request b;
};

/// A and B windows for commit c_a, buffer b and gap c_b.
inline layered_requests layered(std::int64_t c_a, std::int64_t b,
                                std::int64_t c_b) {
  using experimental::port_disposition;
  layered_requests out;
  const std::int64_t period = c_a + c_b;
  out.a.period = period;
  out.a.commit = experimental::round_range{0, c_a};
  out.a.buffers = {{-b, 0}, {c_a, c_a + b}};
  out.a.input = {port_disposition::open, 0.01};
  out.a.output = {port_disposition::open, std::nullopt};
  out.a.sends = {{"forward", std::nullopt, {}}, {"backward", std::nullopt, {}}};
  out.b.period = period;
  out.b.offset = -c_b;
  out.b.commit = experimental::round_range{0, c_b};
  out.b.input = {port_disposition::closed, std::nullopt};
  out.b.output = {port_disposition::closed, std::nullopt};
  return out;
} // end - layered()

/// A sequential sliding window: commit step rounds, then look ahead.
inline experimental::window_request sliding(std::int64_t step,
                                            std::int64_t size) {
  using experimental::port_disposition;
  experimental::window_request w;
  w.period = step;
  w.commit = experimental::round_range{0, step};
  w.buffers = {{step, size}};
  w.input = {port_disposition::closed, std::nullopt};
  w.output = {port_disposition::open, std::nullopt};
  w.sends = {{"forward", std::nullopt, {}}};
  return w;
}

/// A guard sliding window: commit step rounds between lead rounds before
/// and trail rounds after, with open ports and no sends, so its windows are
/// independent and the first rows of each commit zone have no finalizer.
inline experimental::window_request guard(std::int64_t step, std::int64_t lead,
                                          std::int64_t trail) {
  using experimental::port_disposition;
  experimental::window_request w;
  w.period = step;
  w.commit = experimental::round_range{0, step};
  if (lead > 0)
    w.buffers.push_back({-lead, 0});
  if (trail > 0)
    w.buffers.push_back({step, step + trail});
  w.input = {port_disposition::open, 0.01};
  w.output = {port_disposition::open, std::nullopt};
  w.soundness = experimental::soundness_class::unchecked_seams;
  return w;
}

} // namespace cudaq::qec
