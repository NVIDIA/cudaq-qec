/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Unit tests for the experiment template and decoding windows built from
// dem_chunks: per-round phases, chunks and offsets against an expanded shot;
// window rows, columns, ports, sends and measurement maps against a dense
// slice of the whole shot; the window spec's nine-SEC example; the spec's
// invalid constructions; the column-handling options and parallel-column
// conflicts; variant keys and translation invariance; the sparse model in
// the kernel's forms, and a window whose dense model would take gigabytes
// building in little memory; the window schedule and commitment validation:
// row finalization (F1-F4) checked against the built windows, each failure's
// own message, send and receive matching, and ambiguous parallel commit
// columns; the serial parallel-window reference: its windows match the
// schedule and its models the production ones, single faults decode exactly,
// each send is needed, sampled shots are sound and the production windows
// commit, send and update the frame as it does, the production windows,
// received and decoded serially, decode as it does, and the logical error
// rate tracks monolithic matching; receiving a send, a window with nothing
// to decode, the decoder a window takes, and a decode step that allocates
// nothing per shot; the ingest core: shots streamed in records cut at
// random, whose every window view is checked against the detectors the
// closed model's D forms from the whole shot, with the raw logical value,
// FINAL and record errors, a ring of fixed size that keeps what views out
// need, and records that allocate nothing; the decode_window core and the
// serial pipeline: ingest and the cores, run on raw measurements with
// windows from the store, decode as the reference does, bit for bit,
// fires allocate nothing beyond their decoder, a missing residual leaves
// the imports zero, and what is not a core's window is rejected; a layer
// of two nodes, whose predecode_window node receives the window its
// decode_window node decodes; and the data artifact store:
// sha256, canonical content, shared entries, templates as content, and
// lookups that never build.

#include "allocation_counter.h"
#include "parallel_window_reference.h"
#include "task_graph_test_fixtures.h"
#include "../lib/decoding_task/decoding_task_commitment.h"
#include "../lib/decoding_task/decoding_task_data_artifacts.h"
#include "../lib/decoding_task/decoding_task_decode_window_core.h"
#include "../lib/decoding_task/decoding_task_decode_window_node.h"
#include "../lib/decoding_task/decoding_task_decoding_window.h"
#include "../lib/decoding_task/decoding_task_edge_value.h"
#include "../lib/decoding_task/decoding_task_experiment_template.h"
#include "../lib/decoding_task/decoding_task_ingest_core.h"
#include "../lib/decoding_task/decoding_task_ingest_node.h"
#include "../lib/decoding_task/decoding_task_logical_readout_node.h"
#include "../lib/decoding_task/decoding_task_parallel_window_pattern.h"
#include "../lib/decoding_task/decoding_task_predecode_window_core.h"
#include "cudaq/qec/code.h"
#include "cudaq/qec/decoder_config_schema.h"
#include "cudaq/qec/decoding_task_graph.h"
#include "cudaq/qec/dem_chunks_memory.h"
#include "cudaq/qec/dem_construction_code.h"
#include "cudaq/qec/dem_sampling.h"
#include "cudaq/qec/logger.h"
#include "cudaq/qec/pcm_utils.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <deque>
#include <fstream>
#include <functional>
#include <future>
#include <gtest/gtest.h>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace cudaq::qec {
namespace {

// Only the repeating phase: no prefix or suffix.
dem_chunks_spec repeating_only_spec() {
  auto spec = arbitrary_memory_spec(5);
  spec.phases = {spec.phases[1]};
  spec.connections = {{phase_name::dem_bulk, phase_name::dem_bulk}};
  return spec;
}

// A surface-code-like tail: a penultimate phase whose outgoing seam reaches 2
// of its 4 detectors, then a readout phase with 2 detectors and its own H.
// Rounds of different widths need D_sparse rows: 4 measurements a round, and
// 2 in the readout round, each detector differencing the round before.
dem_chunks_spec narrow_readout_spec() {
  auto spec = arbitrary_memory_spec(5, true);
  const auto after = phase_id::from_name("after0");
  dem_chunk_spec penultimate;
  dem_chunk_spec readout;
  penultimate.num_faults = 4;
  penultimate.error_rates.assign(4, 0.02);
  penultimate.O_sparse = {0, -1};
  penultimate.seam_specs = {
      {seam_name::prev_round, {{0, -1, 1, -1, 2, -1, 3, -1}, {}}},
      {seam_name::next_round, {{0, -1, 1, -1}, {}}}};
  penultimate.num_measurements = 4;
  penultimate.D_sparse = {0, 4, -1, 1, 5, -1, 2, 6, -1, 3, 7, -1};
  readout.num_faults = 3;
  readout.error_rates.assign(3, 0.03);
  readout.O_sparse = {0, 2, -1};
  readout.seam_specs = {{seam_name::prev_round, {{0, 2, -1, 1, 2, -1}, {}}}};
  readout.num_measurements = 2;
  readout.D_sparse = {0, 4, -1, 1, 5, -1};
  spec.phases.back().spec = readout;
  spec.phases.push_back({after, penultimate});
  spec.connections = {{phase_name::dem_init, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_bulk},
                      {phase_name::dem_bulk, after},
                      {after, phase_name::dem_final}};
  return spec;
} // end - narrow_readout_spec()

// A first round with 2 detectors, then rounds with 4. Each later detector k
// differences measurement k of its round against measurement k of the round
// before, where that round has one; the ramp phase reads the 2-wide first
// round. Without D_sparse the rows and counts are cleared.
dem_chunks_spec widening_spec(bool explicit_d) {
  auto spec = arbitrary_memory_spec(5, true);
  const auto ramp_id = phase_id::from_name("ramp");
  auto ramp = spec.phases[1].spec;
  auto &init = spec.phases[0].spec;
  init.H_sparse.clear();
  init.seam_specs = {
      {seam_name::prev_round, {{0, -1, 1, -1}, {}}},
      {seam_name::next_round, {{0, -1, 1, -1, 2, -1, 3, -1}, {}}}};
  init.num_measurements = 2;
  init.D_sparse = {0, -1, 1, -1};
  ramp.D_sparse = {0, 2, -1, 1, 3, -1, 4, -1, 5, -1};
  spec.phases.push_back({ramp_id, ramp});
  spec.connections = {{phase_name::dem_init, ramp_id},
                      {ramp_id, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_final}};
  if (!explicit_d)
    for (auto &phase : spec.phases) {
      phase.spec.D_sparse.clear();
      phase.spec.num_measurements.reset();
    }
  return spec;
} // end - widening_spec()

// The rep-5 chain without its self-loop: a fixed three-round shot.
dem_chunks_spec linear_spec() {
  auto spec = rep5_spec();
  spec.connections = {{phase_name::dem_init, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_final}};
  spec.num_rounds.reset();
  return spec;
}

// The mutable spec of phase id.
dem_chunk_spec &phase_of(dem_chunks_spec &spec, phase_id id) {
  for (auto &entry : spec.phases)
    if (entry.id == id)
      return entry.spec;
  throw std::out_of_range("no phase " + id.name());
}

// Explicit D, 4 measurements a round, and a 5-measurement readout round whose
// map reads 3 of them.
dem_chunks_spec wide_readout_spec() {
  auto spec = arbitrary_memory_spec(5, true);
  auto &last = phase_of(spec, phase_name::dem_final);
  last.num_measurements = 5;
  last.m2o_sparse = {0, 2, 4, -1};
  return spec;
}

// Expect check() to throw std::invalid_argument mentioning every text.
template <typename Check, typename... Texts>
void expect_error(Check &&check, const Texts &...texts) {
  const std::vector<std::string> expected{std::string(texts)...};
  try {
    check();
    ADD_FAILURE() << "expected: " << expected.front();
  } catch (const std::invalid_argument &e) {
    for (const auto &text : expected)
      EXPECT_NE(std::string(e.what()).find(text), std::string::npos)
          << e.what();
  }
}

// The first row of each round in an R-round shot, and the shot's row count
// at index R, from the expanded chain's to_seam bands. The total is checked
// against the closed model.
std::vector<std::size_t> expanded_row_offsets(dem_chunks_spec spec,
                                              std::size_t R) {
  std::vector<std::size_t> offsets(R + 1, 0);
  spec.num_rounds = R;
  const auto chunks = dem_chunks_from_spec(spec);
  for (std::size_t r = 0; r < R; ++r)
    offsets[r + 1] = offsets[r] +
                     chunks[r].get_seam(spec.seam.to_seam).num_rows() +
                     chunks[r].num_interior_rows();
  EXPECT_EQ(offsets[R], dem_close_all(chunks).num_detectors());
  return offsets;
}

// Phases, chunks and offsets agree with the expanded shot for every length.
TEST(ExperimentTemplate, MatchesExpandedShot) {
  for (const auto &spec :
       {rep5_spec(), arbitrary_memory_spec(5), multi_terminal_memory_spec(5, 3),
        repeating_only_spec(), narrow_readout_spec()}) {
    const experiment_template tmpl(spec);
    EXPECT_TRUE(tmpl.repeats());
    EXPECT_EQ(tmpl.max_span(), 1u);
    for (auto R = tmpl.min_rounds(); R <= 12; ++R) {
      auto fixed = spec;
      SCOPED_TRACE("R=" + std::to_string(R));
      fixed.num_rounds = R;
      const auto sequence = fixed.phase_sequence();
      const auto rows = expanded_row_offsets(spec, R);
      const auto columns =
          dem_chunks_to_fault_offsets(dem_chunks_from_spec(fixed));
      for (std::size_t r = 0; r <= R; ++r) {
        EXPECT_EQ(tmpl.row_offset(r, R), rows[r]);
        EXPECT_EQ(tmpl.column_offset(r, R), columns[r]);
        if (r == R)
          continue;
        EXPECT_TRUE(tmpl.phase(r, R) == sequence[r]);
        EXPECT_EQ(tmpl.chunk(r, R).has_seam(spec.seam.from_seam), r + 1 < R);
      }
      // Rounds are [0, R); offsets also take R, the shot's end.
      EXPECT_THROW(tmpl.phase(R, R), std::invalid_argument);
      EXPECT_THROW(tmpl.chunk(R, R), std::invalid_argument);
      EXPECT_THROW(tmpl.row_offset(R + 1, R), std::invalid_argument);
      EXPECT_THROW(tmpl.column_offset(R + 1, R), std::invalid_argument);
      EXPECT_THROW(tmpl.measurement_offset(R + 1, R), std::invalid_argument);
    } // end - for(R)
  } // end - for(spec)
} // end - TEST(ExperimentTemplate, MatchesExpandedShot)

// Prefix, suffix and minimum lengths, and the span of a fault in rounds.
TEST(ExperimentTemplate, ReportsItsShape) {
  const experiment_template tail(multi_terminal_memory_spec(5, 3));
  const experiment_template bare(repeating_only_spec());
  EXPECT_EQ(tail.prefix_rounds(), 1u);
  EXPECT_EQ(tail.suffix_rounds(), 3u);
  EXPECT_EQ(tail.min_rounds(), 5u);
  EXPECT_EQ(tail.num_observables(), 1u);
  EXPECT_THROW(tail.row_offset(0, 4), std::invalid_argument);
  EXPECT_EQ(bare.prefix_rounds() + bare.suffix_rounds(), 0u);
  EXPECT_EQ(bare.min_rounds(), 2u);
  EXPECT_EQ(experiment_template(single_round_spec()).max_span(), 0u);
  // A fault that flips only the next round's detectors still reaches it.
  EXPECT_EQ(experiment_template(next_only_spec()).max_span(), 1u);
}

// A phase no connection names is not part of any shot, so it is neither
// built nor checked: one of another width, without D_sparse, whose faults
// reach the next round changes neither the checks nor max_span.
TEST(ExperimentTemplate, IgnoresPhasesTheChainDoesNotUse) {
  auto spec = single_round_spec();
  auto spare = spec.phases.at(1);
  spare.id = phase_id::from_name("spare");
  spare.spec.seam_specs = {{seam_name::prev_round, {{0, -1, 1, -1}, {}}},
                           {seam_name::next_round, {{0, -1, 1, -1}, {}}}};
  spec.phases.push_back(spare);
  const experiment_template tmpl(spec);
  const experiment_template plain(single_round_spec());
  EXPECT_EQ(tmpl.max_span(), 0u);
  EXPECT_EQ(tmpl.min_rounds(), plain.min_rounds());
  EXPECT_EQ(tmpl.row_offset(6, 6), plain.row_offset(6, 6));
}

// A spec without a repeating phase supports exactly its own length.
TEST(ExperimentTemplate, LinearChainHasOneLength) {
  const experiment_template tmpl(linear_spec());
  const auto sequence = linear_spec().phase_sequence();
  const auto rows = expanded_row_offsets(linear_spec(), 3);
  EXPECT_FALSE(tmpl.repeats());
  EXPECT_EQ(tmpl.min_rounds(), 3u);
  for (std::size_t r = 0; r < 3; ++r) {
    EXPECT_TRUE(tmpl.phase(r, 3) == sequence[r]);
    EXPECT_EQ(tmpl.row_offset(r, 3), rows[r]);
  }
  expect_error([&] { tmpl.phase(0, 4); }, "only 3-round shots");
}

// A spec that cannot be expanded is rejected up front, not on first use.
TEST(ExperimentTemplate, RejectsSpecsItCannotExpand) {
  auto missing = rep5_spec();
  missing.connections.push_back(
      {phase_name::dem_final, phase_id::from_name("absent")});
  // Three phases need at least three rounds.
  expect_error([] { experiment_template{rep5_spec(2)}; }, "num_rounds 2");
  expect_error([&] { experiment_template{missing}; }, "'absent'");
}

// A phase graph does not say which phase each round of a shot is, so the
// template refuses it, with or without a round count.
TEST(ExperimentTemplate, RefusesAPhaseGraph) {
  auto fixed = readout_graph_spec();
  fixed.num_rounds = 7;
  for (const auto &spec : {readout_graph_spec(), fixed})
    expect_error([&] { experiment_template{spec}; },
                 "dem_chunks_spec: a phase graph (phase 'bulk' leads to more "
                 "than one phase) needs round tags");
}

// Measurement offsets follow each phase's width in the stream, the readout
// map is the last phase's, and only the last suffix phase may differ from
// bulk in width. Without D_sparse a round measures one bit per detector,
// the memory convention, whatever a declared count says.
TEST(ExperimentTemplate, MeasurementWidthsAndReadout) {
  const experiment_template tmpl(wide_readout_spec());
  const experiment_template plain(arbitrary_memory_spec(5));
  auto tail = multi_terminal_memory_spec(5, 2);
  for (auto R = tmpl.min_rounds(); R <= 8; ++R) {
    EXPECT_EQ(tmpl.measurement_offset(R - 1, R), 4 * (R - 1));
    EXPECT_EQ(tmpl.measurement_offset(R, R), 4 * (R - 1) + 5);
  }
  EXPECT_EQ(tmpl.readout(), (std::vector<std::int64_t>{0, 2, 4, -1}));
  EXPECT_TRUE(plain.readout().empty());
  for (auto spec : {arbitrary_memory_spec(5), rep5_spec()}) {
    spec.measurements_per_round = 7;
    const experiment_template counted(spec);
    for (std::size_t r = 0; r <= 5; ++r)
      EXPECT_EQ(counted.measurement_offset(r, 5), counted.row_offset(r, 5));
  }

  // A surface-code memory has two suffix phases: a bulk-width round, then a
  // wider readout. Only the readout, which FINAL identifies, may differ.
  phase_of(tail, phase_name::dem_final).num_measurements = 5;
  EXPECT_EQ(experiment_template(tail).measurement_offset(5, 5), 21u);
  phase_of(tail, phase_id::from_name("terminal0")).num_measurements = 5;
  expect_error([&] { experiment_template{tail}; }, "precedes FINAL");
} // end - TEST(ExperimentTemplate, MeasurementWidthsAndReadout)

// Without D_sparse, detector k of a round differences measurement k of that
// round and of the one before, so every round needs the same detectors, as
// the whole-shot map dem_chunks_to_d_sparse() requires. A wider round would
// read its own measurements as the previous round's, and a narrower one
// leaves the whole-shot map undefined. With D_sparse rows both are fine.
TEST(ExperimentTemplate, MemoryConventionNeedsUniformRounds) {
  auto widening = widening_spec(false);
  auto narrowing = narrow_readout_spec();
  for (auto &phase : narrowing.phases) {
    phase.spec.D_sparse.clear();
    phase.spec.num_measurements.reset();
  }
  widening.num_rounds = 6;
  narrowing.num_rounds = 6;
  expect_error([&] { experiment_template{widening}; },
               "experiment_template: without D_sparse rows",
               "phase 'init' has 2 detectors a round, but its outgoing seam "
               "reaches 4");
  EXPECT_THROW(dem_chunks_to_d_sparse(widening), std::invalid_argument);
  expect_error([&] { experiment_template{narrowing}; },
               "experiment_template: without D_sparse rows");
  EXPECT_THROW(dem_chunks_to_d_sparse(narrowing), std::invalid_argument);
  EXPECT_NO_THROW(experiment_template{widening_spec(true)});
  EXPECT_NO_THROW(experiment_template{narrow_readout_spec()});
} // end - TEST(ExperimentTemplate, MemoryConventionNeedsUniformRounds)

// ---------------------------------------------------------------------------
// Decoding windows
// ---------------------------------------------------------------------------

// Every layer of every layout the window tests sweep.
std::vector<window_request> sweep_requests() {
  std::vector<window_request> all;
  for (const auto &[c_a, b, c_b] : std::vector<std::array<std::int64_t, 3>>{
           {1, 1, 1}, {2, 1, 3}, {3, 2, 2}, {2, 3, 1}}) {
    const auto layers = layered(c_a, b, c_b);
    all.push_back(layers.a);
    all.push_back(layers.b);
  }
  all.push_back(sliding(2, 5));
  return all;
}

// The closed model of a whole R-round shot, and where each round's rows and
// each chunk's columns start in it, built without the template.
struct whole_shot {
  std::size_t rounds = 0;
  detector_error_model model;
  std::vector<std::size_t> row;
  std::vector<std::size_t> column;
};

// Expands spec to R rounds and closes it.
whole_shot make_whole_shot(dem_chunks_spec spec, std::size_t R) {
  whole_shot s;
  spec.num_rounds = R;
  const auto chunks = dem_chunks_from_spec(spec);
  s.rounds = R;
  s.model = dem_close_all(chunks);
  s.row = expanded_row_offsets(spec, R);
  s.column = dem_chunks_to_fault_offsets(chunks);
  return s;
}

// Entries (r, c) of the shot's H, for rows and columns given as lists.
std::vector<std::vector<uint8_t>> h_block(const whole_shot &s,
                                          const std::vector<std::size_t> &rows,
                                          std::size_t col_begin,
                                          std::size_t col_end) {
  std::vector<std::vector<uint8_t>> out;
  for (const auto r : rows) {
    auto &line = out.emplace_back();
    for (auto c = col_begin; c < col_end; ++c)
      line.push_back(s.model.detector_error_matrix.at({r, c}));
  }
  return out;
}

// The window's model as dense matrices, H padded with the logical-error
// columns it leaves out.
detector_error_model dense(const decoding_window &w) {
  return dense_model(w.model);
}

// Entries of the window model's H, for its rows and columns [begin, end).
std::vector<std::vector<uint8_t>>
window_h(const decoding_window &w, std::size_t col_begin, std::size_t col_end) {
  std::vector<std::vector<uint8_t>> out;
  const auto model = dense(w);
  const auto &h = model.detector_error_matrix;
  for (std::size_t r = 0; r < h.shape()[0]; ++r) {
    auto &line = out.emplace_back();
    for (auto c = col_begin; c < col_end; ++c)
      line.push_back(h.at({r, c}));
  }
  return out;
}

// The shot rows of rounds [begin, end).
std::vector<std::size_t> rows_of(const whole_shot &s, round_range rounds) {
  std::vector<std::size_t> out;
  for (auto r = s.row[rounds.begin]; r < s.row[rounds.end]; ++r)
    out.push_back(r);
  return out;
}

// Each window of every layer, for every shot length, has the shot's rows,
// imports and fault columns, and commits exactly its commit zone's chunks.
TEST(DecodingWindow, MatchesTheWholeShot) {
  for (const auto &spec :
       {rep5_spec(), arbitrary_memory_spec(5), multi_terminal_memory_spec(5, 3),
        narrow_readout_spec()}) {
    const auto tmpl = std::make_shared<const experiment_template>(spec);
    for (auto R = tmpl->min_rounds(); R <= 40; ++R) {
      const auto shot = make_whole_shot(spec, R);
      SCOPED_TRACE("R=" + std::to_string(R));
      for (const auto &request : sweep_requests()) {
        const auto instances = window_instances(request, R);
        for (auto k = instances.begin; k < instances.end; ++k) {
          const auto w = window_from_dem_chunks(tmpl, request, k, R);
          const auto model = dense(w);
          auto rows = rows_of(shot, w.rounds);
          const auto imports = rows_of(shot, w.output.imports);
          SCOPED_TRACE("k=" + std::to_string(k));
          rows.insert(rows.end(), imports.begin(), imports.end());
          ASSERT_EQ(w.num_own_rows + imports.size(), rows.size());
          ASSERT_EQ(w.num_fault_columns,
                    shot.column[w.rounds.end] - shot.column[w.rounds.begin]);
          EXPECT_EQ(window_h(w, 0, w.num_fault_columns),
                    h_block(shot, rows, shot.column[w.rounds.begin],
                            shot.column[w.rounds.end]));
          for (std::size_t c = 0; c < w.num_fault_columns; ++c) {
            const auto shot_c = shot.column[w.rounds.begin] + c;
            EXPECT_EQ(w.model.priors[c], shot.model.error_rates[shot_c]);
            for (std::size_t o = 0; o < tmpl->num_observables(); ++o)
              EXPECT_EQ(model.observables_flips_matrix.at({o, c}),
                        shot.model.observables_flips_matrix.at({o, shot_c}));
          }
          EXPECT_EQ(w.commit_columns.begin,
                    shot.column[w.commit.begin] - shot.column[w.rounds.begin]);
          EXPECT_EQ(w.commit_columns.end,
                    shot.column[w.commit.end] - shot.column[w.rounds.begin]);
        } // end - for(k)
      } // end - for(request)
    } // end - for(R)
  } // end - for(spec)
} // end - TEST(DecodingWindow, MatchesTheWholeShot)

// The A and B commit zones tile every shot exactly once.
TEST(DecodingWindow, CommitZonesTileEveryShot) {
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  const auto layers = layered(2, 2, 3);
  for (std::size_t R = 3; R <= 30; ++R) {
    std::vector<int> covered(R, 0);
    for (const auto &request : {layers.a, layers.b}) {
      const auto instances = window_instances(request, R);
      for (auto k = instances.begin; k < instances.end; ++k) {
        const auto w = window_from_dem_chunks(tmpl, request, k, R);
        EXPECT_FALSE(w.commit.empty());
        for (auto r = w.commit.begin; r < w.commit.end; ++r)
          ++covered[r];
      }
    }
    EXPECT_EQ(covered, std::vector<int>(R, 1)) << "R=" << R;
  } // end - for(R)
}

// An open input adds one virtual-outcome column per seam detector, then one
// logical-error column per observable, all with the port's prior and never
// committed. The inner decoder sees only the virtual-outcome columns.
TEST(DecodingWindow, OpenInputAddsBoundaryColumns) {
  const auto spec = narrow_readout_spec();
  const auto tmpl = std::make_shared<const experiment_template>(spec);
  const auto a = layered(2, 2, 3).a;
  const std::size_t R = 12;
  const auto w = window_from_dem_chunks(tmpl, a, 1, R);
  const auto model = dense(w);
  const auto &h = model.detector_error_matrix;
  const auto &o = model.observables_flips_matrix;
  const auto first = w.num_fault_columns;
  const auto seam = tmpl->row_offset(w.rounds.begin + 1, R) -
                    tmpl->row_offset(w.rounds.begin, R);
  ASSERT_TRUE(w.input.exists);
  ASSERT_EQ(w.num_virtual_outcome_columns, seam);
  ASSERT_EQ(w.num_logical_error_columns, tmpl->num_observables());
  ASSERT_EQ(h.shape()[1], first + seam + tmpl->num_observables());
  EXPECT_EQ(w.num_decoder_columns(), first + seam);
  for (std::size_t j = 0; j < seam; ++j)
    for (std::size_t r = 0; r < h.shape()[0]; ++r) {
      EXPECT_EQ(h.at({r, first + j}), r == j ? 1 : 0);
      for (std::size_t i = 0; i < o.shape()[0]; ++i)
        EXPECT_EQ(o.at({i, first + j}), 0);
    }
  for (std::size_t i = 0; i < tmpl->num_observables(); ++i) {
    const auto c = first + seam + i;
    for (std::size_t r = 0; r < h.shape()[0]; ++r)
      EXPECT_EQ(h.at({r, c}), 0);
    for (std::size_t j = 0; j < o.shape()[0]; ++j)
      EXPECT_EQ(o.at({j, c}), j == i ? 1 : 0);
  }
  for (auto c = first; c < h.shape()[1]; ++c)
    EXPECT_EQ(w.model.priors[c], 0.01);
  EXPECT_LE(w.commit_columns.end, first);
} // end - TEST(DecodingWindow, OpenInputAddsBoundaryColumns)

// A window's chain through the chunk adapter that presents dem_chunks as
// EDEMs, written from its equations as sorted column lists. With to-seam
// rows P, interior rows I, from-seam rows N and observable rows O, chunk r
// is D = [P; I] F + [Id; 0] V_in, V_out = N F and L_out = L_in + O F, and
// wiring chunk r's output to chunk r + 1's input gives
// D_(r+1) = P_(r+1) F_(r+1) + N_r F_r. The chain has an input code block
// when its input is open, and none at round 0. Template chunks have no
// interior rows, so [P; I] is P.
struct adapter_chain {
  std::vector<std::vector<std::size_t>> d_from_f; ///< Per row: fault columns
  std::vector<std::vector<std::size_t>> d_from_v; ///< Per row: V_in entries
  std::vector<std::vector<std::size_t>> l_from_f; ///< Per observable
  std::size_t num_v_in = 0;
};

// Reads each chunk's P, N and O bands; fault columns count from the first
// chunk's.
adapter_chain chunk_adapter(const experiment_template &t, round_range rounds,
                            bool input_block, std::size_t R) {
  adapter_chain out;
  std::vector<std::vector<std::size_t>> incoming;
  std::size_t first = 0;
  const auto &seam = t.spec().seam;
  out.l_from_f.resize(t.num_observables());
  for (auto r = rounds.begin; r < rounds.end; ++r) {
    const auto &chunk = t.chunk(r, R);
    const auto h = chunk.H.to_nested_csr();
    const auto o = chunk.O.to_nested_csr();
    const auto &p = chunk.get_seam(seam.to_seam);
    std::vector<std::vector<std::size_t>> outgoing;
    EXPECT_EQ(chunk.num_interior_rows(), 0u);
    for (auto i = p.row_begin; i < p.row_end; ++i) {
      const auto j = i - p.row_begin;
      auto &row = out.d_from_f.emplace_back();
      auto &v = out.d_from_v.emplace_back();
      for (const auto c : h[i])
        row.push_back(first + c);
      if (r > rounds.begin)
        row.insert(row.end(), incoming[j].begin(), incoming[j].end());
      if (r == rounds.begin && input_block)
        v.push_back(j);
      std::sort(row.begin(), row.end());
    }
    if (r == rounds.begin && input_block)
      out.num_v_in = p.row_end - p.row_begin;
    if (chunk.has_seam(seam.from_seam)) {
      const auto &n = chunk.get_seam(seam.from_seam);
      for (auto i = n.row_begin; i < n.row_end; ++i) {
        auto &row = outgoing.emplace_back();
        for (const auto c : h[i])
          row.push_back(first + c);
      }
    }
    for (std::size_t i = 0; i < o.size(); ++i)
      for (const auto c : o[i])
        out.l_from_f[i].push_back(first + c);
    incoming = std::move(outgoing);
    first += chunk.num_faults();
  } // end - for(r)
  return out;
} // end - chunk_adapter()

// The columns in [begin, end) where row r of a dense matrix is set,
// counted from begin.
std::vector<std::size_t> row_columns(const cudaqx::tensor<uint8_t> &m,
                                     std::size_t r, std::size_t begin,
                                     std::size_t end) {
  std::vector<std::size_t> out;
  for (auto c = begin; c < end; ++c)
    if (m.at({r, c}))
      out.push_back(c - begin);
  return out;
}

// Adapter equivalence, for every variant of every layer the window tests
// sweep: the open input's boundary columns are the adapter's input code
// block, V_in through an identity onto the first round's rows and L_in
// straight to L_out, and the window's O over its fault columns is the
// chain's F -> L_out block, the frame update. Own rows match D over the
// fault columns too.
TEST(DecodingWindow, MatchesTheChunkAdapter) {
  for (const auto &spec :
       {rep5_spec(), arbitrary_memory_spec(5), multi_terminal_memory_spec(5, 3),
        narrow_readout_spec()}) {
    const auto tmpl = std::make_shared<const experiment_template>(spec);
    const auto K = tmpl->num_observables();
    for (auto R = tmpl->min_rounds(); R <= 25; ++R) {
      SCOPED_TRACE("R=" + std::to_string(R));
      for (const auto &request : sweep_requests()) {
        const auto instances = window_instances(request, R);
        for (auto k = instances.begin; k < instances.end; ++k) {
          const auto w = window_from_dem_chunks(tmpl, request, k, R);
          // Truncation has no adapter counterpart; the sweep has none.
          const bool block =
              w.input.exists && w.input.disposition == port_disposition::open;
          ASSERT_EQ(w.num_crossing_columns, 0u);
          const auto adapter = chunk_adapter(*tmpl, w.rounds, block, R);
          const auto model = dense(w);
          const auto &h = model.detector_error_matrix;
          const auto &o = model.observables_flips_matrix;
          const auto F = w.num_fault_columns;
          const auto V = w.num_virtual_outcome_columns;
          SCOPED_TRACE("k=" + std::to_string(k));
          ASSERT_EQ(w.num_own_rows, adapter.d_from_f.size());
          ASSERT_EQ(V, adapter.num_v_in);
          ASSERT_EQ(w.num_logical_error_columns, block ? K : 0);
          for (std::size_t r = 0; r < w.num_own_rows; ++r) {
            EXPECT_EQ(row_columns(h, r, 0, F), adapter.d_from_f[r]) << r;
            EXPECT_EQ(row_columns(h, r, F, F + V), adapter.d_from_v[r]) << r;
          }
          for (std::size_t r = 0; r < h.shape()[0]; ++r)
            EXPECT_TRUE(row_columns(h, r, F + V, h.shape()[1]).empty());
          for (std::size_t i = 0; i < K; ++i) {
            EXPECT_EQ(row_columns(o, i, 0, F), adapter.l_from_f[i]) << i;
            EXPECT_EQ(row_columns(o, i, F, h.shape()[1]),
                      block ? std::vector<std::size_t>{V + i}
                            : std::vector<std::size_t>{});
          }
        } // end - for(k)
      } // end - for(request)
    } // end - for(R)
  } // end - for(spec)
} // end - TEST(DecodingWindow, MatchesTheChunkAdapter)

// A closed input adds no columns: the previous chunk's straddlers arrive as
// deltas. An open output keeps the last chunk's straddlers with their outside
// rows omitted. Together they are get_pcm_for_rounds() without the start
// straddlers and with the end ones; a window ending at R has no end
// straddlers, and there the oracle's end flag would also take start ones.
TEST(DecodingWindow, ClosedInputAndOpenOutputMatchGetPcmForRounds) {
  const auto spec = arbitrary_memory_spec(5);
  const auto tmpl = std::make_shared<const experiment_template>(spec);
  const std::size_t R = 15;
  const auto shot = make_whole_shot(spec, R);
  const auto request = sliding(2, 5);
  const auto instances = window_instances(request, R);
  for (auto k = instances.begin; k < instances.end; ++k) {
    const auto w = window_from_dem_chunks(tmpl, request, k, R);
    const auto model = dense(w);
    const auto [pcm, first, last] = get_pcm_for_rounds(
        shot.model.detector_error_matrix, rep5_checks, w.rounds.begin,
        w.rounds.end - 1, false, w.output.exists);
    SCOPED_TRACE("k=" + std::to_string(k));
    EXPECT_EQ(w.num_virtual_outcome_columns + w.num_logical_error_columns, 0u);
    ASSERT_EQ(pcm.shape()[1], w.num_fault_columns);
    for (std::size_t r = 0; r < pcm.shape()[0]; ++r)
      for (std::size_t c = 0; c < pcm.shape()[1]; ++c)
        EXPECT_EQ(pcm.at({r, c}), model.detector_error_matrix.at({r, c}));
  } // end - for(k)
} // end - TEST(DecodingWindow, ClosedInputAndOpenOutputMatchGetPcmForRounds)

// A closed output imports M rounds past its wire by default, or the named
// rounds, against the window's own columns; the shot's ends are physical
// edges, not ports.
TEST(DecodingWindow, PortsAtTheShotEdgesAreNotPorts) {
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  auto b = layered(2, 2, 3).b;
  const std::size_t R = 12;
  const auto inner = window_from_dem_chunks(tmpl, b, 2, R);
  const auto a = layered(2, 2, 3).a;
  const auto first = window_from_dem_chunks(tmpl, a, 0, R);
  ASSERT_TRUE(inner.output.exists);
  EXPECT_EQ(inner.output.imports,
            (round_range{inner.rounds.end, inner.rounds.end + 1}));
  b.output.imports = round_range{3, 5};
  EXPECT_EQ(window_from_dem_chunks(tmpl, b, 2, R).output.imports,
            (round_range{inner.rounds.end, inner.rounds.end + 2}));

  // A[0] starts at round 0: no input port, so no boundary columns.
  EXPECT_FALSE(first.input.exists);
  EXPECT_EQ(first.num_virtual_outcome_columns, 0u);
  // In a 10-round shot the last B window ends at R: no output port, so no
  // imports.
  const auto instances = window_instances(b, 10);
  const auto last = window_from_dem_chunks(tmpl, b, instances.end - 1, 10);
  EXPECT_EQ(last.rounds.end, 10);
  EXPECT_FALSE(last.output.exists);
  EXPECT_TRUE(last.output.imports.empty());
} // end - TEST(DecodingWindow, PortsAtTheShotEdgesAreNotPorts)

// One detector per round: a measurement fault flips its round and the next,
// and a data fault only its own.
dem_chunks_spec one_check_spec() {
  auto spec = arbitrary_memory_spec(5);
  for (auto &phase : spec.phases) {
    const bool last = phase.id == phase_name::dem_final;
    phase.spec.H_sparse.clear();
    phase.spec.num_faults = last ? 1 : 2;
    phase.spec.O_sparse = {0, -1};
    phase.spec.error_rates.assign(phase.spec.num_faults, 0.01);
    phase.spec.seam_specs = {{seam_name::prev_round,
                              {last ? std::vector<std::int64_t>{0, -1}
                                    : std::vector<std::int64_t>{0, 1, -1},
                               {}}}};
    if (!last)
      phase.spec.seam_specs.push_back({seam_name::next_round, {{0, -1}, {}}});
  }
  return spec;
} // end - one_check_spec()

// The window spec's nine-SEC example. SEC i is round i; layer A buffers SEC
// 1-3 and 7-9 around commit SEC 4-6. With detectors 3, 4, 6 and 7 firing and
// e_3 = e_6 = 1, commitment keeps only e_6; the forward delta over 7-9 is
// [1, 0, 0] and the backward residual over 4-6 is [1, 0, 0].
TEST(DecodingWindow, NineSecExample) {
  const auto tmpl =
      std::make_shared<const experiment_template>(one_check_spec());
  const std::size_t R = 11;
  window_request a;
  a.period = 12;
  a.commit = round_range{4, 7};
  a.buffers = {{1, 4}, {7, 10}};
  a.input = {port_disposition::open, 0.01};
  a.output = {port_disposition::open, std::nullopt};
  a.sends = {{"to_b", send_mode::delta, {{7, 10}}},
             {"to_prev_b", send_mode::residual, {{4, 7}}}};
  const auto w = window_from_dem_chunks(tmpl, a, 0, R);
  ASSERT_EQ(w.rounds, (round_range{1, 10}));
  ASSERT_EQ(w.num_own_rows, 9u);
  // Each chunk has a measurement fault (column 0) and a data fault.
  const auto meas = [&](std::int64_t sec) {
    return static_cast<std::size_t>(2 * (sec - w.rounds.begin));
  };
  EXPECT_LT(meas(3), w.commit_columns.begin);
  EXPECT_GE(meas(6), w.commit_columns.begin);
  EXPECT_LT(meas(6), w.commit_columns.end);

  std::vector<uint8_t> d(w.model.h.num_rows(), 0);
  std::vector<uint8_t> e(w.model.o.num_cols(), 0);
  for (const std::int64_t sec : {3, 4, 6, 7})
    d[sec - w.rounds.begin] = 1;
  e[meas(3)] = e[meas(6)] = 1;
  const auto out = commit_window(w, d, e);
  std::vector<uint8_t> kept(e.size(), 0);
  kept[meas(6)] = 1;
  EXPECT_EQ(out.committed, kept);
  ASSERT_EQ(out.sends.size(), 2u);
  EXPECT_EQ(out.sends[0], (std::vector<uint8_t>{1, 0, 0}));
  EXPECT_EQ(out.sends[1], (std::vector<uint8_t>{1, 0, 0}));
  EXPECT_EQ(out.frame, (std::vector<uint8_t>{1}));
} // end - TEST(DecodingWindow, NineSecExample)

// Each delta is the shot's H on the send's rows times the committed faults,
// and each residual adds the window's detectors. Sends may overlap, and may
// cover rows no commit fault flips.
TEST(DecodingWindow, SendsMatchTheWholeShot) {
  const auto spec = arbitrary_memory_spec(5);
  const auto tmpl = std::make_shared<const experiment_template>(spec);
  const std::size_t R = 14;
  const auto shot = make_whole_shot(spec, R);
  auto a = layered(3, 2, 3).a;
  std::mt19937 rng(7);
  a.sends.push_back({"wide", send_mode::delta, {{-2, 5}}});
  a.sends.push_back({"far", send_mode::residual, {{-2, -1}, {4, 5}}});
  const auto instances = window_instances(a, R);
  for (auto k = instances.begin; k < instances.end; ++k) {
    const auto w = window_from_dem_chunks(tmpl, a, k, R);
    const auto model = dense(w);
    const auto &h = model.detector_error_matrix;
    std::vector<uint8_t> d(h.shape()[0]);
    std::vector<uint8_t> e(h.shape()[1]);
    SCOPED_TRACE("k=" + std::to_string(k));
    for (auto &bit : d)
      bit = rng() & 1;
    for (auto &bit : e)
      bit = rng() & 1;
    const auto out = commit_window(w, d, e);
    ASSERT_EQ(out.sends.size(), w.sends.size());
    for (std::size_t s = 0; s < w.sends.size(); ++s) {
      const auto &send = w.sends[s];
      ASSERT_EQ(out.sends[s].size(), send.rows.size());
      for (std::size_t i = 0; i < send.rows.size(); ++i) {
        const auto row = shot.row[w.rounds.begin] + send.rows[i];
        uint8_t delta = 0;
        for (auto c = w.commit_columns.begin; c < w.commit_columns.end; ++c)
          delta ^= shot.model.detector_error_matrix.at(
                       {row, shot.column[w.rounds.begin] + c}) &
                   e[c];
        const uint8_t want = send.mode == send_mode::residual
                                 ? (d[send.rows[i]] ^ delta)
                                 : delta;
        EXPECT_EQ(out.sends[s][i], want) << send.id << " row " << i;
      }
    } // end - for(s)
    // The default sends cover the first M rounds of a zone, clipped.
    EXPECT_EQ(w.sends[0].id, "forward");
    EXPECT_EQ(w.sends[1].id, "backward");
    EXPECT_EQ(w.sends[1].rounds,
              (std::vector<round_range>{{w.commit.begin, w.commit.begin + 1}}));
  } // end - for(k)
} // end - TEST(DecodingWindow, SendsMatchTheWholeShot)

// Applies an affine map to an input vector over GF(2).
std::vector<uint8_t> apply_map(const affine_map &map,
                               const std::vector<uint8_t> &input) {
  std::vector<uint8_t> out = map.offset;
  const auto rows = map.matrix.to_nested_csr();
  for (std::size_t r = 0; r < rows.size(); ++r)
    for (const auto c : rows[r])
      out[r] ^= input[c];
  return out;
}

// m2d applied to a shot's measurements gives the shot's detectors on the
// window's own rows, then the virtual outcomes on the commit zone's outgoing
// wire and on the output port, with or without explicit D rows, and across
// rounds that widen or narrow.
TEST(DecodingWindow, M2dMatchesTheWholeShot) {
  std::mt19937 rng(11);
  for (const auto &spec :
       {arbitrary_memory_spec(5, true), wide_readout_spec(), rep5_spec(),
        narrow_readout_spec(), widening_spec(true)}) {
    const auto tmpl = std::make_shared<const experiment_template>(spec);
    for (std::size_t R = tmpl->min_rounds(); R <= 16; ++R) {
      auto fixed = spec;
      fixed.num_rounds = R;
      const auto d_rows = dem_chunks_to_d_sparse(fixed);
      const auto shot = make_whole_shot(spec, R);
      // Without explicit D, each round measures its detectors.
      const auto moff = [&](std::int64_t r) {
        return spec.has_D_sparse() ? tmpl->measurement_offset(r, R)
                                   : shot.row[r];
      };
      std::vector<uint8_t> m(moff(R));
      for (auto &bit : m)
        bit = rng() & 1;
      for (const auto &request : sweep_requests()) {
        const auto instances = window_instances(request, R);
        for (auto k = instances.begin; k < instances.end; ++k) {
          const auto w = window_from_dem_chunks(tmpl, request, k, R);
          const auto s = w.rounds.begin;
          const auto e = w.rounds.end;
          std::vector<uint8_t> input;
          SCOPED_TRACE("R=" + std::to_string(R) + " k=" + std::to_string(k));
          if (s > 0)
            input.assign(m.begin() + moff(s - 1), m.begin() + moff(s));
          ASSERT_EQ(input.size(), w.num_virtual_outcomes);
          input.insert(input.end(), m.begin() + moff(s), m.begin() + moff(e));
          const auto out = apply_map(w.m2d, input);
          std::vector<uint8_t> want;
          for (auto row = shot.row[s]; row < shot.row[e]; ++row) {
            uint8_t bit = 0;
            for (const auto c : d_rows[row])
              bit ^= m[c];
            want.push_back(bit);
          }
          // The wire after round r - 1 carries round r - 1's measurements:
          // first the commit zone's outgoing wire, unless it is the shot's
          // end, then the output port's wire if it is another one.
          std::vector<std::int64_t> wires;
          if (w.commit.end < static_cast<std::int64_t>(R))
            wires.push_back(w.commit.end);
          if (w.output.exists && e != w.commit.end)
            wires.push_back(e);
          for (const auto wire : wires)
            want.insert(want.end(), m.begin() + moff(wire - 1),
                        m.begin() + moff(wire));
          EXPECT_EQ(out, want);
        } // end - for(k)
      } // end - for(request)
    } // end - for(R)
  } // end - for(spec)
} // end - TEST(DecodingWindow, M2dMatchesTheWholeShot)

// Running v <- v_out(m, v) on one-round windows from round 0 gives every
// round's incoming virtual outcomes, as reading the previous round does.
TEST(DecodingWindow, M2dRecurrenceGivesTheIncomingVirtualOutcomes) {
  const auto spec = arbitrary_memory_spec(5, true);
  const auto tmpl = std::make_shared<const experiment_template>(spec);
  const std::size_t R = 9;
  window_request round;
  std::vector<uint8_t> m(tmpl->measurement_offset(R, R));
  std::vector<uint8_t> v;
  std::mt19937 rng(3);
  round.period = 1;
  round.commit = round_range{0, 1};
  round.input = {port_disposition::closed, std::nullopt};
  round.output = {port_disposition::open, std::nullopt};
  for (auto &bit : m)
    bit = rng() & 1;
  for (std::size_t r = 0; r + 1 < R; ++r) {
    const auto w = window_from_dem_chunks(tmpl, round, r, R);
    const auto begin = m.begin() + tmpl->measurement_offset(r, R);
    const auto end = m.begin() + tmpl->measurement_offset(r + 1, R);
    std::vector<uint8_t> input = v;
    input.insert(input.end(), begin, end);
    const auto out = apply_map(w.m2d, input);
    v.assign(out.begin() + w.num_own_rows, out.end());
    EXPECT_EQ(v, std::vector<uint8_t>(begin, end)) << "round " << r;
  }
} // end - TEST(DecodingWindow, M2dRecurrenceGivesTheIncomingVirtualOutcomes)

// m2o, when requested, reads the readout records of the last round.
TEST(DecodingWindow, M2oReadsTheReadoutRound) {
  const auto tmpl =
      std::make_shared<const experiment_template>(wide_readout_spec());
  const std::size_t R = 9;
  const auto b = layered(2, 2, 3).b;
  const auto instances = window_instances(b, R);
  const auto w = window_from_dem_chunks(tmpl, b, instances.end - 1, R, true);
  std::vector<uint8_t> m(w.num_measurements, 0);
  ASSERT_TRUE(w.m2o.has_value());
  ASSERT_EQ(w.rounds.end, static_cast<std::int64_t>(R));
  const auto readout = tmpl->measurement_offset(R - 1, R) -
                       tmpl->measurement_offset(w.rounds.begin, R);
  // The map reads records 0, 2 and 4 of the readout round.
  m[readout + 2] = 1;
  EXPECT_EQ(apply_map(*w.m2o, m), (std::vector<uint8_t>{1}));
  m[readout + 1] = 1;
  EXPECT_EQ(apply_map(*w.m2o, m), (std::vector<uint8_t>{1}));
  m[readout + 4] = 1;
  EXPECT_EQ(apply_map(*w.m2o, m), (std::vector<uint8_t>{0}));
  EXPECT_FALSE(window_from_dem_chunks(tmpl, b, 1, R).m2o.has_value());
  expect_error([&] { window_from_dem_chunks(tmpl, b, 1, R, true); },
               "readout round");
} // end - TEST(DecodingWindow, M2oReadsTheReadoutRound)

// A template that reads an observable mid-circuit has no window m2o: no
// window holding the readout round also holds the earlier reading round. The
// store builds none, and asking for one is refused.
TEST(DecodingWindow, M2oNeedsEveryReadoutOnTheLastPhase) {
  auto spec = mid_readout_spec(5);
  spec.num_rounds.reset();
  const std::size_t R = 9;
  const auto b = layered(2, 2, 3).b;
  data_artifact_store store;
  const auto context = store.add_template(spec);

  expect_error(
      [&] {
        window_from_dem_chunks(context, b, window_instances(b, R).end - 1, R,
                               true);
      },
      "m2o needs every readout map on the last phase");
  store.add_windows(context, b);
  for (const auto &[key, window] : store.find_windows(*context, b))
    EXPECT_FALSE(window->m2o.has_value());
}

// Without D_sparse the stream is detector-packed, so m2o reads the readout
// round at its detector offsets, which is what the whole-shot memory
// convention gives. A readout map past the round's detectors is rejected
// when the spec is validated, even under a wider num_measurements, so
// construction never meets one.
TEST(DecodingWindow, M2oWithoutDSparseReadsTheDetectorPackedRound) {
  auto spec = arbitrary_memory_spec(5);
  phase_of(spec, phase_name::dem_final).m2o_sparse = {0, 3, -1};
  const auto tmpl = std::make_shared<const experiment_template>(spec);
  const std::size_t R = 9;
  const auto b = layered(2, 2, 3).b;
  const auto w =
      window_from_dem_chunks(tmpl, b, window_instances(b, R).end - 1, R, true);
  const auto first = tmpl->row_offset(w.rounds.begin, R);
  const auto readout = tmpl->row_offset(R - 1, R) - first;
  std::vector<uint8_t> m(w.num_measurements, 0);
  ASSERT_TRUE(w.m2o.has_value());
  ASSERT_EQ(w.num_measurements, tmpl->row_offset(R, R) - first);
  ASSERT_EQ(readout + 4, w.num_measurements);
  m[readout] = 1;
  EXPECT_EQ(apply_map(*w.m2o, m), (std::vector<uint8_t>{1}));
  m[readout + 3] = 1;
  EXPECT_EQ(apply_map(*w.m2o, m), (std::vector<uint8_t>{0}));
  m[readout + 1] = 1;
  EXPECT_EQ(apply_map(*w.m2o, m), (std::vector<uint8_t>{0}));

  spec.measurements_per_round = 4;
  phase_of(spec, phase_name::dem_final).num_measurements = 5;
  phase_of(spec, phase_name::dem_final).m2o_sparse = {0, 4, -1};
  expect_error([&] { experiment_template{spec}; },
               "m2o_sparse reads measurement 4, past the 4 measurements its "
               "round has; without D_sparse");
} // end - TEST(DecodingWindow, M2oWithoutDSparseReadsTheDetectorPackedRound)

// The spec's invalid constructions are each rejected with their own message.
// The measurement maps index a window's measurements with 32 bits, so a
// window whose rounds hold more is rejected before any index is formed,
// rather than wrapping.
TEST(DecodingWindow, RejectsMoreMeasurementsThanTheMapsIndex) {
  auto spec = arbitrary_memory_spec(5, true);
  for (auto &phase : spec.phases)
    phase.spec.num_measurements = (std::uint64_t{1} << 32) + 1;
  const auto tmpl = std::make_shared<const experiment_template>(spec);
  expect_error([&] { window_from_dem_chunks(tmpl, layered(2, 2, 3).a, 1, 12); },
               "window_from_dem_chunks: window 1 holds",
               "measurements, more than its maps can index");
}

TEST(DecodingWindow, RejectsInvalidRequests) {
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  const auto good = layered(2, 2, 3).a;
  const auto rejects = [&](window_request request, const std::string &text) {
    expect_error([&] { window_from_dem_chunks(tmpl, request, 1, 12); }, text);
  };
  auto r = good;
  EXPECT_NO_THROW(window_from_dem_chunks(tmpl, good, 1, 12));

  r = good;
  r.period = 0;
  rejects(r, "period");
  r = good;
  r.commit.reset();
  rejects(r, "no commit zone");
  r = good;
  r.commit = round_range{1, 1};
  rejects(r, "empty");
  r = good;
  r.buffers[1] = {1, 4};
  rejects(r, "overlap");
  r = good;
  r.buffers[1] = {3, 5};
  rejects(r, "contiguous");
  r = good;
  r.input.disposition.reset();
  rejects(r, "input port has no disposition");
  r = good;
  r.output.disposition.reset();
  rejects(r, "output port has no disposition");
  for (const double prior : {0.0, 1.0, -0.5}) {
    r = good;
    r.input.prior = prior;
    rejects(r, "strictly between 0 and 1");
  }
  r = good;
  r.input.prior.reset();
  rejects(r, "needs a prior");
  r = layered(2, 2, 3).b;
  r.input.prior = 0.01;
  rejects(r, "closed input takes no prior");
  r = good;
  r.output.imports = round_range{4, 5};
  rejects(r, "open output imports nothing");
  r = layered(2, 2, 3).b;
  r.output.imports = round_range{4, 6};
  rejects(r, "start at the output wire");
  r = good;
  r.sends.push_back({"forward", std::nullopt, {}});
  rejects(r, "send 'forward' is repeated");
  r = good;
  r.sends.push_back({"extra", std::nullopt, {}});
  rejects(r, "send 'extra' needs a mode and rounds");
  r = good;
  r.sends.push_back({"twice", send_mode::delta, {{0, 2}, {1, 3}}});
  rejects(r, "send 'twice' repeats round 1");
  r = good;
  r.sends.push_back({"outside", send_mode::delta, {{3, 6}}});
  rejects(r, "send 'outside' reaches past the window");
  r = layered(2, 2, 3).b;
  r.sends = {{"forward", std::nullopt, {}}};
  rejects(r, "forward send needs a buffer zone after the commit zone");
  // Rounds and offsets lie within 2^31 of the anchor, so that the window
  // arithmetic stays within int64.
  constexpr std::int64_t far = std::int64_t{1} << 40;
  r = good;
  r.period = far;
  rejects(r, "period " + std::to_string(far) + " is beyond");
  r = good;
  r.offset = -far;
  rejects(r, "offset " + std::to_string(-far) + " is beyond");
  r = good;
  r.commit = round_range{0, far};
  r.buffers = {};
  rejects(r, "round " + std::to_string(far) + " is beyond");
  r = good;
  r.sends.push_back({"far", send_mode::delta, {{-far, 0}}});
  rejects(r, "round " + std::to_string(-far) + " is beyond");

  // Only the instances window_instances() lists exist.
  const auto instances = window_instances(good, 12);
  for (const auto k : {instances.begin - 1, instances.end})
    expect_error([&] { window_from_dem_chunks(tmpl, good, k, 12); },
                 "has no commit round");
} // end - TEST(DecodingWindow, RejectsInvalidRequests)

// ---------------------------------------------------------------------------
// Column-handling options
// ---------------------------------------------------------------------------

// Four detectors a round, per seam, with eight faults a chunk:
//   0, 1: detector 0 in both rounds, no observable (identical pair);
//   2, 3: detector 1 in both rounds; 2 flips the observable, 3 does not;
//   4, 5: detector 2; 4 also flips it in the next round, 5 does not;
//   6:    detector 3 in both rounds;
//   7:    silent: no detector, no observable.
dem_chunks_spec duplicate_columns_spec() {
  auto spec = arbitrary_memory_spec(5);
  const std::vector<std::int64_t> prev{0, 1, -1, 2, 3, -1, 4, 5, -1, 6, -1};
  const std::vector<std::int64_t> next{0, 1, -1, 2, 3, -1, 4, -1, 6, -1};
  for (auto &phase : spec.phases) {
    phase.spec.H_sparse.clear();
    phase.spec.num_faults = 8;
    phase.spec.O_sparse = {2, -1};
    phase.spec.error_rates = {0.01, 0.02, 0.03, 0.01, 0.02, 0.02, 0.02, 0.005};
    phase.spec.seam_specs = {{seam_name::prev_round, {prev, {}}}};
    if (phase.id != phase_name::dem_final)
      phase.spec.seam_specs.push_back({seam_name::next_round, {next, {}}});
  }
  return spec;
} // end - duplicate_columns_spec()

// Column c of a window's H, over its rows, and its O.
std::pair<std::vector<uint8_t>, std::vector<uint8_t>>
column_of(const decoding_window &w, std::size_t c) {
  std::pair<std::vector<uint8_t>, std::vector<uint8_t>> out;
  const auto model = dense(w);
  const auto &h = model.detector_error_matrix;
  const auto &o = model.observables_flips_matrix;
  for (std::size_t r = 0; r < h.shape()[0]; ++r)
    out.first.push_back(h.at({r, c}));
  for (std::size_t i = 0; i < o.shape()[0]; ++i)
    out.second.push_back(o.at({i, c}));
  return out;
}

// The zone of an unmerged fault column: 0 for the commit zone, else 1 plus
// the buffer's index.
std::size_t zone_of(const decoding_window &w, std::size_t column,
                    std::size_t faults_per_round) {
  const auto round =
      w.rounds.begin + static_cast<std::int64_t>(column / faults_per_round);
  if (round >= w.commit.begin && round < w.commit.end)
    return 0;
  for (std::size_t b = 0; b < w.buffers.size(); ++b)
    if (round >= w.buffers[b].begin && round < w.buffers[b].end)
      return b + 1;
  return w.buffers.size() + 1;
}

// merge_identical merges same-zone columns with identical full rows and
// observable effect, with the combined prior, and records every source with
// the most likely first. It never merges across zones, a pair that differs
// only in rows omitted at the open output, or the boundary columns.
TEST(DecodingWindowColumns, MergeIdenticalMergesWithinAZone) {
  const auto tmpl =
      std::make_shared<const experiment_template>(duplicate_columns_spec());
  auto request = layered(2, 2, 3).a;
  const std::size_t R = 14;
  const auto plain = window_from_dem_chunks(tmpl, request, 1, R);
  request.columns.merge_identical = true;
  const auto w = window_from_dem_chunks(tmpl, request, 1, R);
  std::vector<int> seen(plain.num_fault_columns, 0);
  ASSERT_EQ(w.rounds, (round_range{3, 9}));
  ASSERT_EQ(plain.num_fault_columns, 48u);
  // Per zone of two chunks: 0 and 1 merge in each chunk, and the two silent
  // columns merge, leaving 16 - 2 - 1 = 13.
  EXPECT_EQ(w.num_fault_columns, 39u);
  ASSERT_EQ(w.fault_column_sources.size(), w.num_fault_columns);
  for (std::size_t c = 0; c < w.num_fault_columns; ++c) {
    const auto &sources = w.fault_column_sources[c];
    double prior = 0.0;
    ASSERT_FALSE(sources.empty());
    for (const auto source : sources) {
      ++seen[source];
      EXPECT_EQ(column_of(w, c), column_of(plain, source)) << c;
      EXPECT_EQ(zone_of(plain, source, 8), zone_of(plain, sources[0], 8));
      EXPECT_LE(plain.model.priors[source], plain.model.priors[sources[0]]);
      prior = prior + plain.model.priors[source] -
              2 * prior * plain.model.priors[source];
    }
    EXPECT_NEAR(w.model.priors[c], prior, 1e-12);
    const bool in_commit = zone_of(plain, sources[0], 8) == 0;
    EXPECT_EQ(in_commit,
              c >= w.commit_columns.begin && c < w.commit_columns.end);
  } // end - for(c)
  EXPECT_EQ(seen, std::vector<int>(plain.num_fault_columns, 1));
  // The commit zone's first chunk: 0 and 1 merge, reported against 1.
  const auto merged = w.commit_columns.begin;
  EXPECT_EQ(w.fault_column_sources[merged], (std::vector<std::size_t>{17, 16}));
  EXPECT_NEAR(w.model.priors[merged], 0.01 + 0.02 - 2 * 0.01 * 0.02, 1e-12);
  // In the last chunk, 4 and 5 agree inside the window; round 9 differs.
  EXPECT_EQ(column_of(plain, 44), column_of(plain, 45));
  for (const auto &sources : w.fault_column_sources)
    for (const auto source : sources)
      if (source == 44)
        EXPECT_EQ(sources, (std::vector<std::size_t>{44}));
  EXPECT_EQ(w.num_virtual_outcome_columns, plain.num_virtual_outcome_columns);
  EXPECT_EQ(w.num_logical_error_columns, plain.num_logical_error_columns);
} // end - TEST(DecodingWindowColumns, MergeIdenticalMergesWithinAZone)

// Without an option, every built column is its own source.
TEST(DecodingWindowColumns, DefaultKeepsEveryColumn) {
  const auto tmpl =
      std::make_shared<const experiment_template>(duplicate_columns_spec());
  const auto w = window_from_dem_chunks(tmpl, layered(2, 2, 3).a, 1, 14);
  ASSERT_EQ(w.fault_column_sources.size(), w.num_fault_columns);
  for (std::size_t c = 0; c < w.num_fault_columns; ++c)
    EXPECT_EQ(w.fault_column_sources[c], (std::vector<std::size_t>{c}));
}

// conflicting_parallel: most_likely merges a same-zone class with identical
// full rows but different observable effects into one column with the most
// likely member's response; ties keep the first. Identical pairs stay unless
// merge_identical is also set.
TEST(DecodingWindowColumns, MostLikelyKeepsTheMoreLikelyResponse) {
  auto spec = duplicate_columns_spec();
  auto request = layered(2, 2, 3).a;
  const std::size_t R = 14;
  request.columns.conflicting_parallel = parallel_resolution::most_likely;
  const auto check = [&](const dem_chunks_spec &s, std::size_t reported,
                         double prior) {
    const auto tmpl = std::make_shared<const experiment_template>(s);
    const auto plain = window_from_dem_chunks(tmpl, layered(2, 2, 3).a, 1, R);
    const auto w = window_from_dem_chunks(tmpl, request, 1, R);
    // Each chunk's 2 and 3 become one column: 48 - 6.
    ASSERT_EQ(w.num_fault_columns, 42u);
    // The commit zone's first chunk is unmerged columns 16..23.
    const auto c = w.commit_columns.begin + 2;
    EXPECT_EQ(w.fault_column_sources[c],
              (std::vector<std::size_t>{reported, 18 + 19 - reported}));
    EXPECT_EQ(column_of(w, c), column_of(plain, reported));
    EXPECT_NEAR(w.model.priors[c], prior, 1e-12);
    EXPECT_EQ(w.fault_column_sources[w.commit_columns.begin],
              (std::vector<std::size_t>{16}));
  };
  check(spec, 18, 0.03 + 0.01 - 2 * 0.03 * 0.01);
  for (auto &phase : spec.phases)
    phase.spec.error_rates[3] = 0.03;
  check(spec, 18, 0.03 + 0.03 - 2 * 0.03 * 0.03);
  for (auto &phase : spec.phases)
    phase.spec.error_rates[3] = 0.04;
  check(spec, 19, 0.03 + 0.04 - 2 * 0.03 * 0.04);
} // end - TEST(DecodingWindowColumns, MostLikelyKeepsTheMoreLikelyResponse)

// most_likely keeps the observable effect whose faults together are most
// likely, not the single most likely fault's: faults 2 and 8 flip the
// observable at 0.01 each, about 0.0198 together, and outweigh fault 3,
// which does not, at 0.015. The merged column reports against fault 2, the
// first of the winning effect's most likely faults.
TEST(DecodingWindowColumns, MostLikelyWeighsEachEffectsFaultsTogether) {
  auto spec = duplicate_columns_spec();
  const std::vector<std::int64_t> prev{0, 1, -1, 2, 3, 8, -1, 4, 5, -1, 6, -1};
  const std::vector<std::int64_t> next{0, 1, -1, 2, 3, 8, -1, 4, -1, 6, -1};
  for (auto &phase : spec.phases) {
    auto &p = phase.spec;
    p.num_faults = 9;
    p.error_rates = {0.01, 0.02, 0.01, 0.015, 0.02, 0.02, 0.02, 0.005, 0.01};
    p.O_sparse = {2, 8, -1};
    p.seam_specs = {{seam_name::prev_round, {prev, {}}}};
    if (phase.id != phase_name::dem_final)
      p.seam_specs.push_back({seam_name::next_round, {next, {}}});
  }
  const auto tmpl = std::make_shared<const experiment_template>(spec);
  auto request = layered(2, 2, 3).a;
  request.columns.conflicting_parallel = parallel_resolution::most_likely;
  const auto plain = window_from_dem_chunks(tmpl, layered(2, 2, 3).a, 1, 14);
  const auto w = window_from_dem_chunks(tmpl, request, 1, 14);
  // The commit zone's first chunk is unmerged columns 18..26: faults 2, 3
  // and 8 of it are columns 20, 21 and 26.
  const auto merged = std::find_if(
      w.fault_column_sources.begin(), w.fault_column_sources.end(),
      [](const auto &sources) {
        return std::find(sources.begin(), sources.end(), 20) != sources.end();
      });
  ASSERT_NE(merged, w.fault_column_sources.end());
  const auto c =
      static_cast<std::size_t>(merged - w.fault_column_sources.begin());
  const double x = 0.01 + 0.01 - 2 * 0.01 * 0.01;
  EXPECT_EQ(*merged, (std::vector<std::size_t>{20, 26, 21}));
  EXPECT_EQ(column_of(w, c), column_of(plain, 20));
  EXPECT_NEAR(w.model.priors[c], x + 0.015 - 2 * x * 0.015, 1e-12);
} // end - TEST(DecodingWindowColumns,
  // MostLikelyWeighsEachEffectsFaultsTogether)

// Each commit column's first conflicting parallel column. In the commit zone
// of rounds 5 and 6, faults 2 and 3 have the same full rows, but only 2
// flips the observable; 0 and 1 are identical, which is no conflict.
// most_likely merges the pairs, and merge_identical alone does not.
TEST(DecodingWindowColumns, ParallelConflictsNameTheObservableCase) {
  const auto tmpl =
      std::make_shared<const experiment_template>(duplicate_columns_spec());
  const auto observable = parallel_conflict::observable;
  const std::vector<parallel_columns> expected{{18, 19, observable},
                                               {19, 18, observable},
                                               {26, 27, observable},
                                               {27, 26, observable}};
  auto request = layered(2, 2, 3).a;
  const auto unmerged = [](const decoding_window &w) {
    std::vector<parallel_columns> out;
    for (const auto &p : w.parallel_conflicts)
      out.push_back({w.fault_column_sources[p.commit_column].front(),
                     w.fault_column_sources[p.other_column].front(),
                     p.conflict});
    return out;
  };
  EXPECT_EQ(window_from_dem_chunks(tmpl, request, 1, 14).parallel_conflicts,
            expected);
  request.columns.merge_identical = true;
  EXPECT_EQ(unmerged(window_from_dem_chunks(tmpl, request, 1, 14)), expected);
  request.columns.conflicting_parallel = parallel_resolution::most_likely;
  EXPECT_TRUE(
      window_from_dem_chunks(tmpl, request, 1, 14).parallel_conflicts.empty());
} // end - TEST(DecodingWindowColumns, ParallelConflictsNameTheObservableCase)

// Without a trailing buffer, the commit zone ends at the open output:
// faults 4 and 5 of round 6 agree on the window's rows, but 4 also flips
// round 7's detector 2.
TEST(DecodingWindowColumns, ParallelConflictsNameRowsOutsideTheWindow) {
  const auto tmpl =
      std::make_shared<const experiment_template>(duplicate_columns_spec());
  const auto observable = parallel_conflict::observable;
  const auto outside = parallel_conflict::outside_rows;
  auto request = layered(2, 2, 3).a;
  request.buffers = {{-2, 0}};
  request.sends = {{"backward", std::nullopt, {}}};
  const auto w = window_from_dem_chunks(tmpl, request, 1, 14);
  ASSERT_EQ(w.rounds, (round_range{3, 7}));
  EXPECT_EQ(w.parallel_conflicts,
            (std::vector<parallel_columns>{{18, 19, observable},
                                           {19, 18, observable},
                                           {26, 27, observable},
                                           {27, 26, observable},
                                           {28, 29, outside},
                                           {29, 28, outside}}));
}

// boundary: truncate replaces the open input's boundary columns with the
// previous chunk's crossing faults, restricted to the window's rows, with
// their own priors and never committed: get_pcm_for_rounds() with the start
// straddlers.
TEST(DecodingWindowColumns, TruncateMatchesGetPcmForRounds) {
  const auto spec = arbitrary_memory_spec(5);
  const auto tmpl = std::make_shared<const experiment_template>(spec);
  const std::size_t R = 15;
  const auto shot = make_whole_shot(spec, R);
  auto request = layered(2, 2, 3).a;
  request.input = {port_disposition::open, std::nullopt,
                   input_boundary::truncate};
  const auto instances = window_instances(request, R);
  for (auto k = instances.begin; k < instances.end; ++k) {
    const auto w = window_from_dem_chunks(tmpl, request, k, R);
    const auto model = dense(w);
    const auto [pcm, first, last] = get_pcm_for_rounds(
        shot.model.detector_error_matrix, rep5_checks, w.rounds.begin,
        w.rounds.end - 1, true, w.output.exists);
    const auto F = w.num_fault_columns;
    const auto C = w.num_crossing_columns;
    SCOPED_TRACE("k=" + std::to_string(k));
    EXPECT_EQ(w.num_virtual_outcome_columns + w.num_logical_error_columns, 0u);
    EXPECT_EQ(C, w.rounds.begin > 0 ? 4u : 0u);
    EXPECT_EQ(w.num_decoder_columns(), F + C);
    ASSERT_EQ(pcm.shape()[1], F + C);
    // get_pcm_for_rounds() keeps shot order: the crossing columns first.
    for (std::size_t r = 0; r < pcm.shape()[0]; ++r) {
      for (std::size_t c = 0; c < C; ++c)
        EXPECT_EQ(pcm.at({r, c}), model.detector_error_matrix.at({r, F + c}));
      for (std::size_t c = 0; c < F; ++c)
        EXPECT_EQ(pcm.at({r, C + c}), model.detector_error_matrix.at({r, c}));
    }
    for (std::size_t c = 0; c < C; ++c)
      EXPECT_EQ(w.model.priors[F + c],
                shot.model.error_rates[shot.column[w.rounds.begin - 1] + c]);
    EXPECT_LE(w.commit_columns.end, F);
  } // end - for(k)
} // end - TEST(DecodingWindowColumns, TruncateMatchesGetPcmForRounds)

// Truncated crossing columns never merge, even when identical in the window.
TEST(DecodingWindowColumns, TruncatedColumnsNeverMerge) {
  const auto tmpl =
      std::make_shared<const experiment_template>(duplicate_columns_spec());
  auto request = layered(2, 2, 3).a;
  request.input = {port_disposition::open, std::nullopt,
                   input_boundary::truncate};
  request.columns.merge_identical = true;
  const auto w = window_from_dem_chunks(tmpl, request, 1, 14);
  const auto F = w.num_fault_columns;
  // Faults 0, 1, 2, 3, 4 and 6 of round 2 reach round 3; 5 and 7 do not.
  ASSERT_EQ(w.num_crossing_columns, 6u);
  EXPECT_EQ(column_of(w, F), column_of(w, F + 1));
}

// The options' own invalid combinations.
TEST(DecodingWindowColumns, RejectsInvalidOptions) {
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  auto truncated = layered(2, 2, 3).a;
  auto closed = layered(2, 2, 3).b;
  truncated.input.boundary = input_boundary::truncate;
  closed.input.boundary = input_boundary::columns;
  expect_error([&] { window_from_dem_chunks(tmpl, truncated, 1, 12); },
               "a truncated input takes no prior");
  expect_error([&] { window_from_dem_chunks(tmpl, closed, 1, 12); },
               "a closed input takes no boundary");
}

// ---------------------------------------------------------------------------
// Variants and hot-path forms
// ---------------------------------------------------------------------------

// The distinct variant keys of a layer over shots [min_rounds, end).
std::set<variant_key> keys_up_to(const experiment_template &tmpl,
                                 const window_request &request,
                                 std::size_t end) {
  std::set<variant_key> keys;
  for (auto R = tmpl.min_rounds(); R < end; ++R) {
    const auto instances = window_instances(request, R);
    for (auto k = instances.begin; k < instances.end; ++k)
      keys.insert(window_variant(tmpl, request, k, R));
  }
  return keys;
}

// The layer's keys, counted by hand for arbitrary_memory_spec (one prefix
// and one suffix round, max_span 1). A[k] (period 5, rounds [-2, 4) of its
// anchor 5k) meets the prefix only at k = 0 and the shot's end while
// R - 5k <= 5, so 1 prefix key, 5 terminal keys, 3 short-shot pairs
// (R = 3, 4, 5) and the bulk. B[k] (rounds [5k - 3, 5k), importing round 5k)
// never meets the prefix and meets the end while R - (5k - 3) <= 4: 4
// terminal keys and the bulk. Longer probes add none.
TEST(WindowVariants, CountMatchesTheLayout) {
  const experiment_template tmpl(arbitrary_memory_spec(5));
  const auto layers = layered(2, 2, 3);
  for (const auto &[request, count] :
       {std::pair{layers.a, 10u}, std::pair{layers.b, 5u}}) {
    const auto end = variant_probe_rounds(tmpl, request);
    const auto keys = keys_up_to(tmpl, request, end);
    EXPECT_EQ(keys.size(), count);
    EXPECT_EQ(keys_up_to(tmpl, request, end + 50), keys);
    EXPECT_EQ(keys.count(variant_key{}), 1u);
  }
}

// Windows with equal keys are the same problem up to a shift of rounds. A
// key from bounds found once is the key window_variant() finds.
TEST(WindowVariants, EqualKeysBuildTheSameWindow) {
  for (const auto &spec : {rep5_spec(), arbitrary_memory_spec(5, true),
                           multi_terminal_memory_spec(5, 3),
                           narrow_readout_spec(), duplicate_columns_spec()}) {
    const auto tmpl = std::make_shared<const experiment_template>(spec);
    for (const auto &request : sweep_requests()) {
      std::map<variant_key, decoding_window> first;
      const auto bounds = variant_bounds_of(*tmpl, request);
      const auto end = variant_probe_rounds(*tmpl, request) + 2 * 12;
      for (auto R = tmpl->min_rounds(); R < end; ++R) {
        const auto instances = window_instances(request, R);
        for (auto k = instances.begin; k < instances.end; ++k) {
          const auto key = window_variant(*tmpl, request, k, R);
          auto w = window_from_dem_chunks(tmpl, request, k, R);
          EXPECT_TRUE(window_variant(bounds, request, k, R) == key)
              << "R=" << R << " k=" << k;
          const auto [it, inserted] = first.emplace(key, w);
          if (!inserted)
            EXPECT_NO_THROW(check_same_window_up_to_shift(it->second, w))
                << "R=" << R << " k=" << k;
        }
      } // end - for(R)
    } // end - for(request)
  } // end - for(spec)
} // end - TEST(WindowVariants, EqualKeysBuildTheSameWindow)

// The bulk windows k_bulk and k_bulk + 1 agree for every layer, and the
// comparison names the first field two windows differ in.
TEST(WindowVariants, BulkWindowsAreTranslationInvariant) {
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  const auto a = layered(2, 2, 3).a;
  auto other_prior = a;
  for (const auto &spec : {rep5_spec(), arbitrary_memory_spec(5, true)}) {
    const auto t = std::make_shared<const experiment_template>(spec);
    for (const auto &request : sweep_requests())
      EXPECT_NO_THROW(check_translation_invariance(t, request));
  }
  // No dem_chunks spec has a varying bulk, so compare windows that differ.
  expect_error(
      [&] {
        check_same_window_up_to_shift(window_from_dem_chunks(tmpl, a, 0, 20),
                                      window_from_dem_chunks(tmpl, a, 1, 20));
      },
      "windows 0 and 1 differ in their rounds");
  other_prior.input.prior = 0.02;
  expect_error(
      [&] {
        check_same_window_up_to_shift(
            window_from_dem_chunks(tmpl, a, 1, 20),
            window_from_dem_chunks(tmpl, other_prior, 2, 20));
      },
      "windows 1 and 2 differ in their input port");
} // end - TEST(WindowVariants, BulkWindowsAreTranslationInvariant)

// The model is in the kernel's forms: H over the decoder's columns and O
// over every column, both canonical CSC, and a prior per column. The dense
// view pads H with the logical-error columns, which touch no detector.
TEST(WindowModel, HoldsTheKernelForms) {
  const auto tmpl =
      std::make_shared<const experiment_template>(narrow_readout_spec());
  auto request = layered(2, 2, 3).a;
  for (const auto truncate : {false, true}) {
    if (truncate)
      request.input = {port_disposition::open, std::nullopt,
                       input_boundary::truncate};
    const auto w = window_from_dem_chunks(tmpl, request, 1, 14);
    const auto model = dense(w);
    const auto total = w.num_decoder_columns() + w.num_logical_error_columns;
    const std::vector<std::size_t> shape{w.model.h.num_rows(), total};
    SCOPED_TRACE(truncate ? "truncate" : "columns");
    EXPECT_EQ(w.num_logical_error_columns, truncate ? 0u : 1u);
    EXPECT_EQ(w.model.h.layout(), sparse_binary_matrix_layout::csc);
    EXPECT_EQ(w.model.o.layout(), sparse_binary_matrix_layout::csc);
    EXPECT_NO_THROW(w.model.h.validate_sorted_unique_indices());
    EXPECT_NO_THROW(w.model.o.validate_sorted_unique_indices());
    EXPECT_EQ(w.model.h.num_cols(), w.num_decoder_columns());
    EXPECT_EQ(w.model.o.num_cols(), total);
    EXPECT_EQ(w.model.priors.size(), total);
    ASSERT_EQ(model.detector_error_matrix.shape(), shape);
    EXPECT_EQ(model.error_rates, w.model.priors);
    for (std::size_t r = 0; r < shape[0]; ++r)
      for (auto c = w.num_decoder_columns(); c < total; ++c)
        EXPECT_EQ(model.detector_error_matrix.at({r, c}), 0);
  } // end - for(truncate)
} // end - TEST(WindowModel, HoldsTheKernelForms)

// The large-window test caps its own address space, which needs Linux's
// /proc to measure what the process already maps.
#if defined(__linux__)

// A capped address space proves nothing under a sanitizer, whose allocator
// aborts on a refused allocation and reserves address space of its own.
constexpr bool sanitized = QEC_TEST_SANITIZED;

// A repetition-code memory over n bits: n - 1 detectors a round.
dem_chunks_spec repetition_memory_spec(std::size_t n) {
  using index = sparse_binary_matrix::index_type;
  std::vector<std::vector<index>> checks(n - 1);
  for (std::size_t i = 0; i + 1 < n; ++i)
    checks[i] = {static_cast<index>(i), static_cast<index>(i + 1)};
  const auto hz = sparse_binary_matrix::from_nested_csr(
      static_cast<index>(n - 1), static_cast<index>(n), checks);
  const auto lz =
      sparse_binary_matrix::from_nested_csr(1, static_cast<index>(n), {{0}});
  return phenomenological_memory_spec(hz, lz, 0.01, 0.01);
}

// Bytes of address space the process maps.
std::size_t mapped_bytes() {
  std::ifstream statm("/proc/self/statm");
  std::size_t pages = 0;
  statm >> pages;
  return pages * static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
}

// An A window over a 3000-bit repetition memory: 10 rounds of 2999 rows and
// 5999 fault columns, then 2999 boundary columns and 1 logical-error column.
// That is about 2 GB as a dense H and a few megabytes sparse, and it builds
// within a little address space beyond what the process maps. The child
// lowers only its soft limit, which needs no privilege, and proves the limit
// refuses a dense H before building, by reserving that much address space:
// an mmap the compiler cannot remove, as it may an unused malloc. Its exit
// code says which step failed: 1 the shape, 2 setting the limit, 3 a limit
// that admits the dense H.
TEST(DecodingWindowDeathTest, BuildsLargeWindowsSparsely) {
  if (sanitized)
    GTEST_SKIP() << "a sanitizer's allocator aborts on a refused allocation";
  constexpr std::size_t bits = 3000;          // 2999 detectors a round
  constexpr std::size_t headroom = 256 << 20; // under a seventh of dense H
  constexpr std::size_t rows = 10 * (bits - 1);
  constexpr std::size_t columns = 10 * (2 * bits - 1) + bits;
  const auto tmpl =
      std::make_shared<const experiment_template>(repetition_memory_spec(bits));
  const auto request = layered(4, 3, 6).a;
  const auto build = [&] {
    rlimit limit{};
    void *dense = MAP_FAILED;
    if (getrlimit(RLIMIT_AS, &limit) != 0)
      std::exit(2);
    limit.rlim_cur =
        std::min<rlim_t>(mapped_bytes() + headroom, limit.rlim_max);
    if (setrlimit(RLIMIT_AS, &limit) != 0)
      std::exit(2);
    dense = mmap(nullptr, rows * columns, PROT_NONE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (dense != MAP_FAILED) {
      munmap(dense, rows * columns);
      std::exit(3);
    }
    const auto w = window_from_dem_chunks(tmpl, request, 1, 40);
    std::exit(w.model.h.num_rows() == rows && w.model.o.num_cols() == columns
                  ? 0
                  : 1);
  };
  EXPECT_EXIT(build(), testing::ExitedWithCode(0), "");
} // end - TEST(DecodingWindowDeathTest, BuildsLargeWindowsSparsely)

#endif // defined(__linux__)

// ---------------------------------------------------------------------------
// Window schedule and commitment validation
//
// With one-round chunks, max_span() is at most 1 and every zone has a round,
// so the layout's size conditions (b, c_A and c_B at least max_span()) hold
// for every valid request. The failure tests break the same conditions with
// explicit sends and ports instead.
// ---------------------------------------------------------------------------

// Both layers resolve observable conflicts by the more likely column.
window_graph with_most_likely(window_graph g) {
  for (auto &layer : g.layers)
    layer.request.columns.conflicting_parallel =
        parallel_resolution::most_likely;
  return g;
}

// Calls validate_commitment() on a fresh template of spec twice: building
// the windows for the check alone, and into a store, as a graph's build
// does. Both must agree, rejecting with the same message or not at all, and
// a store that passes holds every layer's windows. Rethrows the rejection.
void validate(const dem_chunks_spec &spec, const window_graph &g) {
  data_artifact_store store;
  const auto context = store.add_template(spec);
  std::string alone;
  std::string stored;
  try {
    validate_commitment(std::make_shared<const experiment_template>(spec),
                        g.layers, g.edges);
  } catch (const std::invalid_argument &e) {
    alone = e.what();
  }
  try {
    validate_commitment(context, g.layers, g.edges, &store);
  } catch (const std::invalid_argument &e) {
    stored = e.what();
  }
  EXPECT_EQ(stored, alone);
  if (!alone.empty())
    throw std::invalid_argument(alone);
  for (const auto &layer : g.layers)
    EXPECT_NO_THROW(store.find_windows(*context, layer.request))
        << layer.node << "'s windows are not in the store";
} // end - validate()

// ---------------------------------------------------------------------------
// Schedule
// ---------------------------------------------------------------------------

// Whether window k of request has a commit round in an R-round shot,
// computed from the anchor alone.
bool has_commit(const window_request &request, std::int64_t k, std::int64_t R) {
  const auto anchor = request.offset + k * request.period;
  return std::max<std::int64_t>(0, anchor + request.commit->begin) <
         std::min<std::int64_t>(R, anchor + request.commit->end);
}

// For every shot length, the schedule lists exactly the windows with a
// commit round, by layer then k, with the built window's zones, ports and
// sends, its variant, and one dependency per incoming edge on producer
// instance k + index_offset.
TEST(WindowSchedule, MatchesAnIndependentEnumeration) {
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  for (const auto &g :
       {parallel_graph(layered(2, 2, 3)), sliding_graph(2, 5)}) {
    for (auto R = tmpl->min_rounds(); R <= 30; ++R) {
      const auto schedule = schedule_windows(tmpl, g.layers, g.edges, R);
      const auto shot = static_cast<std::int64_t>(R);
      std::size_t i = 0;
      SCOPED_TRACE("R=" + std::to_string(R));
      EXPECT_EQ(schedule.num_rounds, R);
      for (const auto &layer : g.layers) {
        for (std::int64_t k = -10; k < 40; ++k) {
          std::vector<window_dependency> inputs;
          if (!has_commit(layer.request, k, shot))
            continue;
          ASSERT_LT(i, schedule.windows.size());
          const auto &s = schedule.windows[i++];
          const auto w = window_from_dem_chunks(tmpl, layer.request, k, R);
          EXPECT_EQ(s.node, layer.node);
          EXPECT_EQ(s.k, k);
          EXPECT_EQ(s.variant, window_variant(*tmpl, layer.request, k, R));
          EXPECT_EQ(s.rounds, w.rounds);
          EXPECT_EQ(s.commit, w.commit);
          EXPECT_EQ(s.buffers, w.buffers);
          EXPECT_EQ(s.input, w.input);
          EXPECT_EQ(s.output, w.output);
          EXPECT_EQ(s.sends, w.sends);
          for (const auto &e : g.edges) {
            if (e.to_node != layer.node)
              continue;
            const auto producer = std::find_if(
                g.layers.begin(), g.layers.end(),
                [&](const window_layer &l) { return l.node == e.from_node; });
            const auto j = k + e.index_offset;
            inputs.push_back({e.from_node, e.from_output, j, e.to_input,
                              has_commit(producer->request, j, shot)});
          }
          EXPECT_EQ(s.inputs, inputs);
        } // end - for(k)
      } // end - for(layer)
      EXPECT_EQ(i, schedule.windows.size());
    } // end - for(R)
  } // end - for(g)
} // end - TEST(WindowSchedule, MatchesAnIndependentEnumeration)

// A repeated node, an edge naming a node that is not a layer or a send its
// producer lacks, and an invalid request are rejected.
TEST(WindowSchedule, RejectsUnknownNamesAndInvalidRequests) {
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  auto g = parallel_graph(layered(2, 2, 3));
  const auto schedule = [&] { schedule_windows(tmpl, g.layers, g.edges, 10); };
  g.layers[1].node = "A";
  expect_error(schedule, "schedule_windows", "node 'A' is repeated");
  g = parallel_graph(layered(2, 2, 3));
  g.edges[0].from_node = "ingest";
  expect_error(schedule, "schedule_windows",
               "edge ingest.forward -> B.receive_0", "not a window layer");
  g = parallel_graph(layered(2, 2, 3));
  g.edges[1].from_output = "sideways";
  expect_error(schedule, "schedule_windows", "A has no send 'sideways'");
  g = parallel_graph(layered(2, 2, 3));
  g.layers[1].request.commit.reset();
  expect_error(schedule, "window request: no commit zone");
}

// The probe shots hold every variant key that any longer shot has, for
// every layer.
TEST(WindowSchedule, ProbeRoundsCoverEveryVariant) {
  for (const auto &spec :
       {arbitrary_memory_spec(5), multi_terminal_memory_spec(5, 3)}) {
    const experiment_template tmpl(spec);
    for (const auto &requests :
         {layered(2, 1, 3), layered(3, 2, 2), interior_commit(3, 2, 2)}) {
      const auto g = parallel_graph(requests);
      const auto probe = commitment_probe_rounds(tmpl, g.layers, g.edges);
      const auto period = static_cast<std::size_t>(requests.a.period);
      for (const auto &layer : g.layers) {
        std::set<variant_key> early;
        std::set<variant_key> late;
        for (auto R = tmpl.min_rounds(); R < probe + 4 * period; ++R) {
          const auto instances = window_instances(layer.request, R);
          for (auto k = instances.begin; k < instances.end; ++k) {
            const auto key = window_variant(tmpl, layer.request, k, R);
            late.insert(key);
            if (R < probe)
              early.insert(key);
          }
        }
        EXPECT_EQ(early, late) << layer.node;
      } // end - for(layer)
    } // end - for(requests)
  } // end - for(spec)
} // end - TEST(WindowSchedule, ProbeRoundsCoverEveryVariant)

// Layers of one graph share a period; a chain without a repeating phase
// admits one shot length.
TEST(WindowSchedule, ProbeRoundsNeedOnePeriod) {
  const experiment_template tmpl(arbitrary_memory_spec(5));
  auto g = parallel_graph(layered(2, 2, 3));
  auto chain = rep5_spec();
  g.layers[1].request.period = 4;
  expect_error([&] { commitment_probe_rounds(tmpl, g.layers, g.edges); },
               "commitment_probe_rounds", "periods 5 and 4");
  chain.connections.erase(chain.connections.begin() + 1);
  chain.num_rounds.reset();
  const experiment_template fixed(chain);
  EXPECT_EQ(commitment_probe_rounds(
                fixed, parallel_graph(layered(1, 1, 1)).layers, {}),
            fixed.min_rounds() + 1);
}

// ---------------------------------------------------------------------------
// Row finalization
// ---------------------------------------------------------------------------

// For every probe shot, read off the built windows' models: every row that
// a fault touches has exactly one finalizer, a window holding the row whose
// columns on it are all commit columns, and every detectable fault column
// of the shot is committed exactly once. validate_commitment() accepts it.
void expect_sound(const dem_chunks_spec &spec, const window_graph &g) {
  const auto tmpl = std::make_shared<const experiment_template>(spec);
  const auto probe = commitment_probe_rounds(*tmpl, g.layers, g.edges);
  EXPECT_NO_THROW(validate_commitment(tmpl, g.layers, g.edges));
  for (auto R = tmpl->min_rounds(); R < probe; ++R) {
    auto fixed = spec;
    fixed.num_rounds = R;
    const auto shot = dem_close_all(dem_chunks_from_spec(fixed));
    const auto &h = shot.detector_error_matrix;
    std::vector<int> finalizers(h.shape()[0], 0);
    std::vector<int> commits(h.shape()[1], 0);
    SCOPED_TRACE("R=" + std::to_string(R));
    for (const auto &layer : g.layers) {
      const auto instances = window_instances(layer.request, R);
      for (auto k = instances.begin; k < instances.end; ++k) {
        const auto w = window_from_dem_chunks(tmpl, layer.request, k, R);
        const auto full = dense(w);
        const auto &model = full.detector_error_matrix;
        const auto first_row = tmpl->row_offset(w.rounds.begin, R);
        const auto first_column = tmpl->column_offset(w.rounds.begin, R);
        for (std::size_t i = 0; i < model.shape()[0]; ++i) {
          std::size_t columns = 0;
          bool all_commit = true;
          for (std::size_t c = 0; c < w.num_decoder_columns(); ++c) {
            if (!model.at({i, c}))
              continue;
            ++columns;
            all_commit = all_commit && c >= w.commit_columns.begin &&
                         c < w.commit_columns.end;
          }
          const auto row = i < w.num_own_rows
                               ? first_row + i
                               : tmpl->row_offset(w.output.imports.begin, R) +
                                     i - w.num_own_rows;
          if (columns > 0 && all_commit)
            ++finalizers[row];
        } // end - for(i)
        for (auto c = w.commit_columns.begin; c < w.commit_columns.end; ++c)
          for (const auto source : w.fault_column_sources[c])
            ++commits[first_column + source];
      } // end - for(k)
    } // end - for(layer)
    for (std::size_t r = 0; r < h.shape()[0]; ++r) {
      bool touched = false;
      for (std::size_t c = 0; c < h.shape()[1]; ++c)
        touched = touched || h.at({r, c});
      if (touched)
        EXPECT_EQ(finalizers[r], 1) << "row " << r;
    }
    for (std::size_t c = 0; c < h.shape()[1]; ++c) {
      bool detectable = false;
      for (std::size_t r = 0; r < h.shape()[0]; ++r)
        detectable = detectable || h.at({r, c});
      if (detectable)
        EXPECT_EQ(commits[c], 1) << "column " << c;
    }
  } // end - for(R)
} // end - expect_sound()

// F1-F4 hold for the default A/B layout and the interior-commit layout,
// with and without truncate, on the memory fixtures.
TEST(Commitment, ParallelWindowLayoutsFinalizeEveryRowOnce) {
  for (const auto &spec :
       {arbitrary_memory_spec(5), multi_terminal_memory_spec(5, 3)}) {
    for (const auto &requests :
         {layered(2, 1, 3), layered(3, 2, 2), layered(2, 3, 1),
          interior_commit(3, 2, 2), interior_commit(4, 2, 1)}) {
      SCOPED_TRACE("c_a=" + std::to_string(requests.a.commit->end) +
                   " period=" + std::to_string(requests.a.period));
      expect_sound(spec, parallel_graph(requests));
      expect_sound(spec, parallel_graph(with_truncate(requests)));
    }
  }
}

// A sliding window finalizes its commit zone, its forward delta reaching
// the next instance's first round.
TEST(Commitment, SlidingWindowFinalizesEveryRowOnce) {
  for (const auto &[step, size] :
       std::vector<std::pair<std::int64_t, std::int64_t>>{
           {1, 2}, {2, 5}, {3, 4}})
    expect_sound(arbitrary_memory_spec(5), sliding_graph(step, size));
}

// A guard window's commit zone starts where the previous window's trailing
// buffer holds its first round, so no window finalizes that round's rows:
// rejected as exact, accepted with unchecked seams.
TEST(Commitment, AGuardLayoutNeedsUncheckedSeams) {
  for (const auto &[step, lead, trail] :
       std::vector<std::array<std::int64_t, 3>>{
           {1, 1, 1}, {2, 1, 2}, {3, 2, 2}, {2, 2, 3}}) {
    SCOPED_TRACE("step " + std::to_string(step) + ", lead " +
                 std::to_string(lead) + ", trail " + std::to_string(trail));
    auto g = guard_graph(step, lead, trail);
    EXPECT_NO_THROW(validate(arbitrary_memory_spec(5), g));
    g.layers[0].request.soundness = soundness_class::exact;
    expect_error([&] { validate(arbitrary_memory_spec(5), g); },
                 "validate_commitment: F1: row",
                 "has no finalizer; held by W[");
  }
}

// Unchecked seams relax only a row no window finalizes. Two finalizers, a
// fault committed twice, and a row that an exact layer also holds are
// rejected as before.
TEST(Commitment, UncheckedSeamsKeepEveryOtherRule) {
  auto two = layered(2, 2, 3);
  two.a.buffers = {{2, 4}};
  two.a.input = {port_disposition::closed, std::nullopt};
  two.a.soundness = soundness_class::unchecked_seams;
  two.b.soundness = soundness_class::unchecked_seams;
  expect_error([&] { validate(arbitrary_memory_spec(5), parallel_graph(two)); },
               "validate_commitment: F1: row", "has 2 finalizers: A[1], B[1]");

  auto twice = guard_graph(2, 1, 1);
  twice.layers[0].request.commit = round_range{0, 3};
  twice.layers[0].request.buffers = {{-1, 0}, {3, 4}};
  expect_error([&] { validate(arbitrary_memory_spec(5), twice); },
               "validate_commitment: F4: fault", "committed by 2 windows");

  // B's open input leaves its first round without a finalizer, held by
  // A[k-1] and B[k]: still F1 while B is exact. Once both are unchecked,
  // the row passes and the parallel-column check that follows still runs.
  auto open_b = layered(2, 2, 3);
  open_b.b.input = {port_disposition::open, 0.01};
  open_b.a.soundness = soundness_class::unchecked_seams;
  expect_error(
      [&] { validate(arbitrary_memory_spec(5), parallel_graph(open_b)); },
      "validate_commitment: F1: row", "has no finalizer; held by A[");
  open_b.b.soundness = soundness_class::unchecked_seams;
  expect_error(
      [&] { validate(arbitrary_memory_spec(5), parallel_graph(open_b)); },
      "validate_commitment: B[", "is parallel to column",
      "a boundary or truncated column");
} // end - TEST(Commitment, UncheckedSeamsKeepEveryOtherRule)

// single_round_spec() as a fixed three-round chain whose last round has no
// faults. Its bulk round has a fifth fault, which flips only the next
// round's detector 0, the one detector of the last round any fault flips.
dem_chunks_spec faultless_last_round_spec() {
  auto spec = single_round_spec();
  auto &bulk = phase_of(spec, phase_name::dem_bulk);
  auto &last = phase_of(spec, phase_name::dem_final);
  spec.connections = {{phase_name::dem_init, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_final}};
  spec.num_rounds.reset();
  bulk.num_faults = 5;
  bulk.error_rates.assign(5, 0.02);
  bulk.seam_specs[1].spec.H_sparse = {4, -1, -1, -1, -1};
  last.num_faults = 0;
  last.error_rates.clear();
  last.O_sparse = {-1};
  last.seam_specs = {{seam_name::prev_round, {{-1, -1, -1, -1}, {}}},
                     {seam_name::next_round, {{-1, -1, -1, -1}, {}}}};
  return spec;
}

// Unchecked seams relax only a row some window holds. Here no window holds
// round 2, whose row 8 round 1's fault 4 flips: the round has no faults, so
// F4 passes, and the row is still rejected by F1.
TEST(Commitment, UncheckedSeamsStillNeedAHolder) {
  window_graph g;
  window_request w;
  w.period = 3;
  w.commit = round_range{0, 2};
  w.input = {port_disposition::open, 0.01};
  w.output = {port_disposition::open, std::nullopt};
  w.soundness = soundness_class::unchecked_seams;
  g.layers = {{"W", "w", w}};
  expect_error([&] { validate(faultless_last_round_spec(), g); },
               "validate_commitment: F1: row 8 (round 2) of the 3-round shot "
               "has no finalizer; held by no window");
}

// F1: B with an open input has a boundary column on its first round, where
// A[k-1] has its trailing buffer, so no window finalizes the round.
TEST(Commitment, RejectsARowWithoutAFinalizer) {
  auto requests = layered(2, 2, 3);
  requests.b.input = {port_disposition::open, 0.01};
  expect_error(
      [&] { validate(arbitrary_memory_spec(5), parallel_graph(requests)); },
      "validate_commitment: F1: row", "has no finalizer; held by A[");
}

// F1: without a leading buffer, and with a closed input, A[k] finalizes its
// first commit round, which B[k] imports and finalizes too.
TEST(Commitment, RejectsARowWithTwoFinalizers) {
  auto requests = layered(2, 2, 3);
  requests.a.buffers = {{2, 4}};
  requests.a.input = {port_disposition::closed, std::nullopt};
  expect_error(
      [&] { validate(arbitrary_memory_spec(5), parallel_graph(requests)); },
      "validate_commitment: F1: row", "has 2 finalizers: A[1], B[1]");
}

// A round no window commits is reported as F4, before the rows it leaves
// unsettled: here a layer importing it would finalize its rows, with the
// round's own faults on them uncommitted. F4 implies F2, which therefore
// needs no check of its own.
TEST(Commitment, RejectsAFaultNoWindowCommits) {
  window_graph g;
  window_request w;
  w.period = 3;
  w.commit = round_range{0, 2};
  w.input = {port_disposition::closed, std::nullopt};
  w.output = {port_disposition::closed, round_range{2, 3}};
  g.layers = {{"W", "w", w}};
  expect_error([&] { validate(arbitrary_memory_spec(5), g); },
               "validate_commitment: F4: fault 8 (round 2) of the 3-round "
               "shot is committed by no window");
}

// F3: without the receive_1 edge, A[k] commits faults on the rows B[k]
// imports and finalizes but sends it nothing; without receive_0, the same
// holds for A[k-1] and B[k]'s first round.
TEST(Commitment, RejectsAMissingSendEdge) {
  auto g = parallel_graph(layered(2, 2, 3));
  g.edges.pop_back();
  expect_error([&] { validate(arbitrary_memory_spec(5), g); },
               "validate_commitment: F3: row", "finalized by B[1]",
               "A[1] commits fault", "no send of A[1] to B[1] covers round 5");
  g = parallel_graph(layered(2, 2, 3));
  g.edges.erase(g.edges.begin());
  expect_error([&] { validate(arbitrary_memory_spec(5), g); },
               "validate_commitment: F3: row", "finalized by B[1]",
               "A[0] commits fault", "no send of A[0] to B[1] covers round 2");
}

// A window that commits detectors hands every row of the rounds it
// commits, imports or sends to the window that finalizes it, so that
// whatever it changes there is seen. Here A sends both of its buffers
// whole. Without the edge that carries the leading one to B[k], which
// finalizes its rows, what was changed there would be lost.
TEST(Commitment, RejectsASendThatMissesItsRowsFinalizer) {
  auto requests = layered(2, 2, 3);
  requests.a.sends = {{"forward", send_mode::delta, {{2, 4}}},
                      {"backward", std::nullopt, {}},
                      {"lead", send_mode::delta, {{-2, 0}}}};
  auto g = parallel_graph(requests);
  const auto spec = arbitrary_memory_spec(5);
  g.layers[0].commits_detectors = true;
  expect_error([&] { validate(spec, g); }, "validate_commitment: row",
               "finalized by B[1]", "A[1] commits, imports or sends its round",
               "no send of A[1] to B[1] covers round 3");
  g.edges.push_back({"A", "lead", "B", "receive_2", 0});
  validate(spec, g);
} // end - TEST(Commitment, RejectsASendThatMissesItsRowsFinalizer)

// Only a window that commits detectors can change a row its committed
// faults do not touch. Here A commits a period's first round, B the second
// and C the third, with the second as its leading buffer, and A sends C a
// delta over that round, which B finalizes. No fault crosses rounds, so the
// delta is always zero and B needs nothing from A. Were A to commit
// detectors, what it may change in that round would have to reach B.
TEST(Commitment, OnlyDetectorCommitsMustReachTheirFinalizer) {
  window_graph g;
  window_request a;
  window_request b;
  window_request c;
  a.period = 3;
  a.commit = round_range{0, 1};
  a.input = {port_disposition::closed, std::nullopt};
  a.output = {port_disposition::open, std::nullopt};
  b = a;
  b.offset = 1;
  c = a;
  c.offset = 2;
  c.buffers = {{-1, 0}};
  a.buffers = {{1, 2}};
  a.sends = {{"ahead", send_mode::delta, {{1, 2}}}};
  g.layers = {{"A", "a", a}, {"B", "b", b}, {"C", "c", c}};
  g.edges = {{"A", "ahead", "C", "receive_0", 0}};
  EXPECT_NO_THROW(validate(single_round_spec(), g));
  g.layers[0].commits_detectors = true;
  expect_error([&] { validate(single_round_spec(), g); },
               "validate_commitment: row", "finalized by B[0]",
               "A[0] commits, imports or sends its round",
               "no send of A[0] to B[0] covers round 1");
} // end - TEST(Commitment, OnlyDetectorCommitsMustReachTheirFinalizer)

// F4: a second layer commits a round the sliding window commits, and sends
// it a delta there, so every row still has one finalizer and sees every
// commit on it. Every fault touches its own round only.
TEST(Commitment, RejectsAFaultCommittedTwice) {
  auto g = sliding_graph(2, 3);
  window_request d;
  d.period = 2;
  d.offset = 1;
  d.commit = round_range{0, 1};
  d.input = {port_disposition::open, 0.01};
  d.output = {port_disposition::open, std::nullopt};
  d.sends = {{"delta", send_mode::delta, {{0, 1}}}};
  g.layers.push_back({"D", "d", d});
  g.edges.push_back({"D", "delta", "W", "receive_1", 0});
  expect_error([&] { validate(single_round_spec(), g); },
               "validate_commitment: F4: fault 4 (round 1)",
               "committed by 2 windows: W[0], D[0]");
  // Without the delta edge, the rows would also fail F3; the double commit
  // is reported first, as the cause.
  g.edges.pop_back();
  expect_error([&] { validate(single_round_spec(), g); },
               "validate_commitment: F4: fault 4 (round 1)",
               "committed by 2 windows: W[0], D[0]");
}

// ---------------------------------------------------------------------------
// Sends and receives
// ---------------------------------------------------------------------------

// A forward delta moved into A's commit zone lands before B[k+1]'s rounds.
TEST(CommitmentSends, RejectsADeltaOutsideTheReceiversRounds) {
  auto requests = layered(2, 2, 3);
  requests.a.sends[0] = {"forward", send_mode::delta, {{1, 2}}};
  expect_error(
      [&] { validate(arbitrary_memory_spec(5), parallel_graph(requests)); },
      "validate_commitment: edge A.forward -> B.receive_0 (index_offset -1)",
      "A[0]'s delta 'forward' reaches round 1, outside B[1]'s rounds [2, 3)");
}

// Without index_offset: -1, B[k] reads A[k]'s forward delta, which lies
// past B[k]'s rounds.
TEST(CommitmentSends, RejectsAForwardEdgeWithoutItsIndexOffset) {
  auto g = parallel_graph(layered(2, 2, 3));
  g.edges[0].index_offset = 0;
  expect_error([&] { validate(arbitrary_memory_spec(5), g); },
               "validate_commitment: edge A.forward -> B.receive_0",
               "A[1]'s delta 'forward' reaches round 7, outside B[1]'s "
               "rounds [2, 5)");
}

// A backward residual must cover exactly the receiver's imports: one moved
// into A's leading buffer, and one shorter than the imports, are rejected.
TEST(CommitmentSends, RejectsAResidualThatDiffersFromTheImports) {
  auto requests = layered(2, 2, 3);
  requests.a.sends[1] = {"backward", send_mode::residual, {{-1, 0}}};
  expect_error(
      [&] { validate(arbitrary_memory_spec(5), parallel_graph(requests)); },
      "validate_commitment: edge A.backward -> B.receive_1",
      "A[1]'s residual 'backward' covers rounds [4, 5), but B[1] imports "
      "[5, 6); round 4 differs");
  requests = layered(2, 2, 3);
  requests.b.output = {port_disposition::closed, round_range{3, 5}};
  expect_error(
      [&] { validate(arbitrary_memory_spec(5), parallel_graph(requests)); },
      "A[1]'s residual 'backward' covers rounds [5, 6), but B[1] imports "
      "[5, 7); round 6 differs");
}

// Imports take their values from exactly one residual: a second residual
// send over the same rounds is rejected.
TEST(CommitmentSends, RejectsTwoResidualsForOneImport) {
  auto requests = layered(2, 2, 3);
  requests.a.sends.push_back({"again", send_mode::residual, {{0, 1}}});
  auto g = parallel_graph(requests);
  g.edges.push_back({"A", "again", "B", "receive_2", 0});
  expect_error([&] { validate(arbitrary_memory_spec(5), g); },
               "validate_commitment: B[1] of the",
               "imports rounds [5, 6) but receives 2 residuals");
}

// The probe shots reach every edge's producer: with an extra edge seven
// instances back, the range grows by six periods, and that edge's delta,
// which lands before its receiver's rounds, is rejected.
TEST(CommitmentSends, ProbesReachAProducerSeveralPeriodsBack) {
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  auto g = sliding_graph(2, 5);
  const auto probe = commitment_probe_rounds(*tmpl, g.layers, g.edges);
  g.edges.push_back({"W", "forward", "W", "receive_1", -7});
  EXPECT_EQ(commitment_probe_rounds(*tmpl, g.layers, g.edges), probe + 6 * 2);
  expect_error([&] { validate(arbitrary_memory_spec(5), g); },
               "validate_commitment: edge W.forward -> W.receive_1 "
               "(index_offset -7)",
               "outside W[");
}

// The probe range and the schedule hold only offsets a shot can: an edge
// reaching back more than 2^31 instances, the most negative int64 included,
// is rejected instead of overflowing.
TEST(CommitmentSends, RejectsAnIndexOffsetBeyondAnyShot) {
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  for (const auto offset :
       {std::numeric_limits<std::int64_t>::min(), -(std::int64_t{1} << 40)}) {
    auto g = sliding_graph(2, 5);
    const auto text = "edge W.forward -> W.receive_1 (index_offset " +
                      std::to_string(offset) + ") reaches back beyond";
    g.edges.push_back({"W", "forward", "W", "receive_1", offset});
    expect_error([&] { commitment_probe_rounds(*tmpl, g.layers, g.edges); },
                 "commitment_probe_rounds: " + text);
    expect_error([&] { schedule_windows(tmpl, g.layers, g.edges, 20); },
                 "schedule_windows: " + text);
  }
}

// One producer's send reaching a receiver twice, through two edges, would
// cancel itself, so it is rejected naming both inputs.
TEST(CommitmentSends, RejectsASendDeliveredTwice) {
  auto g = parallel_graph(layered(2, 2, 3));
  g.edges.push_back({"A", "forward", "B", "receive_2", -1});
  expect_error([&] { validate(arbitrary_memory_spec(5), g); },
               "validate_commitment: B[1] of the",
               "receives A[0]'s delta 'forward' twice, on receive_0 and "
               "receive_2");
}

// ---------------------------------------------------------------------------
// Parallel columns
// ---------------------------------------------------------------------------

// Fault 4 flips only the next round's detector 3, and fault 5 only its own
// round's: fault 4 of round r and fault 5 of round r + 1 are twins with the
// same full rows. Without twins, only fault 5 is added.
dem_chunks_spec twin_spec(bool twins) {
  auto spec = arbitrary_memory_spec(5);
  const std::vector<std::int64_t> own{0, -1, 1, -1, 2, -1, 3, 5, -1};
  const std::vector<std::int64_t> next{0, -1, 1, -1, 2, -1, 3, 4, -1};
  const std::vector<std::int64_t> own_only{0, -1, 1, -1, 2, -1, 3, 4, -1};
  for (auto &phase : spec.phases) {
    phase.spec.H_sparse.clear();
    phase.spec.num_faults = twins ? 6 : 5;
    phase.spec.error_rates.assign(phase.spec.num_faults, 0.02);
    phase.spec.seam_specs = {
        {seam_name::prev_round, {twins ? own : own_only, {}}}};
    if (phase.id != phase_name::dem_final)
      phase.spec.seam_specs.push_back(
          {seam_name::next_round,
           {twins ? next
                  : std::vector<std::int64_t>{0, -1, 1, -1, 2, -1, 3, -1},
            {}}});
  }
  return spec;
} // end - twin_spec()

// A commit column parallel to a buffer column with the same rows is the
// spec's merge case: the decoder's choice between them changes what is
// committed.
TEST(CommitmentParallel, RejectsATwinInAnotherZone) {
  const auto tmpl =
      std::make_shared<const experiment_template>(twin_spec(true));
  const auto w = window_from_dem_chunks(tmpl, layered(2, 2, 3).a, 1, 14);
  // Rounds 3-8, six faults a round: round 5's fault 5 is round 4's fault
  // 4, and round 6's fault 4 is round 7's fault 5. Round 5's fault 4 and
  // round 6's fault 5 are twins in the commit zone, which is allowed.
  EXPECT_EQ(
      w.parallel_conflicts,
      (std::vector<parallel_columns>{{17, 10, parallel_conflict::other_zone},
                                     {22, 29, parallel_conflict::other_zone}}));
  expect_error(
      [&] { validate(twin_spec(true), parallel_graph(layered(2, 2, 3))); },
      "validate_commitment: A[0]", "commit column", "in another zone");
}

// Boundary-column twins of buffer columns are accepted. Without a leading
// buffer, a commit column's boundary or truncated twin is rejected.
TEST(CommitmentParallel, AcceptsBoundaryTwinsOfBufferColumns) {
  const auto tmpl =
      std::make_shared<const experiment_template>(twin_spec(false));
  auto requests = layered(2, 2, 3);
  const auto w = window_from_dem_chunks(tmpl, requests.a, 1, 14);
  const auto model = dense(w);
  const auto &h = model.detector_error_matrix;
  // Round 3's fault 4 has the same rows as boundary column 3.
  for (std::size_t r = 0; r < h.shape()[0]; ++r)
    EXPECT_EQ(h.at({r, 4}), h.at({r, w.num_fault_columns + 3}));
  EXPECT_TRUE(w.parallel_conflicts.empty());
  expect_sound(twin_spec(false), parallel_graph(requests));

  requests.a.buffers = {{2, 4}};
  for (const auto &a : {requests.a, with_truncate(requests).a}) {
    const auto edge = window_from_dem_chunks(tmpl, a, 1, 14);
    EXPECT_EQ(edge.parallel_conflicts,
              (std::vector<parallel_columns>{{4, edge.num_fault_columns + 3,
                                              parallel_conflict::boundary}}));
    expect_error(
        [&] { validate(twin_spec(false), parallel_graph({a, requests.b})); },
        "validate_commitment: A[", "a boundary or truncated column");
  }
} // end - TEST(CommitmentParallel, AcceptsBoundaryTwinsOfBufferColumns)

// Rep-5's faults 0 and 5 have the same full rows, but 0 flips the
// observable: reject fails, and most_likely keeps the more likely.
TEST(CommitmentParallel, MostLikelyResolvesAnObservableConflict) {
  const auto g = parallel_graph(layered(2, 2, 3));
  expect_error([&] { validate(rep5_spec(), g); }, "validate_commitment: A[0]",
               "different observable effect",
               "conflicting_parallel: most_likely");
  expect_sound(rep5_spec(), with_most_likely(g));
}

// ---------------------------------------------------------------------------
// Serial parallel-window reference
// ---------------------------------------------------------------------------

using pw_reference::make_decoder;
using pw_reference::observables_of;
using pw_reference::parallel_window_reference;
using pw_reference::syndrome_of;

// Phenomenological memory over the distance-d surface code's Z checks, or
// its X checks with @p x_checks.
dem_chunks_spec surface_memory_spec(std::size_t distance, double p,
                                    bool x_checks = false) {
  cudaqx::heterogeneous_map options;
  options.insert("distance", distance);
  const auto matrices =
      css_matrices_from_code(*code::get("surface_code", options));
  return x_checks
             ? phenomenological_memory_spec(matrices.hx, matrices.lx, p, p)
             : phenomenological_memory_spec(matrices.hz, matrices.lz, p, p);
}

// Detection events of one fault column.
std::vector<std::uint8_t> detectors_of(const pw_reference::shot &s,
                                       std::size_t column) {
  std::vector<std::uint8_t> e(s.h.size(), 0);
  e[column] = 1;
  return syndrome_of(s, e);
}

// Row i of a sampled tensor.
std::vector<std::uint8_t> row_of(const cudaqx::tensor<std::uint8_t> &t,
                                 std::size_t i) {
  std::vector<std::uint8_t> row(t.shape()[1]);
  for (std::size_t j = 0; j < row.size(); ++j)
    row[j] = t.at({i, j});
  return row;
}

// Whether a correction is equivalent to a fault: the same detection events
// and the same observables, so they differ by at most a stabilizer.
bool equivalent(const pw_reference::shot &s,
                const std::vector<std::uint8_t> &correction,
                const std::vector<std::uint8_t> &fault) {
  return syndrome_of(s, correction) == syndrome_of(s, fault) &&
         observables_of(s, correction) == observables_of(s, fault);
}

// pymatching keeps the lighter of parallel edges, which boundary columns
// can create.
const cudaqx::heterogeneous_map matching{
    {"merge_strategy", std::string{"smallest_weight"}}};

// Every layout the single-fault test sweeps: the default A/B sizes, the
// interior-commit layout of the same sizes, and both with truncate.
std::vector<window_graph> swept_layouts() {
  return {parallel_graph(layered(2, 1, 3)),
          parallel_graph(layered(3, 2, 2)),
          parallel_graph(interior_commit(3, 2, 2)),
          parallel_graph(with_truncate(layered(2, 1, 3))),
          parallel_graph(with_truncate(interior_commit(3, 2, 2))),
          sliding_graph(2, 5)};
}

// Every window of g, at every shot length up to 30, as the reference and
// the commitment schedule enumerate them: same instances, zones, ports,
// imports, sends and producer instances.
void expect_schedule_matches(const dem_chunks_spec &spec,
                             const window_graph &g) {
  const auto tmpl = std::make_shared<const experiment_template>(spec);
  for (auto R = tmpl->min_rounds(); R <= 30; ++R) {
    const parallel_window_reference reference(spec, g, R, "single_error_lut");
    const auto schedule = schedule_windows(tmpl, g.layers, g.edges, R);
    const auto &windows = reference.windows();
    SCOPED_TRACE("R=" + std::to_string(R));
    ASSERT_EQ(windows.size(), schedule.windows.size());
    for (std::size_t i = 0; i < windows.size(); ++i) {
      const auto &w = windows[i];
      const auto &s = schedule.windows[i];
      SCOPED_TRACE(w.node + "[" + std::to_string(w.k) + "]");
      EXPECT_EQ(w.node, s.node);
      EXPECT_EQ(w.k, s.k);
      EXPECT_EQ(w.rounds, s.rounds);
      EXPECT_EQ(w.commit, s.commit);
      EXPECT_EQ(w.buffers, s.buffers);
      EXPECT_EQ(w.input_exists, s.input.exists);
      EXPECT_EQ(w.output_exists, s.output.exists);
      EXPECT_EQ(w.imports, s.output.imports);
      EXPECT_EQ(w.inputs, s.inputs);
      ASSERT_EQ(w.sends.size(), s.sends.size());
      for (std::size_t j = 0; j < w.sends.size(); ++j) {
        EXPECT_EQ(w.sends[j].id, s.sends[j].id);
        EXPECT_EQ(w.sends[j].mode, s.sends[j].mode);
        EXPECT_EQ(w.sends[j].rounds, s.sends[j].rounds);
      }
    } // end - for(i)
  } // end - for(R)
} // end - expect_schedule_matches()

// The reference's windows and dependencies are the commitment schedule's,
// which is built independently. next_only_spec has faults that reach the
// next round without touching their own, which still sets the width of the
// default sends and imports.
TEST(ParallelWindowReference, WindowsMatchTheSchedule) {
  for (const auto &spec : {arbitrary_memory_spec(5), next_only_spec()})
    for (const auto &g : swept_layouts())
      expect_schedule_matches(spec, g);
}

// The request of g's layer for node.
const window_request &request_of(const window_graph &g,
                                 const std::string &node) {
  return std::find_if(g.layers.begin(), g.layers.end(),
                      [&](const window_layer &l) { return l.node == node; })
      ->request;
}

// The rows of column c of a dense matrix.
std::vector<std::uint32_t> column_rows(const cudaqx::tensor<uint8_t> &m,
                                       std::size_t c) {
  std::vector<std::uint32_t> rows;
  for (std::size_t r = 0; r < m.shape()[0]; ++r)
    if (m.at({r, c}))
      rows.push_back(static_cast<std::uint32_t>(r));
  return rows;
}

// Every production window of g in an R-round shot, built by
// window_from_dem_chunks(), against the reference's slice of the whole shot:
// its rows, the decoder's columns over them with their priors, every shot
// column's observables, and which of its own faults it commits.
void expect_models_match(const std::shared_ptr<const experiment_template> &t,
                         const window_graph &g, std::size_t R) {
  const parallel_window_reference reference(t->spec(), g, R,
                                            "single_error_lut");
  const auto &s = reference.model();
  const auto &windows = reference.windows();
  SCOPED_TRACE("R=" + std::to_string(R));
  for (std::size_t i = 0; i < windows.size(); ++i) {
    const auto &rw = windows[i];
    const auto w = window_from_dem_chunks(t, request_of(g, rw.node), rw.k, R);
    const auto model = dense(w);
    const auto &h = model.detector_error_matrix;
    const auto &o = model.observables_flips_matrix;
    const auto &columns = reference.decoder_columns(i);
    SCOPED_TRACE(rw.node + "[" + std::to_string(rw.k) + "]");
    ASSERT_EQ(w.num_own_rows, rw.num_own_rows);
    ASSERT_EQ(h.shape()[0], rw.rows.size());
    ASSERT_EQ(w.num_decoder_columns(), columns.size());
    for (std::size_t c = 0; c < columns.size(); ++c) {
      EXPECT_EQ(column_rows(h, c), columns[c]) << "column " << c;
      EXPECT_EQ(w.model.priors[c], reference.priors(i)[c]) << c;
    }
    for (std::size_t c = 0; c < rw.columns.size(); ++c)
      EXPECT_EQ(column_rows(o, c), s.o[rw.columns[c]]) << "column " << c;
    for (std::size_t c = 0; c < rw.num_faults; ++c)
      EXPECT_EQ(rw.committed[c] != 0,
                c >= w.commit_columns.begin && c < w.commit_columns.end)
          << "column " << c;
  } // end - for(i)
} // end - expect_models_match()

// The production models agree with the reference's, which slices the whole
// shot independently, for every layout and shot length up to 30. The
// reference does not model the column options; the DecodingWindowColumns
// tests check merged windows against these unmerged ones instead.
TEST(ParallelWindowReference, ModelsMatchTheWindows) {
  for (const auto &spec :
       {arbitrary_memory_spec(5), multi_terminal_memory_spec(5, 3),
        surface_memory_spec(3, 0.01)}) {
    const auto tmpl = std::make_shared<const experiment_template>(spec);
    for (const auto &g : swept_layouts())
      for (auto R = tmpl->min_rounds(); R <= 30; ++R)
        expect_models_match(tmpl, g, R);
  }
}

// Every single detectable fault decodes to an equivalent correction, at
// every shot length, with one single_error_lut per window, and every window
// explains its input. This covers every straddler and every terminal clip.
// rep5_spec has two faults with the same rows and different observables,
// which no decoder can tell apart, so the sweep uses memories without them.
TEST(ParallelWindowReference, SingleFaultsDecodeExactly) {
  for (const auto &spec :
       {arbitrary_memory_spec(5), multi_terminal_memory_spec(5, 3),
        surface_memory_spec(3, 0.01)}) {
    for (const auto &g : swept_layouts()) {
      for (auto R = experiment_template(spec).min_rounds(); R <= 30; ++R) {
        parallel_window_reference reference(spec, g, R, "single_error_lut");
        const auto &s = reference.model();
        SCOPED_TRACE("R=" + std::to_string(R));
        for (std::size_t c = 0; c < s.h.size(); ++c) {
          std::vector<std::uint8_t> fault(s.h.size(), 0);
          if (s.h[c].empty())
            continue;
          fault[c] = 1;
          const auto got = reference.decode(detectors_of(s, c));
          EXPECT_TRUE(equivalent(s, got.errors, fault)) << "column " << c;
          EXPECT_TRUE(got.satisfied) << "column " << c;
        }
      } // end - for(R)
    } // end - for(g)
  } // end - for(spec)
} // end - TEST(ParallelWindowReference, SingleFaultsDecodeExactly)

// Without either send, some single fault decodes wrongly in each layout, so
// each send is needed for single faults to decode exactly. Without the
// forward delta, a measurement error in A's last commit round reaches B's
// first round, where a boundary data fault of B explains it a second time.
// Without the backward residual, B's imports keep detection events A's
// commit already explains, and B explains them again. PyMatching explains
// whatever it is given; single_error_lut commits nothing for a pattern no
// single column explains, which hides the missing residual.
TEST(ParallelWindowReference, SendsAreNeeded) {
  constexpr std::size_t R = 20; // two periods of each layout
  const auto spec = surface_memory_spec(3, 0.01);
  for (const auto &g : {parallel_graph(layered(2, 1, 3)),
                        parallel_graph(interior_commit(3, 2, 2))}) {
    parallel_window_reference reference(spec, g, R, "pymatching", matching);
    const auto &s = reference.model();
    for (const std::string send : {"forward", "backward"}) {
      std::size_t wrong = 0;
      for (std::size_t c = 0; c < s.h.size(); ++c) {
        std::vector<std::uint8_t> fault(s.h.size(), 0);
        const auto detectors = detectors_of(s, c);
        fault[c] = 1;
        EXPECT_TRUE(equivalent(s, reference.decode(detectors).errors, fault))
            << "column " << c;
        wrong +=
            !equivalent(s, reference.decode(detectors, {send}).errors, fault);
      }
      EXPECT_GT(wrong, 0u) << "without " << send;
    } // end - for(send)
  } // end - for(g)
} // end - TEST(ParallelWindowReference, SendsAreNeeded)

// commit_window() on the production window, from the reference's detectors
// and estimate, commits the reference's faults and gives its sends and frame
// update, which the reference takes from the whole shot.
void expect_commit_matches(const decoding_window &w,
                           const pw_reference::reference_window &rw,
                           const pw_reference::window_decode &d) {
  auto estimate = d.estimate;
  std::vector<std::size_t> committed;
  estimate.resize(w.num_decoder_columns() + w.num_logical_error_columns, 0);
  const auto out = commit_window(w, d.detectors, estimate);
  for (std::size_t c = 0; c < rw.num_faults; ++c)
    if (out.committed[c])
      committed.push_back(rw.columns[c]);
  ASSERT_EQ(committed, d.committed);
  ASSERT_EQ(out.sends, d.sends);
  ASSERT_EQ(out.frame, d.frame);
}

// On sampled shots where every window converged, the committed faults
// reproduce every detection event of the shot (the soundness invariant),
// and every window's solution explains its input (what verify_residual
// checks). From the reference's detectors and estimate, every production
// window commits the same faults and gives the same sends and frame update.
TEST(ParallelWindowReference, SampledShotsAreSound) {
  constexpr std::size_t R = 20;        // two periods of each layout
  constexpr std::size_t shots = 10000; // enough to reach every window variant
  for (const auto &spec :
       {arbitrary_memory_spec(5), surface_memory_spec(3, 0.02)}) {
    const auto tmpl = std::make_shared<const experiment_template>(spec);
    for (const auto &g : {parallel_graph(layered(3, 3, 9)),
                          parallel_graph(interior_commit(3, 3, 9)),
                          parallel_graph(with_truncate(layered(3, 3, 9)))}) {
      parallel_window_reference reference(spec, g, R, "pymatching", matching);
      const auto &s = reference.model();
      const auto &windows = reference.windows();
      const auto [detectors, errors] = dem_sampler::cpu::sample_dem(
          s.dem.detector_error_matrix, shots, s.dem.error_rates, 11);
      std::vector<decoding_window> production;
      std::size_t checked = 0;
      for (const auto &rw : windows)
        production.push_back(
            window_from_dem_chunks(tmpl, request_of(g, rw.node), rw.k, R));
      for (std::size_t i = 0; i < shots; ++i) {
        const auto syndrome = row_of(detectors, i);
        const auto got = reference.decode(syndrome);
        if (!got.converged)
          continue;
        ++checked;
        ASSERT_EQ(syndrome_of(s, got.errors), syndrome) << "shot " << i;
        ASSERT_TRUE(got.satisfied) << "shot " << i;
        for (std::size_t j = 0; j < windows.size(); ++j)
          ASSERT_NO_FATAL_FAILURE(
              expect_commit_matches(production[j], windows[j], got.windows[j]))
              << "shot " << i << ", window " << j;
      }
      EXPECT_EQ(checked, shots);
    } // end - for(g)
  } // end - for(spec)
} // end - TEST(ParallelWindowReference, SampledShotsAreSound)

// Windowed decoding agrees with monolithic matching on every shot with at
// most one fault, and the two are right on the same shots but for a few: the
// logical error rates, near 0.11 at d = 3 and 0.06 at d = 5, then differ by
// at most 0.0033. The bound leaves room for samples that differ between
// standard libraries; on this one the two disagree on at most 2 shots.
TEST(ParallelWindowReference, TracksMonolithicMatching) {
  constexpr std::size_t shots = 3000;     // a few hundred logical errors
  constexpr std::size_t disagreeing = 10; // shots one decoder alone gets right
  constexpr double p = 0.01;              // well below threshold
  for (const std::size_t d : {3, 5}) {
    const auto spec = surface_memory_spec(d, p);
    const auto c = static_cast<std::int64_t>(d);
    const std::size_t R = 8 * d + 1; // two periods of the layouts below
    for (const auto &g : {parallel_graph(layered(c, c, 3 * c)),
                          parallel_graph(interior_commit(c, c, 3 * c))}) {
      parallel_window_reference reference(spec, g, R, "pymatching", matching);
      const auto &s = reference.model();
      const auto monolithic = make_decoder(s.h, s.row.back(), s.dem.error_rates,
                                           "pymatching", matching);
      const auto [detectors, errors] = dem_sampler::cpu::sample_dem(
          s.dem.detector_error_matrix, shots, s.dem.error_rates, 13);
      std::size_t windowed_wrong = 0;
      std::size_t monolithic_wrong = 0;
      std::size_t differ = 0;
      for (std::size_t i = 0; i < shots; ++i) {
        const auto syndrome = row_of(detectors, i);
        const auto fault = row_of(errors, i);
        const auto truth = observables_of(s, fault);
        const auto windowed = reference.decode(syndrome).observables;
        const auto out = monolithic->decode(
            std::vector<float_t>(syndrome.begin(), syndrome.end()));
        std::vector<std::uint8_t> matched(out.result.size());
        for (std::size_t j = 0; j < matched.size(); ++j)
          matched[j] = convert_soft_to_hard(out.result[j]);
        const auto whole = observables_of(s, matched);
        if (std::accumulate(fault.begin(), fault.end(), 0u) <= 1)
          EXPECT_EQ(windowed, truth) << "d=" << d << " shot " << i;
        windowed_wrong += windowed != truth;
        monolithic_wrong += whole != truth;
        differ += (windowed != truth) != (whole != truth);
      } // end - for(i)
      EXPECT_LE(differ, disagreeing)
          << "d=" << d << ": windowed " << windowed_wrong << ", monolithic "
          << monolithic_wrong << " of " << shots;
    } // end - for(g)
  } // end - for(d)
} // end - TEST(ParallelWindowReference, TracksMonolithicMatching)

// The shot rows of a window's model rows: its own rounds' rows, then its
// imports', as the template lays out the shot.
std::vector<std::size_t> shot_rows(const decoding_window &w) {
  const auto &t = *w.context;
  const auto R = w.shot_rounds;
  std::vector<std::size_t> rows;
  for (auto r = t.row_offset(w.rounds.begin, R);
       r < t.row_offset(w.rounds.end, R); ++r)
    rows.push_back(r);
  if (!w.output.imports.empty())
    for (auto r = t.row_offset(w.output.imports.begin, R);
         r < t.row_offset(w.output.imports.end, R); ++r)
      rows.push_back(r);
  return rows;
}

// One production window's decode, with the detectors it decoded.
struct production_decode {
  std::vector<std::uint8_t> detectors;
  window_solution solution;
};

// Every window of g in an R-round shot, built, received and decoded by the
// production code alone, one at a time in the reference's order: a window's
// detectors come from the shot by the template's offsets, and what its
// producers sent arrives through receive_send(). Each window keeps one
// workspace for every shot, as a node would.
class production_windows {
public:
  production_windows(const std::shared_ptr<const experiment_template> &t,
                     const window_graph &g, std::size_t R,
                     const std::vector<std::size_t> &order,
                     const std::string &decoder_name,
                     const cudaqx::heterogeneous_map &params = {})
      : schedule_(schedule_windows(t, g.layers, g.edges, R)), order_(order) {
    for (std::size_t i = 0; i < schedule_.windows.size(); ++i) {
      const auto &s = schedule_.windows[i];
      index_[{s.node, s.k}] = i;
      windows_.push_back(
          window_from_dem_chunks(t, request_of(g, s.node), s.k, R));
      decoders_.push_back(
          make_window_decoder(windows_.back(), decoder_name, params));
      workspaces_.push_back(make_window_workspace(windows_.back()));
    }
  }

  // Each window's decode of one shot's detection events, in schedule order.
  std::vector<production_decode> decode(const std::vector<std::uint8_t> &shot) {
    std::vector<production_decode> out(windows_.size());
    for (const auto i : order_) {
      auto &d = out[i];
      for (const auto row : shot_rows(windows_[i]))
        d.detectors.push_back(shot[row]);
      for (const auto &input : schedule_.windows[i].inputs) {
        if (!input.exists)
          continue;
        const auto p = index_.at({input.from_node, input.k});
        const auto &sends = windows_[p].sends;
        const auto send = static_cast<std::size_t>(
            std::find_if(sends.begin(), sends.end(),
                         [&](const window_send &x) {
                           return x.id == input.from_output;
                         }) -
            sends.begin());
        receive_send(windows_[i], windows_[p], send,
                     out[p].solution.outputs.sends.at(send), d.detectors);
      }
      solve_window(windows_[i], decoders_[i].get(), d.detectors,
                   workspaces_[i]);
      d.solution = workspaces_[i].solution;
    } // end - for(i)
    return out;
  } // end - decode()

  const std::vector<decoding_window> &windows() const { return windows_; }

private:
  window_schedule schedule_;
  std::vector<std::size_t> order_;
  std::map<std::pair<std::string, std::int64_t>, std::size_t> index_;
  std::vector<decoding_window> windows_;
  std::vector<std::unique_ptr<decoder>> decoders_;
  std::vector<window_workspace> workspaces_;
};

// Each production window's decode equals the reference's bit for bit: its
// detectors after receiving, its estimate over the decoder's columns,
// convergence and H e = d, and the faults it commits, its sends and its frame
// update.
void expect_decodes_match(const parallel_window_reference &reference,
                          const production_windows &production,
                          const std::vector<production_decode> &got,
                          const pw_reference::result &want) {
  for (std::size_t i = 0; i < got.size(); ++i) {
    const auto &rw = reference.windows()[i];
    const auto &w = production.windows()[i];
    const auto &mine = got[i].solution;
    const auto &theirs = want.windows[i];
    std::vector<std::size_t> committed;
    SCOPED_TRACE(rw.node + "[" + std::to_string(rw.k) + "]");
    ASSERT_EQ(mine.outputs.committed.size(), w.model.o.num_cols());
    for (std::size_t c = 0; c < rw.num_faults; ++c)
      if (mine.outputs.committed[c])
        committed.push_back(rw.columns[c]);
    ASSERT_EQ(got[i].detectors, theirs.detectors);
    ASSERT_EQ(std::vector<std::uint8_t>(mine.estimate.begin(),
                                        mine.estimate.begin() +
                                            w.num_decoder_columns()),
              theirs.estimate);
    ASSERT_EQ(mine.converged, theirs.converged);
    ASSERT_EQ(mine.satisfied, theirs.satisfied);
    ASSERT_EQ(committed, theirs.committed);
    ASSERT_EQ(mine.outputs.sends, theirs.sends);
    ASSERT_EQ(mine.outputs.frame, theirs.frame);
  } // end - for(i)
} // end - expect_decodes_match()

// The production windows, decoded serially with their own decoders, decode
// every single fault as the reference does, window by window, for every
// layout and shot length up to 30.
TEST(ParallelWindowReference, ProductionDecodesSingleFaultsAlike) {
  for (const auto &spec :
       {arbitrary_memory_spec(5), multi_terminal_memory_spec(5, 3),
        surface_memory_spec(3, 0.01)}) {
    const auto tmpl = std::make_shared<const experiment_template>(spec);
    for (const auto &g : swept_layouts()) {
      for (auto R = tmpl->min_rounds(); R <= 30; ++R) {
        parallel_window_reference reference(spec, g, R, "single_error_lut");
        production_windows production(tmpl, g, R, reference.order(),
                                      "single_error_lut");
        const auto &s = reference.model();
        SCOPED_TRACE("R=" + std::to_string(R));
        for (std::size_t c = 0; c < s.h.size(); ++c) {
          const auto detectors = detectors_of(s, c);
          ASSERT_NO_FATAL_FAILURE(expect_decodes_match(
              reference, production, production.decode(detectors),
              reference.decode(detectors)))
              << "column " << c;
        }
      } // end - for(R)
    } // end - for(g)
  } // end - for(spec)
} // end - TEST(ParallelWindowReference, ProductionDecodesSingleFaultsAlike)

// The same on sampled shots with PyMatching, where windows commit several
// faults and send what they leave.
TEST(ParallelWindowReference, ProductionDecodesSampledShotsAlike) {
  constexpr std::size_t R = 20;       // two periods of each layout
  constexpr std::size_t shots = 2000; // a few hundred with several faults
  for (const auto &spec :
       {arbitrary_memory_spec(5), surface_memory_spec(3, 0.02)}) {
    const auto tmpl = std::make_shared<const experiment_template>(spec);
    for (const auto &g : {parallel_graph(layered(3, 3, 9)),
                          parallel_graph(interior_commit(3, 3, 9)),
                          parallel_graph(with_truncate(layered(3, 3, 9)))}) {
      parallel_window_reference reference(spec, g, R, "pymatching", matching);
      production_windows production(tmpl, g, R, reference.order(), "pymatching",
                                    matching);
      const auto &s = reference.model();
      const auto [detectors, errors] = dem_sampler::cpu::sample_dem(
          s.dem.detector_error_matrix, shots, s.dem.error_rates, 17);
      for (std::size_t i = 0; i < shots; ++i) {
        const auto syndrome = row_of(detectors, i);
        ASSERT_NO_FATAL_FAILURE(expect_decodes_match(
            reference, production, production.decode(syndrome),
            reference.decode(syndrome)))
            << "shot " << i;
      }
    } // end - for(g)
  } // end - for(spec)
} // end - TEST(ParallelWindowReference, ProductionDecodesSampledShotsAlike)

// A send reaches its receiver only on the rows it is meant for: a delta on
// its own rows and a residual on its imports, in the same shot, one value per
// row. Delivered to the wrong window, or with the wrong values, it is
// rejected.
TEST(DecodingWindow, ReceiveSendRejectsRowsItCannotTake) {
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  const auto layers = layered(2, 2, 3);
  const std::size_t R = 20;
  const auto a = window_from_dem_chunks(tmpl, layers.a, 1, R);
  const auto b = window_from_dem_chunks(tmpl, layers.b, 1, R);
  const auto next_b = window_from_dem_chunks(tmpl, layers.b, 2, R);
  const auto other_shot = window_from_dem_chunks(tmpl, layers.b, 2, R + 1);
  const std::vector<std::uint8_t> forward(a.sends[0].rows.size(), 1);
  const std::vector<std::uint8_t> backward(a.sends[1].rows.size(), 1);
  auto detectors = std::vector<std::uint8_t>(next_b.model.h.num_rows(), 0);
  ASSERT_EQ(a.sends[0].id, "forward");
  ASSERT_EQ(a.sends[1].id, "backward");
  // A[1].forward reaches B[2]'s own rows; A[1].backward is B[1]'s imports.
  receive_send(next_b, a, 0, forward, detectors);
  EXPECT_EQ(std::count(detectors.begin(), detectors.end(), 1),
            static_cast<std::ptrdiff_t>(forward.size()));
  detectors.assign(b.model.h.num_rows(), 0);
  receive_send(b, a, 1, backward, detectors);
  EXPECT_EQ(std::count(detectors.begin(), detectors.end(), 1),
            static_cast<std::ptrdiff_t>(backward.size()));
  EXPECT_THROW(receive_send(b, a, 0, forward, detectors),
               std::invalid_argument);
  EXPECT_THROW(receive_send(next_b, a, 1, backward, detectors),
               std::invalid_argument);
  EXPECT_THROW(receive_send(next_b, a, 0, {1}, detectors),
               std::invalid_argument);
  EXPECT_THROW(receive_send(other_shot, a, 0, forward, detectors),
               std::invalid_argument);
  EXPECT_THROW(receive_send(next_b, a, 2, forward, detectors),
               std::invalid_argument);
} // end - TEST(DecodingWindow, ReceiveSendRejectsRowsItCannotTake)

// A window with nothing to decode has no decoder: its estimate is zero, it
// commits nothing, and it explains its detectors only when they are zero.
TEST(DecodingWindow, AWindowWithoutADecoderCommitsNothing) {
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  const auto w = window_from_dem_chunks(tmpl, layered(2, 2, 3).a, 1, 20);
  std::vector<std::uint8_t> detectors(w.model.h.num_rows(), 0);
  auto ws = make_window_workspace(w);
  solve_window(w, nullptr, detectors, ws);
  const auto quiet = ws.solution;
  detectors[0] = 1;
  solve_window(w, nullptr, detectors, ws);
  const auto loud = ws.solution;
  EXPECT_EQ(quiet.estimate, std::vector<std::uint8_t>(w.model.o.num_cols(), 0));
  EXPECT_TRUE(quiet.satisfied);
  EXPECT_FALSE(loud.satisfied);
  EXPECT_EQ(loud.outputs.frame,
            std::vector<std::uint8_t>(w.model.o.num_rows(), 0));
  EXPECT_NE(make_window_decoder(w, "single_error_lut"), nullptr);
}

// A decoder whose params make it misreport what a window decoder must be:
// observables instead of fault columns, or one detector or column more than
// the window has.
class window_misfit_probe final : public decoder {
public:
  window_misfit_probe(decoder_init inputs,
                      const cudaqx::heterogeneous_map &params)
      : decoder(std::move(inputs),
                decoder_output_request{params.get<bool>("observables", false)
                                           ? decode_result_type::observables
                                           : decode_result_type::errors}) {
    syndrome_size += params.get<std::size_t>("extra_rows", 0);
    block_size += params.get<std::size_t>("extra_columns", 0);
  }

  decoder_result decode(const std::vector<float_t> &) override {
    return {true, std::vector<float_t>(block_size, 0.0)};
  }

  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      window_misfit_probe,
      static std::unique_ptr<decoder> create(
          decoder_init inputs, std::optional<decoder_output_request>,
          const cudaqx::heterogeneous_map &params) {
        return std::make_unique<window_misfit_probe>(std::move(inputs), params);
      })
};
CUDAQ_EXT_PT_REGISTER_TYPE(window_misfit_probe)

// A window's decoder must return fault columns, take the window's rows and
// return its decoder columns; any other is rejected when it is made.
TEST(DecodingWindow, MakeWindowDecoderRejectsADecoderThatDoesNotFit) {
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  const auto w = window_from_dem_chunks(tmpl, layered(2, 2, 3).a, 1, 20);
  const auto rows = std::to_string(w.model.h.num_rows());
  const auto columns = std::to_string(w.num_decoder_columns());
  const auto made = [&](const cudaqx::heterogeneous_map &params) {
    return
        [&w, params] { make_window_decoder(w, "window_misfit_probe", params); };
  };
  EXPECT_NE(make_window_decoder(w, "window_misfit_probe"), nullptr);
  expect_error(made({{"observables", true}}),
               "make_window_decoder: decoder 'window_misfit_probe' returns "
               "observables");
  expect_error(made({{"extra_rows", std::size_t{1}}}),
               "make_window_decoder: decoder 'window_misfit_probe' takes " +
                   std::to_string(w.model.h.num_rows() + 1) +
                   " detectors and returns " + columns,
               "window 1 has " + rows + " rows and " + columns);
  expect_error(made({{"extra_columns", std::size_t{1}}}),
               "takes " + rows + " detectors and returns " +
                   std::to_string(w.num_decoder_columns() + 1));
} // end - TEST(DecodingWindow, MakeWindowDecoderRejectsADecoderThatDoesNotFit)

// A workspace serves only a window of its own size: solving or committing on
// another window's is rejected before anything is written.
TEST(DecodingWindow, AWorkspaceServesOnlyItsOwnWindow) {
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  const auto layers = layered(2, 2, 3);
  const auto a = window_from_dem_chunks(tmpl, layers.a, 1, 20);
  const auto b = window_from_dem_chunks(tmpl, layers.b, 1, 20);
  const std::vector<std::uint8_t> detectors(a.model.h.num_rows(), 0);
  auto a_ws = make_window_workspace(a);
  auto b_ws = make_window_workspace(b);
  ASSERT_NE(a.model.h.num_rows(), b.model.h.num_rows());
  expect_error([&] { solve_window(a, nullptr, detectors, b_ws); },
               "solve_window: the workspace is not sized for window 1");
  expect_error([&] { commit_window(a, detectors, b_ws); },
               "commit_window: the workspace is not sized for window 1");
  // One value short of a send.
  a_ws.solution.outputs.sends.back().pop_back();
  expect_error([&] { commit_window(a, detectors, a_ws); },
               "commit_window: the workspace is not sized for window 1");
}

// Decodes with @p inner, counting what each of its decode() calls
// allocates, so a test can tell its caller's allocations from the decoder's
// own in the same call.
class allocation_counting_decoder final : public decoder {
public:
  allocation_counting_decoder(const decoding_window &window,
                              std::unique_ptr<decoder> inner)
      : decoder(decoder_init(window.model.h)), inner_(std::move(inner)) {}

  decoder_result decode(const std::vector<float_t> &syndrome) override {
    decoder_result result;
    last_decode_allocations_ =
        allocation_counter::during([&] { result = inner_->decode(syndrome); });
    return result;
  }

  std::size_t last_decode_allocations() const {
    return last_decode_allocations_;
  }

private:
  std::unique_ptr<decoder> inner_;
  std::size_t last_decode_allocations_ = 0;
};

// A count that ends in an exception stops counting, so the test's own
// allocations after it are not counted.
TEST(AllocationCounter, AThrowingRunStopsCounting) {
  EXPECT_THROW(allocation_counter::during(
                   [] { throw std::runtime_error("from the run"); }),
               std::runtime_error);
  EXPECT_FALSE(allocation_counter::counting);
}

// On a workspace sized beforehand, receiving a send, solving a window
// without a decoder and committing allocate nothing, and solving with a
// decoder allocates only what the decoder's own decode() does in that call.
// The results match a fresh workspace's, so nothing is left over from the
// last shot.
TEST(DecodingWindow, TheDecodeStepAllocatesNothingPerShot) {
  if (QEC_TEST_SANITIZED)
    GTEST_SKIP() << "a sanitizer's allocator replaces the counting operator "
                    "new";
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  const auto layers = layered(2, 2, 3);
  const std::size_t R = 20;
  const auto a = window_from_dem_chunks(tmpl, layers.a, 1, R);
  const auto next_b = window_from_dem_chunks(tmpl, layers.b, 2, R);
  allocation_counting_decoder dec(a,
                                  make_window_decoder(a, "single_error_lut"));
  const std::vector<std::uint8_t> forward(a.sends[0].rows.size(), 1);
  std::vector<std::uint8_t> b_detectors(next_b.model.h.num_rows(), 0);
  std::vector<std::uint8_t> a_detectors(a.model.h.num_rows(), 0);
  auto a_ws = make_window_workspace(a);
  auto b_ws = make_window_workspace(next_b);
  const auto allocations = [](const auto &run) {
    return allocation_counter::during(run);
  };
  // The detectors fault column c of A flips.
  const auto fault = [&](std::size_t c) {
    std::vector<std::uint8_t> d(a.model.h.num_rows(), 0);
    for (auto p = a.model.h.ptr()[c]; p < a.model.h.ptr()[c + 1]; ++p)
      d[a.model.h.indices()[p]] = 1;
    return d;
  };
  // ws holds what a fresh workspace's decode of the same detectors gives.
  const auto expect_fresh = [](const decoding_window &w, decoder *d,
                               const std::vector<std::uint8_t> &detectors,
                               const window_workspace &ws) {
    auto fresh = make_window_workspace(w);
    solve_window(w, d, detectors, fresh);
    EXPECT_EQ(ws.solution.estimate, fresh.solution.estimate);
    EXPECT_EQ(ws.solution.satisfied, fresh.solution.satisfied);
    EXPECT_EQ(ws.solution.outputs.committed, fresh.solution.outputs.committed);
    EXPECT_EQ(ws.solution.outputs.sends, fresh.solution.outputs.sends);
    EXPECT_EQ(ws.solution.outputs.frame, fresh.solution.outputs.frame);
  };
  // The counter sees plain and aligned allocations alike.
  ASSERT_EQ(allocations([] {
              constexpr std::align_val_t line{64}; // a cache line
              ::operator delete(::operator new(8));
              ::operator delete(::operator new(8, line), line);
            }),
            2u);
  // A first shot commits A's first commit column, leaving its estimate,
  // sends and frame in the workspace.
  a_detectors = fault(a.commit_columns.begin);
  solve_window(a, &dec, a_detectors, a_ws);
  ASSERT_EQ(a_ws.solution.outputs.committed[a.commit_columns.begin], 1);
  // The next shot commits another.
  a_detectors = fault(a.commit_columns.begin + 1);
  EXPECT_EQ(
      allocations([&] { receive_send(next_b, a, 0, forward, b_detectors); }),
      0u);
  EXPECT_EQ(
      allocations([&] { solve_window(next_b, nullptr, b_detectors, b_ws); }),
      0u);
  EXPECT_EQ(allocations([&] { commit_window(next_b, b_detectors, b_ws); }), 0u);
  // Counted first, so that the decoder's count read next is this call's.
  const auto solved =
      allocations([&] { solve_window(a, &dec, a_detectors, a_ws); });
  EXPECT_EQ(solved, dec.last_decode_allocations());
  EXPECT_EQ(a_ws.solution.outputs.committed[a.commit_columns.begin], 0);
  expect_fresh(a, &dec, a_detectors, a_ws);
  expect_fresh(next_b, nullptr, b_detectors, b_ws);
} // end - TEST(DecodingWindow, TheDecodeStepAllocatesNothingPerShot)

// single_error_lut that also lists the columns that fired, counting the
// decodes it is asked for each way. `extra`, when set, is added to its
// next list; with `fail`, that list is then abandoned by a throw.
class listing_lut final : public decoder, public fired_column_provider {
public:
  static inline std::size_t dense_decodes = 0;
  static inline std::size_t listed_decodes = 0;
  static inline std::optional<std::uint32_t> extra;
  static inline bool fail = false;

  listing_lut(decoder_init inputs, decoder_output_request output,
              const cudaqx::heterogeneous_map &params)
      : decoder(inputs, output),
        inner_(get_decoder("single_error_lut", inputs, output, params)) {}

  decoder_result decode(const std::vector<float_t> &syndrome) override {
    ++dense_decodes;
    return inner_->decode(syndrome);
  }

  bool decode_fired_columns(const std::vector<float_t> &syndrome,
                            std::vector<std::uint32_t> &columns) override {
    const auto result = inner_->decode(syndrome);
    ++listed_decodes;
    columns.clear();
    for (std::uint32_t c = 0; c < result.result.size(); ++c)
      if (convert_soft_to_hard(result.result[c]))
        columns.push_back(c);
    if (extra)
      columns.push_back(*extra);
    extra.reset();
    if (fail) {
      fail = false;
      throw std::invalid_argument("listing_lut: failed mid-list");
    }
    return result.converged;
  } // end - decode_fired_columns()

  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      listing_lut,
      static std::unique_ptr<decoder> create(
          decoder_init inputs, std::optional<decoder_output_request> output,
          const cudaqx::heterogeneous_map &params) {
        return std::make_unique<listing_lut>(
            std::move(inputs),
            output.value_or(decoder_output_request{decode_result_type::errors}),
            params);
      })

private:
  std::unique_ptr<decoder> inner_;
};
CUDAQ_EXT_PT_REGISTER_TYPE(listing_lut)

// A decoder that lists the columns that fired is asked for the list and
// not for its dense result, and the window's solution is the one the dense
// result gives, shot after shot in one workspace. A column listed twice,
// or one the window does not have, is rejected, as is a list the decoder
// throws from, and the workspace decodes the next shot as a fresh one does.
TEST(DecodingWindow, ADecoderThatListsItsColumnsIsAskedForTheList) {
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  // A bulk window with buffers on both sides.
  const auto w = window_from_dem_chunks(tmpl, layered(2, 2, 3).a, 1, 20);
  const auto c1 = w.commit_columns.begin;
  const auto c2 = w.commit_columns.end - 1;
  const auto dense = make_window_decoder(w, "single_error_lut");
  const auto listing = make_window_decoder(w, "listing_lut");
  const auto columns = static_cast<std::uint32_t>(w.model.h.num_cols());
  auto dense_ws = make_window_workspace(w);
  auto listing_ws = make_window_workspace(w);
  // The detectors the faults @p fired flip together.
  const auto detectors_of = [&](std::initializer_list<std::size_t> fired) {
    std::vector<std::uint8_t> d(w.model.h.num_rows(), 0);
    for (const auto c : fired)
      for (auto p = w.model.h.ptr()[c]; p < w.model.h.ptr()[c + 1]; ++p)
        d[w.model.h.indices()[p]] ^= 1;
    return d;
  };
  const auto expect_alike = [&](const std::vector<std::uint8_t> &detectors) {
    solve_window(w, dense.get(), detectors, dense_ws);
    solve_window(w, listing.get(), detectors, listing_ws);
    EXPECT_EQ(listing_ws.solution.estimate, dense_ws.solution.estimate);
    EXPECT_EQ(listing_ws.solution.converged, dense_ws.solution.converged);
    EXPECT_EQ(listing_ws.solution.satisfied, dense_ws.solution.satisfied);
    EXPECT_EQ(listing_ws.solution.outputs.committed,
              dense_ws.solution.outputs.committed);
    EXPECT_EQ(listing_ws.solution.outputs.sends,
              dense_ws.solution.outputs.sends);
    EXPECT_EQ(listing_ws.solution.outputs.frame,
              dense_ws.solution.outputs.frame);
  }; // end - expect_alike()
  ASSERT_GT(c1, 0u);
  listing_lut::dense_decodes = 0;
  listing_lut::listed_decodes = 0;
  for (const auto &detectors :
       {detectors_of({c1}), detectors_of({0}), detectors_of({}),
        detectors_of({c2}), detectors_of({c1, c2})})
    expect_alike(detectors);
  EXPECT_EQ(listing_lut::dense_decodes, 0u);
  EXPECT_EQ(listing_lut::listed_decodes, 5u);

  listing_lut::extra = columns;
  expect_error(
      [&] { solve_window(w, listing.get(), detectors_of({c1}), listing_ws); },
      "solve_window: the decoder listed column " + std::to_string(columns) +
          " of a window with " + std::to_string(columns));
  expect_alike(detectors_of({c2}));
  listing_lut::extra = static_cast<std::uint32_t>(c1);
  expect_error(
      [&] { solve_window(w, listing.get(), detectors_of({c1}), listing_ws); },
      "solve_window: the decoder listed column " + std::to_string(c1) +
          " twice");
  expect_alike(detectors_of({c2}));
  // Thrown from with a column the window does not have on its list, which
  // the next solve would otherwise clear.
  listing_lut::extra = columns;
  listing_lut::fail = true;
  expect_error(
      [&] { solve_window(w, listing.get(), detectors_of({c1}), listing_ws); },
      "listing_lut: failed mid-list");
  EXPECT_TRUE(listing_ws.fired.empty());
  expect_alike(detectors_of({c2}));
} // end - TEST(DecodingWindow, ADecoderThatListsItsColumnsIsAskedForTheList)

// ---------------------------------------------------------------------------
// Ingest core
// ---------------------------------------------------------------------------

// multi_terminal_memory_spec with three suffix phases, the first of which
// forms its detectors from its own measurements alone, unlike bulk, so a
// suffix round taken for bulk would form other detectors.
dem_chunks_spec distinct_suffix_spec() {
  auto spec = multi_terminal_memory_spec(5, 3);
  for (auto &phase : spec.phases)
    if (phase.id == phase_id::from_name("terminal0"))
      phase.spec.D_sparse = {4, -1, 5, -1, 6, -1, 7, -1};
  return spec;
}

// Expect check() to throw E mentioning text.
template <typename E, typename Check>
void expect_throw(Check &&check, const std::string &text) {
  try {
    check();
    ADD_FAILURE() << "expected: " << text;
  } catch (const E &e) {
    EXPECT_NE(std::string(e.what()).find(text), std::string::npos) << e.what();
  }
}

// A shot of R rounds on spec: random measurements, and the detectors the
// closed model's D forms from them, independently of ingest.
struct shot {
  std::shared_ptr<const experiment_template> context;
  std::size_t R = 0;
  std::vector<std::uint8_t> measurements;
  std::vector<std::uint8_t> detectors;

  shot(const dem_chunks_spec &spec, std::size_t rounds, std::mt19937 &rng)
      : context(std::make_shared<const experiment_template>(spec)), R(rounds) {
    auto expanded = spec;
    expanded.num_rounds = R;
    const auto d = dem_chunks_to_d_sparse(expanded);
    measurements.resize(context->measurement_offset(R, R));
    for (auto &m : measurements)
      m = static_cast<std::uint8_t>(rng() & 1);
    detectors.assign(d.size(), 0);
    for (std::size_t r = 0; r < d.size(); ++r)
      for (const auto c : d[r])
        detectors[r] ^= measurements.at(c);
  }

  // Round r's detectors.
  std::vector<std::uint8_t> round(std::int64_t r) const {
    const auto i = static_cast<std::size_t>(r);
    return {detectors.begin() + context->row_offset(i, R),
            detectors.begin() + context->row_offset(i + 1, R)};
  }

  // The readout round's measurements through the last phase's m2o_sparse.
  std::vector<std::uint8_t> logical() const {
    std::vector<std::uint8_t> out;
    std::uint8_t value = 0;
    const auto base = context->measurement_offset(R - 1, R);
    for (const auto i : context->readout()) {
      if (i == -1) {
        out.push_back(value);
        value = 0;
      } else {
        value ^= measurements.at(base + static_cast<std::size_t>(i));
      }
    }
    return out;
  }
};

// Ingest's layers for requests, each with a pool of three views.
std::vector<ingest_layer> layers_of(const std::vector<window_request> &reqs) {
  std::vector<ingest_layer> out;
  for (const auto &request : reqs)
    out.push_back({request, 3});
  return out;
}

// The view is the shot's window k of its layer, rows and variant alike.
void expect_view(const ingest_core &core, const shot &s,
                 const std::vector<window_request> &requests,
                 const window_view &view) {
  const auto &request = requests.at(view.layer);
  const auto placed = place_window(s.context, request, view.k, s.R);
  SCOPED_TRACE("layer " + std::to_string(view.layer) + ", window " +
               std::to_string(view.k));
  EXPECT_EQ(view.rounds, placed.rounds);
  EXPECT_EQ(
      view.first_row,
      s.context->row_offset(static_cast<std::size_t>(view.rounds.begin), s.R));
  EXPECT_EQ(view.source, &core);
  EXPECT_TRUE(view.variant == window_variant(*s.context, request, view.k, s.R));
  for (auto r = view.rounds.begin; r < view.rounds.end; ++r) {
    const auto got = core.detectors(r);
    EXPECT_EQ(std::vector<std::uint8_t>(got.begin(), got.end()), s.round(r))
        << "round " << r;
  }
}

// Streams shot s into core in records cut at random, no longer than its
// limit, ending with a FINAL record that starts anywhere within a record's
// length of the shot's end: before the readout round, inside it, or at its
// end, when the FINAL record is empty. Every publication is checked against the
// shot, its views held for a while, checked again and released. @p before_final
// counts the indices published before the FINAL record.
void expect_streams(ingest_core &core, const shot &s,
                    const std::vector<window_request> &requests,
                    std::mt19937 &rng, std::size_t &before_final) {
  const auto total = s.measurements.size();
  const auto limit = core.record_limit();
  const auto final_start = std::uniform_int_distribution<std::size_t>(
      total > limit ? total - limit : 0, total)(rng);
  std::deque<const window_view *> held;
  std::set<std::pair<std::size_t, std::int64_t>> published;
  std::int64_t last_k = std::numeric_limits<std::int64_t>::min();
  bool final_taken = false;
  before_final = 0;
  // Publications ready so far, checked, with views held up to two indices.
  const auto drain = [&] {
    while (const auto *p = core.poll()) {
      EXPECT_GT(p->k, last_k);
      last_k = p->k;
      before_final += final_taken ? 0 : 1;
      for (std::size_t l = 0; l < p->views.size(); ++l) {
        const auto instances = window_instances(requests[l], s.R);
        EXPECT_EQ(p->views[l] != nullptr,
                  p->k >= instances.begin && p->k < instances.end)
            << "layer " << l << ", window " << p->k;
        if (!p->views[l])
          continue;
        expect_view(core, s, requests, *p->views[l]);
        EXPECT_TRUE(published.insert({l, p->k}).second);
        held.push_back(p->views[l]);
      }
      while (held.size() > 2 * requests.size()) {
        expect_view(core, s, requests, *held.front());
        core.release(*held.front());
        held.pop_front();
      }
    } // end - while(p)
  };
  // Feeds one record, releasing every held view if the ring defers it.
  const auto feed = [&](std::size_t begin, std::size_t end, bool final) {
    auto status =
        core.enqueue(s.measurements.data() + begin, end - begin, final);
    if (status == ingest_status::deferred) {
      for (const auto *view : held)
        core.release(*view);
      held.clear();
      drain();
      status = core.enqueue(s.measurements.data() + begin, end - begin, final);
    }
    ASSERT_EQ(status, ingest_status::accepted);
  };
  for (std::size_t at = 0; at < final_start;) {
    const auto len = std::uniform_int_distribution<std::size_t>(
        1, std::min(limit, final_start - at))(rng);
    ASSERT_NO_FATAL_FAILURE(feed(at, at + len, false));
    at += len;
    drain();
  }
  final_taken = true;
  ASSERT_NO_FATAL_FAILURE(feed(final_start, total, true));
  drain();
  for (const auto *view : held)
    core.release(*view);
  held.clear();
  EXPECT_TRUE(core.done());
  EXPECT_EQ(core.shot_rounds(), s.R);
  for (std::size_t l = 0; l < requests.size(); ++l) {
    const auto instances = window_instances(requests[l], s.R);
    for (auto k = instances.begin; k < instances.end; ++k)
      EXPECT_TRUE(published.count({l, k}))
          << "layer " << l << ", window " << k << " was never published";
  }
} // end - expect_streams()

// arbitrary_memory_spec with explicit D, whose rounds are 100 measurements
// wide but whose readout round is one: a record's rounds are bounded by the
// rounds it can complete before FINAL, not by the narrow readout round.
dem_chunks_spec one_measurement_readout_spec() {
  auto spec = arbitrary_memory_spec(5, true);
  for (auto &phase : spec.phases) {
    auto &p = phase.spec;
    if (phase.id == phase_name::dem_init) {
      p.num_measurements = 100;
      p.D_sparse = {0, -1, 1, -1, 2, -1, 3, -1};
    } else if (phase.id == phase_name::dem_bulk) {
      p.num_measurements = 100;
      p.D_sparse = {0, 100, -1, 1, 101, -1, 2, 102, -1, 3, 103, -1};
    } else {
      p.num_measurements = 1;
      p.D_sparse = {0, 100, -1, 1, -1, 2, -1, 3, -1};
    }
  }
  return spec;
}

// Every layout the streaming tests run: the parallel-window layers at two
// sizes, and a sequential sliding window.
std::vector<std::vector<window_request>> ingest_layouts() {
  const auto large = layered(3, 3, 9);
  const auto small = layered(2, 2, 3);
  return {{large.a, large.b}, {small.a, small.b}, {sliding(2, 5)}};
}

// Every view of every window, in shots of every length up to 40 and back
// down, cut into records at random, holds the rows the whole shot's D forms,
// on specs with D_sparse and without, with one suffix phase or three, one of
// them unlike bulk, with no prefix or suffix at all, with a first round
// narrower than the rest, and with a wider readout round or narrower ones,
// one as narrow as a single measurement beside rounds of a hundred. Windows
// are handed over before FINAL once complete.
TEST(IngestCore, StreamsShotsCutAnywhere) {
  std::mt19937 rng(7);
  for (const auto &spec :
       {arbitrary_memory_spec(5, true), rep5_spec(),
        multi_terminal_memory_spec(5, 3), distinct_suffix_spec(),
        wide_readout_spec(), narrow_readout_spec(),
        one_measurement_readout_spec(), repeating_only_spec(),
        widening_spec(true)}) {
    const auto context = std::make_shared<const experiment_template>(spec);
    std::vector<std::size_t> lengths;
    // Rising then falling, so a shot follows both a shorter and a longer one.
    for (auto R = context->min_rounds(); R <= 40; ++R)
      lengths.push_back(R);
    for (auto R = std::size_t{40}; R >= context->min_rounds(); --R)
      lengths.push_back(R);
    for (const auto &requests : ingest_layouts()) {
      ingest_core core(context, layers_of(requests));
      for (const auto R : lengths) {
        SCOPED_TRACE("R=" + std::to_string(R) + ", " +
                     std::to_string(requests.size()) + " layers");
        const shot s(spec, R, rng);
        std::size_t early = 0;
        expect_streams(core, s, requests, rng, early);
        if (HasFatalFailure())
          return;
        if (R >= 30)
          EXPECT_GT(early, 0u) << "nothing was handed over before FINAL";
        core.reset();
      } // end - for(R)
    } // end - for(requests)
  } // end - for(spec)
} // end - TEST(IngestCore, StreamsShotsCutAnywhere)

// arbitrary_memory_spec with explicit D as a chain that does not repeat:
// init, bulk and final, so its shots have exactly three rounds.
dem_chunks_spec fixed_length_spec() {
  auto spec = arbitrary_memory_spec(3, true);
  spec.connections = {{phase_name::dem_init, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_final}};
  return spec;
}

// A template that does not repeat has one shot length: its shots stream as
// any other's, and a record that runs past its last round is rejected,
// FINAL or not, however much it holds.
TEST(IngestCore, StreamsAShotOfFixedLength) {
  const auto spec = fixed_length_spec();
  const auto context = std::make_shared<const experiment_template>(spec);
  const auto layers = layered(3, 3, 9);
  const std::vector<window_request> requests{layers.a, layers.b};
  const std::vector<std::uint8_t> record(48, 0);
  std::mt19937 rng(17);
  ASSERT_FALSE(context->repeats());
  ASSERT_EQ(context->min_rounds(), 3u);
  for (const auto &layout : ingest_layouts()) {
    ingest_core core(context, layers_of(layout));
    for (int i = 0; i < 5; ++i) {
      const shot s(spec, 3, rng);
      std::size_t early = 0;
      ASSERT_NO_FATAL_FAILURE(expect_streams(core, s, layout, rng, early));
      core.reset();
    }
  }
  ingest_core core(context, layers_of(requests));
  for (const auto len : {4u * 4u, 4u * 4u + 1u, 4u * 6u + 3u}) {
    core.reset();
    expect_throw<std::invalid_argument>(
        [&] { core.enqueue(record.data(), len, true); },
        "ingest: the FINAL record runs past the shot's last round, 3 rounds "
        "long");
  }
  core.reset();
  expect_throw<std::invalid_argument>(
      [&] { core.enqueue(record.data(), 4u * 3u + 1u, false); },
      "ingest: a record runs past the shot's last round, 3 rounds long");
  // The rejected record left no round formed.
  EXPECT_EQ(core.poll(), nullptr);
  expect_throw<std::out_of_range>([&] { core.detectors(0); },
                                  "ingest: round 0's detectors are not in "
                                  "the ring");
} // end - TEST(IngestCore, StreamsAShotOfFixedLength)

// The readout round may arrive before FINAL, in part or whole: a record
// longer than the rounds before it, then a FINAL record with the rest, or
// nothing at all. Its measurements are never taken for a bulk round, so the
// shot's views are as they would be had FINAL carried it.
TEST(IngestCore, TakesAReadoutRoundThatArrivesBeforeFinal) {
  const auto layers = layered(3, 3, 9);
  const std::vector<window_request> requests{layers.a, layers.b};
  std::mt19937 rng(23);
  // Streams s in records of the given lengths, the last of them FINAL, and
  // checks every view.
  const auto streams = [&](const shot &s, std::vector<std::size_t> lengths) {
    ingest_core core(s.context, layers_of(requests));
    std::size_t at = 0;
    std::size_t views = 0;
    for (std::size_t i = 0; i < lengths.size(); ++i) {
      ASSERT_EQ(core.enqueue(s.measurements.data() + at, lengths[i],
                             i + 1 == lengths.size()),
                ingest_status::accepted);
      at += lengths[i];
      while (const auto *p = core.poll())
        for (const auto *view : p->views)
          if (view) {
            expect_view(core, s, requests, *view);
            core.release(*view);
            ++views;
          }
    }
    ASSERT_EQ(at, s.measurements.size());
    EXPECT_TRUE(core.done());
    EXPECT_GT(views, 0u);
  };
  // 14 rounds of 4 measurements, then a readout round of 5.
  const shot wide(wide_readout_spec(), 15, rng);
  ASSERT_EQ(wide.measurements.size(), 61u);
  ASSERT_NO_FATAL_FAILURE(streams(wide, {60, 1}));
  ASSERT_NO_FATAL_FAILURE(streams(wide, {48, 13, 0}));
  // A readout round as wide as bulk, whole before an empty FINAL.
  const shot even(arbitrary_memory_spec(5, true), 15, rng);
  ASSERT_NO_FATAL_FAILURE(streams(even, {48, 12, 0}));
} // end - TEST(IngestCore, TakesAReadoutRoundThatArrivesBeforeFinal)

// A record no longer than the limit is always taken once nothing is held:
// rounds a record can complete before FINAL are bounded by the rounds cut
// before it, which a one-measurement readout round does not narrow.
TEST(IngestCore, TakesAnyLegalRecordWhenNothingIsHeld) {
  const auto context = std::make_shared<const experiment_template>(
      one_measurement_readout_spec());
  const std::vector<std::uint8_t> record(400, 0);
  ingest_core core(context, layers_of({sliding(2, 5)}));
  ASSERT_EQ(core.record_limit(), 200u);
  EXPECT_EQ(core.enqueue(record.data(), 99, false), ingest_status::accepted);
  EXPECT_EQ(core.enqueue(record.data(), 200, false), ingest_status::accepted);
}

// A record longer than one period of rounds is rejected, and the core takes
// no more input until it is reset.
TEST(IngestCore, RejectsARecordLongerThanAPeriod) {
  const auto spec = arbitrary_memory_spec(5, true);
  const auto context = std::make_shared<const experiment_template>(spec);
  const auto layers = layered(3, 3, 9);
  ingest_core core(context, layers_of({layers.a, layers.b}));
  const std::vector<std::uint8_t> record(core.record_limit() + 1, 0);
  EXPECT_EQ(core.record_limit(), 12u * 4u);
  expect_throw<std::invalid_argument>(
      [&] { core.enqueue(record.data(), record.size(), false); },
      "ingest: a record of 49 measurements is longer than one period of "
      "rounds, 48");
  expect_throw<std::logic_error>([&] { core.enqueue(record.data(), 4, false); },
                                 "ingest: reset() is needed after a failure");
  core.reset();
  EXPECT_EQ(core.enqueue(record.data(), 4, false), ingest_status::accepted);
} // end - TEST(IngestCore, RejectsARecordLongerThanAPeriod)

// A FINAL record must end a shot the template admits: its readout round is
// whole, the rounds before it are whole, and the shot is long enough. Input
// after FINAL waits for reset().
TEST(IngestCore, RejectsAFinalRecordThatEndsNoShot) {
  const auto spec = arbitrary_memory_spec(5, true);
  const auto context = std::make_shared<const experiment_template>(spec);
  const auto layers = layered(3, 3, 9);
  const std::vector<std::uint8_t> record(48, 0);
  ingest_core core(context, layers_of({layers.a, layers.b}));
  const auto rejects = [&](std::size_t before, std::size_t final_len,
                           const std::string &text) {
    core.reset();
    ASSERT_EQ(core.enqueue(record.data(), before, false),
              ingest_status::accepted);
    expect_throw<std::invalid_argument>(
        [&] { core.enqueue(record.data(), final_len, true); }, text);
  };
  rejects(0, 3,
          "ingest: the shot holds 3 measurements, fewer than its readout "
          "round's 4");
  rejects(0, 10,
          "ingest: the FINAL record ends mid-round: round 1 has 2 of its 4 "
          "measurements before the readout round");
  rejects(1, 9,
          "ingest: the FINAL record ends mid-round: round 1 has 2 of its 4 "
          "measurements before the readout round");
  rejects(0, 4,
          "ingest: the FINAL record ends the shot at 1 round, but the "
          "template's shots have at least " +
              std::to_string(context->min_rounds()));
  // A failed core hands nothing over, though windows were complete.
  core.reset();
  ASSERT_EQ(core.enqueue(record.data(), 48, false), ingest_status::accepted);
  expect_throw<std::invalid_argument>(
      [&] { core.enqueue(record.data(), 10, true); },
      "ingest: the FINAL record ends mid-round");
  EXPECT_EQ(core.poll(), nullptr);
  core.reset();
  ASSERT_EQ(core.enqueue(record.data(), 2, false), ingest_status::accepted);
  ASSERT_EQ(core.enqueue(record.data(), 34, true), ingest_status::accepted);
  EXPECT_EQ(core.shot_rounds(), 9u);
  expect_throw<std::logic_error>(
      [&] { core.enqueue(record.data(), 4, false); },
      "ingest: input after FINAL; reset() starts the next shot");
} // end - TEST(IngestCore, RejectsAFinalRecordThatEndsNoShot)

// The ring is sized at construction and never grows: while views are out,
// it keeps their rounds intact and defers what it has no room for, and a
// full pool holds back the next index. Releasing them lets the shot go on.
TEST(IngestCore, HoldsEveryRoundAViewNeeds) {
  const auto spec = arbitrary_memory_spec(5, true);
  const auto layers = layered(3, 3, 9);
  const std::vector<window_request> requests{layers.a, layers.b};
  std::mt19937 rng(11);
  const shot s(spec, 200, rng);
  ingest_core core(s.context, layers_of(requests));
  const auto ring = core.ring_rounds();
  const auto period = 12u * 4u;
  std::vector<const window_view *> out;
  std::size_t at = 0;
  // Records of one period until the ring defers one.
  for (;;) {
    ASSERT_LT(at + period, s.measurements.size());
    if (core.enqueue(s.measurements.data() + at, period, false) ==
        ingest_status::deferred)
      break;
    at += period;
    while (const auto *p = core.poll())
      for (const auto *view : p->views)
        if (view)
          out.push_back(view);
  }
  EXPECT_EQ(core.ring_rounds(), ring);
  // A's pool of three is out, with B's views of the same indices: B has no
  // window 0.
  EXPECT_EQ(out.size(), 3u + 2u);
  EXPECT_EQ(core.poll(), nullptr);
  for (const auto *view : out)
    expect_view(core, s, requests, *view);
  for (const auto *view : out)
    core.release(*view);
  expect_throw<std::logic_error>([&] { core.release(*out.front()); },
                                 "ingest: release of a view that is not out");
  // Released, the rest of the shot streams through.
  out.clear();
  for (;;) {
    const auto len = std::min<std::size_t>(period, s.measurements.size() - at);
    const bool final = at + len == s.measurements.size();
    ASSERT_EQ(core.enqueue(s.measurements.data() + at, len, final),
              ingest_status::accepted);
    at += len;
    while (const auto *p = core.poll())
      for (const auto *view : p->views)
        if (view) {
          expect_view(core, s, requests, *view);
          core.release(*view);
        }
    if (final)
      break;
  }
  EXPECT_TRUE(core.done());
  EXPECT_EQ(core.ring_rounds(), ring);
  expect_throw<std::out_of_range>([&] { core.detectors(0); },
                                  "ingest: round 0's detectors are not in "
                                  "the ring");
} // end - TEST(IngestCore, HoldsEveryRoundAViewNeeds)

// A view's rows are read through the view, round by round, as detectors()
// reads them; a round outside the view is not read through it, even while
// the ring holds it.
TEST(IngestCore, AViewReadsOnlyItsRounds) {
  const auto layers = layered(3, 3, 9);
  std::mt19937 rng(5);
  const shot s(arbitrary_memory_spec(5, true), 40, rng);
  ingest_core core(s.context, layers_of({layers.a, layers.b}));
  const ingest_publication *p = nullptr;
  const window_view *view = nullptr;
  for (std::size_t at = 0; !p; at += 48) {
    ASSERT_LE(at + 48, s.measurements.size());
    ASSERT_EQ(core.enqueue(s.measurements.data() + at, 48, false),
              ingest_status::accepted);
    p = core.poll();
  }
  view = p->views[0];
  ASSERT_NE(view, nullptr);
  for (auto r = view->rounds.begin; r < view->rounds.end; ++r) {
    const auto through_view = core.view_detectors(*view, r);
    const auto direct = core.detectors(r);
    EXPECT_EQ(through_view.data(), direct.data());
    EXPECT_EQ(through_view.size(), direct.size());
  }
  ASSERT_NO_THROW(core.detectors(view->rounds.end));
  expect_throw<std::out_of_range>(
      [&] { core.view_detectors(*view, view->rounds.end); },
      "ingest: window " + std::to_string(view->k) +
          "'s view does not hold round " + std::to_string(view->rounds.end) +
          " in the ring");
} // end - TEST(IngestCore, AViewReadsOnlyItsRounds)

// A view out holds its shot: reset() waits for it; and the layers share a
// period.
TEST(IngestCore, ChecksResetAndPeriods) {
  const auto layers = layered(3, 3, 9);
  const std::vector<window_request> requests{layers.a, layers.b};
  std::mt19937 rng(3);
  const shot s(arbitrary_memory_spec(5, true), 40, rng);
  ingest_core core(s.context, layers_of(requests));
  const ingest_publication *p = nullptr;
  for (std::size_t at = 0; !p; at += 48) {
    ASSERT_LE(at + 48, s.measurements.size());
    ASSERT_EQ(core.enqueue(s.measurements.data() + at, 48, false),
              ingest_status::accepted);
    p = core.poll();
  }
  expect_throw<std::logic_error>([&] { core.reset(); },
                                 "ingest: reset() with views out");
  expect_throw<std::invalid_argument>(
      [&] { ingest_core(s.context, layers_of({layers.a, sliding(2, 5)})); },
      "ingest: the layers' periods differ: 12 and 2");
} // end - TEST(IngestCore, ChecksResetAndPeriods)

// Records, polls and releases allocate nothing once the core is built, with
// three suffix phases held back.
TEST(IngestCore, AllocatesNothingPerRecord) {
  if (QEC_TEST_SANITIZED)
    GTEST_SKIP() << "a sanitizer's allocator replaces the counting operator "
                    "new";
  const auto layers = layered(3, 3, 9);
  const std::vector<window_request> requests{layers.a, layers.b};
  std::mt19937 rng(5);
  for (const auto &spec : {distinct_suffix_spec(), wide_readout_spec()}) {
    const shot s(spec, 120, rng);
    ingest_core core(s.context, layers_of(requests));
    std::size_t allocations = 0;
    for (std::size_t at = 0; at < s.measurements.size();) {
      const auto len = std::min<std::size_t>(17, s.measurements.size() - at);
      const bool final = at + len == s.measurements.size();
      auto status = ingest_status::deferred;
      allocations += allocation_counter::during([&] {
        status = core.enqueue(s.measurements.data() + at, len, final);
        while (const auto *p = core.poll())
          for (const auto *view : p->views)
            if (view)
              core.release(*view);
      });
      ASSERT_EQ(status, ingest_status::accepted);
      at += len;
    }
    EXPECT_TRUE(core.done());
    EXPECT_EQ(allocations, 0u);
  } // end - for(spec)
} // end - TEST(IngestCore, AllocatesNothingPerRecord)

// ---------------------------------------------------------------------------
// Decode window core and the serial pipeline
// ---------------------------------------------------------------------------

// Measurements whose detectors are @p detectors where a round's detector j
// is its measurement j, XOR the round before's, as in the memory specs:
// each round's measurement j is detector j XOR the round before's
// measurement j, and measurements past a round's detectors are 0.
std::vector<std::uint8_t>
memory_measurements(const experiment_template &t, std::size_t R,
                    const std::vector<std::uint8_t> &detectors) {
  std::vector<std::uint8_t> m(t.measurement_offset(R, R), 0);
  for (std::size_t r = 0; r < R; ++r) {
    const auto row = t.row_offset(r, R);
    const auto at = t.measurement_offset(r, R);
    const auto before = r == 0 ? 0 : t.measurement_offset(r - 1, R);
    for (std::size_t j = 0; j < t.row_offset(r + 1, R) - row; ++j)
      m[at + j] = detectors[row + j] ^ (r == 0 ? 0 : m[before + j]);
  }
  return m;
} // end - memory_measurements()

// The readout round's measurements through the last phase's m2o_sparse.
std::vector<std::uint8_t> raw_logical(const experiment_template &t,
                                      std::size_t R,
                                      const std::vector<std::uint8_t> &m) {
  std::vector<std::uint8_t> out;
  std::uint8_t value = 0;
  for (const auto i : t.readout()) {
    if (i == -1) {
      out.push_back(value);
      value = 0;
    } else {
      value ^= m.at(t.measurement_offset(R - 1, R) + i);
    }
  }
  return out;
} // end - raw_logical()

// single_error_lut, counting what each decode() allocates into
// decode_allocations, so a test can tell a fire's own allocations from its
// decoder's.
class allocation_counting_lut final : public decoder {
public:
  /// Atomic: copies of a node decode on several threads.
  static inline std::atomic<std::size_t> decode_allocations = 0;

  allocation_counting_lut(decoder_init inputs, decoder_output_request output,
                          const cudaqx::heterogeneous_map &params)
      : decoder(inputs, output),
        inner_(get_decoder("single_error_lut", inputs, output, params)) {}

  decoder_result decode(const std::vector<float_t> &syndrome) override {
    decoder_result result;
    decode_allocations +=
        allocation_counter::during([&] { result = inner_->decode(syndrome); });
    return result;
  }

  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      allocation_counting_lut,
      static std::unique_ptr<decoder> create(
          decoder_init inputs, std::optional<decoder_output_request> output,
          const cudaqx::heterogeneous_map &params) {
        return std::make_unique<allocation_counting_lut>(
            std::move(inputs),
            output.value_or(decoder_output_request{decode_result_type::errors}),
            params);
      })

private:
  std::unique_ptr<decoder> inner_;
};
CUDAQ_EXT_PT_REGISTER_TYPE(allocation_counting_lut)

// The window @p view holds, copied from its ring as an ingest node hands it
// over.
window_rows rows_of(const window_view &view) {
  window_rows rows;
  view.source->copy_window(view, rows);
  return rows;
}

// A windowed graph run without the executor, for shots of any length, with
// its windows from a data artifact store: ingest takes a shot's
// measurements in records of one period, and each index it hands over
// fires its layers in g's order, each receiving the sends of the producer
// instances its edges name. A window's rows are copied as its view is
// released, as an ingest node hands them over. Every window's detectors and
// solution are kept.
//
// With in_flight set, as the executor's fire pools will: each window fires
// on its own thread once its producers have finished and its slot is free,
// with no barrier between layers or indices, while this thread hands ingest
// records and collects finished fires. A slot is free
// once every fire that may receive from its last window has finished, so up
// to in_flight indices are in flight at once.
class core_pipeline {
public:
  core_pipeline(const dem_chunks_spec &spec, const window_graph &g,
                const std::string &decoder_name,
                const cudaqx::heterogeneous_map &params = {},
                std::size_t in_flight = 0)
      : graph_(g), context_(store_.add_template(spec)), in_flight_(in_flight) {
    std::vector<ingest_layer> layers;
    for (const auto &e : g.edges)
      lead_ = std::max(lead_, -e.index_offset);
    // Serially, a producer's window is still held when its consumers fire.
    // Pipelined, a slot's last window stays leased to fires up to lead_
    // indices later.
    const std::size_t views = in_flight ? in_flight + 1 : 2;
    const std::size_t slots =
        in_flight ? in_flight + static_cast<std::size_t>(lead_) : 4;
    for (const auto &layer : g.layers) {
      store_.add_windows(context_, layer.request);
      layers.push_back({layer.request, views});
      cores_.push_back(std::make_unique<decode_window_core>(
          store_, context_, layer.request, decoder_name, params, slots));
    }
    ingest_ = std::make_unique<ingest_core>(context_, std::move(layers));
  } // end - core_pipeline()

  // Decodes one shot of measurements.
  void run(const std::vector<std::uint8_t> &measurements) {
    ingest_->reset();
    for (auto &core : cores_)
      core->reset();
    decodes_.clear();
    commits_.clear();
    published_.clear();
    finished_.clear();
    measurements_ = &measurements;
    at_ = 0;
    if (in_flight_) {
      ASSERT_NO_FATAL_FAILURE(run_pipelined());
      return;
    }
    while (at_ < measurements.size()) {
      ASSERT_TRUE(feed());
      while (const auto *p = ingest_->poll())
        fire_index(*p);
    }
    ASSERT_TRUE(ingest_->done());
  } // end - run()

  const std::shared_ptr<const experiment_template> &context() const {
    return context_;
  }
  const ingest_core &ingest() const { return *ingest_; }
  const decode_window_core &core(std::size_t l) const { return *cores_[l]; }
  // Every window's decode, by node and instance.
  const std::map<std::pair<std::string, std::int64_t>, production_decode> &
  decodes() const {
    return decodes_;
  }
  // Every window's commit zone, by node and instance.
  const std::map<std::pair<std::string, std::int64_t>, round_range> &
  commits() const {
    return commits_;
  }
  // What the fires themselves allocated, the decoder's included; serial
  // runs only.
  std::size_t fire_allocations() const { return fire_allocations_; }
  // Records ingest took while fires ran.
  std::size_t fed_while_firing() const { return fed_while_firing_; }
  // Fires begun while a fire of another layer ran.
  std::size_t fired_beside_other_layers() const {
    return fired_beside_other_layers_;
  }

private:
  // A layer and an index: one window instance.
  using instance = std::pair<std::size_t, std::int64_t>;

  // A published window waiting for its producers and its slot.
  struct waiting_fire {
    std::size_t l = 0;
    std::int64_t k = 0;
    window_rows window; ///< Copied as ingest released its view
  };

  // What a fire's thread hands back: its record, or why it failed.
  struct finished_fire {
    instance at;
    const window_fire *fire = nullptr;
    std::string error;
  };

  // Hands ingest the shot's next record, if one is left; false when the
  // ring has no room for it yet.
  bool feed() {
    const auto len =
        std::min(ingest_->record_limit(), measurements_->size() - at_);
    const bool final = at_ + len == measurements_->size();
    if (at_ == measurements_->size() ||
        ingest_->enqueue(measurements_->data() + at_, len, final) !=
            ingest_status::accepted)
      return false;
    at_ += len;
    return true;
  }

  // Fires each layer's window of the index, in g's order, from its rows,
  // copied as the view is released.
  void fire_index(const ingest_publication &p) {
    for (std::size_t l = 0; l < graph_.layers.size(); ++l) {
      const auto *view = p.views[l];
      const auto receives = receives_of(l, p.k);
      const window_fire *f = nullptr;
      if (!view)
        continue;
      ingest_->copy_window(*view, rows_);
      ingest_->release(*view);
      fire_allocations_ += allocation_counter::during(
          [&] { f = &cores_[l]->fire(slot_of(l, p.k), rows_, receives); });
      keep(l, *f);
    } // end - for(l)
  } // end - fire_index()

  // Feeds ingest, queues what it publishes, starts every queued fire that
  // may start and collects those that have finished, until the shot's last
  // window has finished. Waits only while fires run.
  void run_pipelined() {
    std::deque<waiting_fire> waiting;
    while (!ingest_->done() || !waiting.empty() || !running_.empty()) {
      bool moved = false;
      if (feed()) {
        moved = true;
        if (!running_.empty())
          ++fed_while_firing_;
      }
      while (const auto *p = ingest_->poll()) {
        for (std::size_t l = 0; l < graph_.layers.size(); ++l)
          if (p->views[l]) {
            published_.insert({l, p->k});
            waiting.push_back({l, p->k, rows_of(*p->views[l])});
            ingest_->release(*p->views[l]);
          }
        moved = true;
      }
      for (auto it = waiting.begin(); it != waiting.end();) {
        if (!may_start(*it, waiting)) {
          ++it;
          continue;
        }
        start(*it);
        it = waiting.erase(it);
        moved = true;
      }
      moved = collect() || moved;
      if (!moved && running_.empty()) {
        ADD_FAILURE() << "the pipeline stalled with " << waiting.size()
                      << " windows waiting";
        return;
      }
      if (!moved)
        std::this_thread::yield();
    } // end - while(windows)
  } // end - run_pipelined()

  // Whether w's producers have finished and its slot is free: every fire
  // that may receive from the slot's last window, at an index up to lead_
  // past it, has finished. Fires are published in index order, so those
  // still to finish are the waiting and running ones.
  bool may_start(const waiting_fire &w,
                 const std::deque<waiting_fire> &waiting) const {
    const auto slots = static_cast<std::int64_t>(cores_[w.l]->num_slots());
    const auto lease_end = w.k - slots + lead_;
    for (const auto &other : waiting)
      if (other.k <= lease_end)
        return false;
    for (const auto &[at, fire] : running_)
      if (at.second <= lease_end)
        return false;
    for (const auto &e : graph_.edges) {
      const instance producer{layer_of(e.from_node), w.k + e.index_offset};
      if (e.to_node == graph_.layers[w.l].node && published_.count(producer) &&
          !finished_.count(producer))
        return false;
    }
    return true;
  }

  // Starts w on its own thread, with its receives found here.
  void start(const waiting_fire &w) {
    auto receives = receives_of(w.l, w.k);
    const auto slot = slot_of(w.l, w.k);
    for (const auto &[at, fire] : running_)
      if (at.first != w.l) {
        ++fired_beside_other_layers_;
        break;
      }
    running_[{w.l, w.k}] =
        std::thread([this, w, slot, receives = std::move(receives)] {
          finished_fire f{{w.l, w.k}, nullptr, ""};
          try {
            f.fire = &cores_[w.l]->fire(slot, w.window, receives);
          } catch (const std::exception &e) {
            f.error = e.what();
          }
          const std::lock_guard<std::mutex> lock(finished_mutex_);
          finished_queue_.push_back(std::move(f));
        });
  }

  // Joins the fires that have finished and keeps their records. Returns
  // whether any had.
  bool collect() {
    std::vector<finished_fire> done;
    {
      const std::lock_guard<std::mutex> lock(finished_mutex_);
      done.swap(finished_queue_);
    }
    for (auto &f : done) {
      running_.at(f.at).join();
      EXPECT_EQ(f.error, "")
          << graph_.layers[f.at.first].node << "[" << f.at.second << "]";
      if (f.fire)
        keep(f.at.first, *f.fire);
      running_.erase(f.at);
      finished_.insert(f.at);
    }
    return !done.empty();
  }

  // What layer l's window k receives: the sends of the producer instances
  // its edges name, held in the slots they fired into, or null for none. A
  // producer's slot is not firing: a later window takes it only once the
  // fires that receive from this one have finished.
  std::vector<const window_send_value *> receives_of(std::size_t l,
                                                     std::int64_t k) const {
    std::vector<const window_send_value *> receives;
    for (const auto &e : graph_.edges) {
      if (e.to_node != graph_.layers[l].node)
        continue;
      const auto port = std::stoul(e.to_input.substr(8)); // "receive_k"
      const auto p = layer_of(e.from_node);
      const auto &f = cores_[p]->held(slot_of(p, k + e.index_offset));
      receives.resize(std::max(receives.size(), port + 1), nullptr);
      receives[port] = f.fired && f.k == k + e.index_offset
                           ? &f.sends[cores_[p]->send_index(e.from_output)]
                           : nullptr;
    }
    return receives;
  }

  // The slot layer l fires window k into: consecutive indices take
  // different slots.
  std::size_t slot_of(std::size_t l, std::int64_t k) const {
    const auto slots = static_cast<std::int64_t>(cores_[l]->num_slots());
    return static_cast<std::size_t>((k % slots + slots) % slots);
  }

  // Keeps layer l's fire f.
  void keep(std::size_t l, const window_fire &f) {
    decodes_[{graph_.layers[l].node, f.k}] = {
        {f.detectors.begin(), f.detectors.end()}, *f.solution};
    commits_[{graph_.layers[l].node, f.k}] = f.commit;
  }

  // The layer of node id.
  std::size_t layer_of(const std::string &id) const {
    for (std::size_t l = 0; l < graph_.layers.size(); ++l)
      if (graph_.layers[l].node == id)
        return l;
    throw std::logic_error("no layer " + id);
  }

  window_graph graph_;
  data_artifact_store store_;
  std::shared_ptr<const experiment_template> context_;
  std::size_t in_flight_ = 0; ///< Indices in flight; 0 for one at a time
  std::int64_t lead_ = 0;     ///< The most indices a receive reaches back
  std::unique_ptr<ingest_core> ingest_;
  std::vector<std::unique_ptr<decode_window_core>> cores_;
  const std::vector<std::uint8_t> *measurements_ = nullptr;
  window_rows rows_;   ///< A serial fire's window, reused
  std::size_t at_ = 0; ///< The shot's measurements handed to ingest
  // Pipelined: the shot's published and finished windows, the running
  // fires, and those finished but not yet collected.
  std::set<instance> published_;
  std::set<instance> finished_;
  std::map<instance, std::thread> running_;
  std::mutex finished_mutex_;
  std::vector<finished_fire> finished_queue_;
  std::map<std::pair<std::string, std::int64_t>, production_decode> decodes_;
  std::map<std::pair<std::string, std::int64_t>, round_range> commits_;
  std::size_t fire_allocations_ = 0;
  std::size_t fed_while_firing_ = 0;
  std::size_t fired_beside_other_layers_ = 0;
};

// The pipeline, run on the measurements behind @p detectors, decodes as the
// reference does, window by window and bit for bit, over the same commit
// zones, and the frames it folds are the reference's.
void expect_pipeline_matches(core_pipeline &pipeline,
                             parallel_window_reference &reference,
                             const production_windows &production,
                             const std::vector<std::uint8_t> &detectors,
                             std::size_t R) {
  const auto want = reference.decode(detectors);
  std::vector<production_decode> got;
  std::vector<std::uint8_t> frame(want.frame.size(), 0);
  ASSERT_NO_FATAL_FAILURE(
      pipeline.run(memory_measurements(*pipeline.context(), R, detectors)));
  ASSERT_EQ(pipeline.decodes().size(), reference.windows().size());
  for (const auto &rw : reference.windows()) {
    got.push_back(pipeline.decodes().at({rw.node, rw.k}));
    EXPECT_EQ(pipeline.commits().at({rw.node, rw.k}), rw.commit)
        << rw.node << "[" << rw.k << "]";
  }
  ASSERT_NO_FATAL_FAILURE(
      expect_decodes_match(reference, production, got, want));
  for (const auto &d : got)
    for (std::size_t j = 0; j < frame.size(); ++j)
      frame[j] ^= d.solution.outputs.frame[j];
  EXPECT_EQ(frame, want.frame);
} // end - expect_pipeline_matches()

// @p requests with every anchor @p by rounds later, so other windows
// straddle round 0.
layered_requests shifted(layered_requests requests, std::int64_t by) {
  requests.a.offset += by;
  requests.b.offset += by;
  return requests;
}

// Ingest and the decode_window cores, run serially on raw measurements with
// windows from the store, decode every single fault as the reference does,
// window by window, for every layout and shot length up to 24, and with
// the default layout a round earlier, whose first A window's commit zone
// starts before the shot. One pipeline serves every length.
TEST(DecodeWindowCore, PipelineDecodesSingleFaultsAsTheReference) {
  auto layouts = swept_layouts();
  layouts.push_back(parallel_graph(shifted(layered(2, 1, 3), -1)));
  for (const auto &spec :
       {arbitrary_memory_spec(5), multi_terminal_memory_spec(5, 3)}) {
    for (const auto &g : layouts) {
      core_pipeline pipeline(spec, g, "single_error_lut");
      for (auto R = pipeline.context()->min_rounds(); R <= 24; ++R) {
        parallel_window_reference reference(spec, g, R, "single_error_lut");
        const production_windows production(
            pipeline.context(), g, R, reference.order(), "single_error_lut");
        const auto &s = reference.model();
        SCOPED_TRACE("R=" + std::to_string(R));
        for (std::size_t c = 0; c < s.h.size(); ++c)
          ASSERT_NO_FATAL_FAILURE(expect_pipeline_matches(
              pipeline, reference, production, detectors_of(s, c), R))
              << "column " << c;
      } // end - for(R)
    } // end - for(g)
  } // end - for(spec)
} // end - TEST(DecodeWindowCore, PipelineDecodesSingleFaultsAsTheReference)

// One pipeline decodes shots of any length in any order: a shorter shot
// after a longer one finds no fire of the longer one's windows.
TEST(DecodeWindowCore, PipelineServesShotsOfAnyLengthInAnyOrder) {
  const auto spec = arbitrary_memory_spec(5);
  const auto g = parallel_graph(layered(2, 1, 3));
  core_pipeline pipeline(spec, g, "single_error_lut");
  for (const std::size_t R : {24u, 9u, 17u, 9u, 6u}) {
    SCOPED_TRACE("R=" + std::to_string(R));
    parallel_window_reference reference(spec, g, R, "single_error_lut");
    const production_windows production(pipeline.context(), g, R,
                                        reference.order(), "single_error_lut");
    const auto &s = reference.model();
    for (std::size_t c = 0; c < s.h.size(); c += 3)
      ASSERT_NO_FATAL_FAILURE(expect_pipeline_matches(
          pipeline, reference, production, detectors_of(s, c), R))
          << "column " << c;
  }
}

// The same on sampled shots with PyMatching, where windows commit several
// faults and send what they leave.
TEST(DecodeWindowCore, PipelineDecodesSampledShotsAsTheReference) {
  constexpr std::size_t R = 20;      // two periods of each layout
  constexpr std::size_t shots = 500; // a hundred or so with several faults
  for (const auto &spec : {arbitrary_memory_spec(5), wide_readout_spec()}) {
    for (const auto &g : {parallel_graph(layered(3, 3, 9)),
                          parallel_graph(with_truncate(layered(3, 3, 9)))}) {
      core_pipeline pipeline(spec, g, "pymatching", matching);
      parallel_window_reference reference(spec, g, R, "pymatching", matching);
      const production_windows production(
          pipeline.context(), g, R, reference.order(), "pymatching", matching);
      const auto &s = reference.model();
      const auto [detectors, errors] = dem_sampler::cpu::sample_dem(
          s.dem.detector_error_matrix, shots, s.dem.error_rates, 23);
      for (std::size_t i = 0; i < shots; ++i) {
        const auto syndrome = row_of(detectors, i);
        ASSERT_NO_FATAL_FAILURE(expect_pipeline_matches(
            pipeline, reference, production, syndrome, R))
            << "shot " << i;
      }
    } // end - for(g)
  } // end - for(spec)
} // end - TEST(DecodeWindowCore, PipelineDecodesSampledShotsAsTheReference)

// A fire allocates nothing beyond what its decoder's decode() does, over a
// long shot with every kind of variant.
TEST(DecodeWindowCore, FiresAllocateNothingBeyondTheDecoder) {
  if (QEC_TEST_SANITIZED)
    GTEST_SKIP() << "a sanitizer's allocator replaces the counting operator "
                    "new";
  const auto spec = arbitrary_memory_spec(5);
  const auto g = parallel_graph(layered(3, 3, 9));
  constexpr std::size_t R = 60; // five periods: prefix, bulk and terminal
  core_pipeline pipeline(spec, g, "allocation_counting_lut");
  const parallel_window_reference reference(spec, g, R, "single_error_lut");
  allocation_counting_lut::decode_allocations = 0;
  ASSERT_NO_FATAL_FAILURE(pipeline.run(memory_measurements(
      *pipeline.context(), R, detectors_of(reference.model(), 37))));
  EXPECT_GT(allocation_counting_lut::decode_allocations, 0u);
  EXPECT_EQ(pipeline.fire_allocations(),
            allocation_counting_lut::decode_allocations);
} // end - TEST(DecodeWindowCore, FiresAllocateNothingBeyondTheDecoder)

// A window imports rows only when the instance that values them exists, so
// one fired without its residual is rejected, and its slot keeps the fire
// it held, imports and all.
TEST(DecodeWindowCore, AMissingResidualIsRejected) {
  const auto spec = arbitrary_memory_spec(5);
  const auto g = parallel_graph(layered(2, 1, 3));
  constexpr std::size_t R = 30;
  std::mt19937 rng(13);
  data_artifact_store store;
  const auto context = store.add_template(spec);
  for (const auto &layer : g.layers)
    store.add_windows(context, layer.request);
  decode_window_core a(store, context, g.layers[0].request, "single_error_lut",
                       {}, 2);
  decode_window_core b(store, context, g.layers[1].request, "single_error_lut",
                       {}, 2);
  ingest_core ingest(context,
                     {{g.layers[0].request, 4}, {g.layers[1].request, 4}});
  std::vector<std::uint8_t> m(context->measurement_offset(R, R));
  for (auto &x : m)
    x = static_cast<std::uint8_t>(rng() & 1);
  const ingest_publication *p = nullptr;
  for (std::size_t at = 0; !p || !p->views[1]; at += ingest.record_limit()) {
    ASSERT_LT(at + ingest.record_limit(), m.size());
    ASSERT_EQ(ingest.enqueue(m.data() + at, ingest.record_limit(), false),
              ingest_status::accepted);
    while ((p = ingest.poll()) && !p->views[1])
      ;
  }
  const auto &fired = a.fire(0, rows_of(*p->views[0]), {});
  const auto &residual = fired.sends[a.send_index("backward")];
  const window_send_value *with[] = {nullptr, &residual};
  const window_send_value *without[] = {nullptr, nullptr};
  const auto imported = [&](const window_fire &f) {
    return std::vector<std::uint8_t>(
        f.detectors.end() - static_cast<std::ptrdiff_t>(residual.values.size()),
        f.detectors.end());
  };
  ASSERT_NE(std::count(residual.values.begin(), residual.values.end(), 1), 0);
  EXPECT_EQ(imported(b.fire(0, rows_of(*p->views[1]), with)),
            std::vector<std::uint8_t>(residual.values.begin(),
                                      residual.values.end()));
  expect_error([&] { b.fire(0, rows_of(*p->views[1]), without); },
               "decode_window: window " + std::to_string(p->k) + " imports " +
                   std::to_string(residual.values.size()) +
                   " rows, but no residual reaches its imported row 0");
  ASSERT_TRUE(b.held(0).fired);
  EXPECT_EQ(b.held(0).k, p->k);
  EXPECT_EQ(imported(b.held(0)),
            std::vector<std::uint8_t>(residual.values.begin(),
                                      residual.values.end()));
} // end - TEST(DecodeWindowCore, AMissingResidualIsRejected)

// A graph reserves a predecode_result's copies by the bytes they own: the
// detectors and the three vectors its predecoder fills.
TEST(PredecodeWindowCore, AResultCountsTheVectorsItOwns) {
  predecode_result result;
  result.detectors.assign(20, 0);
  result.residual.assign(20, 0);
  result.delta.assign(20, 0);
  result.frame.assign(3, 0);
  EXPECT_EQ(edge_value_storage<predecode_result>::bytes(result),
            sizeof(result) + 63);
  EXPECT_EQ(edge_value_storage<predecode_result>::bytes(predecode_result{}),
            sizeof(predecode_result));
} // end - TEST(PredecodeWindowCore, AResultCountsTheVectorsItOwns)

// A predecode_window core without a predecoder applies a window's receives
// and hands its detectors on, and a decode_window core decodes what it is
// handed as it decodes the window and its receives themselves. The core that
// receives rejects a window missing its residual, and the core that decodes
// a result that is not its variant's rows.
TEST(PredecodeWindowCore, HandsOnWhatAFireWouldDecode) {
  const auto spec = arbitrary_memory_spec(5);
  const auto g = parallel_graph(layered(2, 1, 3));
  constexpr std::size_t R = 30; // long enough for a bulk window of B
  std::mt19937 rng(13);
  data_artifact_store store;
  const auto context = store.add_template(spec);
  for (const auto &layer : g.layers)
    store.add_windows(context, layer.request);
  decode_window_core a(store, context, g.layers[0].request, "single_error_lut",
                       {}, 1);
  decode_window_core direct(store, context, g.layers[1].request,
                            "single_error_lut", {}, 1);
  decode_window_core handed(store, context, g.layers[1].request,
                            "single_error_lut", {}, 1);
  // No predecoder: the core only receives.
  predecode_window_core pre(store, context, g.layers[1].request, "", {},
                            predecode_form::parity_check,
                            predecode_variants::all, 1);
  ingest_core ingest(context,
                     {{g.layers[0].request, 4}, {g.layers[1].request, 4}});
  std::vector<std::uint8_t> m(context->measurement_offset(R, R));
  predecode_result result;
  for (auto &x : m)
    x = static_cast<std::uint8_t>(rng() & 1);
  const ingest_publication *p = nullptr;
  for (std::size_t at = 0; !p || !p->views[1]; at += ingest.record_limit()) {
    ASSERT_LT(at + ingest.record_limit(), m.size());
    ASSERT_EQ(ingest.enqueue(m.data() + at, ingest.record_limit(), false),
              ingest_status::accepted);
    while ((p = ingest.poll()) && !p->views[1])
      ;
  }
  const auto &fired = a.fire(0, rows_of(*p->views[0]), {});
  const auto &residual = fired.sends[a.send_index("backward")];
  const window_send_value *with[] = {nullptr, &residual};
  const window_send_value *without[] = {nullptr, nullptr};
  const auto rows = rows_of(*p->views[1]);
  const auto bytes = [](std::span<const std::uint8_t> values) {
    return std::vector<std::uint8_t>(values.begin(), values.end());
  };
  ASSERT_NE(std::count(residual.values.begin(), residual.values.end(), 1), 0);

  pre.fire(0, rows, with, result);
  const auto &want = direct.fire(0, rows, with);
  const auto &got = handed.fire(0, result);
  EXPECT_EQ(result.k, rows.k);
  EXPECT_EQ(result.rounds, rows.rounds);
  EXPECT_EQ(result.variant, rows.variant);
  EXPECT_EQ(result.first_row, rows.first_row);
  EXPECT_EQ(result.detectors, bytes(want.detectors));
  EXPECT_TRUE(result.residual.empty());
  EXPECT_EQ(bytes(got.detectors), bytes(want.detectors));
  EXPECT_EQ(got.k, want.k);
  EXPECT_EQ(got.commit, want.commit);
  EXPECT_EQ(got.solution->estimate, want.solution->estimate);
  EXPECT_EQ(got.solution->outputs.frame, want.solution->outputs.frame);
  // Once the result has held a window, receiving one allocates nothing.
  EXPECT_EQ(
      allocation_counter::during([&] { pre.fire(0, rows, with, result); }), 0u);

  expect_error([&] { pre.fire(0, rows, without, result); },
               "predecode_window: window " + std::to_string(p->k) +
                   " imports " + std::to_string(residual.values.size()) +
                   " rows, but no residual reaches its imported row 0");
  pre.fire(0, rows, with, result);
  result.detectors.pop_back();
  expect_error([&] { handed.fire(0, result); },
               "decode_window: window " + std::to_string(p->k) + " holds " +
                   std::to_string(result.detectors.size()) + " rows, not the " +
                   std::to_string(result.detectors.size() + 1) +
                   " of its variant after its receives");
} // end - TEST(PredecodeWindowCore, HandsOnWhatAFireWouldDecode)

// single_error_lut whose decode() throws while fail_next is set, so a test
// can fail a fire after it has started rewriting its slot.
class failing_lut final : public decoder {
public:
  static inline bool fail_next = false;

  failing_lut(decoder_init inputs, decoder_output_request output,
              const cudaqx::heterogeneous_map &params)
      : decoder(inputs, output),
        inner_(get_decoder("single_error_lut", inputs, output, params)) {}

  decoder_result decode(const std::vector<float_t> &syndrome) override {
    if (fail_next)
      throw std::runtime_error("failing_lut: decode failed");
    return inner_->decode(syndrome);
  }

  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      failing_lut,
      static std::unique_ptr<decoder> create(
          decoder_init inputs, std::optional<decoder_output_request> output,
          const cudaqx::heterogeneous_map &params) {
        return std::make_unique<failing_lut>(
            std::move(inputs),
            output.value_or(decoder_output_request{decode_result_type::errors}),
            params);
      })

private:
  std::unique_ptr<decoder> inner_;
};
CUDAQ_EXT_PT_REGISTER_TYPE(failing_lut)

// A fire whose decoder fails has already begun rewriting its slot, so it
// leaves the slot empty: neither the window it held nor the one that failed
// is found there. It frees its variant's decoder, so a prefix window whose
// decode failed may fire again.
TEST(DecodeWindowCore, AFailedDecodeLeavesItsSlotEmpty) {
  const auto spec = arbitrary_memory_spec(5);
  const auto g = parallel_graph(layered(2, 1, 3));
  constexpr std::size_t R = 30;
  data_artifact_store store;
  const auto context = store.add_template(spec);
  store.add_windows(context, g.layers[0].request);
  decode_window_core a(store, context, g.layers[0].request, "failing_lut", {},
                       1);
  ingest_core ingest(context, {{g.layers[0].request, 4}});
  const std::vector<std::uint8_t> m(context->measurement_offset(R, R), 0);
  std::vector<const window_view *> views;
  for (std::size_t at = 0; views.size() < 2; at += ingest.record_limit()) {
    ASSERT_LT(at + ingest.record_limit(), m.size());
    ASSERT_EQ(ingest.enqueue(m.data() + at, ingest.record_limit(), false),
              ingest_status::accepted);
    while (const auto *p = ingest.poll())
      views.push_back(p->views[0]);
  }
  failing_lut::fail_next = false;
  a.fire(0, rows_of(*views[0]), {});
  ASSERT_TRUE(a.held(0).fired);
  ASSERT_EQ(a.held(0).k, views[0]->k);
  failing_lut::fail_next = true;
  EXPECT_THROW(a.fire(0, rows_of(*views[0]), {}), std::runtime_error);
  failing_lut::fail_next = false;
  EXPECT_FALSE(a.held(0).fired);
  // The failed fire freed its variant's one decoder.
  ASSERT_FALSE(views[0]->variant.bulk());
  EXPECT_EQ(a.fire(0, rows_of(*views[0]), {}).k, views[0]->k);
  failing_lut::fail_next = true;
  EXPECT_THROW(a.fire(0, rows_of(*views[1]), {}), std::runtime_error);
  failing_lut::fail_next = false;
  EXPECT_FALSE(a.held(0).fired);
  expect_error([&] { a.held(1); },
               "decode_window: slot 1 does not exist; there are 1");
} // end - TEST(DecodeWindowCore, AFailedDecodeLeavesItsSlotEmpty)

// A decoder that finds no fault, whatever the detectors, and says it
// converged unless told otherwise: its estimate satisfies only a window
// whose detectors are all zero.
class blind_decoder final : public decoder {
public:
  static inline bool converges = true;

  blind_decoder(decoder_init inputs, decoder_output_request output)
      : decoder(inputs, output) {}

  decoder_result decode(const std::vector<float_t> &) override {
    decoder_result result;
    result.converged = converges;
    result.result.assign(get_block_size(), 0.0);
    return result;
  }

  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      blind_decoder,
      static std::unique_ptr<decoder> create(
          decoder_init inputs, std::optional<decoder_output_request> output,
          const cudaqx::heterogeneous_map &) {
        return std::make_unique<blind_decoder>(
            std::move(inputs), output.value_or(decoder_output_request{
                                   decode_result_type::errors}));
      })
};
CUDAQ_EXT_PT_REGISTER_TYPE(blind_decoder)

namespace {

// Window 1 of layer A of layered(2, 2, 3) in a 20 round shot of
// arbitrary_memory_spec(5): a bulk window with buffers, for the predecode
// tests.
decoding_window predecode_test_window() {
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  return window_from_dem_chunks(tmpl, layered(2, 2, 3).a, 1, 20);
}

// The detectors @p columns of @p w flip together.
std::vector<std::uint8_t>
syndrome_of(const decoding_window &w,
            std::initializer_list<std::size_t> columns) {
  const auto h = w.model.h.to_nested_csc();
  std::vector<std::uint8_t> detectors(w.model.h.num_rows(), 0);
  for (const auto c : columns)
    for (const auto row : h[c])
      detectors[row] ^= 1;
  return detectors;
}

} // namespace

// A predecoder that returns fault columns leaves what they do not explain
// of the detectors, and commits those the window commits: a fault of the
// commit zone gives its detectors as the delta and its observables as the
// frame, and one of a buffer gives neither. One that finds nothing leaves
// every detector. One that does not converge, or a window without one,
// predecodes nothing.
TEST(PredecodeWindow, LeavesWhatItsDecoderDoesNotExplain) {
  const auto w = predecode_test_window();
  const auto o = w.model.o.to_nested_csc();
  const auto c = w.commit_columns.begin;
  const auto detectors = syndrome_of(w, {c});
  const auto lut = make_window_decoder(w, "single_error_lut");
  const auto blind = make_window_decoder(w, "blind_decoder");
  const std::vector<std::uint8_t> no_rows(detectors.size(), 0);
  const std::vector<std::uint8_t> no_flips(w.model.o.num_rows(), 0);
  std::vector<float_t> syndrome(w.model.h.num_rows());
  std::vector<std::uint32_t> fired;
  std::vector<std::uint8_t> residual;
  std::vector<std::uint8_t> delta;
  std::vector<std::uint8_t> frame;
  auto flips = no_flips;
  for (const auto observable : o[c])
    flips[observable] ^= 1;
  ASSERT_GT(w.commit_columns.begin, 0u);

  ASSERT_TRUE(predecode_window(w, lut.get(), detectors, syndrome, fired,
                               residual, delta, frame));
  EXPECT_EQ(residual, no_rows);
  EXPECT_EQ(delta, detectors);
  EXPECT_EQ(frame, flips);

  // Column 0 is a fault of the leading buffer.
  ASSERT_TRUE(predecode_window(w, lut.get(), syndrome_of(w, {0}), syndrome,
                               fired, residual, delta, frame));
  ASSERT_EQ(fired, std::vector<std::uint32_t>{0});
  EXPECT_EQ(residual, no_rows);
  EXPECT_EQ(delta, no_rows);
  EXPECT_EQ(frame, no_flips);

  ASSERT_TRUE(predecode_window(w, blind.get(), detectors, syndrome, fired,
                               residual, delta, frame));
  EXPECT_EQ(residual, detectors);
  EXPECT_EQ(delta, no_rows);
  EXPECT_EQ(frame, no_flips);

  blind_decoder::converges = false;
  EXPECT_FALSE(predecode_window(w, blind.get(), detectors, syndrome, fired,
                                residual, delta, frame));
  blind_decoder::converges = true;
  EXPECT_TRUE(residual.empty());
  EXPECT_TRUE(delta.empty());
  EXPECT_TRUE(frame.empty());
  EXPECT_FALSE(predecode_window(w, nullptr, detectors, syndrome, fired,
                                residual, delta, frame));
  EXPECT_TRUE(residual.empty());

  syndrome.pop_back();
  expect_error(
      [&] {
        predecode_window(w, lut.get(), detectors, syndrome, fired, residual,
                         delta, frame);
      },
      "predecode_window: expected " + std::to_string(detectors.size()) +
          " detectors and as much scratch");
} // end - TEST(PredecodeWindow, LeavesWhatItsDecoderDoesNotExplain)

// A predecoded window's decoder decodes the residual, and the predecoder's
// delta and frame are added to what it commits: the frame and the sends are
// those of one decoder that found both faults. The decoder must explain the
// residual, and is not asked to decode a zero one.
TEST(PredecodeWindow, TheInnerDecoderFinishesWhatIsLeft) {
  const auto w = predecode_test_window();
  const auto o = w.model.o.to_nested_csc();
  const auto c1 = w.commit_columns.begin;
  const auto c2 = w.commit_columns.end - 1;
  const auto detectors = syndrome_of(w, {c1, c2});
  const auto delta = syndrome_of(w, {c1});
  const auto residual = syndrome_of(w, {c2});
  const std::vector<std::uint8_t> nothing(detectors.size(), 0);
  const auto inner = make_window_decoder(w, "single_error_lut");
  const auto failing = make_window_decoder(w, "failing_lut");
  auto ws = make_window_workspace(w);
  std::vector<std::uint8_t> frame(w.model.o.num_rows(), 0);
  std::vector<std::uint8_t> both(w.model.o.num_cols(), 0);
  for (const auto observable : o[c1])
    frame[observable] ^= 1;
  ASSERT_NE(delta, residual);

  // The predecoder found c1; the inner decoder is left c2's detectors.
  solve_predecoded_window(w, inner.get(), detectors, residual, delta, frame,
                          ws);
  EXPECT_TRUE(ws.solution.converged);
  EXPECT_TRUE(ws.solution.satisfied);
  both.assign(ws.solution.estimate.begin(), ws.solution.estimate.end());
  ASSERT_EQ(both[c1], 0);
  ASSERT_EQ(both[c2], 1);
  both[c1] = 1;
  const auto committed = commit_window(w, detectors, both);
  EXPECT_EQ(ws.solution.outputs.frame, committed.frame);
  EXPECT_EQ(ws.solution.outputs.sends, committed.sends);

  // The inner decoder must explain the residual, not the detectors.
  solve_predecoded_window(w, nullptr, detectors, residual, delta, frame, ws);
  EXPECT_FALSE(ws.solution.satisfied);

  // The predecoder found everything: the inner decoder is not asked.
  failing_lut::fail_next = true;
  solve_predecoded_window(w, failing.get(), delta, nothing, delta, frame, ws);
  EXPECT_TRUE(ws.solution.satisfied);
  EXPECT_EQ(ws.solution.outputs.frame, frame);
  EXPECT_THROW(solve_predecoded_window(w, failing.get(), detectors, residual,
                                       delta, frame, ws),
               std::runtime_error);
  failing_lut::fail_next = false;

  frame.push_back(0);
  expect_error(
      [&] {
        solve_predecoded_window(w, inner.get(), detectors, residual, delta,
                                frame, ws);
      },
      "solve_predecoded_window: expected " + std::to_string(detectors.size()) +
          " detectors, as many residual and delta rows and " +
          std::to_string(w.model.o.num_rows()) + " observables");
} // end - TEST(PredecodeWindow, TheInnerDecoderFinishesWhatIsLeft)

// A model predecoder for tests. It finds a fault only when the detectors
// are exactly those of one whole fault column: it asks for the window's
// columns, so it never uses one the window has cut or a virtual one. It
// returns that column's observables as its result and the detectors left
// as residual_detectors. Unless told otherwise it says it converged and
// returns both; told to return nothing, it returns neither.
class whole_fault_oracle final : public decoder {
public:
  static inline bool converges = true;
  static inline bool returns_nothing = false;

  whole_fault_oracle(decoder_init inputs, decoder_output_request output,
                     const cudaqx::heterogeneous_map &params)
      : decoder(std::move(inputs), output),
        rows_(get_inputs().detector_error_matrix().to_nested_csc()),
        flips_(get_inputs().observable_flips_matrix().to_nested_csc()),
        whole_(rows_.size(), 1) {
    for (const auto *key : {"truncated_columns", "virtual_columns"})
      if (params.contains(key))
        for (const auto c : params.get<std::vector<std::size_t>>(key))
          whole_[c] = 0;
  }

  decoder_result decode(const std::vector<float_t> &syndrome) override {
    decoder_result result;
    std::vector<float_t> residual(syndrome.size(), 0.0);
    std::vector<std::uint32_t> fired;
    cudaqx::heterogeneous_map auxiliary;
    result.converged = converges;
    if (returns_nothing)
      return result;
    result.result.assign(get_inputs().num_observables(), 0.0);
    for (std::size_t r = 0; r < syndrome.size(); ++r)
      if (convert_soft_to_hard(syndrome[r])) {
        fired.push_back(static_cast<std::uint32_t>(r));
        residual[r] = 1.0;
      }
    for (std::size_t c = 0; !fired.empty() && c < rows_.size(); ++c)
      if (whole_[c] && rows_[c] == fired) {
        for (const auto observable : flips_[c])
          result.result[observable] = 1.0;
        std::fill(residual.begin(), residual.end(), 0.0);
        break;
      }
    auxiliary.insert("residual_detectors", std::move(residual));
    result.opt_results = std::move(auxiliary);
    return result;
  } // end - decode()

  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      whole_fault_oracle,
      static std::unique_ptr<decoder> create(
          decoder_init inputs, std::optional<decoder_output_request> output,
          const cudaqx::heterogeneous_map &params) {
        return std::make_unique<whole_fault_oracle>(
            std::move(inputs),
            output.value_or(decoder_output_request{decode_result_type::errors}),
            params);
      })

private:
  std::vector<std::vector<std::uint32_t>> rows_;  ///< Detectors, by column
  std::vector<std::vector<std::uint32_t>> flips_; ///< Observables, by column
  std::vector<std::uint8_t> whole_; ///< Columns that are whole faults
};
CUDAQ_EXT_PT_REGISTER_TYPE(whole_fault_oracle)

// It lists truncated_columns, which is how a decoder asks for the window's
// columns.
struct whole_fault_oracle_schema_registrar {
  whole_fault_oracle_schema_registrar() {
    using k = decoding::config::param_kind;
    decoding::config::register_decoder_schema(
        {"whole_fault_oracle",
         {{"truncated_columns", k::f64_vec}, {"virtual_columns", k::f64_vec}}});
  }
};
static whole_fault_oracle_schema_registrar whole_fault_oracle_schema;

// A row is in a predecoder's reach only where a fault of its window's own
// rounds touches it. Here one fault a round flips only the next round's
// detector 0, so of the round B imports, only that detector's row is B's
// to change: A finalizes the others, and B has no column on them. B's own
// rows, all committed, are in reach.
TEST(PredecodeWindow, ReachHoldsOnlyRowsTheWindowsFaultsTouch) {
  const auto tmpl =
      std::make_shared<const experiment_template>(next_only_spec());
  const auto b = window_from_dem_chunks(tmpl, layered(2, 2, 3).b, 1, 20);
  const auto reach = predecode_reach(b);
  ASSERT_EQ(reach.size(), b.num_own_rows + 4);
  for (std::size_t r = 0; r < reach.size(); ++r)
    EXPECT_EQ(reach[r], r <= b.num_own_rows ? 1 : 0) << "row " << r;
}

// A model predecoder returns observables and the detectors it leaves. A
// fault it finds in the commit zone is taken whole: its detectors are the
// delta and its observables the frame. What it changes outside
// the rows its window finalizes or sends is discarded, as is a result it
// did not converge on. A decoder that returns only fault columns cannot
// be one.
TEST(PredecodeWindow, ModelPredecodeKeepsWhatIsInItsReach) {
  const auto w = predecode_test_window();
  const auto h = w.model.h.to_nested_csc();
  const auto o = w.model.o.to_nested_csc();
  const auto dec = make_window_model_predecoder(w, "whole_fault_oracle");
  const auto reach = predecode_reach(w);
  std::vector<float_t> syndrome(w.model.h.num_rows());
  std::vector<std::uint8_t> residual;
  std::vector<std::uint8_t> delta;
  std::vector<std::uint8_t> frame;
  // A fault the window commits that flips an observable, and a whole fault
  // of the leading buffer, whose rows the window neither finalizes nor
  // sends.
  std::size_t committed = w.commit_columns.begin;
  std::size_t buffered = 0;
  while (committed < w.commit_columns.end && o[committed].empty())
    ++committed;
  ASSERT_LT(committed, w.commit_columns.end);
  while (buffered < w.commit_columns.begin &&
         std::any_of(
             h[buffered].begin(), h[buffered].end(),
             [&](std::uint32_t row) { return reach[row]; }))
    ++buffered;
  ASSERT_LT(buffered, w.commit_columns.begin);
  ASSERT_EQ(reach.size(), w.model.h.num_rows());

  ASSERT_TRUE(predecode_window_model(w, dec.get(), syndrome_of(w, {committed}),
                                     reach, syndrome, residual, delta, frame));
  EXPECT_EQ(residual, std::vector<std::uint8_t>(syndrome.size(), 0));
  EXPECT_EQ(delta, syndrome_of(w, {committed}));
  EXPECT_EQ(frame.size(), w.model.o.num_rows());
  for (const auto observable : o[committed])
    EXPECT_EQ(frame[observable], 1);

  // The same decoder finds the buffer's fault, but that is out of reach.
  EXPECT_FALSE(predecode_window_model(w, dec.get(), syndrome_of(w, {buffered}),
                                      reach, syndrome, residual, delta, frame));
  EXPECT_TRUE(residual.empty());
  EXPECT_TRUE(delta.empty());
  EXPECT_TRUE(frame.empty());
  // With every row in reach it is kept.
  EXPECT_TRUE(predecode_window_model(w, dec.get(), syndrome_of(w, {buffered}),
                                     std::vector<std::uint8_t>(reach.size(), 1),
                                     syndrome, residual, delta, frame));
  EXPECT_EQ(residual, std::vector<std::uint8_t>(syndrome.size(), 0));
  EXPECT_EQ(delta, syndrome_of(w, {buffered}));

  whole_fault_oracle::converges = false;
  EXPECT_FALSE(predecode_window_model(w, dec.get(), syndrome_of(w, {committed}),
                                      reach, syndrome, residual, delta, frame));
  // One that did not converge need not have returned anything.
  whole_fault_oracle::returns_nothing = true;
  EXPECT_FALSE(predecode_window_model(w, dec.get(), syndrome_of(w, {committed}),
                                      reach, syndrome, residual, delta, frame));
  whole_fault_oracle::converges = true;
  EXPECT_TRUE(residual.empty());
  // One that converged must have.
  expect_error(
      [&] {
        predecode_window_model(w, dec.get(), syndrome_of(w, {committed}), reach,
                               syndrome, residual, delta, frame);
      },
      "predecode_window_model: the decoder returned 0 observables and no "
      "residual detectors");
  whole_fault_oracle::returns_nothing = false;
  EXPECT_FALSE(predecode_window_model(w, nullptr, syndrome_of(w, {committed}),
                                      reach, syndrome, residual, delta, frame));

  // A decoder that returns only faults refuses the request itself.
  expect_error([&] { make_window_model_predecoder(w, "single_error_lut"); },
               "does not produce auxiliary outputs");
} // end - TEST(PredecodeWindow, ModelPredecodeKeepsWhatIsInItsReach)

// A predecode_window core runs its predecoder on the received window and
// hands on what it commits and what it leaves, and a decode_window core
// decodes that as the window itself. With variants bulk only a bulk window
// is predecoded, and a predecoder that does not converge predecodes none.
TEST(PredecodeWindowCore, PredecodesAReceivedWindow) {
  const auto spec = arbitrary_memory_spec(5);
  const auto g = parallel_graph(layered(2, 1, 3));
  constexpr std::size_t R = 40; // long enough for prefix and bulk windows
  std::mt19937 rng(17);
  data_artifact_store store;
  const auto context = store.add_template(spec);
  for (const auto &layer : g.layers)
    store.add_windows(context, layer.request);
  const auto &request = g.layers[0].request; // A: nothing to receive
  decode_window_core direct(store, context, request, "single_error_lut", {}, 1);
  decode_window_core handed(store, context, request, "single_error_lut", {}, 1);
  predecode_window_core every(store, context, request, "blind_decoder", {},
                              predecode_form::parity_check,
                              predecode_variants::all, 1);
  predecode_window_core bulk(store, context, request, "blind_decoder", {},
                             predecode_form::parity_check,
                             predecode_variants::bulk, 1);
  predecode_window_core counting(
      store, context, request, "allocation_counting_lut", {},
      predecode_form::parity_check, predecode_variants::all, 1);
  ingest_core ingest(context, {{request, 4}});
  std::vector<std::uint8_t> m(context->measurement_offset(R, R));
  predecode_result result;
  std::size_t seen_bulk = 0;
  std::size_t seen_other = 0;
  for (auto &x : m)
    x = static_cast<std::uint8_t>(rng() & 1);
  for (std::size_t at = 0; at + ingest.record_limit() < m.size();
       at += ingest.record_limit()) {
    ASSERT_EQ(ingest.enqueue(m.data() + at, ingest.record_limit(), false),
              ingest_status::accepted);
    while (const auto *p = ingest.poll()) {
      if (!p->views[0])
        continue;
      const auto rows = rows_of(*p->views[0]);
      ingest.release(*p->views[0]);
      const auto &want = direct.fire(0, rows, {});
      const std::vector<std::uint8_t> detectors(want.detectors.begin(),
                                                want.detectors.end());
      (rows.variant.bulk() ? seen_bulk : seen_other) += 1;

      // A blind predecoder finds nothing and leaves every detector.
      every.fire(0, rows, {}, result);
      EXPECT_EQ(result.detectors, detectors);
      EXPECT_EQ(result.residual, detectors);
      EXPECT_EQ(result.delta, std::vector<std::uint8_t>(detectors.size(), 0));
      EXPECT_EQ(result.frame,
                std::vector<std::uint8_t>(context->num_observables(), 0));
      const auto &got = handed.fire(0, result);
      EXPECT_EQ(got.solution->estimate, want.solution->estimate);
      EXPECT_EQ(got.solution->outputs.frame, want.solution->outputs.frame);
      EXPECT_EQ(got.solution->satisfied, want.solution->satisfied);

      bulk.fire(0, rows, {}, result);
      EXPECT_EQ(result.residual.empty(), !rows.variant.bulk());

      blind_decoder::converges = false;
      every.fire(0, rows, {}, result);
      blind_decoder::converges = true;
      EXPECT_TRUE(result.delta.empty());
      EXPECT_TRUE(result.residual.empty());

      // Once the result has held a window, a fire allocates only what its
      // predecoder's decode() does.
      counting.fire(0, rows, {}, result);
      allocation_counting_lut::decode_allocations = 0;
      const auto fire_allocations = allocation_counter::during(
          [&] { counting.fire(0, rows, {}, result); });
      EXPECT_EQ(fire_allocations,
                allocation_counting_lut::decode_allocations.load());
    } // end - while(p)
  } // end - for(at)
  EXPECT_GT(seen_bulk, 0u);
  EXPECT_GT(seen_other, 0u);

  // What a decode_window core is handed must fit its variant.
  result.delta.assign(3, 0);
  expect_error([&] { handed.fire(0, result); },
               "predecode result holds " +
                   std::to_string(result.residual.size()) +
                   " residual rows, 3 delta rows");
} // end - TEST(PredecodeWindowCore, PredecodesAReceivedWindow)

// verify_residual. With fail, a fire whose solution leaves a detector
// unexplained records why, naming the window and the first row where H e
// differs from d, and leaves its slot empty, as a failed decode does. With
// report, the fire's record says the window was checked and the solution
// does not hold; with none, that it was not checked. A solution that holds
// passes all three.
TEST(DecodeWindowCore, AnUnsatisfiedSolutionFailsOrIsReported) {
  const auto spec = arbitrary_memory_spec(5);
  const auto request = parallel_graph(layered(2, 1, 3)).layers[0].request;
  constexpr std::size_t R = 30;
  data_artifact_store store;
  const auto context = store.add_template(spec);
  std::mt19937 rng(41);
  std::vector<std::uint8_t> noisy(context->measurement_offset(R, R));
  const std::vector<std::uint8_t> quiet(noisy.size(), 0);
  std::size_t own = 0;
  store.add_windows(context, request);
  decode_window_core none(store, context, request, "blind_decoder", {}, 1);
  decode_window_core report(store, context, request, "blind_decoder", {}, 1,
                            verify_residual_mode::report);
  decode_window_core fail(store, context, request, "blind_decoder", {}, 1,
                          verify_residual_mode::fail);
  ingest_core noisy_ingest(context, {{request, 1}});
  ingest_core quiet_ingest(context, {{request, 1}});
  // The first window ingest hands over from a shot of measurements m.
  const auto first_view = [](ingest_core &ingest,
                             const std::vector<std::uint8_t> &m) {
    const ingest_publication *p = nullptr;
    for (std::size_t at = 0; !p && at + ingest.record_limit() <= m.size();
         at += ingest.record_limit()) {
      ingest.enqueue(m.data() + at, ingest.record_limit(), false);
      p = ingest.poll();
    }
    return p ? p->views[0] : nullptr;
  };
  for (auto &x : noisy)
    x = static_cast<std::uint8_t>(rng() & 1);
  const auto *noisy_view = first_view(noisy_ingest, noisy);
  const auto *quiet_view = first_view(quiet_ingest, quiet);
  ASSERT_NE(noisy_view, nullptr);
  ASSERT_NE(quiet_view, nullptr);
  for (auto r = noisy_view->rounds.begin; r < noisy_view->rounds.end; ++r)
    own += noisy_ingest.view_detectors(*noisy_view, r).size();

  const auto &reported = report.fire(0, rows_of(*noisy_view), {});
  EXPECT_TRUE(reported.checked);
  EXPECT_FALSE(reported.solution->satisfied);
  const auto missed = static_cast<std::size_t>(
      std::find(reported.detectors.begin(), reported.detectors.end(), 1) -
      reported.detectors.begin());
  ASSERT_LT(missed, own);
  EXPECT_FALSE(none.fire(0, rows_of(*noisy_view), {}).checked);
  EXPECT_EQ(fail.fire(0, rows_of(*noisy_view), {}).failure,
            "decode_window: window " + std::to_string(noisy_view->k) +
                "'s solution does not satisfy its detectors "
                "(verify_residual: fail): H e first differs from d at its "
                "row " +
                std::to_string(missed) + ", shot row " +
                std::to_string(noisy_view->first_row + missed));
  EXPECT_FALSE(fail.held(0).fired);
  EXPECT_TRUE(report.held(0).failure.empty());

  for (auto *core : {&none, &report, &fail}) {
    const auto &f = core->fire(0, rows_of(*quiet_view), {});
    EXPECT_TRUE(f.solution->satisfied);
    EXPECT_EQ(f.checked, core != &none);
    EXPECT_TRUE(f.failure.empty());
  }
} // end - TEST(DecodeWindowCore, AnUnsatisfiedSolutionFailsOrIsReported)

// With verify_residual fail, a row H e misses among a window's imported
// rows is named as one: B's own rows are quiet, and a forged residual of
// ones sets its imported rows.
TEST(DecodeWindowCore, VerifyResidualNamesAnImportedRow) {
  const auto spec = arbitrary_memory_spec(5);
  const auto g = parallel_graph(layered(2, 1, 3));
  constexpr std::size_t R = 30;
  data_artifact_store store;
  const auto context = store.add_template(spec);
  for (const auto &layer : g.layers)
    store.add_windows(context, layer.request);
  decode_window_core a(store, context, g.layers[0].request, "blind_decoder", {},
                       1);
  decode_window_core b(store, context, g.layers[1].request, "blind_decoder", {},
                       1, verify_residual_mode::fail);
  ingest_core ingest(context,
                     {{g.layers[0].request, 4}, {g.layers[1].request, 4}});
  const std::vector<std::uint8_t> m(context->measurement_offset(R, R), 0);
  const ingest_publication *p = nullptr;
  for (std::size_t at = 0; !p || !p->views[1]; at += ingest.record_limit()) {
    ASSERT_LT(at + ingest.record_limit(), m.size());
    ASSERT_EQ(ingest.enqueue(m.data() + at, ingest.record_limit(), false),
              ingest_status::accepted);
    while ((p = ingest.poll()) && !p->views[1])
      ;
  }
  const auto &residual =
      a.fire(0, rows_of(*p->views[0]), {}).sends[a.send_index("backward")];
  const std::vector<std::uint8_t> ones(residual.values.size(), 1);
  const window_send_value forged{ones, residual.send, residual.first_row};
  const window_send_value *receives[] = {nullptr, &forged};
  ASSERT_FALSE(ones.empty());
  EXPECT_EQ(b.fire(0, rows_of(*p->views[1]), receives).failure,
            "decode_window: window " + std::to_string(p->k) +
                "'s solution does not satisfy its detectors "
                "(verify_residual: fail): H e first differs from d at its "
                "imported row 0");
  EXPECT_FALSE(b.held(0).fired);
} // end - TEST(DecodeWindowCore, VerifyResidualNamesAnImportedRow)

// A predecoded window's decoder must explain what the predecoder left,
// not the detectors, and verify_residual fail says so: here the detectors
// are quiet and the predecoder's residual has row 0 set, which a blind
// decoder leaves.
TEST(DecodeWindowCore, VerifyResidualNamesWhatAPredecoderLeft) {
  const auto spec = arbitrary_memory_spec(5);
  const auto request = parallel_graph(layered(2, 1, 3)).layers[0].request;
  constexpr std::size_t R = 30;
  data_artifact_store store;
  const auto context = store.add_template(spec);
  store.add_windows(context, request);
  decode_window_core fail(store, context, request, "blind_decoder", {}, 1,
                          verify_residual_mode::fail);
  predecode_window_core pre(store, context, request, "blind_decoder", {},
                            predecode_form::parity_check,
                            predecode_variants::all, 1);
  ingest_core ingest(context, {{request, 1}});
  const std::vector<std::uint8_t> m(context->measurement_offset(R, R), 0);
  const ingest_publication *p = nullptr;
  predecode_result result;
  for (std::size_t at = 0; !p; at += ingest.record_limit()) {
    ASSERT_LT(at + ingest.record_limit(), m.size());
    ingest.enqueue(m.data() + at, ingest.record_limit(), false);
    p = ingest.poll();
  }
  ASSERT_NE(p->views[0], nullptr);
  pre.fire(0, rows_of(*p->views[0]), {}, result);
  ASSERT_FALSE(result.residual.empty());
  // As if the predecoder had flipped row 0.
  result.residual[0] = 1;
  result.delta[0] = 1;
  EXPECT_EQ(fail.fire(0, result).failure,
            "decode_window: window " + std::to_string(result.k) +
                "'s solution does not satisfy what its predecoder left "
                "(verify_residual: fail): H e first differs from the "
                "residual at its row 0, shot row " +
                std::to_string(result.first_row));
  EXPECT_FALSE(fail.held(0).fired);
} // end - TEST(DecodeWindowCore, VerifyResidualNamesWhatAPredecoderLeft)

// A node's verify_residual is read as its mode, none when unset; any other
// spelling is rejected, naming the kind.
TEST(DecodeWindowCore, VerifyResidualIsReadFromItsParameter) {
  const auto mode_of = [](const std::string &value) {
    return verify_residual_of({{"verify_residual", value}}, "decode_window");
  };
  EXPECT_EQ(verify_residual_of({}, "decode_window"),
            verify_residual_mode::none);
  EXPECT_EQ(mode_of("none"), verify_residual_mode::none);
  EXPECT_EQ(mode_of("fail"), verify_residual_mode::fail);
  EXPECT_EQ(mode_of("report"), verify_residual_mode::report);
  expect_throw<std::runtime_error>(
      [&] { mode_of("true"); },
      "decode_window: verify_residual must be none, fail or report; got "
      "'true'");
} // end - TEST(DecodeWindowCore, VerifyResidualIsReadFromItsParameter)

// single_error_lut that notes a decode() begun while its decoder is still
// decoding, and holds each decode a while, so that fires begun together
// overlap.
class overlap_probe_lut final : public decoder {
public:
  static inline std::atomic<std::size_t> shared = 0; ///< Decodes that overlap
  static inline std::atomic<std::size_t> running = 0;
  static inline std::atomic<bool> overlapped = false; ///< Any two at once

  overlap_probe_lut(decoder_init inputs, decoder_output_request output,
                    const cudaqx::heterogeneous_map &params)
      : decoder(inputs, output),
        inner_(get_decoder("single_error_lut", inputs, output, params)) {}

  decoder_result decode(const std::vector<float_t> &syndrome) override {
    // Long enough for the other fires of a batch to begin.
    constexpr auto hold = std::chrono::milliseconds(2);
    decoder_result result;
    if (busy_.exchange(true))
      ++shared;
    if (++running > 1)
      overlapped = true;
    std::this_thread::sleep_for(hold);
    result = inner_->decode(syndrome);
    --running;
    busy_ = false;
    return result;
  }

  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      overlap_probe_lut,
      static std::unique_ptr<decoder> create(
          decoder_init inputs, std::optional<decoder_output_request> output,
          const cudaqx::heterogeneous_map &params) {
        return std::make_unique<overlap_probe_lut>(
            std::move(inputs),
            output.value_or(decoder_output_request{decode_result_type::errors}),
            params);
      })

private:
  std::unique_ptr<decoder> inner_;
  std::atomic<bool> busy_ = false;
};
CUDAQ_EXT_PT_REGISTER_TYPE(overlap_probe_lut)

// Fires into different slots run at once, as a pipelined executor runs
// them: each window on its own thread once its producers have finished,
// with no barrier between layers, while ingest takes records and finished
// fires are collected on another. No two fires share a decoder, and every
// window decodes as the reference does, on the parallel layout and on a
// sliding one whose windows receive from their own layer.
TEST(DecodeWindowCore, FiresRunAtOnceWhileIngestTakesRecords) {
  constexpr std::size_t R = 30;        // ten periods: prefix, bulk, terminal
  constexpr std::size_t in_flight = 4; // indices at once, as max_in_flight
  const auto spec = arbitrary_memory_spec(5);
  overlap_probe_lut::shared = 0;
  overlap_probe_lut::overlapped = false;
  for (const auto &g :
       {parallel_graph(layered(2, 1, 3)), sliding_graph(2, 5)}) {
    SCOPED_TRACE(g.layers[0].node);
    core_pipeline pipeline(spec, g, "overlap_probe_lut", {}, in_flight);
    parallel_window_reference reference(spec, g, R, "single_error_lut");
    const production_windows production(pipeline.context(), g, R,
                                        reference.order(), "single_error_lut");
    const auto &s = reference.model();
    for (std::size_t c = 0; c < s.h.size(); c += 7)
      ASSERT_NO_FATAL_FAILURE(expect_pipeline_matches(
          pipeline, reference, production, detectors_of(s, c), R))
          << "column " << c;
    EXPECT_GT(pipeline.fed_while_firing(), 0u)
        << "ingest took no record while fires ran";
    if (g.layers.size() > 1)
      EXPECT_GT(pipeline.fired_beside_other_layers(), 0u)
          << "no layer's fire began while another layer's ran";
  } // end - for(g)
  EXPECT_EQ(overlap_probe_lut::shared, 0u) << "fires shared a decoder";
  EXPECT_TRUE(overlap_probe_lut::overlapped) << "no fires ran at once";
} // end - TEST(DecodeWindowCore, FiresRunAtOnceWhileIngestTakesRecords)

// single_error_lut whose decode() counts itself in, then waits until the
// test opens the gate, so a test can fire again while a fire is decoding.
class gated_lut final : public decoder {
public:
  static inline std::atomic<std::size_t> entered = 0;
  static inline std::atomic<bool> open = true;

  gated_lut(decoder_init inputs, decoder_output_request output,
            const cudaqx::heterogeneous_map &params)
      : decoder(inputs, output),
        inner_(get_decoder("single_error_lut", inputs, output, params)) {}

  decoder_result decode(const std::vector<float_t> &syndrome) override {
    ++entered;
    while (!open)
      std::this_thread::yield();
    return inner_->decode(syndrome);
  }

  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      gated_lut,
      static std::unique_ptr<decoder> create(
          decoder_init inputs, std::optional<decoder_output_request> output,
          const cudaqx::heterogeneous_map &params) {
        return std::make_unique<gated_lut>(
            std::move(inputs),
            output.value_or(decoder_output_request{decode_result_type::errors}),
            params);
      })

private:
  std::unique_ptr<decoder> inner_;
};
CUDAQ_EXT_PT_REGISTER_TYPE(gated_lut)

// A prefix or terminal variant has one decoder, so a window fired into a
// second slot while its first fire decodes is rejected, and that slot keeps
// what it held; the first fire completes. Its results lie in the variant's
// one workspace, so they hold until the variant fires again, in any slot.
// A bulk window may fire into two slots at once, each with its own decoder.
TEST(DecodeWindowCore, AWindowFiresIntoOneSlotAtATime) {
  const auto spec = arbitrary_memory_spec(5);
  const auto g = parallel_graph(layered(2, 1, 3));
  constexpr std::size_t R = 30;
  data_artifact_store store;
  const auto context = store.add_template(spec);
  store.add_windows(context, g.layers[0].request);
  decode_window_core a(store, context, g.layers[0].request, "gated_lut", {}, 2);
  ingest_core ingest(context, {{g.layers[0].request, 8}});
  const std::vector<std::uint8_t> m(context->measurement_offset(R, R), 0);
  const window_view *edge = nullptr; // a prefix or terminal window
  const window_view *bulk = nullptr;
  std::string errors[2];
  std::atomic<std::size_t> finished = 0;
  // Fires view's window into slot s on its own thread, keeping what it
  // throws.
  const auto fire_on_thread = [&](std::size_t s, const window_view &view) {
    return std::thread([&, s, window = rows_of(view)] {
      try {
        a.fire(s, window, {});
      } catch (const std::exception &e) {
        errors[s] = e.what();
      }
      ++finished;
    });
  };
  for (std::size_t at = 0; !edge || !bulk; at += ingest.record_limit()) {
    ASSERT_LT(at + ingest.record_limit(), m.size());
    ASSERT_EQ(ingest.enqueue(m.data() + at, ingest.record_limit(), false),
              ingest_status::accepted);
    while (const auto *p = ingest.poll()) {
      if (!p->views[0])
        continue;
      if (p->views[0]->variant.bulk() && !bulk)
        bulk = p->views[0];
      if (!p->views[0]->variant.bulk() && !edge)
        edge = p->views[0];
    }
  } // end - for(at)

  // Slot 1 holds a bulk window, which a rejected fire leaves there.
  gated_lut::open = true;
  ASSERT_EQ(a.fire(1, rows_of(*bulk), {}).k, bulk->k);
  // The second fire is rejected before it reaches the decoder, or, were it
  // not, waits there beside the first until the gate opens.
  gated_lut::open = false;
  gated_lut::entered = 0;
  auto first = fire_on_thread(0, *edge);
  while (gated_lut::entered < 1)
    std::this_thread::yield();
  auto second = fire_on_thread(1, *edge);
  while (finished < 1 && gated_lut::entered < 2)
    std::this_thread::yield();
  gated_lut::open = true;
  first.join();
  second.join();
  EXPECT_EQ(errors[0], "");
  EXPECT_NE(errors[1].find("decode_window: window " + std::to_string(edge->k) +
                           "'s variant is decoding in another slot; a window "
                           "fires into one slot at a time"),
            std::string::npos)
      << errors[1];
  EXPECT_TRUE(a.held(0).fired);
  EXPECT_EQ(a.held(0).k, edge->k);
  EXPECT_TRUE(a.held(1).fired);
  EXPECT_EQ(a.held(1).k, bulk->k);
  // Once the first fire is done, the window may fire again, and the first
  // fire's results no longer hold.
  EXPECT_TRUE(a.holds(a.held(0)));
  EXPECT_TRUE(a.holds(a.held(1)));
  EXPECT_EQ(a.fire(1, rows_of(*edge), {}).k, edge->k);
  EXPECT_FALSE(a.holds(a.held(0)));
  EXPECT_TRUE(a.holds(a.held(1)));

  // Both fires of a bulk window reach their decoders at once.
  gated_lut::open = false;
  gated_lut::entered = 0;
  finished = 0;
  errors[0].clear();
  errors[1].clear();
  first = fire_on_thread(0, *bulk);
  second = fire_on_thread(1, *bulk);
  while (finished < 1 && gated_lut::entered < 2)
    std::this_thread::yield();
  EXPECT_EQ(gated_lut::entered, 2u);
  gated_lut::open = true;
  first.join();
  second.join();
  EXPECT_EQ(errors[0], "");
  EXPECT_EQ(errors[1], "");
} // end - TEST(DecodeWindowCore, AWindowFiresIntoOneSlotAtATime)

// A rejected fire changes nothing: its slot still holds the window it last
// fired, rows and solution alike, whether a received send is misdirected,
// the window spans more rounds than its own, or it holds fewer rows than
// its variant.
TEST(DecodeWindowCore, ARejectedFireLeavesItsSlotAsItWas) {
  const auto spec = arbitrary_memory_spec(5);
  const auto g = parallel_graph(layered(2, 1, 3));
  constexpr std::size_t R = 40;
  std::mt19937 rng(19);
  data_artifact_store store;
  const auto context = store.add_template(spec);
  for (const auto &layer : g.layers)
    store.add_windows(context, layer.request);
  decode_window_core a(store, context, g.layers[0].request, "single_error_lut",
                       {}, 2);
  decode_window_core b(store, context, g.layers[1].request, "single_error_lut",
                       {}, 2);
  ingest_core ingest(context,
                     {{g.layers[0].request, 8}, {g.layers[1].request, 8}});
  std::vector<std::uint8_t> m(context->measurement_offset(R, R));
  std::vector<const window_view *> a_views;
  std::vector<const window_view *> b_views;
  for (auto &x : m)
    x = static_cast<std::uint8_t>(rng() & 1);
  for (std::size_t at = 0; b_views.size() < 2; at += ingest.record_limit()) {
    ASSERT_LT(at + ingest.record_limit(), m.size());
    ASSERT_EQ(ingest.enqueue(m.data() + at, ingest.record_limit(), false),
              ingest_status::accepted);
    while (const auto *p = ingest.poll()) {
      if (p->views[0])
        a_views.push_back(p->views[0]);
      if (p->views[1])
        b_views.push_back(p->views[1]);
    }
  }
  const auto k = b_views[0]->k;
  const auto &before =
      a.fire(0, rows_of(*a_views[static_cast<std::size_t>(k - 1)]), {});
  const auto &at_k =
      a.fire(1, rows_of(*a_views[static_cast<std::size_t>(k)]), {});
  const window_send_value *receives[] = {&before.sends[a.send_index("forward")],
                                         &at_k.sends[a.send_index("backward")]};
  const window_send_value *misdirected[] = {
      nullptr, &at_k.sends[a.send_index("backward")]};
  const auto &fired = b.fire(0, rows_of(*b_views[0]), receives);
  const std::vector<std::uint8_t> detectors(fired.detectors.begin(),
                                            fired.detectors.end());
  const auto estimate = fired.solution->estimate;
  auto longer = rows_of(*b_views[1]);
  auto shorter = rows_of(*b_views[1]);
  longer.rounds.end += 1000;
  shorter.detectors.pop_back();
  expect_error([&] { b.fire(0, rows_of(*b_views[1]), misdirected); },
               "send 'backward' reaches shot row");
  expect_error([&] { b.fire(0, longer, {}); }, "decode_window: window " +
                                                   std::to_string(k + 1) +
                                                   " spans rounds");
  expect_error(
      [&] { b.fire(0, shorter, {}); },
      "decode_window: window " + std::to_string(k + 1) + " holds " +
          std::to_string(shorter.detectors.size()) + " rows, not the " +
          std::to_string(shorter.detectors.size() + 1) + " of its variant");
  const auto &kept = b.held(0);
  ASSERT_TRUE(kept.fired);
  EXPECT_EQ(kept.k, k);
  EXPECT_EQ(
      std::vector<std::uint8_t>(kept.detectors.begin(), kept.detectors.end()),
      detectors);
  EXPECT_EQ(kept.solution->estimate, estimate);
} // end - TEST(DecodeWindowCore, ARejectedFireLeavesItsSlotAsItWas)

// A view of another layer's window is rejected even when its variant key
// and its rows match this layer's: with the default sizes, B's windows are
// as long as A's, and both layers' bulk keys are empty.
TEST(DecodeWindowCore, RejectsAnotherLayersViewOfTheSameSize) {
  const auto g = parallel_graph(layered(3, 3, 9));
  constexpr std::size_t R = 60;
  data_artifact_store store;
  const auto context = store.add_template(arbitrary_memory_spec(5));
  for (const auto &layer : g.layers)
    store.add_windows(context, layer.request);
  decode_window_core a(store, context, g.layers[0].request, "single_error_lut",
                       {}, 2);
  ingest_core ingest(context,
                     {{g.layers[0].request, 8}, {g.layers[1].request, 8}});
  const std::vector<std::uint8_t> m(context->measurement_offset(R, R), 0);
  const window_view *b_view = nullptr;
  for (std::size_t at = 0; !b_view || b_view->variant.position;
       at += ingest.record_limit()) {
    ASSERT_LT(at + ingest.record_limit(), m.size());
    ASSERT_EQ(ingest.enqueue(m.data() + at, ingest.record_limit(), false),
              ingest_status::accepted);
    while (const auto *p = ingest.poll())
      if (p->views[1])
        b_view = p->views[1];
  }
  ASSERT_EQ(b_view->rounds.end - b_view->rounds.begin, 9);
  expect_error([&] { a.fire(0, rows_of(*b_view), {}); },
               "decode_window: window " + std::to_string(b_view->k) +
                   " spans rounds");
}

// A fire takes only its own layer's windows, whose index and first row
// agree with their key and rounds, into existing slots, and a send only
// onto the rows its mode reaches in the receiving window.
TEST(DecodeWindowCore, RejectsWhatIsNotItsWindow) {
  const auto spec = arbitrary_memory_spec(5);
  const auto g = parallel_graph(layered(2, 1, 3));
  constexpr std::size_t R = 30;
  data_artifact_store store;
  const auto context = store.add_template(spec);
  for (const auto &layer : g.layers)
    store.add_windows(context, layer.request);
  decode_window_core a(store, context, g.layers[0].request, "single_error_lut",
                       {}, 2);
  decode_window_core b(store, context, g.layers[1].request, "single_error_lut",
                       {}, 2);
  ingest_core ingest(context,
                     {{g.layers[0].request, 4}, {g.layers[1].request, 4}});
  const auto m = memory_measurements(
      *context, R, std::vector<std::uint8_t>(context->row_offset(R, R), 0));
  std::vector<const window_view *> a_views;
  std::vector<const window_view *> b_views;
  // Records until A has three views out and B two, held.
  for (std::size_t at = 0; a_views.size() < 3 || b_views.size() < 2;
       at += ingest.record_limit()) {
    ASSERT_LT(at + ingest.record_limit(), m.size());
    ASSERT_EQ(ingest.enqueue(m.data() + at, ingest.record_limit(), false),
              ingest_status::accepted);
    while (const auto *p = ingest.poll()) {
      if (p->views[0])
        a_views.push_back(p->views[0]);
      if (p->views[1])
        b_views.push_back(p->views[1]);
    }
  }
  auto unknown = rows_of(*a_views[0]);
  unknown.variant.position = 1000;
  expect_error([&] { a.fire(2, rows_of(*a_views[0]), {}); },
               "decode_window: slot 2 does not exist; there are 2");
  expect_error([&] { a.fire(0, unknown, {}); },
               "decode_window: window 0's variant is none of this layer's");
  // A window's index and first row agree with its key and rounds.
  auto renumbered = rows_of(*a_views[0]);
  auto misplaced = rows_of(*a_views[1]);
  ASSERT_EQ(renumbered.variant.position, std::optional<std::int64_t>(0));
  renumbered.k = 1;
  misplaced.first_row += 1;
  expect_error([&] { a.fire(0, renumbered, {}); },
               "decode_window: window 1 carries window 0's variant");
  expect_error([&] { a.fire(0, misplaced, {}); },
               "decode_window: window 1's first row is " +
                   std::to_string(misplaced.first_row) + ", not " +
                   std::to_string(misplaced.first_row - 1));
  expect_error([&] { a.fire(0, rows_of(*b_views.back()), {}); },
               "decode_window: window " + std::to_string(b_views.back()->k) +
                   " spans rounds");
  // A[k].backward is B[k]'s imports, before B[k + 1]'s rows.
  ASSERT_EQ(b_views[1]->k, b_views[0]->k + 1);
  const auto &fired =
      a.fire(0, rows_of(*a_views[static_cast<std::size_t>(b_views[0]->k)]), {});
  const window_send_value *misdirected[] = {
      nullptr, &fired.sends[a.send_index("backward")]};
  expect_error([&] { b.fire(0, rows_of(*b_views[1]), misdirected); },
               "send 'backward' reaches shot row");
  expect_error([&] { a.send_index("sideways"); },
               "decode_window: the layer has no send 'sideways'");
} // end - TEST(DecodeWindowCore, RejectsWhatIsNotItsWindow)

// ---------------------------------------------------------------------------
// Data artifact store
// ---------------------------------------------------------------------------

// Expect check() to throw std::logic_error mentioning text.
template <typename Check>
void expect_logic_error(Check &&check, const std::string &text) {
  try {
    check();
    ADD_FAILURE() << "expected: " << text;
  } catch (const std::logic_error &e) {
    EXPECT_NE(std::string(e.what()).find(text), std::string::npos) << e.what();
  }
}

// sha256_hex() gives the FIPS 180-2 test vectors, and the lengths either side
// of the block boundary where the length field moves to a second block, after
// no whole block and after one or two.
TEST(DataArtifactStore, Sha256MatchesTheStandardVectors) {
  EXPECT_EQ(sha256_hex(""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  // A default view may hold a null pointer; offsetting it by zero is defined.
  EXPECT_EQ(sha256_hex(std::string_view{}),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(sha256_hex("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  EXPECT_EQ(
      sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
      "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  EXPECT_EQ(sha256_hex(std::string(1000000, 'a')),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
  EXPECT_EQ(sha256_hex(std::string(55, 'a')),
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318");
  EXPECT_EQ(sha256_hex(std::string(56, 'a')),
            "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a");
  EXPECT_EQ(sha256_hex(std::string(64, 'a')),
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb");
  EXPECT_EQ(sha256_hex(std::string(63, 'a')),
            "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34");
  EXPECT_EQ(sha256_hex(std::string(119, 'a')),
            "31eba51c313a5c08226adf18d4a359cfdfd8d2e816b13f4af952f7ea6584dcfb");
  EXPECT_EQ(sha256_hex(std::string(120, 'a')),
            "2f3d335432c70b580af0e8e1b3674a7c020d683aa5f73aaaedfdc55af904c21c");
  EXPECT_EQ(sha256_hex(std::string(127, 'a')),
            "c57e9278af78fa3cab38667bef4ce29d783787a2f731d4e12200270f0c32320a");
  EXPECT_EQ(sha256_hex(std::string(128, 'a')),
            "6836cf13bac400e9105071cd6af47084dfacad4e5e302c94bfed24e013afb73e");
}

// Changing any one field of a template or a window request changes its
// canonical bytes, so no field is left out of the content.
TEST(DataArtifactStore, EveryFieldIsContent) {
  using spec_change = std::function<void(dem_chunks_spec &)>;
  using request_change = std::function<void(window_request &)>;
  const auto spec = arbitrary_memory_spec(5, true);
  const auto request = layered(2, 2, 3).a;
  const std::vector<spec_change> spec_changes{
      [](auto &s) { s.num_rounds = 7; },
      [](auto &s) { s.num_rounds.reset(); },
      [](auto &s) { s.measurements_per_round = 4; },
      [](auto &s) { s.phases_supply_D_sparse = true; },
      [](auto &s) { s.observable_names = {"Z_L"}; },
      [](auto &s) { s.connections.pop_back(); },
      [](auto &s) { std::swap(s.seam.from_seam, s.seam.to_seam); },
      [](auto &s) { s.phases[0].id = phase_name::dem_final; },
      [](auto &s) { s.phases[0].spec.num_faults = 5; },
      [](auto &s) { s.phases[0].spec.H_sparse = {0, 1, -1}; },
      [](auto &s) {
        s.phases[0].spec.seam_specs = {{seam_name::prev_round, {{0, -1}, {}}}};
      },
      [](auto &s) {
        s.phases[0].spec.seam_specs = {
            {seam_name::prev_round, {{0, -1}, {0, -1}}}};
      },
      [](auto &s) { s.phases[0].spec.O_sparse = {1, -1}; },
      [](auto &s) { s.phases[0].spec.error_rates[0] = 0.03; },
      [](auto &s) { s.phases[0].spec.D_sparse = {0, -1}; },
      [](auto &s) { s.phases[0].spec.num_measurements = 5; },
      [](auto &s) { s.phases[2].spec.m2o_sparse = {0, -1}; }};
  const std::vector<request_change> request_changes{
      [](auto &r) { r.period = 6; },
      [](auto &r) { r.offset = 1; },
      [](auto &r) { r.commit = round_range{0, 1}; },
      [](auto &r) { r.buffers.pop_back(); },
      [](auto &r) { r.input.disposition = port_disposition::closed; },
      [](auto &r) { r.input.prior = 0.02; },
      [](auto &r) { r.input.boundary = input_boundary::columns; },
      [](auto &r) { r.output.disposition = port_disposition::closed; },
      [](auto &r) { r.output.imports = round_range{4, 5}; },
      [](auto &r) { r.sends[0].id = "ahead"; },
      [](auto &r) { r.sends[0].mode = send_mode::delta; },
      [](auto &r) { r.sends[0].rounds = {{2, 3}}; },
      [](auto &r) { r.columns.merge_identical = true; },
      [](auto &r) {
        r.columns.conflicting_parallel = parallel_resolution::most_likely;
      },
      [](auto &r) { r.soundness = soundness_class::unchecked_seams; }};
  std::set<std::string> seen{canonical_bytes(spec), canonical_bytes(request)};
  for (const auto &change : spec_changes) {
    auto changed = spec;
    change(changed);
    EXPECT_TRUE(seen.insert(canonical_bytes(changed)).second);
  }
  for (const auto &change : request_changes) {
    auto changed = request;
    change(changed);
    EXPECT_TRUE(seen.insert(canonical_bytes(changed)).second);
  }
  EXPECT_EQ(canonical_bytes(spec), canonical_bytes(dem_chunks_spec(spec)));
} // end - TEST(DataArtifactStore, EveryFieldIsContent)

// Equal content is one entry and one handle; its record gives the kind and
// the size and sha256 of the canonical bytes. Lookups return what was added.
TEST(DataArtifactStore, EqualTemplatesShareOneEntry) {
  data_artifact_store store;
  const auto spec = arbitrary_memory_spec(5);
  const auto first = store.add_template(spec);
  const auto again = store.add_template(dem_chunks_spec(spec));
  const auto other = store.add_template(rep5_spec());
  const auto bytes = canonical_bytes(spec);
  EXPECT_EQ(first, again);
  EXPECT_NE(first, other);
  EXPECT_EQ(store.find_template(spec), first);
  ASSERT_EQ(store.records().size(), 2u);
  EXPECT_EQ(
      store.records()[0],
      (data_artifact_record{"dem_chunks", bytes.size(), sha256_hex(bytes)}));
  EXPECT_NE(store.records()[1].sha256, store.records()[0].sha256);
  expect_logic_error(
      [&] { store.find_template(single_round_spec()); },
      "data_artifact_store::find_template: no template with this content was "
      "added");
}

// A Stim DEM is keyed by its text, whether the store hashes it or is given
// the hash a caller has already computed.
TEST(DataArtifactStore, StimDemsAreKeyedByTheirText) {
  data_artifact_store store;
  const std::string text = "error(0.01) D0\n";
  store.add_stim_dem(text);
  store.add_stim_dem(std::string(text));
  store.add_stim_dem(text, sha256_hex(text));
  store.add_stim_dem("error(0.02) D0\n");
  ASSERT_EQ(store.records().size(), 2u);
  EXPECT_EQ(store.records()[0],
            (data_artifact_record{"stim_dem", text.size(), sha256_hex(text)}));
}

// Every variant of a request is built once, at the first shot length that
// has it, and equal requests from other nodes reuse it. Lookups never build:
// a variant, request or template the store did not build is a logic error.
// A lookup by the template's sha256 finds what a lookup by the template
// does.
TEST(DataArtifactStore, VariantsBuildOnceAndLookupsNeverBuild) {
  data_artifact_store store;
  data_artifact_store other;
  const auto tmpl = store.add_template(arbitrary_memory_spec(5));
  const auto request = layered(2, 2, 3).a;
  std::set<variant_key> keys;
  store.add_windows(tmpl, request);
  const auto digest = store.template_sha256(*tmpl);
  const auto added = store.records().size();
  store.add_windows(tmpl, window_request(request));
  EXPECT_EQ(store.records().size(), added);
  for (auto R = tmpl->min_rounds();
       R < variant_probe_rounds(*tmpl, request) + 2 * request.period; ++R) {
    const auto instances = window_instances(request, R);
    for (auto k = instances.begin; k < instances.end; ++k) {
      const auto key = window_variant(*tmpl, request, k, R);
      const auto w = store.find_window(*tmpl, request, key);
      keys.insert(key);
      ASSERT_NE(w, nullptr);
      EXPECT_EQ(store.find_window(*tmpl, request, key), w);
      EXPECT_EQ(store.find_window(digest, request, key), w);
      EXPECT_NO_THROW(check_same_window_up_to_shift(
          *w, window_from_dem_chunks(tmpl, request, k, R)));
    }
  } // end - for(R)
  EXPECT_EQ(added, 1 + keys.size());
  for (std::size_t i = 1; i < added; ++i)
    EXPECT_EQ(store.records()[i].kind, "window");
  expect_logic_error(
      [&] { store.find_window(*tmpl, layered(2, 2, 3).b, *keys.begin()); },
      "was not built at configuration time");
  expect_logic_error(
      [&] { store.find_window(*tmpl, request, variant_key{999, 999}); },
      "was not built at configuration time");
  expect_logic_error(
      [&] { store.find_window(std::string(64, '0'), request, *keys.begin()); },
      "was not built at configuration time");
} // end - TEST(DataArtifactStore, VariantsBuildOnceAndLookupsNeverBuild)

// A template is its content: an equal one built elsewhere finds the store's
// windows, a zero's sign is not content, and a store that holds no template
// with that content rejects it.
TEST(DataArtifactStore, TemplatesAreTheirContent) {
  data_artifact_store store;
  data_artifact_store other;
  auto spec = arbitrary_memory_spec(5);
  auto negative = spec;
  spec.phases[0].spec.error_rates[0] = 0.0;
  negative.phases[0].spec.error_rates[0] = -0.0;
  const auto tmpl = store.add_template(spec);
  const auto twin = std::make_shared<const experiment_template>(negative);
  const auto request = layered(2, 2, 3).a;
  const auto key = window_variant(*tmpl, request, 1, 14);
  store.add_windows(twin, request);
  EXPECT_EQ(canonical_bytes(negative), canonical_bytes(spec));
  EXPECT_EQ(store.add_template(negative), tmpl);
  EXPECT_EQ(store.find_template(negative), tmpl);
  EXPECT_EQ(store.find_window(*twin, request, key),
            store.find_window(*tmpl, request, key));
  EXPECT_EQ(store.records()[0].kind, "dem_chunks");
  for (std::size_t i = 1; i < store.records().size(); ++i)
    EXPECT_EQ(store.records()[i].kind, "window");
  expect_logic_error([&] { other.add_windows(tmpl, request); },
                     "no template with this content was added");
  expect_logic_error([&] { other.find_window(*tmpl, request, key); },
                     "no template with this content was added");
} // end - TEST(DataArtifactStore, TemplatesAreTheirContent)

// A stored window that holds the shot's readout round carries the
// template's readout map, which a variant fixes since its key fixes where it
// ends; every other window has none. wide_readout_spec's last phase has
// m2o_sparse.
TEST(DataArtifactStore, WindowsHoldingTheReadoutCarryM2o) {
  data_artifact_store store;
  const auto tmpl = store.add_template(wide_readout_spec());
  std::size_t with_m2o = 0;
  for (const auto &request : {layered(2, 2, 3).a, layered(2, 2, 3).b}) {
    store.add_windows(tmpl, request);
    for (auto R = tmpl->min_rounds(); R < variant_probe_rounds(*tmpl, request);
         ++R) {
      const auto instances = window_instances(request, R);
      for (auto k = instances.begin; k < instances.end; ++k) {
        const auto w = store.find_window(*tmpl, request,
                                         window_variant(*tmpl, request, k, R));
        const bool readout =
            w->rounds.end == static_cast<std::int64_t>(w->shot_rounds);
        SCOPED_TRACE("R=" + std::to_string(R) + " k=" + std::to_string(k));
        EXPECT_EQ(w->m2o.has_value(), readout);
        with_m2o += w->m2o.has_value();
        EXPECT_NO_THROW(check_same_window_up_to_shift(
            *w, window_from_dem_chunks(tmpl, request, k, R, readout)));
      }
    } // end - for(R)
  } // end - for(request)
  EXPECT_GT(with_m2o, 0u);
} // end - TEST(DataArtifactStore, WindowsHoldingTheReadoutCarryM2o)

} // namespace

// The windowed graph's payloads are edge-value types registered by name, so
// their ports wire together, and an edge value refilled with a window or a
// send no larger than the one it holds allocates nothing, as an executor's
// join refills its copies.
TEST(WindowPayloads, AreEdgeValuesRefilledInPlace) {
  window_rows rows;
  const window_send send{"forward", send_mode::delta, {}, {0, 1, 2}};
  const std::vector<std::uint8_t> values{1, 0, 1};
  window_send_payload payload;
  EXPECT_EQ(edge_value_type("window_rows"), edge_value_type::of<window_rows>());
  EXPECT_EQ(edge_value_type("window_send"),
            edge_value_type::of<window_send_payload>());

  copy_send({values, &send, 7}, payload);
  EXPECT_EQ(payload.values, values);
  EXPECT_EQ(payload.send, &send);
  EXPECT_EQ(payload.first_row, 7u);
  const auto received = receive_of(payload);
  EXPECT_EQ(received.values.data(), payload.values.data());
  EXPECT_EQ(received.values.size(), values.size());
  EXPECT_EQ(received.send, &send);
  EXPECT_EQ(received.first_row, 7u);

  if (QEC_TEST_SANITIZED)
    GTEST_SKIP() << "a sanitizer's allocator replaces the counting operator "
                    "new";
  rows.k = 3;
  rows.detectors.assign(64, 1);
  edge_value held_rows(rows);
  edge_value held_send(payload);
  rows.k = 4;
  rows.detectors.assign(40, 0);
  payload.values.assign(2, 1);
  const edge_value next_rows(rows);
  const edge_value next_send(payload);
  EXPECT_EQ(allocation_counter::during([&] {
              held_rows = next_rows;
              held_send = next_send;
              copy_send(receive_of(next_send.get<window_send_payload>()),
                        held_send.get<window_send_payload>());
            }),
            0u);
  EXPECT_EQ(held_rows.get<window_rows>().k, 4);
  EXPECT_EQ(held_rows.get<window_rows>().detectors, rows.detectors);
  EXPECT_EQ(held_send.get<window_send_payload>().values, payload.values);
} // end - TEST(WindowPayloads, AreEdgeValuesRefilledInPlace)

// ---------------------------------------------------------------------------
// The ingest node
// ---------------------------------------------------------------------------

// One publication of an ingest node, as a test keeps it.
struct node_publication {
  std::optional<std::int64_t> index;
  std::vector<std::optional<window_rows>> windows; ///< One per layer
};

// The publication @p node holds, copied.
node_publication current_publication(const ingest_node &node,
                                     std::size_t layers) {
  node_publication out;
  out.index = node.published_index(0);
  // Every window port carries the publication's index, and there is no
  // other port; a window commits nothing, so no publication has coverage.
  for (std::size_t l = 0; l < layers; ++l)
    EXPECT_EQ(node.published_index(l), out.index);
  EXPECT_FALSE(node.published_index(layers).has_value());
  EXPECT_EQ(node.streaming_output(layers), nullptr);
  EXPECT_FALSE(node.streaming_coverage().has_value());
  for (std::size_t l = 0; l < layers; ++l) {
    const auto *value = node.streaming_output(l);
    out.windows.push_back(value ? std::optional{value->get<window_rows>()}
                                : std::nullopt);
  }
  return out;
}

// Streams shot s into @p node in records cut at random, no longer than its
// chunk limit, the last of them FINAL, then flushes it, handing over and
// keeping every publication.
std::vector<node_publication> stream_into(ingest_node &node, const shot &s,
                                          std::size_t layers,
                                          std::mt19937 &rng) {
  std::vector<node_publication> out;
  const auto limit = *node.raw_chunk_limit();
  const auto keep = [&](bool published) {
    for (bool more = published; more; more = node.publish_next())
      out.push_back(current_publication(node, layers));
  };
  for (std::size_t at = 0; at < s.measurements.size();) {
    const auto len =
        std::min(std::uniform_int_distribution<std::size_t>(1, limit)(rng),
                 s.measurements.size() - at);
    const auto type = at + len == s.measurements.size() ? round_type::FINAL
                                                        : round_type::BULK;
    keep(node.enqueue(s.measurements.data() + at, len, type));
    at += len;
  }
  keep(node.flush());
  return out;
} // end - stream_into()

// The windows a node built over @p requests publishes, its layers named
// L0, L1, ...
std::vector<experimental::ingest_window>
named_windows(const std::vector<window_request> &requests) {
  std::vector<experimental::ingest_window> windows;
  for (std::size_t l = 0; l < requests.size(); ++l)
    windows.push_back({"L" + std::to_string(l), requests[l], ""});
  return windows;
}

// @p rows is shot s's window k of @p request: its rounds, first row, variant
// and rows.
void expect_window_rows(const shot &s, const window_request &request,
                        std::int64_t k, const window_rows &rows) {
  const auto placed = place_window(s.context, request, k, s.R);
  std::vector<std::uint8_t> want;
  SCOPED_TRACE("window " + std::to_string(k));
  for (auto r = placed.rounds.begin; r < placed.rounds.end; ++r) {
    const auto round = s.round(r);
    want.insert(want.end(), round.begin(), round.end());
  }
  EXPECT_EQ(rows.k, k);
  EXPECT_EQ(rows.rounds, placed.rounds);
  EXPECT_EQ(rows.first_row,
            s.context->row_offset(static_cast<std::size_t>(placed.rounds.begin),
                                  s.R));
  EXPECT_TRUE(rows.variant == window_variant(*s.context, request, k, s.R));
  EXPECT_EQ(rows.detectors, want);
}

// An ingest node publishes each index's windows, numbered from 0, the first
// index any layer has: every window the shot holds, once, in index order,
// with the shot's rows, and none it does not. A record may ready several
// indices, at FINAL all that remain, and each is handed over in turn;
// flush() then publishes nothing. One node serves shots of any length in
// any order.
// No delivery readies more publications than the node declares, which
// sizes its consumers' join tables: whole records of every length, the
// FINAL one readying all that remain.
TEST(IngestNode, ReadiesNoMoreThanItDeclaresPerDelivery) {
  std::mt19937 rng(31);
  const auto spec = wide_readout_spec();
  const auto context = std::make_shared<const experiment_template>(spec);
  std::size_t most = 0; // the most one delivery readied
  for (const auto &requests : ingest_layouts()) {
    ingest_node node(context, named_windows(requests));
    const auto declared = node.max_publications_per_delivery();
    const auto limit = *node.raw_chunk_limit();
    for (auto R = context->min_rounds(); R <= 40; ++R) {
      SCOPED_TRACE("R=" + std::to_string(R));
      const shot s(spec, R, rng);
      const auto &m = s.measurements;
      node.reset_streaming_state();
      for (std::size_t at = 0; at < m.size(); at += limit) {
        const auto len = std::min(limit, m.size() - at);
        std::size_t readied = 0;
        for (bool more = node.enqueue(m.data() + at, len,
                                      at + len == m.size() ? round_type::FINAL
                                                           : round_type::BULK);
             more; more = node.publish_next())
          ++readied;
        EXPECT_LE(readied, declared) << "record at " << at;
        most = std::max(most, readied);
      }
      EXPECT_FALSE(node.flush());
    }
  }
  // A FINAL record readies several windows, so the bound is not one.
  EXPECT_GT(most, 1u);
}

TEST(IngestNode, PublishesEachIndexsWindowsFromZero) {
  std::mt19937 rng(29);
  const auto spec = wide_readout_spec();
  const auto context = std::make_shared<const experiment_template>(spec);
  auto layouts = ingest_layouts();
  // Anchors a period later, so the first window is k = -1 and the node's
  // numbering is its own.
  const auto later = shifted(layered(2, 1, 3), layered(2, 1, 3).a.period);
  layouts.push_back({later.a, later.b});
  ASSERT_NE(std::min(window_instances(later.a, 30).begin,
                     window_instances(later.b, 30).begin),
            0);
  for (const auto &requests : layouts) {
    ingest_node node(context, named_windows(requests));
    for (const auto R :
         {context->min_rounds(), std::size_t{30}, std::size_t{13},
          std::size_t{22}, context->min_rounds() + 1}) {
      SCOPED_TRACE("R=" + std::to_string(R) + ", " +
                   std::to_string(requests.size()) + " layers");
      const shot s(spec, R, rng);
      auto first = std::numeric_limits<std::int64_t>::max();
      auto end = std::numeric_limits<std::int64_t>::min();
      for (const auto &request : requests) {
        first = std::min(first, window_instances(request, R).begin);
        end = std::max(end, window_instances(request, R).end);
      }
      const auto got = stream_into(node, s, requests.size(), rng);
      ASSERT_EQ(got.size(), static_cast<std::size_t>(end - first));
      for (std::size_t i = 0; i < got.size(); ++i) {
        const auto k = first + static_cast<std::int64_t>(i);
        ASSERT_EQ(got[i].index, std::optional<std::int64_t>(i));
        for (std::size_t l = 0; l < requests.size(); ++l) {
          const auto instances = window_instances(requests[l], R);
          ASSERT_EQ(got[i].windows[l].has_value(),
                    k >= instances.begin && k < instances.end)
              << "layer " << l << ", window " << k;
          if (got[i].windows[l])
            expect_window_rows(s, requests[l], k, *got[i].windows[l]);
        }
      } // end - for(i)
      EXPECT_FALSE(node.flush());
      // Clearing a flushed shot's corrections starts the next shot.
      node.clear_corrections();
    } // end - for(R)
  } // end - for(requests)
} // end - TEST(IngestNode, PublishesEachIndexsWindowsFromZero)

// An ingest node takes raw measurements on `input`, in chunks no longer
// than a period of its widest rounds, and offers one port of windows per
// layer, and no correction. It streams only.
TEST(IngestNode, DeclaresItsPorts) {
  const auto layers = layered(3, 3, 9);
  const auto context =
      std::make_shared<const experiment_template>(wide_readout_spec());
  const std::vector<experimental::ingest_window> windows{{"A", layers.a, ""},
                                                         {"B", layers.b, ""}};
  ingest_node reading(context, windows);
  const ingest_core core(context, layers_of({layers.a, layers.b}));
  std::vector<edge_value> outputs;
  EXPECT_EQ(reading.inputs(), std::vector<std::string>{"input"});
  EXPECT_EQ(reading.outputs(), (std::vector<std::string>{"A", "B"}));
  EXPECT_TRUE(reading.output_type(1) == edge_value_type::of<window_rows>());
  EXPECT_FALSE(reading.output_type(2).has_value());
  EXPECT_FALSE(reading.reads_logical());
  EXPECT_TRUE(reading.accepts_input_type(0, measurement_results_type));
  EXPECT_FALSE(reading.accepts_input_type(0, detection_events_type));
  EXPECT_TRUE(reading.supports_raw_streaming_input(0));
  EXPECT_EQ(reading.streaming(),
            static_cast<streaming_task_graph_node *>(&reading));
  EXPECT_FALSE(reading.supports_fire_pool());
  EXPECT_EQ(reading.raw_chunk_limit(), core.record_limit());
  EXPECT_EQ(reading.num_msyn_per_decode(), core.record_limit());
  // A round is the repeating round's 4 measurements, not a period of the
  // widest (the 5-measurement readout) that bounds a record.
  EXPECT_EQ(reading.num_msyn_per_round(), 4u);
  EXPECT_EQ(core.round_width(), 4u);
  // Its schedule is a record's period of rounds, whatever their widths, and
  // it commits nothing itself.
  const auto period = static_cast<std::uint32_t>(layers.a.period);
  const auto schedule = reading.streaming_schedule();
  ASSERT_TRUE(schedule.has_value());
  EXPECT_TRUE(*schedule == (window_spec{period, period, 0, 0}));
  EXPECT_EQ(reading.num_observables(), 0u);
  expect_throw<std::logic_error>(
      [&] { reading.execute_indexed({}, outputs); },
      "ingest: the node streams; it has no one-shot path");
} // end - TEST(IngestNode, DeclaresItsPorts)

// Every publication is handed over before the node takes more: enqueue()
// or flush() while some still wait is rejected, naming how many. flush()
// publishes nothing.
TEST(IngestNode, HandsEveryPublicationOverBeforeTakingMore) {
  const auto layers = layered(3, 3, 9);
  const auto spec = wide_readout_spec();
  const auto context = std::make_shared<const experiment_template>(spec);
  std::mt19937 rng(31);
  const shot s(spec, 40, rng);
  ingest_node node(context, named_windows({layers.a, layers.b}));
  const auto limit = *node.raw_chunk_limit();
  const auto total = s.measurements.size();
  // The FINAL record: the shot's last limit measurements or fewer.
  const auto final_start = (total - 1) / limit * limit;
  std::size_t waiting = 0;
  for (std::size_t at = 0; at < final_start; at += limit)
    for (bool more =
             node.enqueue(s.measurements.data() + at, limit, round_type::BULK);
         more; more = node.publish_next())
      ;
  // Mid-shot, clearing the corrections keeps the shot.
  node.clear_corrections();
  EXPECT_FALSE(node.flush());
  ASSERT_TRUE(node.enqueue(s.measurements.data() + final_start,
                           total - final_start, round_type::FINAL));
  while (node.publish_next())
    ++waiting;
  ASSERT_GE(waiting, 1u) << "FINAL readied one index only";

  // Again, holding the FINAL record's publications back.
  node.reset_streaming_state();
  for (std::size_t at = 0; at < final_start; at += limit)
    for (bool more =
             node.enqueue(s.measurements.data() + at, limit, round_type::BULK);
         more; more = node.publish_next())
      ;
  ASSERT_TRUE(node.enqueue(s.measurements.data() + final_start,
                           total - final_start, round_type::FINAL));
  expect_throw<std::logic_error>(
      [&] { node.flush(); },
      "ingest: flush() while " + std::to_string(waiting) +
          " publications wait to be handed over; publish_next() hands each "
          "over");
  expect_throw<std::logic_error>(
      [&] { node.enqueue(nullptr, 0, round_type::BULK); },
      "ingest: enqueue() while " + std::to_string(waiting) +
          " publications wait to be handed over");
  while (node.publish_next())
    ;
  EXPECT_FALSE(node.flush());
  EXPECT_FALSE(node.publish_next());
} // end - TEST(IngestNode, HandsEveryPublicationOverBeforeTakingMore)

// A graph that reads outputs in place reads them after publish_next() says
// nothing more waits, so the last publication stays current until the node
// takes more: the FINAL record's last window, until flush().
TEST(IngestNode, KeepsTheLastPublicationCurrent) {
  const auto layers = layered(3, 3, 9);
  const auto spec = wide_readout_spec();
  const auto context = std::make_shared<const experiment_template>(spec);
  std::mt19937 rng(41);
  const shot s(spec, 40, rng);
  ingest_node node(context, named_windows({layers.a, layers.b}));
  const auto limit = *node.raw_chunk_limit();
  const auto total = s.measurements.size();
  const auto final_start = (total - 1) / limit * limit;
  const std::size_t window_ports = 2;
  // The last publication's value and index on each window port.
  std::vector<const edge_value *> last(window_ports, nullptr);
  std::vector<std::optional<std::int64_t>> last_index(window_ports);
  for (std::size_t at = 0; at < final_start; at += limit)
    for (bool more =
             node.enqueue(s.measurements.data() + at, limit, round_type::BULK);
         more; more = node.publish_next())
      ;
  for (bool more = node.enqueue(s.measurements.data() + final_start,
                                total - final_start, round_type::FINAL);
       more; more = node.publish_next())
    for (std::size_t l = 0; l < window_ports; ++l) {
      last[l] = node.streaming_output(l);
      last_index[l] = node.published_index(l);
    }
  ASSERT_TRUE(last[0] || last[1]) << "the last publication has no window";
  for (std::size_t l = 0; l < window_ports; ++l) {
    EXPECT_EQ(node.streaming_output(l), last[l]) << "port " << l;
    EXPECT_EQ(node.published_index(l), last_index[l]) << "port " << l;
  }

  EXPECT_FALSE(node.flush());
  EXPECT_FALSE(node.publish_next());
  for (std::size_t l = 0; l < window_ports; ++l)
    EXPECT_EQ(node.streaming_output(l), nullptr) << "port " << l;
} // end - TEST(IngestNode, KeepsTheLastPublicationCurrent)

// From its first shot, an ingest node streams a shot, FINAL's burst of
// windows included, without allocating: windows are copied into buffers
// sized at construction.
TEST(IngestNode, StreamsAShotWithoutAllocating) {
  if (QEC_TEST_SANITIZED)
    GTEST_SKIP() << "a sanitizer's allocator replaces the counting operator "
                    "new";
  const auto layers = layered(3, 3, 9);
  const auto spec = wide_readout_spec();
  const auto context = std::make_shared<const experiment_template>(spec);
  std::mt19937 rng(37);
  const shot s(spec, 60, rng);
  ingest_node node(context, named_windows({layers.a, layers.b}));
  const auto limit = *node.raw_chunk_limit();
  std::size_t allocations = 0;
  std::size_t published = 0;
  // Streams the shot, counting the node's own allocations.
  const auto stream = [&] {
    allocations = 0;
    published = 0;
    for (std::size_t at = 0; at < s.measurements.size(); at += limit) {
      const auto len = std::min(limit, s.measurements.size() - at);
      const auto type = at + len == s.measurements.size() ? round_type::FINAL
                                                          : round_type::BULK;
      bool more = false;
      allocations += allocation_counter::during([&] {
        for (more = node.enqueue(s.measurements.data() + at, len, type); more;
             more = node.publish_next())
          published += node.streaming_output(0) != nullptr;
      });
    }
    allocations += allocation_counter::during([&] { node.flush(); });
    node.reset_streaming_state();
  };
  stream();
  EXPECT_GT(published, 0u);
  EXPECT_EQ(allocations, 0u) << "the first shot allocated";
  stream();
  EXPECT_EQ(allocations, 0u) << "the second shot allocated";
} // end - TEST(IngestNode, StreamsAShotWithoutAllocating)

// ---------------------------------------------------------------------------
// The logical_readout node
// ---------------------------------------------------------------------------

namespace {

// @p spec with @p m2o as its last phase's m2o_sparse.
dem_chunks_spec with_readout(dem_chunks_spec spec,
                             std::vector<std::int64_t> m2o) {
  phase_of(spec, phase_name::dem_final).m2o_sparse = std::move(m2o);
  return spec;
}

// Specs with readouts of several shapes: wide, narrow, one measurement after
// rounds of 100, and a fixed shot with no repeating phase.
std::vector<dem_chunks_spec> readout_specs() {
  return {wide_readout_spec(), with_readout(narrow_readout_spec(), {0, 1, -1}),
          with_readout(one_measurement_readout_spec(), {0, -1}),
          with_readout(linear_spec(), {0, 3, -1})};
}

} // namespace

// A logical_readout node streams a shot cut anywhere and publishes the final
// readout's value once: at flush() after FINAL, or, for a template that does
// not repeat, with the chunk completing it. One-shot reads the same value.
// Clearing a flushed shot starts the next, of any length.
TEST(LogicalReadoutNode, PublishesTheRawLogicalOnceAtTheEnd) {
  std::mt19937 rng(41);
  for (const auto &spec : readout_specs()) {
    const auto context = std::make_shared<const experiment_template>(spec);
    logical_readout_node node(context);
    const auto lengths =
        context->repeats()
            ? std::vector<std::size_t>{context->min_rounds(), 30, 13, 22,
                                       context->min_rounds() + 1}
            : std::vector<std::size_t>{context->min_rounds(),
                                       context->min_rounds()};
    for (const auto R : lengths) {
      SCOPED_TRACE("R=" + std::to_string(R));
      const shot s(spec, R, rng);
      const auto &m = s.measurements;
      const std::vector<std::uint8_t> zero(s.logical().size(), 0);
      std::vector<edge_value> outputs(1);
      for (std::size_t at = 0; at < m.size();) {
        const auto len = std::min<std::size_t>(1 + rng() % 13, m.size() - at);
        const bool last = at + len == m.size();
        EXPECT_EQ(node.enqueue(m.data() + at, len,
                               last ? round_type::FINAL : round_type::BULK),
                  last && !context->repeats());
        EXPECT_EQ(node.streaming_output(0) != nullptr,
                  last && !context->repeats());
        at += len;
      }
      if (context->repeats())
        EXPECT_EQ(std::vector<std::uint8_t>(node.corrections(),
                                            node.corrections() +
                                                node.num_observables()),
                  zero);
      ASSERT_TRUE(node.flush());
      ASSERT_NE(node.streaming_output(0), nullptr);
      EXPECT_EQ(node.streaming_output(0)->get<logical_outcome>().bits,
                s.logical());
      ASSERT_TRUE(node.streaming_coverage().has_value());
      EXPECT_EQ(node.streaming_coverage()->begin_round, 0u);
      EXPECT_EQ(node.streaming_coverage()->end_round,
                streaming_task_graph_node::whole_shot);
      EXPECT_EQ(std::vector<std::uint8_t>(node.corrections(),
                                          node.corrections() +
                                              node.num_observables()),
                s.logical());
      EXPECT_FALSE(node.publish_next());
      EXPECT_FALSE(node.flush());
      node.execute_indexed({edge_value{measurement_results{m}}}, outputs);
      EXPECT_EQ(outputs[0].get<logical_outcome>().bits, s.logical());
      node.clear_corrections();
    } // end - for(R)
  } // end - for(spec)
} // end - TEST(LogicalReadoutNode, PublishesTheRawLogicalOnceAtTheEnd)

// A logical_readout node takes raw measurements on `input` and offers the
// observables on `output`, shares ingest's round width, publishes on no
// schedule, and runs one-shot too.
TEST(LogicalReadoutNode, DeclaresItsPorts) {
  const auto layers = layered(3, 3, 9);
  std::mt19937 rng(47);
  for (const auto &spec : readout_specs()) {
    const auto context = std::make_shared<const experiment_template>(spec);
    logical_readout_node node(context);
    const shot s(spec, context->min_rounds(), rng);
    EXPECT_EQ(node.inputs(), std::vector<std::string>{"input"});
    EXPECT_EQ(node.outputs(), std::vector<std::string>{"output"});
    EXPECT_EQ(node.output_type(0), logical_outcome_type);
    EXPECT_FALSE(node.output_type(1).has_value());
    EXPECT_EQ(node.output_value_size(0), s.logical().size());
    EXPECT_TRUE(node.accepts_input_type(0, measurement_results_type));
    EXPECT_FALSE(node.accepts_input_type(0, logical_outcome_type));
    EXPECT_FALSE(node.accepts_input_type(1, measurement_results_type));
    EXPECT_TRUE(node.supports_raw_streaming_input(0));
    EXPECT_FALSE(node.raw_chunk_limit().has_value());
    EXPECT_EQ(node.num_observables(), s.logical().size());
    if (context->repeats())
      EXPECT_EQ(node.num_msyn_per_round(),
                ingest_node(context, named_windows({layers.a, layers.b}))
                    .num_msyn_per_round());
    EXPECT_FALSE(node.streaming_schedule().has_value());
    EXPECT_FALSE(node.exact_interval_coverage());
    EXPECT_TRUE(node.reads_logical());
    // FINAL places a repeating template's readout round; otherwise it is the
    // last round.
    EXPECT_EQ(node.logical_completion_rounds(),
              context->repeats()
                  ? std::vector<std::optional<std::uint64_t>>{std::nullopt}
                  : std::vector<std::optional<std::uint64_t>>{
                        context->min_rounds() - 1});
    EXPECT_TRUE(node.has_one_shot_path());
    EXPECT_FALSE(node.supports_fire_pool());
    EXPECT_EQ(node.streaming(), &node);
  } // end - for(spec)
} // end - TEST(LogicalReadoutNode, DeclaresItsPorts)

// A logical_readout node refuses a template without a readout map, a shot
// shorter than its prefix and suffix rounds, and a chunk after FINAL until
// the next shot.
TEST(LogicalReadoutNode, RefusesWhatItCannotRead) {
  const auto unread = std::make_shared<const experiment_template>(
      with_readout(wide_readout_spec(), {}));
  const auto context =
      std::make_shared<const experiment_template>(wide_readout_spec());
  const std::vector<std::uint8_t> four(4, 1);
  const std::vector<std::uint8_t> five(5, 1);
  std::vector<edge_value> outputs(1);

  expect_error([&] { logical_readout_node node(unread); }, "logical_readout",
               "no phase of the template carries m2o_sparse");
  expect_error(
      [&] {
        experiment_template(with_readout(wide_readout_spec(), {0, 5, -1}));
      },
      "m2o_sparse reads measurement 5");
  logical_readout_node node(context);
  // A 4-measurement first round and a 5-measurement readout round.
  expect_error(
      [&] { node.enqueue(four.data(), four.size(), round_type::FINAL); },
      "the shot holds 4 measurements, fewer than the 9 of its prefix and "
      "suffix rounds");
  node.reset_streaming_state();
  expect_error(
      [&] {
        node.execute_indexed({edge_value{measurement_results{four}}}, outputs);
      },
      "fewer than the 9 of its prefix and suffix rounds");
  node.enqueue(four.data(), four.size(), round_type::BULK);
  node.enqueue(five.data(), five.size(), round_type::FINAL);
  expect_throw<std::logic_error>(
      [&] { node.enqueue(four.data(), four.size(), round_type::BULK); },
      "a chunk after FINAL");
  node.clear_corrections();
  EXPECT_FALSE(node.enqueue(four.data(), four.size(), round_type::BULK));
} // end - TEST(LogicalReadoutNode, RefusesWhatItCannotRead)

// A mid-circuit readout is read as it arrives: the chunk completing it
// publishes with coverage up to that round, while the final readout waits
// for FINAL. One-shot gives the same value.
TEST(LogicalReadoutNode, ReadsAMidCircuitReadoutAsItArrives) {
  auto spec = mid_readout_spec(5);
  spec.num_rounds.reset();
  const auto context = std::make_shared<const experiment_template>(spec);
  logical_readout_node node(context);
  std::mt19937 rng(53);
  std::vector<edge_value> outputs(1);
  // The mid-circuit readout round is the third, of 4 measurements each.
  constexpr std::size_t mid_end = 12;

  EXPECT_EQ(node.logical_completion_rounds(),
            (std::vector<std::optional<std::uint64_t>>{2, std::nullopt}));
  for (const auto R :
       {context->min_rounds(), std::size_t{12}, std::size_t{30}}) {
    SCOPED_TRACE("R=" + std::to_string(R));
    const shot s(spec, R, rng);
    const auto &m = s.measurements;
    const auto readout = context->measurement_offset(R - 1, R);
    const std::vector<std::uint8_t> want{
        m[context->measurement_offset(2, R) + 1],
        static_cast<std::uint8_t>(m[readout] ^ m[readout + 2])};
    std::size_t published = 0;
    for (std::size_t at = 0; at < m.size(); at += 5) {
      const auto len = std::min<std::size_t>(5, m.size() - at);
      const bool reads_mid = at < mid_end && at + len >= mid_end;
      EXPECT_EQ(node.enqueue(m.data() + at, len,
                             at + len == m.size() ? round_type::FINAL
                                                  : round_type::BULK),
                reads_mid)
          << "chunk at " << at;
      if (!reads_mid)
        continue;
      ++published;
      ASSERT_NE(node.streaming_output(0), nullptr);
      EXPECT_EQ(node.streaming_output(0)->get<logical_outcome>().bits[0],
                want[0]);
      ASSERT_TRUE(node.streaming_coverage().has_value());
      EXPECT_EQ(node.streaming_coverage()->end_round, 3u);
    }
    EXPECT_EQ(published, 1u);
    ASSERT_TRUE(node.flush());
    EXPECT_EQ(node.streaming_output(0)->get<logical_outcome>().bits, want);
    EXPECT_EQ(node.streaming_coverage()->end_round,
              streaming_task_graph_node::whole_shot);
    node.execute_indexed({edge_value{measurement_results{m}}}, outputs);
    EXPECT_EQ(outputs[0].get<logical_outcome>().bits, want);
    node.clear_corrections();
  } // end - for(R)
} // end - TEST(LogicalReadoutNode, ReadsAMidCircuitReadoutAsItArrives)

// A chunk that completes one reading round and starts the next publishes
// only what the completed rounds read, as its coverage says; the next chunk
// completes the round and adds its reading.
TEST(LogicalReadoutNode, PublishesNoPartOfAReadingRoundInProgress) {
  auto spec = mid_readout_spec(8);
  const auto mid = phase_id::from_name("mid_readout");
  const auto second = phase_id::from_name("second_readout");
  dem_chunk_spec phase;
  std::vector<edge_value> outputs(1);
  spec.num_rounds.reset();
  // A second mid-circuit readout, in round 3, whose first measurement reads
  // observable 1. Like the bulk after it, it flips only observable 1.
  for (const auto &p : spec.phases)
    if (p.id == phase_name::dem_bulk)
      phase = p.spec;
  phase.m2o_sparse = {-1, 0, -1};
  spec.phases.push_back({second, phase});
  for (auto &connection : spec.connections)
    if (connection.from_phase == mid)
      connection.from_phase = second;
  spec.connections.push_back({mid, second});
  const auto context = std::make_shared<const experiment_template>(spec);
  logical_readout_node node(context);
  const std::size_t R = context->min_rounds() + 2;
  const auto start = context->measurement_offset(3, R);
  const auto end = context->measurement_offset(4, R);
  std::vector<std::uint8_t> m(context->measurement_offset(R, R), 0);
  m[start] = 1;

  // Round 2 whole and round 3's first measurement.
  ASSERT_TRUE(node.enqueue(m.data(), start + 1, round_type::BULK));
  ASSERT_TRUE(node.streaming_coverage().has_value());
  EXPECT_EQ(node.streaming_coverage()->end_round, 3u);
  ASSERT_NE(node.streaming_output(0), nullptr);
  EXPECT_EQ(node.streaming_output(0)->get<logical_outcome>().bits,
            (std::vector<std::uint8_t>{0, 0}));
  EXPECT_EQ(node.corrections()[1], 0);
  // The rest of round 3.
  ASSERT_TRUE(
      node.enqueue(m.data() + start + 1, end - start - 1, round_type::BULK));
  EXPECT_EQ(node.streaming_coverage()->end_round, 4u);
  EXPECT_EQ(node.streaming_output(0)->get<logical_outcome>().bits,
            (std::vector<std::uint8_t>{0, 1}));
  EXPECT_FALSE(node.enqueue(m.data() + end, m.size() - end, round_type::FINAL));
  ASSERT_TRUE(node.flush());
  node.execute_indexed({edge_value{measurement_results{m}}}, outputs);
  EXPECT_EQ(node.streaming_output(0)->get<logical_outcome>().bits,
            outputs[0].get<logical_outcome>().bits);
} // end - TEST(LogicalReadoutNode, PublishesNoPartOfAReadingRoundInProgress)

// From its first shot, a logical_readout node streams a shot and publishes
// its value without allocating.
TEST(LogicalReadoutNode, StreamsAShotWithoutAllocating) {
  if (QEC_TEST_SANITIZED)
    GTEST_SKIP() << "a sanitizer's allocator replaces the counting operator "
                    "new";
  const auto spec = wide_readout_spec();
  const auto context = std::make_shared<const experiment_template>(spec);
  std::mt19937 rng(43);
  const shot s(spec, 60, rng);
  logical_readout_node node(context);
  std::size_t allocations = 0;

  for (const auto *which : {"first", "second"}) {
    allocations = 0;
    for (std::size_t at = 0; at < s.measurements.size(); at += 7) {
      const auto len = std::min<std::size_t>(7, s.measurements.size() - at);
      const auto type = at + len == s.measurements.size() ? round_type::FINAL
                                                          : round_type::BULK;
      allocations += allocation_counter::during(
          [&] { node.enqueue(s.measurements.data() + at, len, type); });
    }
    allocations += allocation_counter::during([&] { node.flush(); });
    EXPECT_EQ(node.streaming_output(0)->get<logical_outcome>().bits,
              s.logical());
    EXPECT_EQ(allocations, 0u) << "the " << which << " shot allocated";
    node.clear_corrections();
  }
} // end - TEST(LogicalReadoutNode, StreamsAShotWithoutAllocating)

// ---------------------------------------------------------------------------
// The decode_window node
// ---------------------------------------------------------------------------

// What a decode_window node published for one window.
struct window_publication {
  std::vector<std::uint8_t> frame;
  bool converged = false;
  streaming_task_graph_node::committed_coverage commit{};
  std::vector<std::vector<std::uint8_t>> sends; ///< One per send port
};

// A windowed graph run on the ingest and decode_window nodes, as an
// executor that joins by index runs it, one fire at a time: each index
// ingest hands over fires its layers in g's order, and each receive is a
// copy of the producer's send, kept as a join keeps it. What every window
// published is kept, by node and window, along with the raw logical value
// when the template has a readout map.
class node_pipeline {
public:
  node_pipeline(const dem_chunks_spec &spec, const window_graph &g,
                const std::string &decoder_name,
                const cudaqx::heterogeneous_map &params = {})
      : graph_(g), context_(store_.add_template(spec)) {
    std::vector<experimental::ingest_window> windows;
    for (const auto &layer : g.layers) {
      store_.add_windows(context_, layer.request);
      windows.push_back({layer.node, layer.request, ""});
    }
    ingest_ = std::make_unique<ingest_node>(context_, windows);
    if (!context_->readout().empty())
      readout_ = std::make_unique<logical_readout_node>(context_);
    for (const auto &layer : g.layers) {
      std::size_t receives = 0;
      for (const auto &e : g.edges)
        receives += e.to_node == layer.node;
      nodes_.push_back(std::make_unique<decode_window_node>(
          store_, context_, layer.request, decoder_name, params, receives,
          verify_residual_mode::none));
    }
  } // end - node_pipeline()

  // Decodes one shot of measurements, in records of @p record
  // measurements, or of the ingest node's limit for 0, the last FINAL.
  void run(const std::vector<std::uint8_t> &measurements,
           std::size_t record = 0) {
    start();
    feed(measurements, record, measurements.size());
    EXPECT_FALSE(ingest_->flush());
    if (readout_ && readout_->flush())
      logical_ = readout_->streaming_output(0)->get<logical_outcome>().bits;
  }

  // Feeds a shot's first @p records records, none FINAL, and stops there,
  // as a shot cut off mid-way.
  void run_part(const std::vector<std::uint8_t> &measurements,
                std::size_t records) {
    const auto limit = *ingest_->raw_chunk_limit();
    start();
    feed(measurements, 0, std::min(records * limit, measurements.size() - 1));
  }

  const std::shared_ptr<const experiment_template> &context() const {
    return context_;
  }
  // What every window published, by node and window.
  const std::map<std::pair<std::string, std::int64_t>, window_publication> &
  published() const {
    return published_;
  }
  const std::vector<std::uint8_t> &logical() const { return logical_; }
  ingest_node &ingest() { return *ingest_; }
  // What the last shot's fires allocated, the decoders' included.
  std::size_t fire_allocations() const { return fire_allocations_; }

private:
  // A new shot: every node reset, and nothing kept from the last.
  void start() {
    ingest_->reset_streaming_state();
    if (readout_)
      readout_->reset_streaming_state();
    for (auto &node : nodes_)
      node->reset_streaming_state();
    published_.clear();
    held_.clear();
    logical_.clear();
    folded_.assign(nodes_.size(), {});
    fire_allocations_ = 0;
  }

  // Feeds measurements [0, end) in records of @p record measurements, or of
  // the ingest node's limit for 0; a record ending the shot is FINAL.
  void feed(const std::vector<std::uint8_t> &measurements, std::size_t record,
            std::size_t end) {
    const auto size = record ? record : *ingest_->raw_chunk_limit();
    ASSERT_LE(size, *ingest_->raw_chunk_limit());
    for (std::size_t at = 0; at < end; at += size) {
      const auto len = std::min(size, end - at);
      const auto type = at + len == measurements.size() ? round_type::FINAL
                                                        : round_type::BULK;
      if (readout_)
        EXPECT_FALSE(readout_->enqueue(measurements.data() + at, len, type));
      for (bool more = ingest_->enqueue(measurements.data() + at, len, type);
           more; more = ingest_->publish_next())
        fire_index();
    }
  } // end - feed()

  // Fires each layer's window of the current index, in g's order.
  void fire_index() {
    const auto i = *ingest_->published_index(0);
    for (std::size_t l = 0; l < nodes_.size(); ++l) {
      const auto *window = ingest_->streaming_output(l);
      std::vector<const edge_value *> inputs(nodes_[l]->inputs().size(),
                                             nullptr);
      if (!window)
        continue;
      inputs[0] = window;
      for (const auto &e : graph_.edges) {
        if (e.to_node != graph_.layers[l].node)
          continue;
        const auto port = std::stoul(e.to_input.substr(8)); // "receive_k"
        const auto it = held_.find(
            {layer_of(e.from_node), i + e.index_offset, e.from_output});
        inputs[1 + port] = it == held_.end() ? nullptr : &it->second;
      }
      bool fired = false;
      fire_allocations_ += allocation_counter::during(
          [&] { fired = nodes_[l]->fire(i, inputs); });
      ASSERT_TRUE(fired);
      keep(l, i, window->get<window_rows>().k);
    } // end - for(l)
  } // end - fire_index()

  // Keeps what layer l's node published for its window k, at index i, and
  // copies its sends as a join would.
  void keep(std::size_t l, std::int64_t i, std::int64_t k) {
    const auto &node = *nodes_[l];
    const auto ports = node.outputs();
    auto &p = published_[{graph_.layers[l].node, k}];
    const auto &frame = node.streaming_output(0)->get<logical_outcome>();
    auto &folded = folded_[l];
    for (std::size_t s = 0; s < ports.size(); ++s)
      EXPECT_EQ(node.published_index(s), std::optional<std::int64_t>(i));
    folded.resize(frame.bits.size(), 0);
    for (std::size_t j = 0; j < folded.size(); ++j)
      folded[j] ^= frame.bits[j];
    EXPECT_EQ(
        std::vector<std::uint8_t>(node.corrections(),
                                  node.corrections() + node.num_observables()),
        folded)
        << "the node's corrections fold its fires";
    p.frame = frame.bits;
    p.converged = frame.converged;
    p.commit = *node.streaming_coverage();
    for (std::size_t s = 1; s < ports.size(); ++s) {
      const auto &send = *node.streaming_output(s);
      p.sends.push_back(send.get<window_send_payload>().values);
      held_[{l, i, ports[s]}] = send;
    }
  } // end - keep()

  // The layer of node id.
  std::size_t layer_of(const std::string &id) const {
    for (std::size_t l = 0; l < graph_.layers.size(); ++l)
      if (graph_.layers[l].node == id)
        return l;
    throw std::logic_error("no layer " + id);
  }

  window_graph graph_;
  data_artifact_store store_;
  std::shared_ptr<const experiment_template> context_;
  std::unique_ptr<ingest_node> ingest_;
  std::unique_ptr<logical_readout_node> readout_; ///< With a readout map
  std::vector<std::unique_ptr<decode_window_node>> nodes_;
  std::map<std::pair<std::string, std::int64_t>, window_publication> published_;
  // Each send, by producer layer, index and port, as a join holds it.
  std::map<std::tuple<std::size_t, std::int64_t, std::string>, edge_value>
      held_;
  std::vector<std::uint8_t> logical_;
  // Each layer's frame updates this shot, XORed together.
  std::vector<std::vector<std::uint8_t>> folded_;
  std::size_t fire_allocations_ = 0;
};

// The shot behind @p detectors, streamed in records of @p record
// measurements (the ingest node's limit for 0), publishes the reference's
// windows: each one's frame update, convergence, commit interval and sends,
// with frames that XOR to the reference's frame. With a readout map, the
// logical value is the readout round's through m2o, computed apart.
void expect_nodes_match(node_pipeline &pipeline,
                        parallel_window_reference &reference,
                        const std::vector<std::uint8_t> &detectors,
                        std::size_t R, std::size_t record = 0) {
  const auto want = reference.decode(detectors);
  const auto measurements =
      memory_measurements(*pipeline.context(), R, detectors);
  std::vector<std::uint8_t> frame(want.frame.size(), 0);
  ASSERT_NO_FATAL_FAILURE(pipeline.run(measurements, record));
  if (pipeline.context()->readout().empty())
    EXPECT_TRUE(pipeline.logical().empty());
  else
    EXPECT_EQ(pipeline.logical(),
              raw_logical(*pipeline.context(), R, measurements));
  ASSERT_EQ(pipeline.published().size(), reference.windows().size());
  for (std::size_t i = 0; i < reference.windows().size(); ++i) {
    const auto &rw = reference.windows()[i];
    const auto &got = pipeline.published().at({rw.node, rw.k});
    SCOPED_TRACE(rw.node + "[" + std::to_string(rw.k) + "]");
    EXPECT_EQ(got.frame, want.windows[i].frame);
    EXPECT_EQ(got.converged, want.windows[i].converged);
    EXPECT_EQ(got.commit.begin_round,
              static_cast<std::uint64_t>(rw.commit.begin));
    EXPECT_EQ(got.commit.end_round, static_cast<std::uint64_t>(rw.commit.end));
    EXPECT_EQ(got.sends, want.windows[i].sends);
    for (std::size_t j = 0; j < frame.size(); ++j)
      frame[j] ^= got.frame[j];
  } // end - for(i)
  EXPECT_EQ(frame, want.frame);
} // end - expect_nodes_match()

// The ingest and decode_window nodes, joined by index as an executor joins
// them, decode single faults as the reference does, window by window, at
// every shot length up to 60, so every remainder of the period and every
// terminal clip: on parallel layouts and a sliding one, with a wider
// readout round and with three suffix phases. Sampled shots with PyMatching
// decode alike.
TEST(DecodeWindowNode, DecodesEveryWindowAsTheReference) {
  for (const auto &spec :
       {wide_readout_spec(), multi_terminal_memory_spec(5, 3)}) {
    for (const auto &g :
         {parallel_graph(layered(2, 1, 3)), parallel_graph(layered(3, 2, 2)),
          sliding_graph(2, 5)}) {
      node_pipeline pipeline(spec, g, "single_error_lut");
      for (auto R = pipeline.context()->min_rounds(); R <= 60; ++R) {
        SCOPED_TRACE("R=" + std::to_string(R));
        parallel_window_reference reference(spec, g, R, "single_error_lut");
        const auto &s = reference.model();
        for (std::size_t c = R % 7; c < s.h.size(); c += 7)
          ASSERT_NO_FATAL_FAILURE(
              expect_nodes_match(pipeline, reference, detectors_of(s, c), R))
              << "column " << c;
      }
    } // end - for(g)
  } // end - for(spec)
  const auto spec = wide_readout_spec();
  const auto g = parallel_graph(layered(3, 3, 9));
  constexpr std::size_t R = 20;
  node_pipeline pipeline(spec, g, "pymatching", matching);
  parallel_window_reference reference(spec, g, R, "pymatching", matching);
  const auto &s = reference.model();
  const auto [detectors, errors] = dem_sampler::cpu::sample_dem(
      s.dem.detector_error_matrix, 20, s.dem.error_rates, 41);
  for (std::size_t i = 0; i < 20; ++i)
    ASSERT_NO_FATAL_FAILURE(
        expect_nodes_match(pipeline, reference, row_of(detectors, i), R))
        << "shot " << i;
} // end - TEST(DecodeWindowNode, DecodesEveryWindowAsTheReference)

// However a shot's records are cut, it decodes as the reference does:
// single measurements, half rounds, whole rounds, several rounds, records
// that end mid-round, or a period of the widest rounds, the last of them
// holding the wider readout round with whatever precedes it.
TEST(DecodeWindowNode, DecodesAlikeHoweverRecordsAreCut) {
  const auto spec = wide_readout_spec(); // 4 measurements a round, 5 last
  const auto g = parallel_graph(layered(3, 3, 9));
  constexpr std::size_t R = 26;
  node_pipeline pipeline(spec, g, "pymatching", matching);
  parallel_window_reference reference(spec, g, R, "pymatching", matching);
  const auto &s = reference.model();
  const auto [detectors, errors] = dem_sampler::cpu::sample_dem(
      s.dem.detector_error_matrix, 5, s.dem.error_rates, 43);
  const auto limit = *pipeline.ingest().raw_chunk_limit();
  for (const std::size_t record :
       {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{9},
        std::size_t{12}, limit}) {
    SCOPED_TRACE("records of " + std::to_string(record));
    for (std::size_t i = 0; i < 5; ++i)
      ASSERT_NO_FATAL_FAILURE(expect_nodes_match(
          pipeline, reference, row_of(detectors, i), R, record))
          << "shot " << i;
  }
} // end - TEST(DecodeWindowNode, DecodesAlikeHoweverRecordsAreCut)

// A shot cut off mid-way leaves nothing behind once the next starts, a
// longer shot's part before a shorter shot or a shorter one's before a
// longer. Input after FINAL is rejected until the next shot starts.
TEST(DecodeWindowNode, AShotCutOffLeavesNothingBehind) {
  const auto spec = wide_readout_spec();
  const auto g = parallel_graph(layered(2, 1, 3));
  node_pipeline pipeline(spec, g, "single_error_lut");
  const auto &context = *pipeline.context();
  std::mt19937 rng(59);
  for (const auto [cut, R] : {std::pair<std::size_t, std::size_t>{40, 18},
                              std::pair<std::size_t, std::size_t>{12, 30}}) {
    SCOPED_TRACE("R=" + std::to_string(R) +
                 " after part of R=" + std::to_string(cut));
    std::vector<std::uint8_t> other(context.measurement_offset(cut, cut));
    parallel_window_reference reference(spec, g, R, "single_error_lut");
    const auto &s = reference.model();
    for (auto &x : other)
      x = static_cast<std::uint8_t>(rng() & 1);
    for (std::size_t c = 0; c < s.h.size(); c += 11) {
      ASSERT_NO_FATAL_FAILURE(pipeline.run_part(other, 3));
      ASSERT_NO_FATAL_FAILURE(
          expect_nodes_match(pipeline, reference, detectors_of(s, c), R))
          << "column " << c;
    }
  } // end - for(cut)
  expect_throw<std::logic_error>(
      [&] { pipeline.ingest().enqueue(nullptr, 0, round_type::BULK); },
      "ingest: input after FINAL; reset() starts the next shot");
} // end - TEST(DecodeWindowNode, AShotCutOffLeavesNothingBehind)

// Window k of @p request in an R-round shot whose detection events are
// @p detectors, made by hand as ingest would hand it over.
window_rows
window_from_shot(const std::shared_ptr<const experiment_template> &context,
                 const window_request &request, std::int64_t k, std::size_t R,
                 const std::vector<std::uint8_t> &detectors) {
  const auto placed = place_window(context, request, k, R);
  const auto end =
      context->row_offset(static_cast<std::size_t>(placed.rounds.end), R);
  window_rows rows;
  rows.k = k;
  rows.rounds = placed.rounds;
  rows.variant = window_variant(*context, request, k, R);
  rows.first_row =
      context->row_offset(static_cast<std::size_t>(placed.rounds.begin), R);
  rows.detectors.assign(detectors.begin() +
                            static_cast<std::ptrdiff_t>(rows.first_row),
                        detectors.begin() + static_cast<std::ptrdiff_t>(end));
  return rows;
}

// A decode_window node depends only on its inputs: windows made by hand
// from the shot's detection events, with no ingest, decode as the
// reference's do.
TEST(DecodeWindowNode, TakesWindowsFromAnyProducer) {
  const auto spec = arbitrary_memory_spec(5);
  const auto g = parallel_graph(layered(2, 1, 3));
  constexpr std::size_t R = 18;
  data_artifact_store store;
  const auto context = store.add_template(spec);
  store.add_windows(context, g.layers[0].request);
  decode_window_node a(store, context, g.layers[0].request, "single_error_lut",
                       {}, 0, verify_residual_mode::none);
  parallel_window_reference reference(spec, g, R, "single_error_lut");
  const auto &s = reference.model();
  for (std::size_t c = 0; c < s.h.size(); c += 3) {
    const auto detectors = detectors_of(s, c);
    const auto want = reference.decode(detectors);
    SCOPED_TRACE("column " + std::to_string(c));
    for (std::size_t i = 0; i < reference.windows().size(); ++i) {
      const auto &rw = reference.windows()[i];
      if (rw.node != "A")
        continue;
      const edge_value input(
          window_from_shot(context, g.layers[0].request, rw.k, R, detectors));
      ASSERT_TRUE(a.fire(rw.k, {&input}));
      EXPECT_EQ(a.streaming_output(0)->get<logical_outcome>().bits,
                want.windows[i].frame);
      EXPECT_EQ(a.streaming_output(1)->get<window_send_payload>().values,
                want.windows[i].sends[0]);
    } // end - for(i)
  } // end - for(c)
} // end - TEST(DecodeWindowNode, TakesWindowsFromAnyProducer)

// A decode_window node takes a window on `input` and a send on each
// `receive_<i>`, of which only the window is required, and offers its
// frame update on `output` and each send of its layer on a port named by
// the send: A sends forward and backward to B. It joins by index and
// streams only.
// A receive from an earlier instance is guaranteed from the first index at
// which its producer exists: in every shot in which the consumer instance
// exists, so does the producer instance, on parallel layouts, shifted ones
// and a sliding window, at every shot length up to 60, and only the first
// instance goes unguaranteed. A residual, at offset 0, and a producer whose
// commit zone starts after the consumer's, are never guaranteed.
TEST(DecodeWindowNode, GuaranteesReceivesFromEarlierInstances) {
  struct receive {
    window_request consumer;
    window_request producer;
  };
  std::vector<receive> deltas;
  for (const auto &r :
       {layered(2, 1, 3), layered(3, 2, 2), shifted(layered(2, 1, 3), -1),
        shifted(layered(2, 1, 3), 4)})
    deltas.push_back({r.b, r.a});
  deltas.push_back({sliding(2, 5), sliding(2, 5)});
  for (const auto &[consumer, producer] : deltas) {
    const auto base = std::min(window_instances(consumer, 0).begin,
                               window_instances(producer, 0).begin);
    const auto first = first_guaranteed_receive(consumer, producer, -1, base);
    ASSERT_TRUE(first.has_value());
    for (std::size_t R = 1; R <= 60; ++R) {
      const auto c = window_instances(consumer, R);
      const auto p = window_instances(producer, R);
      std::size_t unguaranteed = 0; // consumer instances before first
      for (auto kc = c.begin; kc < c.end; ++kc) {
        if (kc - base < *first) {
          ++unguaranteed;
          continue;
        }
        EXPECT_TRUE(kc - 1 >= p.begin && kc - 1 < p.end)
            << "R=" << R << ", instance " << kc - base;
      }
      EXPECT_LE(unguaranteed, 1u) << "R=" << R;
    }
  } // end - for(consumer, producer)
  const auto pw = layered(2, 1, 3);
  auto later = sliding(2, 5);
  later.offset += 4;
  EXPECT_FALSE(first_guaranteed_receive(pw.b, pw.a, 0, 0));
  EXPECT_FALSE(first_guaranteed_receive(sliding(2, 5), later, -1, 0));
} // end - TEST(DecodeWindowNode, GuaranteesReceivesFromEarlierInstances)

TEST(DecodeWindowNode, DeclaresItsPorts) {
  const auto g = parallel_graph(layered(2, 1, 3));
  data_artifact_store store;
  const auto context = store.add_template(arbitrary_memory_spec(5));
  std::vector<edge_value> outputs;
  for (const auto &layer : g.layers)
    store.add_windows(context, layer.request);
  decode_window_node a(store, context, g.layers[0].request, "single_error_lut",
                       {}, 0, verify_residual_mode::none);
  decode_window_node b(store, context, g.layers[1].request, "single_error_lut",
                       {}, 2, verify_residual_mode::none);
  EXPECT_EQ(a.inputs(), std::vector<std::string>{"input"});
  EXPECT_EQ(a.outputs(),
            (std::vector<std::string>{"output", "forward", "backward"}));
  EXPECT_EQ(b.inputs(),
            (std::vector<std::string>{"input", "receive_0", "receive_1"}));
  EXPECT_EQ(b.outputs(), std::vector<std::string>{"output"});
  EXPECT_TRUE(a.output_type(0) == logical_outcome_type);
  EXPECT_TRUE(a.output_type(2) == edge_value_type::of<window_send_payload>());
  EXPECT_FALSE(a.output_type(3).has_value());
  EXPECT_FALSE(b.output_type(1).has_value());
  EXPECT_TRUE(b.accepts_input_type(0, edge_value_type::of<window_rows>()));
  EXPECT_TRUE(
      b.accepts_input_type(2, edge_value_type::of<window_send_payload>()));
  EXPECT_FALSE(b.accepts_input_type(0, measurement_results_type));
  EXPECT_FALSE(
      b.accepts_input_type(3, edge_value_type::of<window_send_payload>()));
  EXPECT_TRUE(b.requires_input(0));
  EXPECT_FALSE(b.requires_input(1));
  EXPECT_TRUE(b.supports_streaming_input(2));
  EXPECT_FALSE(b.supports_streaming_input(3));
  EXPECT_TRUE(b.exact_interval_coverage());
  EXPECT_EQ(b.num_observables(), 1u);
  EXPECT_EQ(b.streaming(), static_cast<streaming_task_graph_node *>(&b));
  EXPECT_EQ(b.indexed_join(), static_cast<indexed_join_node *>(&b));
  EXPECT_EQ(b.streaming_output(0), nullptr);
  EXPECT_FALSE(b.published_index(0).has_value());
  expect_throw<std::logic_error>(
      [&] { b.execute_indexed({}, outputs); },
      "decode_window: the node joins its inputs by index; it has no one-shot "
      "path");
  expect_throw<std::logic_error>(
      [&] { b.enqueue(nullptr, 0, round_type::BULK); },
      "decode_window: the node takes windows, not raw measurements");
} // end - TEST(DecodeWindowNode, DeclaresItsPorts)

// A fire is given one input per port, a window on `input`, and on each
// receive a send or nothing; anything else is rejected. A solution the
// node's verify_residual fails is reported, not thrown. Either publishes
// nothing, taking down the publication of the fire before it.
TEST(DecodeWindowNode, RejectsWhatIsNotAnInstance) {
  const auto g = parallel_graph(layered(2, 1, 3));
  data_artifact_store store;
  const auto context = store.add_template(arbitrary_memory_spec(5));
  std::mt19937 rng(43);
  std::vector<std::uint8_t> m(context->measurement_offset(30, 30));
  for (auto &x : m)
    x = static_cast<std::uint8_t>(rng() & 1);
  store.add_windows(context, g.layers[0].request);
  store.add_windows(context, g.layers[1].request);
  decode_window_node a(store, context, g.layers[0].request, "single_error_lut",
                       {}, 0, verify_residual_mode::none);
  decode_window_node b(store, context, g.layers[1].request, "single_error_lut",
                       {}, 2, verify_residual_mode::none);
  decode_window_node blind(store, context, g.layers[0].request, "blind_decoder",
                           {}, 0, verify_residual_mode::fail);
  ingest_core ingest(context, {{g.layers[0].request, 1}});
  const ingest_publication *p = nullptr;
  for (std::size_t at = 0; !p; at += ingest.record_limit()) {
    ASSERT_LT(at + ingest.record_limit(), m.size());
    ingest.enqueue(m.data() + at, ingest.record_limit(), false);
    p = ingest.poll();
  }
  const edge_value window(rows_of(*p->views[0]));
  const edge_value wrong(logical_outcome{{1}, true});
  auto quiet_rows = rows_of(*p->views[0]);
  std::fill(quiet_rows.detectors.begin(), quiet_rows.detectors.end(), 0);
  const edge_value quiet(quiet_rows);
  // Each rejected fire takes down the publication of the one before.
  const auto rejects = [&](const std::vector<const edge_value *> &inputs,
                           const std::string &text) {
    ASSERT_TRUE(a.fire(0, {&window}));
    expect_error([&] { a.fire(1, inputs); }, text);
    EXPECT_EQ(a.streaming_output(0), nullptr);
    EXPECT_FALSE(a.streaming_coverage().has_value());
    EXPECT_FALSE(a.published_index(0).has_value());
  };
  rejects({&window, &window},
          "decode_window: instance 1 has 2 inputs, not the node's 1");
  rejects({nullptr}, "decode_window: instance 1 has no window on its input");
  rejects({&wrong},
          "decode_window: instance 1's input 'input' holds no window_rows");
  expect_error([&] { b.fire(0, {&window, nullptr, &wrong}); },
               "decode_window: instance 0's input 'receive_1' holds no "
               "window_send");
  rejects({&window}, "decode_window: instance 1 carries window " +
                         std::to_string(window.get<window_rows>().k) +
                         ", but this shot's instances are " +
                         std::to_string(window.get<window_rows>().k) +
                         " below their windows");
  ASSERT_TRUE(blind.fire(0, {&quiet}));
  EXPECT_EQ(blind.fire_failure(), nullptr);
  EXPECT_FALSE(blind.fire(0, {&window}));
  ASSERT_NE(blind.fire_failure(), nullptr);
  EXPECT_NE(blind.fire_failure()->find("does not satisfy its detectors"),
            std::string::npos);
  EXPECT_EQ(blind.streaming_output(0), nullptr);
  EXPECT_FALSE(blind.published_index(0).has_value());
  ASSERT_TRUE(blind.fire(0, {&quiet}));
  EXPECT_EQ(blind.fire_failure(), nullptr);
} // end - TEST(DecodeWindowNode, RejectsWhatIsNotAnInstance)

// A fire's publication stands until the next fire or a reset: its frame
// update, with its decoder's convergence, and its commit zone. Clearing the
// corrections zeroes the node's delta, not what it published.
TEST(DecodeWindowNode, PublishesUntilTheNextFireOrReset) {
  const auto spec = arbitrary_memory_spec(5);
  const auto g = parallel_graph(layered(2, 1, 3));
  constexpr std::size_t R = 18;
  data_artifact_store store;
  const auto context = store.add_template(spec);
  parallel_window_reference reference(spec, g, R, "single_error_lut");
  std::optional<edge_value> window;
  std::vector<std::uint8_t> frame;
  store.add_windows(context, g.layers[0].request);
  decode_window_node a(store, context, g.layers[0].request, "single_error_lut",
                       {}, 0, verify_residual_mode::none);
  decode_window_node doubtful(store, context, g.layers[0].request,
                              "blind_decoder", {}, 0,
                              verify_residual_mode::none);
  // An A window that commits a single fault flipping the observable.
  for (std::size_t c = 0; !window && c < reference.model().h.size(); ++c) {
    const auto detectors = detectors_of(reference.model(), c);
    const auto want = reference.decode(detectors);
    for (std::size_t i = 0; !window && i < want.windows.size(); ++i)
      if (reference.windows()[i].node == "A" &&
          std::count(want.windows[i].frame.begin(), want.windows[i].frame.end(),
                     1) != 0) {
        window = window_from_shot(context, g.layers[0].request,
                                  reference.windows()[i].k, R, detectors);
        frame = want.windows[i].frame;
      }
  } // end - for(c)
  ASSERT_TRUE(window.has_value());
  ASSERT_TRUE(a.fire(7, {&*window}));
  EXPECT_EQ(a.streaming_output(0)->get<logical_outcome>().bits, frame);
  EXPECT_EQ(a.published_index(0), std::optional<std::int64_t>(7));
  EXPECT_TRUE(a.streaming_coverage().has_value());
  EXPECT_EQ(std::vector<std::uint8_t>(a.corrections(),
                                      a.corrections() + a.num_observables()),
            frame);
  // Corrections fold every fire: the same frame twice cancels.
  ASSERT_TRUE(a.fire(7, {&*window}));
  EXPECT_EQ(
      std::count(a.corrections(), a.corrections() + a.num_observables(), 1), 0);
  EXPECT_EQ(a.streaming_output(0)->get<logical_outcome>().bits, frame);
  ASSERT_TRUE(a.fire(7, {&*window}));
  a.clear_corrections();
  EXPECT_EQ(
      std::count(a.corrections(), a.corrections() + a.num_observables(), 1), 0);
  EXPECT_EQ(a.streaming_output(0)->get<logical_outcome>().bits, frame);
  a.reset_streaming_state();
  EXPECT_EQ(a.streaming_output(0), nullptr);
  EXPECT_FALSE(a.streaming_coverage().has_value());
  EXPECT_FALSE(a.published_index(0).has_value());

  blind_decoder::converges = false;
  ASSERT_TRUE(doubtful.fire(0, {&*window}));
  blind_decoder::converges = true;
  EXPECT_FALSE(doubtful.streaming_output(0)->get<logical_outcome>().converged);
  ASSERT_TRUE(doubtful.fire(0, {&*window}));
  EXPECT_TRUE(doubtful.streaming_output(0)->get<logical_outcome>().converged);
} // end - TEST(DecodeWindowNode, PublishesUntilTheNextFireOrReset)

// A fire allocates nothing beyond what its decoder's decode() does, from
// the first: its send buffers are reserved for their largest variant. Two
// shots, over every kind of variant.
TEST(DecodeWindowNode, FiresAllocateNothingBeyondTheDecoder) {
  if (QEC_TEST_SANITIZED)
    GTEST_SKIP() << "a sanitizer's allocator replaces the counting operator "
                    "new";
  const auto spec = arbitrary_memory_spec(5);
  const auto g = parallel_graph(layered(3, 3, 9));
  constexpr std::size_t R = 60;
  node_pipeline pipeline(spec, g, "allocation_counting_lut");
  const parallel_window_reference reference(spec, g, R, "single_error_lut");
  const auto m = memory_measurements(*pipeline.context(), R,
                                     detectors_of(reference.model(), 37));
  for (int shot = 0; shot < 2; ++shot) {
    SCOPED_TRACE(shot == 0 ? "first shot" : "second shot");
    allocation_counting_lut::decode_allocations = 0;
    ASSERT_NO_FATAL_FAILURE(pipeline.run(m));
    EXPECT_EQ(pipeline.published().size(), reference.windows().size());
    EXPECT_GT(allocation_counting_lut::decode_allocations, 0u);
    EXPECT_EQ(pipeline.fire_allocations(),
              allocation_counting_lut::decode_allocations);
  }
} // end - TEST(DecodeWindowNode, FiresAllocateNothingBeyondTheDecoder)

// Stores share what they build: a second store of the same template and
// request holds the first one's template and window variants, the same
// objects, while either lives, and records them as its own. A different
// template shares nothing. Once every store and holder lets go they are
// freed: sharing keeps nothing alive.
TEST(DataArtifactStore, StoresShareWhatTheyBuild) {
  auto spec = wide_readout_spec();
  auto other = spec;
  const auto request = layered(2, 1, 3).a;
  std::weak_ptr<const experiment_template> kept_template;
  std::weak_ptr<const decoding_window> kept_window;
  other.phases.at(0).spec.error_rates.at(0) *= 2;
  {
    data_artifact_store first;
    data_artifact_store second;
    data_artifact_store third;
    const auto a = first.add_template(spec);
    first.add_windows(a, request);
    const auto b = second.add_template(spec);
    second.add_windows(b, request);
    const auto c = third.add_template(other);
    EXPECT_EQ(a, b);
    EXPECT_NE(a, c);
    for (const auto &[key, window] : first.find_windows(*a, request))
      EXPECT_EQ(window, second.find_window(*b, request, key));
    EXPECT_EQ(second.records(), first.records());
    kept_template = a;
    kept_window = first.find_windows(*a, request).front().second;
  }
  EXPECT_TRUE(kept_template.expired());
  EXPECT_TRUE(kept_window.expired());
}

// Stores built at once on two threads end up sharing one template and one
// of each window variant: whichever registers first is kept.
TEST(DataArtifactStore, StoresBuiltAtOnceShareWhatTheyBuild) {
  const auto spec = wide_readout_spec();
  const auto request = layered(3, 2, 2).b;
  std::array<data_artifact_store, 2> stores;
  std::array<std::shared_ptr<const experiment_template>, 2> templates;
  std::vector<std::thread> threads;
  for (std::size_t i = 0; i < stores.size(); ++i)
    threads.emplace_back([&, i] {
      templates[i] = stores[i].add_template(spec);
      stores[i].add_windows(templates[i], request);
    });
  for (auto &thread : threads)
    thread.join();
  EXPECT_EQ(templates[0], templates[1]);
  for (const auto &[key, window] :
       stores[0].find_windows(*templates[0], request))
    EXPECT_EQ(window, stores[1].find_window(*templates[1], request, key));
}

// ---------------------------------------------------------------------------
// Windowed graphs on the executor
// ---------------------------------------------------------------------------

namespace {

// A parallel_window pattern node P over @p spec with @p params, fed by
// measurements and read at the output, as from_topology takes it. A template
// with a readout map gets output: corrections_and_logical unless @p params
// sets output.
task_graph_node_config
pattern_node(const dem_chunks_spec &spec,
             const cudaqx::heterogeneous_map &params,
             std::size_t max_in_flight = 1,
             const std::string &decoder = "single_error_lut") {
  task_graph_node_config cfg;
  cfg.id = "P";
  cfg.kind = "parallel_window";
  cfg.dem = spec;
  cfg.decoder_type = decoder;
  cfg.node_params = params;
  if (spec.has_readout() && !params.contains("output"))
    cfg.node_params.insert("output", std::string("corrections_and_logical"));
  cfg.max_in_flight = max_in_flight;
  return cfg;
}

// The edges into and out of pattern P.
std::vector<task_graph_edge> pattern_edges() {
  return {{"measurements", "output", "P", "input"},
          {"P", "output", "output", "input"}};
}

// The layers pattern_node() lowers into, as the reference's graph.
window_graph lowered_graph(const dem_chunks_spec &spec,
                           const cudaqx::heterogeneous_map &params) {
  std::vector<task_graph_node_config> nodes;
  auto edges = pattern_edges();
  lower_parallel_window(pattern_node(spec, params), nodes, edges);
  return parallel_graph(
      {nodes.at(0).windows.at(0).request, nodes.at(0).windows.at(1).request});
}

// Streams @p measurements into @p graph as one shot, in records of
// @p record measurements, the last FINAL, and returns its corrections.
std::vector<std::uint8_t>
stream_shot(decoding_task_graph &graph,
            const std::vector<std::uint8_t> &measurements, std::size_t record) {
  graph.reset_decoder();
  for (std::size_t at = 0; at < measurements.size(); at += record) {
    const auto len = std::min(record, measurements.size() - at);
    graph.enqueue_syndrome(measurements.data() + at, len,
                           at + len == measurements.size() ? round_type::FINAL
                                                           : round_type::BULK);
  }
  const auto *corrections = graph.get_obs_corrections();
  return {corrections, corrections + graph.get_num_observables()};
}

// @p graph's logical measurements; empty while it has none.
std::vector<std::uint8_t>
logical_measurements(const decoding_task_graph &graph) {
  const auto *bits = graph.get_logical_measurements();
  if (!bits)
    return {};
  return {bits, bits + graph.get_num_logical_measurements()};
}

// The graph @p graph, of layout @p g over wide_readout_spec(), streams
// single faults in records of @p record measurements (the graph's round
// for 0) as the reference decodes them, at every shot length up to
// @p longest: its corrections match the reference's frame, and its logical
// measurements, if any, that frame applied to the raw logical value.
void expect_graph_streams(decoding_task_graph &graph, const window_graph &g,
                          std::size_t record, std::size_t longest = 60) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  std::size_t flipped = 0; // shots whose expected value is not zero
  ASSERT_TRUE(graph.supports_streaming())
      << graph.streaming_incompatibility_reason();
  if (record == 0)
    record = graph.get_num_msyn_per_round();
  for (auto R = tmpl.min_rounds(); R <= longest; ++R) {
    SCOPED_TRACE("R=" + std::to_string(R));
    parallel_window_reference reference(spec, g, R, "single_error_lut");
    const auto &s = reference.model();
    for (std::size_t c = R % 7; c < s.h.size(); c += 7) {
      const auto detectors = detectors_of(s, c);
      const auto measurements = memory_measurements(tmpl, R, detectors);
      const auto want = reference.decode(detectors).frame;
      auto logical = raw_logical(tmpl, R, measurements);
      for (std::size_t j = 0; j < want.size(); ++j)
        logical.at(j) ^= want[j];
      flipped += std::count(want.begin(), want.end(), 1) != 0;
      EXPECT_EQ(stream_shot(graph, measurements, record), want)
          << "column " << c;
      if (graph.get_num_logical_measurements() != 0)
        EXPECT_EQ(logical_measurements(graph), logical) << "column " << c;
    }
  } // end - for(R)
  // A graph that published nothing would match only zero values.
  EXPECT_GT(flipped, 0u);
} // end - expect_graph_streams()

// The pattern over wide_readout_spec() (so with a logical output), built
// with @p options and @p max_in_flight copies of each layer, streams as the
// reference decodes, in records of @p record measurements.
void expect_pattern_streams(const task_graph_options &options,
                            std::size_t max_in_flight, std::size_t record) {
  const auto spec = wide_readout_spec();
  const cudaqx::heterogeneous_map params{{"commit_rounds", std::size_t{2}},
                                         {"buffer_rounds", std::size_t{1}},
                                         {"gap_rounds", std::size_t{3}}};
  std::vector<task_graph_node_config> nodes;
  nodes.push_back(pattern_node(spec, params, max_in_flight));
  auto graph = decoding_task_graph::from_topology(std::move(nodes),
                                                  pattern_edges(), options);
  ASSERT_EQ(graph->get_num_logical_measurements(), 1u);
  expect_graph_streams(*graph, lowered_graph(spec, params), record);
}

// A sliding window W over wide_readout_spec(), written by hand: ingest's
// one layer feeds W, and W[k-1]'s forward delta W[k]'s receive_0. Built
// with @p options and @p max_in_flight copies of W, it streams as the
// reference decodes, in records of @p record measurements.
std::unique_ptr<decoding_task_graph>
sliding_topology(const task_graph_options &options, std::size_t max_in_flight,
                 const std::string &decoder = "single_error_lut") {
  const auto g = sliding_graph(2, 5);
  std::vector<task_graph_node_config> nodes(2);
  nodes[0].id = "ingest";
  nodes[0].kind = "ingest";
  nodes[0].dem = wide_readout_spec();
  nodes[0].windows = {{"W", g.layers.at(0).request, ""}};
  nodes[1].id = "W";
  nodes[1].kind = "decode_window";
  nodes[1].decoder_type = decoder;
  nodes[1].node_params.insert("num_receives", std::size_t{1});
  nodes[1].max_in_flight = max_in_flight;
  return decoding_task_graph::from_topology(
      std::move(nodes),
      {{"measurements", "output", "ingest", "input"},
       {"ingest", "W", "W", "input"},
       {"W", "forward", "W", "receive_0", -1},
       {"W", "output", "output", "input"}},
      options);
}

void expect_sliding_streams(const task_graph_options &options,
                            std::size_t max_in_flight, std::size_t record) {
  expect_graph_streams(*sliding_topology(options, max_in_flight),
                       sliding_graph(2, 5), record);
}

// Puts a predecode_window node, of @p in_flight copies, in front of each
// decode_window node of @p nodes that @p layers names: it takes the node's
// window and its receives, predecodes with @p predecoder, on its bulk
// windows alone for @p variants bulk, and hands the node the result. Nodes
// stay in topological order, each new one just before the node it feeds.
// @p residual_from says what the predecoder returns.
void predecode_layers(std::vector<task_graph_node_config> &nodes,
                      std::vector<task_graph_edge> &edges,
                      const std::vector<std::string> &layers,
                      std::size_t in_flight, const std::string &predecoder,
                      const std::string &variants,
                      const std::string &residual_from) {
  std::vector<task_graph_node_config> ordered;
  for (auto &node : nodes) {
    task_graph_node_config pre;
    if (std::find(layers.begin(), layers.end(), node.id) == layers.end()) {
      ordered.push_back(std::move(node));
      continue;
    }
    pre.id = node.id + ".pre";
    pre.kind = "predecode_window";
    pre.max_in_flight = in_flight;
    pre.decoder_type = predecoder;
    // The receives are the predecode_window node's.
    pre.node_params = node.node_params;
    pre.node_params.insert("residual_from", residual_from);
    if (!variants.empty())
      pre.node_params.insert("variants", variants);
    node.node_params = {};
    for (auto &e : edges)
      if (e.to_node == node.id)
        e.to_node = pre.id;
    edges.push_back({pre.id, "output", node.id, "input"});
    ordered.push_back(std::move(pre));
    ordered.push_back(std::move(node));
  } // end - for(node)
  nodes = std::move(ordered);
} // end - predecode_layers()

// The nodes and edges of the pattern over wide_readout_spec(), lowered, with
// @p in_flight copies of each layer and a predecode_window node of
// @p pre_in_flight copies in front of each of @p layers, predecoding with
// @p predecoder.
struct predecoded_pattern {
  std::vector<task_graph_node_config> nodes;
  std::vector<task_graph_edge> edges = pattern_edges();
  dem_chunks_spec spec = wide_readout_spec();
  cudaqx::heterogeneous_map params{{"commit_rounds", std::size_t{2}},
                                   {"buffer_rounds", std::size_t{1}},
                                   {"gap_rounds", std::size_t{3}}};

  predecoded_pattern(const std::vector<std::string> &layers,
                     std::size_t pre_in_flight = 1, std::size_t in_flight = 1,
                     const std::string &predecoder = "single_error_lut",
                     const std::string &variants = "",
                     const std::string &residual_from = "parity_check") {
    lower_parallel_window(pattern_node(spec, params, in_flight), nodes, edges);
    predecode_layers(nodes, edges, layers, pre_in_flight, predecoder, variants,
                     residual_from);
  }

  /// The edge into @p node's input @p input.
  task_graph_edge &edge_into(const std::string &node,
                             const std::string &input) {
    return *std::find_if(edges.begin(), edges.end(), [&](const auto &e) {
      return e.to_node == node && e.to_input == input;
    });
  }

  /// The node @p id.
  task_graph_node_config &node(const std::string &id) {
    return *std::find_if(nodes.begin(), nodes.end(),
                         [&](const auto &n) { return n.id == id; });
  }

  std::unique_ptr<decoding_task_graph>
  build(const task_graph_options &options = {}) {
    return decoding_task_graph::from_topology(std::move(nodes),
                                              std::move(edges), options);
  }
};

// A predecoded_pattern built with @p options streams as the reference
// decodes the pattern, in records of @p record measurements.
void expect_predecoded_pattern_streams(
    const task_graph_options &options, std::size_t pre_in_flight,
    std::size_t in_flight, std::size_t record,
    const std::vector<std::string> &layers = {"P.A", "P.B"},
    const std::string &predecoder = "single_error_lut",
    const std::string &variants = "",
    const std::string &residual_from = "parity_check") {
  predecoded_pattern p(layers, pre_in_flight, in_flight, predecoder, variants,
                       residual_from);
  const auto reference = lowered_graph(p.spec, p.params);
  auto graph = p.build(options);
  ASSERT_EQ(graph->get_num_logical_measurements(), 1u);
  expect_graph_streams(*graph, reference, record);
}

} // namespace

// The pattern, lowered and built by from_topology, streams through the
// executor as the reference decodes, corrections and logical measurements:
// synchronously, asynchronously, and asynchronously with four copies of each
// layer decoding at once, in records of a round or of 5 measurements, cut
// anywhere.
TEST(WindowedGraph, StreamsThePatternAsTheReference) {
  task_graph_options async;
  async.async_streaming = true;
  for (const std::size_t record : {std::size_t{0}, std::size_t{5}}) {
    SCOPED_TRACE("record " + std::to_string(record));
    EXPECT_NO_THROW(expect_pattern_streams({}, 1, record));
    EXPECT_NO_THROW(expect_pattern_streams(async, 1, record));
    EXPECT_NO_THROW(expect_pattern_streams(async, 4, record));
  }
} // end - TEST(WindowedGraph, StreamsThePatternAsTheReference)

// A layer may be two nodes: a predecode_window node, which takes the layer's
// window and receives, in front of its decode_window node. Without a
// predecoder it hands the received window on, so the pattern streams as the
// reference decodes it: synchronously, and asynchronously with one or four
// copies of either node, so a pool of one feeds a pool of the other.
TEST(WindowedGraph, StreamsAPredecodedPatternAsTheReference) {
  task_graph_options async;
  async.async_streaming = true;
  for (const std::size_t record : {std::size_t{0}, std::size_t{5}}) {
    SCOPED_TRACE("record " + std::to_string(record));
    EXPECT_NO_THROW(expect_predecoded_pattern_streams({}, 1, 1, record));
    EXPECT_NO_THROW(expect_predecoded_pattern_streams(async, 1, 1, record));
    EXPECT_NO_THROW(expect_predecoded_pattern_streams(async, 1, 4, record));
    EXPECT_NO_THROW(expect_predecoded_pattern_streams(async, 4, 4, record));
    EXPECT_NO_THROW(expect_predecoded_pattern_streams(async, 4, 1, record));
  }
} // end - TEST(WindowedGraph, StreamsAPredecodedPatternAsTheReference)

// The pattern decodes the same whatever the predecoder leaves the inner
// decoder: a predecoder that finds nothing leaves it every window whole,
// and one that predecodes only bulk windows leaves it the others.
TEST(WindowedGraph, StreamsThePatternWhateverThePredecoderLeaves) {
  task_graph_options async;
  async.async_streaming = true;
  const std::vector<std::string> both{"P.A", "P.B"};
  EXPECT_NO_THROW(
      expect_predecoded_pattern_streams({}, 1, 1, 0, both, "blind_decoder"));
  EXPECT_NO_THROW(
      expect_predecoded_pattern_streams(async, 2, 4, 0, both, "blind_decoder"));
  EXPECT_NO_THROW(expect_predecoded_pattern_streams(
      {}, 1, 1, 0, both, "single_error_lut", "bulk"));
  EXPECT_NO_THROW(expect_predecoded_pattern_streams(
      async, 2, 4, 0, both, "single_error_lut", "bulk"));
} // end - TEST(WindowedGraph, StreamsThePatternWhateverThePredecoderLeaves)

namespace {

// The parameters of a pattern over wide_readout_spec() that predecodes with
// single_error_lut, on bulk windows alone, with two copies of each
// predecode_window node.
cudaqx::heterogeneous_map predecoding_pattern_params() {
  return {{"commit_rounds", std::size_t{2}},
          {"buffer_rounds", std::size_t{1}},
          {"gap_rounds", std::size_t{3}},
          {"predecoder", std::string("single_error_lut")},
          {"residual_from", std::string("parity_check")},
          {"predecoder_variants", std::string("bulk")},
          {"predecoder_max_in_flight", std::size_t{2}}};
}

} // namespace

// A pattern that names a predecoder lowers a predecode_window node in front
// of each layer, before the layer's decode_window node: it reads the
// layer's window port, takes the layer's receives and the predecoder, with
// its own copies, and feeds the decode_window node, which keeps the inner
// decoder and no receives.
TEST(WindowedGraph, PatternLowersItsPredecoder) {
  cudaqx::heterogeneous_map params{
      {"commit_rounds", std::size_t{2}},
      {"buffer_rounds", std::size_t{1}},
      {"gap_rounds", std::size_t{3}},
      {"predecoder", std::string("multi_error_lut")},
      {"residual_from", std::string("parity_check")},
      {"predecoder_variants", std::string("bulk")},
      {"predecoder_max_in_flight", std::size_t{2}}};
  cudaqx::heterogeneous_map lut;
  std::vector<task_graph_node_config> nodes;
  auto edges = pattern_edges();
  std::vector<std::string> ids;
  lut.insert("lut_error_depth", 1);
  params.insert("predecoder_params", lut);
  lower_parallel_window(pattern_node(wide_readout_spec(), params, 4), nodes,
                        edges);
  for (const auto &node : nodes)
    ids.push_back(node.id);
  EXPECT_EQ(ids, (std::vector<std::string>{"P.ingest", "P.A.pre", "P.A",
                                           "P.B.pre", "P.B", "P.sum",
                                           "P.readout", "P.logical"}));
  for (const std::size_t i : {std::size_t{1}, std::size_t{3}}) {
    const auto &pre = nodes[i];
    const auto &layer = nodes[i + 1];
    SCOPED_TRACE(pre.id);
    EXPECT_EQ(pre.kind, "predecode_window");
    EXPECT_EQ(pre.decoder_type, "multi_error_lut");
    EXPECT_EQ(pre.params.get<int>("lut_error_depth"), 1);
    EXPECT_EQ(pre.max_in_flight, 2u);
    EXPECT_EQ(pre.node_params.get<std::string>("residual_from"),
              "parity_check");
    EXPECT_EQ(pre.node_params.get<std::string>("variants"), "bulk");
    EXPECT_EQ(layer.kind, "decode_window");
    EXPECT_EQ(layer.decoder_type, "single_error_lut");
    EXPECT_EQ(layer.max_in_flight, 4u);
    EXPECT_FALSE(layer.node_params.contains("num_receives"));
  }
  EXPECT_FALSE(nodes[1].node_params.contains("num_receives"));
  EXPECT_EQ(nodes[3].node_params.get<std::size_t>("num_receives"), 2u);
  const auto has = [&](const task_graph_edge &wanted) {
    return std::find(edges.begin(), edges.end(), wanted) != edges.end();
  };
  EXPECT_TRUE(has({"P.ingest", "A", "P.A.pre", "input"}));
  EXPECT_TRUE(has({"P.A.pre", "output", "P.A", "input"}));
  EXPECT_TRUE(has({"P.ingest", "B", "P.B.pre", "input"}));
  EXPECT_TRUE(has({"P.B.pre", "output", "P.B", "input"}));
  EXPECT_TRUE(has({"P.A", "forward", "P.B.pre", "receive_0", -1}));
  EXPECT_TRUE(has({"P.A", "backward", "P.B.pre", "receive_1"}));
  EXPECT_FALSE(has({"P.ingest", "A", "P.A", "input"}));
} // end - TEST(WindowedGraph, PatternLowersItsPredecoder)

// The pattern with a predecoder streams as the reference decodes the
// pattern without one, synchronously and with pools of both nodes.
TEST(WindowedGraph, StreamsThePatternWithItsPredecoder) {
  task_graph_options async;
  async.async_streaming = true;
  const auto spec = wide_readout_spec();
  const auto params = predecoding_pattern_params();
  const cudaqx::heterogeneous_map plain{{"commit_rounds", std::size_t{2}},
                                        {"buffer_rounds", std::size_t{1}},
                                        {"gap_rounds", std::size_t{3}}};
  for (const auto &options : {task_graph_options{}, async}) {
    SCOPED_TRACE(options.async_streaming ? "async" : "sync");
    std::vector<task_graph_node_config> nodes;
    nodes.push_back(pattern_node(spec, params, 4));
    auto graph = decoding_task_graph::from_topology(std::move(nodes),
                                                    pattern_edges(), options);
    ASSERT_EQ(graph->get_num_logical_measurements(), 1u);
    expect_graph_streams(*graph, lowered_graph(spec, plain), 0);
  }
} // end - TEST(WindowedGraph, StreamsThePatternWithItsPredecoder)

namespace {

// The parameters of a pattern over wide_readout_spec() whose predecoder is
// the test model predecoder, with @p reach and @p buffer buffer rounds.
cudaqx::heterogeneous_map model_pattern_params(const std::string &reach,
                                               std::size_t buffer = 1) {
  return {{"commit_rounds", std::size_t{2}},
          {"buffer_rounds", buffer},
          {"gap_rounds", std::size_t{3}},
          {"predecoder", std::string("whole_fault_oracle")},
          {"residual_from", std::string("model")},
          {"predecoder_reach", reach}};
}

} // namespace

// With predecoder_reach window a model predecoder may change any row of
// its window, so layer A hands B what it changed in both buffers: its
// forward send covers the whole trailing buffer, and a new send, lead,
// covers the leading buffer, to B's same instance. Its windows' sends then
// put every row in the predecoder's reach. With commit, the default, the
// sends are the pattern's own and the leading buffer is out of reach.
TEST(WindowedGraph, PatternWidensItsSendsForAModelPredecodersReach) {
  using experimental::send_mode;
  std::vector<task_graph_node_config> nodes;
  std::vector<task_graph_node_config> plain_nodes;
  auto edges = pattern_edges();
  auto plain_edges = pattern_edges();
  lower_parallel_window(
      pattern_node(wide_readout_spec(), model_pattern_params("window")), nodes,
      edges);
  lower_parallel_window(
      pattern_node(wide_readout_spec(), model_pattern_params("commit")),
      plain_nodes, plain_edges);
  const auto &a = nodes.at(0).windows.at(0).request;
  const auto has = [](const std::vector<task_graph_edge> &all,
                      const task_graph_edge &wanted) {
    return std::find(all.begin(), all.end(), wanted) != all.end();
  };
  ASSERT_EQ(nodes.at(0).windows.at(0).layer, "A");
  ASSERT_EQ(a.sends.size(), 3u);
  EXPECT_EQ(a.sends[0].id, "forward");
  EXPECT_EQ(a.sends[0].mode, send_mode::delta);
  EXPECT_EQ(a.sends[0].rounds, (std::vector<round_range>{{2, 3}}));
  EXPECT_EQ(a.sends[1].id, "backward");
  EXPECT_FALSE(a.sends[1].mode.has_value());
  EXPECT_EQ(a.sends[2].id, "lead");
  EXPECT_EQ(a.sends[2].mode, send_mode::delta);
  EXPECT_EQ(a.sends[2].rounds, (std::vector<round_range>{{-1, 0}}));
  EXPECT_EQ(nodes.at(3).id, "P.B.pre");
  EXPECT_EQ(nodes.at(3).node_params.get<std::size_t>("num_receives"), 3u);
  EXPECT_EQ(nodes.at(3).node_params.get<std::string>("residual_from"), "model");
  EXPECT_TRUE(has(edges, {"P.A", "lead", "P.B.pre", "receive_2"}));
  EXPECT_TRUE(has(edges, {"P.A", "forward", "P.B.pre", "receive_0", -1}));

  EXPECT_EQ(plain_nodes.at(0).windows.at(0).request.sends.size(), 2u);
  {
    const auto tmpl =
        std::make_shared<const experiment_template>(wide_readout_spec());
    const auto wide = predecode_reach(window_from_dem_chunks(tmpl, a, 1, 20));
    const auto narrow = predecode_reach(window_from_dem_chunks(
        tmpl, plain_nodes.at(0).windows.at(0).request, 1, 20));
    EXPECT_EQ(std::count(wide.begin(), wide.end(), 0), 0);
    EXPECT_GT(std::count(narrow.begin(), narrow.end(), 0), 0);
  }
  EXPECT_EQ(plain_nodes.at(3).node_params.get<std::size_t>("num_receives"), 2u);
  EXPECT_FALSE(has(plain_edges, {"P.A", "lead", "P.B.pre", "receive_2"}));
} // end - TEST(WindowedGraph, PatternWidensItsSendsForAModelPredecodersReach)

// The builder takes a layer's windows to commit detectors when its
// predecoder returns residual detectors, and holds them to delivering what
// they may change. Here A sends both of its buffers whole, and the edge
// that carries the leading one to B's first node is taken away: with a
// model predecoder the graph is rejected, and with one that returns fault
// columns, which changes only what its windows commit, it builds.
TEST(WindowedGraph, OnlyAModelPredecodedLayerMustDeliverItsReach) {
  // The lowered pattern with wide sends, less its lead edge, predecoded by
  // @p predecoder, which returns @p residual_from.
  const auto build = [](const std::string &predecoder,
                        const std::string &residual_from) {
    std::vector<task_graph_node_config> nodes;
    auto edges = pattern_edges();
    lower_parallel_window(
        pattern_node(wide_readout_spec(), model_pattern_params("window")),
        nodes, edges);
    edges.erase(
        std::remove(edges.begin(), edges.end(),
                    task_graph_edge{"P.A", "lead", "P.B.pre", "receive_2"}),
        edges.end());
    for (auto &node : nodes) {
      if (node.kind != "predecode_window")
        continue;
      node.decoder_type = predecoder;
      node.node_params.insert("residual_from", residual_from);
      if (node.id == "P.B.pre")
        node.node_params.insert("num_receives", std::size_t{2});
    }
    return decoding_task_graph::from_topology(std::move(nodes),
                                              std::move(edges));
  };
  expect_error([&] { build("whole_fault_oracle", "model"); },
               "validate_commitment: row", "finalized by P.B[",
               "commits, imports or sends its round", "no send of P.A[");
  EXPECT_NO_THROW(build("single_error_lut", "parity_check"));
} // end - TEST(WindowedGraph, OnlyAModelPredecodedLayerMustDeliverItsReach)

// The pattern with a model predecoder streams as the reference decodes the
// pattern without one, whichever reach it has: with window, what the
// predecoder finds in a buffer is committed there and handed to the other
// layer, and each fault is still corrected once. That holds with buffers of
// 2 rounds and a gap of 3, where the trailing buffer of one A window and
// the leading buffer of the next share a round, and with buffers as long as
// the gap.
TEST(WindowedGraph, StreamsThePatternWithAModelPredecoder) {
  task_graph_options async;
  async.async_streaming = true;
  const auto spec = wide_readout_spec();
  const std::vector<std::pair<std::string, std::size_t>> cases{
      {"commit", 1}, {"window", 1}, {"window", 2}, {"window", 3}};
  for (const auto &[reach, buffer] : cases)
    for (const auto &options : {task_graph_options{}, async}) {
      const cudaqx::heterogeneous_map plain{{"commit_rounds", std::size_t{2}},
                                            {"buffer_rounds", buffer},
                                            {"gap_rounds", std::size_t{3}}};
      SCOPED_TRACE(reach + " buffer " + std::to_string(buffer) +
                   (options.async_streaming ? " async" : " sync"));
      std::vector<task_graph_node_config> nodes;
      nodes.push_back(
          pattern_node(spec, model_pattern_params(reach, buffer), 4));
      auto graph = decoding_task_graph::from_topology(std::move(nodes),
                                                      pattern_edges(), options);
      ASSERT_EQ(graph->get_num_logical_measurements(), 1u);
      expect_graph_streams(*graph, lowered_graph(spec, plain), 0);
    } // end - for(options)
} // end - TEST(WindowedGraph, StreamsThePatternWithAModelPredecoder)

#ifdef TRT_TEST_WINDOW_A_ONNX_PATH
// A TensorRT engine that returns observables and residual detectors is a
// model predecoder. An engine takes one input shape, so each layer names
// its own, for its bulk windows only. These engines return no observable
// and the detectors unchanged, so the pattern streams as the reference
// decodes the pattern without a predecoder.
TEST(WindowedGraph, StreamsThePatternWithATensorRTPredecoder) {
  task_graph_options async;
  int devices = 0;
  cudaqx::heterogeneous_map params{
      {"commit_rounds", std::size_t{2}},
      {"buffer_rounds", std::size_t{1}},
      {"gap_rounds", std::size_t{4}},
      {"predecoder", std::string("trt_decoder")},
      {"residual_from", std::string("model")},
      {"predecoder_variants", std::string("bulk")}};
  const cudaqx::heterogeneous_map plain{{"commit_rounds", std::size_t{2}},
                                        {"buffer_rounds", std::size_t{1}},
                                        {"gap_rounds", std::size_t{4}}};
  const auto spec = wide_readout_spec();
  if (!decoding::config::find_decoder_schema("trt_decoder"))
    GTEST_SKIP() << "trt_decoder plugin not built in this configuration";
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
    GTEST_SKIP() << "No CUDA GPU available";
  async.async_streaming = true;
  for (const auto &[key, onnx] :
       {std::pair{"predecoder_params_a", TRT_TEST_WINDOW_A_ONNX_PATH},
        std::pair{"predecoder_params_b", TRT_TEST_WINDOW_B_ONNX_PATH}})
    params.insert(key, cudaqx::heterogeneous_map{
                           {"onnx_load_path", std::string(onnx)},
                           {"engine_output_format",
                            std::string("observables_and_residual_detectors")},
                           {"use_cuda_graph", false}});
  for (const auto &options : {task_graph_options{}, async}) {
    SCOPED_TRACE(options.async_streaming ? "async" : "sync");
    std::vector<task_graph_node_config> nodes;
    nodes.push_back(pattern_node(spec, params, 2));
    auto graph = decoding_task_graph::from_topology(std::move(nodes),
                                                    pattern_edges(), options);
    expect_graph_streams(*graph, lowered_graph(spec, plain), 0, 24);
  }
  // An engine of another window's shape is rejected when the graph is
  // built: here layer B is given A's.
  params.insert("predecoder_params_b",
                params.get<cudaqx::heterogeneous_map>("predecoder_params_a"));
  try {
    std::vector<task_graph_node_config> nodes;
    nodes.push_back(pattern_node(spec, params, 2));
    decoding_task_graph::from_topology(std::move(nodes), pattern_edges(), {});
    ADD_FAILURE() << "built with an engine of the wrong shape";
  } catch (const std::exception &e) {
    EXPECT_NE(std::string(e.what()).find("TRT output_size_per_sample (17)"),
              std::string::npos)
        << e.what();
  }
} // end - TEST(WindowedGraph, StreamsThePatternWithATensorRTPredecoder)
#endif

// A layer's own predecoder parameters stand in for the shared ones, so
// each layer can name its own engine.
TEST(WindowedGraph, PatternGivesEachLayerItsPredecoderParameters) {
  cudaqx::heterogeneous_map params{
      {"commit_rounds", std::size_t{2}},
      {"buffer_rounds", std::size_t{1}},
      {"gap_rounds", std::size_t{3}},
      {"predecoder", std::string("multi_error_lut")},
      {"residual_from", std::string("parity_check")}};
  std::vector<task_graph_node_config> nodes;
  auto edges = pattern_edges();
  params.insert("predecoder_params",
                cudaqx::heterogeneous_map{{"lut_error_depth", 1}});
  params.insert("predecoder_params_b",
                cudaqx::heterogeneous_map{{"lut_error_depth", 2}});
  lower_parallel_window(pattern_node(wide_readout_spec(), params), nodes,
                        edges);
  ASSERT_EQ(nodes.at(1).id, "P.A.pre");
  ASSERT_EQ(nodes.at(3).id, "P.B.pre");
  EXPECT_EQ(nodes.at(1).params.get<int>("lut_error_depth"), 1);
  EXPECT_EQ(nodes.at(3).params.get<int>("lut_error_depth"), 2);
} // end - TEST(WindowedGraph, PatternGivesEachLayerItsPredecoderParameters)

// A decoder that finds no fault, as blind_decoder does, and stands for a GPU
// decoder: `claimed_device` names a device without selecting it, so that a
// host with one GPU or none can build graphs whose nodes disagree, and each
// decode counts itself and whether its thread is on another device than the
// decoder's.
class device_probe_decoder final : public decoder {
public:
  static inline std::atomic<std::size_t> decodes{0};
  static inline std::atomic<std::size_t> off_device{0};
  static inline std::atomic<std::size_t> unpinned{0};

  device_probe_decoder(decoder_init inputs, decoder_output_request output,
                       const cudaqx::heterogeneous_map &params)
      : decoder(inputs, output) {
    if (params.contains("claimed_device"))
      cuda_device_id_ = params.get<int>("claimed_device");
  }

  decoder_result decode(const std::vector<float_t> &) override {
    decoder_result result;
    int current = -1;

    ++decodes;
    if (get_cuda_device_id() < 0)
      ++unpinned;
    else if (cudaGetDevice(&current) != cudaSuccess ||
             current != get_cuda_device_id())
      ++off_device;
    result.converged = true;
    result.result.assign(get_block_size(), 0.0);
    return result;
  }

  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      device_probe_decoder,
      static std::unique_ptr<decoder> create(
          decoder_init inputs, std::optional<decoder_output_request> output,
          const cudaqx::heterogeneous_map &params) {
        return std::make_unique<device_probe_decoder>(
            std::move(inputs),
            output.value_or(decoder_output_request{decode_result_type::errors}),
            params);
      })
};
CUDAQ_EXT_PT_REGISTER_TYPE(device_probe_decoder)

// predecoder_params is checked against the predecoder's schema.
struct device_probe_decoder_schema_registrar {
  device_probe_decoder_schema_registrar() {
    using k = decoding::config::param_kind;
    decoding::config::register_decoder_schema(
        {"device_probe_decoder", {{"claimed_device", k::int32}}});
  }
};
device_probe_decoder_schema_registrar register_device_probe_decoder_schema;

// The pattern's cuda_device_id, which the graph entry puts among the inner
// decoder's parameters, reaches the predecoder: predecoder_params cannot
// name a device of its own.
TEST(WindowedGraph, PatternHandsItsDeviceToThePredecoder) {
  auto params = predecoding_pattern_params();
  std::vector<task_graph_node_config> nodes;
  auto edges = pattern_edges();
  auto cfg = pattern_node(wide_readout_spec(), params);

  cfg.params.insert("cuda_device_id", 3);
  lower_parallel_window(std::move(cfg), nodes, edges);
  for (const std::size_t i : {std::size_t{1}, std::size_t{3}}) {
    SCOPED_TRACE(nodes[i].id);
    ASSERT_EQ(nodes[i].kind, "predecode_window");
    ASSERT_TRUE(nodes[i].params.contains("cuda_device_id"));
    EXPECT_EQ(nodes[i].params.get<int>("cuda_device_id"), 3);
    EXPECT_EQ(nodes[i + 1].params.get<int>("cuda_device_id"), 3);
  }
  params.insert("predecoder_params",
                cudaqx::heterogeneous_map{{"cuda_device_id", 5}});
  EXPECT_THROW(lower_parallel_window(pattern_node(wide_readout_spec(), params),
                                     nodes, edges),
               std::runtime_error);
}

// A graph's device is the one its window nodes' decoders are on, the
// predecoders' as well as the inner decoders', and nodes on different
// devices are refused.
TEST(WindowedGraph, WindowNodesDecideTheGraphsDevice) {
  const auto built = [](std::optional<int> inner, std::optional<int> pre) {
    auto params = predecoding_pattern_params();
    cudaqx::heterogeneous_map pre_params;
    std::vector<task_graph_node_config> nodes;
    params.insert("predecoder", std::string("device_probe_decoder"));
    if (pre)
      pre_params.insert("claimed_device", *pre);
    params.insert("predecoder_params", pre_params);
    params.insert("predecoder_max_in_flight", std::size_t{1});
    auto cfg =
        pattern_node(wide_readout_spec(), params, 1, "device_probe_decoder");
    if (inner)
      cfg.params.insert("claimed_device", *inner);
    nodes.push_back(std::move(cfg));
    return decoding_task_graph::from_topology(std::move(nodes), pattern_edges(),
                                              {});
  };

  EXPECT_EQ(built({}, {})->cuda_device_id(), std::nullopt);
  EXPECT_EQ(built(1, {})->cuda_device_id(), 1);
  EXPECT_EQ(built({}, 1)->cuda_device_id(), 1);
  EXPECT_EQ(built(1, 1)->cuda_device_id(), 1);
  try {
    (void)built(0, 1)->cuda_device_id();
    ADD_FAILURE() << "nodes on devices 0 and 1 were accepted";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find("nodes disagree on CUDA device"),
              std::string::npos)
        << e.what();
  }
} // end - TEST(WindowedGraph, WindowNodesDecideTheGraphsDevice)

// A pattern on the highest visible CUDA device, which is not device 0 on a
// host with several: the graph reports the device, and every predecode of
// an asynchronous run, on pool workers, is on it.
TEST(WindowedGraph, StreamsAPredecodedPatternOnItsDevice) {
  int count = 0;
  int previous = 0;
  task_graph_options async;
  auto params = predecoding_pattern_params();
  const cudaqx::heterogeneous_map plain{{"commit_rounds", std::size_t{2}},
                                        {"buffer_rounds", std::size_t{1}},
                                        {"gap_rounds", std::size_t{3}}};
  std::vector<task_graph_node_config> nodes;

  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1)
    GTEST_SKIP() << "needs a CUDA device";
  ASSERT_EQ(cudaGetDevice(&previous), cudaSuccess);
  async.async_streaming = true;
  params.insert("predecoder", std::string("device_probe_decoder"));
  auto cfg = pattern_node(wide_readout_spec(), params, 4);
  cfg.params.insert("cuda_device_id", count - 1);
  nodes.push_back(std::move(cfg));
  device_probe_decoder::decodes = 0;
  device_probe_decoder::off_device = 0;
  device_probe_decoder::unpinned = 0;
  {
    auto graph = decoding_task_graph::from_topology(std::move(nodes),
                                                    pattern_edges(), async);
    EXPECT_EQ(graph->cuda_device_id(), count - 1);
    expect_graph_streams(*graph, lowered_graph(wide_readout_spec(), plain), 0);
  }
  EXPECT_GT(device_probe_decoder::decodes.load(), 0u);
  EXPECT_EQ(device_probe_decoder::unpinned.load(), 0u);
  EXPECT_EQ(device_probe_decoder::off_device.load(), 0u);
  // Building a pinned decoder leaves this thread on its device.
  EXPECT_EQ(cudaSetDevice(previous), cudaSuccess);
} // end - TEST(WindowedGraph, StreamsAPredecodedPatternOnItsDevice)

// The pattern's predecoder parameters come together: a predecoder declares
// residual_from, and the others need a predecoder.
TEST(WindowedGraph, PatternChecksItsPredecoderParameters) {
  const auto rejection = [](const cudaqx::heterogeneous_map &params) {
    std::vector<task_graph_node_config> nodes;
    auto edges = pattern_edges();
    try {
      lower_parallel_window(pattern_node(wide_readout_spec(), params), nodes,
                            edges);
    } catch (const std::exception &e) {
      return std::string(e.what());
    }
    return std::string("lowered");
  };
  const auto with =
      [](std::initializer_list<std::pair<const char *, std::string>> extra) {
        cudaqx::heterogeneous_map params{{"commit_rounds", std::size_t{2}},
                                         {"buffer_rounds", std::size_t{1}},
                                         {"gap_rounds", std::size_t{3}}};
        for (const auto &[key, value] : extra)
          params.insert(key, value);
        return params;
      };
  const auto has = [](const std::string &message, const std::string &text) {
    return message.find(text) != std::string::npos;
  };
  auto message = rejection(with({{"predecoder", "single_error_lut"}}));
  EXPECT_TRUE(has(message, "parallel_window: a predecoder must declare "
                           "residual_from"))
      << message;
  message = rejection(with({{"residual_from", "parity_check"}}));
  EXPECT_TRUE(has(message, "parallel_window: residual_from is for a "
                           "predecoder; set predecoder"))
      << message;
  message = rejection(with({{"predecoder_variants", "bulk"}}));
  EXPECT_TRUE(has(message, "parallel_window: predecoder_variants is for a "
                           "predecoder; set predecoder"))
      << message;
  // What residual_from may be is the predecode_window node's to say; the
  // pattern asks it, so the rejection names the pattern, not a node of its
  // lowering.
  message = rejection(
      with({{"predecoder", "single_error_lut"}, {"residual_from", "guess"}}));
  EXPECT_TRUE(has(message, "parallel_window: residual_from must be "
                           "'parity_check'") &&
              has(message, "got 'guess'"))
      << message;
  {
    // As the pattern's other parameter errors are.
    std::vector<task_graph_node_config> nodes;
    auto edges = pattern_edges();
    EXPECT_THROW(lower_parallel_window(
                     pattern_node(wide_readout_spec(),
                                  with({{"predecoder", "single_error_lut"},
                                        {"residual_from", "guess"}})),
                     nodes, edges),
                 std::runtime_error);
  }
  // Only a model predecoder has a reach to widen.
  message = rejection(with({{"predecoder", "single_error_lut"},
                            {"residual_from", "parity_check"},
                            {"predecoder_reach", "window"}}));
  EXPECT_TRUE(has(message, "parallel_window: predecoder_reach window is for "
                           "a predecoder with residual_from model"))
      << message;
  message = rejection(with({{"predecoder_reach", "window"}}));
  EXPECT_TRUE(has(message, "parallel_window: predecoder_reach is for a "
                           "predecoder; set predecoder"))
      << message;
  message = rejection(with({{"predecoder", "whole_fault_oracle"},
                            {"residual_from", "model"},
                            {"predecoder_reach", "all"}}));
  EXPECT_TRUE(has(message, "predecoder_reach must be commit or window; got "
                           "'all'"))
      << message;
  // A's buffers must lie within B's windows for B to take what A changed.
  {
    auto narrow = with({{"predecoder", "whole_fault_oracle"},
                        {"residual_from", "model"},
                        {"predecoder_reach", "window"}});
    narrow.insert("buffer_rounds", std::size_t{4});
    message = rejection(narrow);
    EXPECT_TRUE(has(message, "parallel_window: predecoder_reach window "
                             "needs gap_rounds of at least buffer_rounds; "
                             "got 3 and 4"))
        << message;
  }
  message = rejection(with({{"predecoder", "single_error_lut"},
                            {"residual_from", "parity_check"},
                            {"predecoder_variants", "most"}}));
  EXPECT_TRUE(has(message, "predecoder_variants must be all or bulk; got "
                           "'most'"))
      << message;
  // The predecoder's parameters are checked against its own schema.
  auto unknown = with(
      {{"predecoder", "single_error_lut"}, {"residual_from", "parity_check"}});
  unknown.insert("predecoder_params",
                 cudaqx::heterogeneous_map{{"no_such_key", 1}});
  message = rejection(unknown);
  EXPECT_TRUE(has(message, "Unknown key 'no_such_key'") &&
              has(message, "predecoder_params"))
      << message;
} // end - TEST(WindowedGraph, PatternChecksItsPredecoderParameters)

// A model predecoder in front of each layer, with the pattern's own sends:
// what it finds in a window's commit zone is committed in detector space,
// and what it finds in a buffer is out of reach and discarded, so the
// pattern still streams as the reference decodes it.
TEST(WindowedGraph, StreamsAModelPredecodedPatternAsTheReference) {
  task_graph_options async;
  async.async_streaming = true;
  const std::vector<std::string> both{"P.A", "P.B"};
  EXPECT_NO_THROW(expect_predecoded_pattern_streams(
      {}, 1, 1, 0, both, "whole_fault_oracle", "", "model"));
  EXPECT_NO_THROW(expect_predecoded_pattern_streams(
      async, 2, 4, 0, both, "whole_fault_oracle", "", "model"));
  EXPECT_NO_THROW(expect_predecoded_pattern_streams(
      async, 2, 4, 5, both, "whole_fault_oracle", "bulk", "model"));
}

// A predecode_window node declares what its predecoder returns, fault
// columns or observables with residual detectors, and may limit it to its
// layer's bulk windows.
TEST(WindowedGraph, ChecksAPredecodeWindowsParameters) {
  // The build's message for @p p, which it must reject.
  const auto rejection = [](predecoded_pattern &p) -> std::string {
    try {
      p.build();
    } catch (const std::exception &e) {
      return e.what();
    }
    return "built";
  };
  const auto has = [](const std::string &message, const std::string &text) {
    return message.find(text) != std::string::npos;
  };
  {
    predecoded_pattern p({"P.A"});
    p.node("P.A.pre").node_params = {};
    const auto message = rejection(p);
    EXPECT_TRUE(has(message, "residual_from") && has(message, "'P.A.pre'"))
        << message;
  }
  {
    predecoded_pattern p({"P.A"});
    p.node("P.A.pre").node_params = {{"residual_from", std::string("model")}};
    const auto message = rejection(p);
    // A model predecoder returns residual detectors, which this one cannot.
    EXPECT_TRUE(has(message, "does not produce auxiliary outputs")) << message;
  }
  {
    predecoded_pattern p({"P.A"});
    p.node("P.A.pre").node_params = {{"residual_from", std::string("guess")}};
    const auto message = rejection(p);
    EXPECT_TRUE(has(message, "residual_from must be 'parity_check' (the "
                             "predecoder returns fault columns) or 'model' "
                             "(it returns observables with residual "
                             "detectors); got 'guess'"))
        << message;
  }
  {
    predecoded_pattern p({"P.A"}, 1, 1, "single_error_lut", "some");
    const auto message = rejection(p);
    EXPECT_TRUE(has(message, "variants must be all or bulk; got 'some'"))
        << message;
  }
  {
    predecoded_pattern p({"P.A"}, 1, 1, "");
    const auto message = rejection(p);
    EXPECT_TRUE(has(message, "'P.A.pre'") && message != "built") << message;
  }
} // end - TEST(WindowedGraph, ChecksAPredecodeWindowsParameters)

// Either layer alone may be predecoded: A, which receives nothing, or B,
// whose receives then go to its predecode_window node.
TEST(WindowedGraph, PredecodesOneLayerOfThePattern) {
  task_graph_options async;
  async.async_streaming = true;
  for (const std::string layer : {"P.A", "P.B"}) {
    SCOPED_TRACE(layer);
    EXPECT_NO_THROW(expect_predecoded_pattern_streams({}, 1, 1, 0, {layer}));
    EXPECT_NO_THROW(expect_predecoded_pattern_streams(async, 2, 4, 0, {layer}));
  }
}

// The windows of a predecoded pattern are the pattern's own: the same
// schedule, each receive named as its layer's decode_window node's, and the
// same decoders for its layers. Each predecode_window node is listed with a
// predecoder for every variant it predecodes: one per copy for the bulk,
// and with variants bulk for no other.
TEST(WindowedGraph, DescribesAPredecodedPatternAsThePattern) {
  task_graph_options async;
  async.async_streaming = true;
  constexpr std::size_t R = 23; // prefix, bulk and terminal windows
  predecoded_pattern predecoded({"P.A", "P.B"}, 2, 4);
  predecoded_pattern bulk_only({"P.A", "P.B"}, 2, 4, "single_error_lut",
                               "bulk");
  predecoded_pattern plain({}, 2, 4);
  const auto got = describe_schedule(std::move(predecoded.nodes),
                                     std::move(predecoded.edges), async, R);
  const auto bulk = describe_schedule(std::move(bulk_only.nodes),
                                      std::move(bulk_only.edges), async, R);
  const auto want = describe_schedule(std::move(plain.nodes),
                                      std::move(plain.edges), async, R);
  // Whether @p d is a predecode_window node's entry.
  const auto of_stage = [](const variant_decoders &d) {
    return d.node.ends_with(".pre");
  };
  std::vector<variant_decoders> layers;
  std::vector<variant_decoders> stages;
  std::vector<variant_decoders> expected;
  for (const auto &d : got.decoders)
    (of_stage(d) ? stages : layers).push_back(d);
  for (const auto &d : want.decoders)
    expected.push_back({d.node + ".pre", d.variant,
                        d.variant.bulk() ? std::size_t{2} : std::size_t{1},
                        d.sha256});
  ASSERT_FALSE(want.windows.empty());
  EXPECT_EQ(got.windows, want.windows);
  EXPECT_EQ(layers, want.decoders);
  EXPECT_EQ(stages, expected);
  EXPECT_EQ(got.templates, want.templates);
  EXPECT_EQ(std::count_if(bulk.decoders.begin(), bulk.decoders.end(), of_stage),
            2);
  for (const auto &d : bulk.decoders)
    if (of_stage(d))
      EXPECT_TRUE(d.variant.bulk() && d.decoders == 2u) << d.node;
} // end - TEST(WindowedGraph, DescribesAPredecodedPatternAsThePattern)

// A predecoded layer's windows are in flight in either of its nodes, so a
// queue left to the graph is sized for the copies of both: with four of
// each, nine periods of five rounds, where four alone stay within the
// default 32.
TEST(WindowedGraph, QueueHoldsBothNodesOfAPredecodedLayer) {
  task_graph_options async;
  async.async_streaming = true;
  predecoded_pattern both({"P.A", "P.B"}, 4, 4);
  predecoded_pattern neither({}, 4, 4);
  EXPECT_EQ(both.build(async)->async_queue_capacity(), 45u);
  EXPECT_EQ(neither.build(async)->async_queue_capacity(), 32u);
}

// A layer names the stage before its node: its predecode_window node, which
// reads the layer's window port, or none. Only a decode_window node reads a
// stage, so a second predecode_window node behind the first is rejected.
TEST(WindowedGraph, ALayerNamesTheStageBeforeItsNode) {
  predecoded_pattern p({"P.B"});
  data_artifact_store store;
  task_graph_node_config mid;

  const auto layers = validate_window_topology(p.nodes, p.edges, store);
  ASSERT_EQ(layers.size(), 1u);
  const auto &of_ingest = layers.at("P.ingest");
  ASSERT_EQ(of_ingest.size(), 2u);
  EXPECT_EQ(of_ingest[0].node, "P.A");
  EXPECT_EQ(of_ingest[0].port, "A");
  EXPECT_TRUE(of_ingest[0].stages.empty());
  EXPECT_EQ(of_ingest[1].node, "P.B");
  EXPECT_EQ(of_ingest[1].port, "B");
  EXPECT_EQ(of_ingest[1].stages, (std::vector<std::string>{"P.B.pre"}));

  mid.id = "P.B.mid";
  mid.kind = "predecode_window";
  p.edge_into("P.B", "input").to_node = "P.B.mid";
  p.edges.push_back({"P.B.mid", "output", "P.B", "input"});
  p.nodes.push_back(std::move(mid));
  expect_error([&] { validate_window_topology(p.nodes, p.edges, store); },
               "from_topology: predecode_window node 'P.B.mid' is fed by "
               "'P.B.pre.output', which is not a window port of an ingest "
               "node");
} // end - TEST(WindowedGraph, ALayerNamesTheStageBeforeItsNode)

// A stage that is not a layer's last feeds the input of exactly one later
// stage at the same instance, the first reads an ingest window port, and
// only the first takes the layer's receives.
TEST(WindowedGraph, RejectsAMisplacedPredecodeWindow) {
  {
    predecoded_pattern p({"P.B"});
    p.node("P.B").node_params.insert("num_receives", std::size_t{2});
    expect_error([&] { p.build(); },
                 "from_topology: decode_window node 'P.B' is fed by "
                 "predecode_window node 'P.B.pre', so the first node of its "
                 "layer takes the layer's receives and its num_receives must "
                 "be 0; it is 2");
  }
  {
    predecoded_pattern p({"P.A"});
    p.edge_into("P.A.pre", "input").from_node = "P.sum";
    p.edge_into("P.A.pre", "input").from_output = "output";
    expect_error([&] { p.build(); },
                 "from_topology: predecode_window node 'P.A.pre' is fed by "
                 "'P.sum.output', which is not a window port of an ingest "
                 "node");
  }
  {
    predecoded_pattern p({"P.A"});
    p.edge_into("P.A", "input").from_node = "P.ingest";
    p.edge_into("P.A", "input").from_output = "A";
    expect_error([&] { p.build(); },
                 "from_topology: predecode_window node 'P.A.pre' must feed "
                 "the input of exactly one decode_window node; it feeds 0");
  }
  // A stage reads a window port, not itself.
  {
    predecoded_pattern p({"P.A"});
    p.edge_into("P.A", "input").from_node = "P.ingest";
    p.edge_into("P.A", "input").from_output = "A";
    p.edge_into("P.A.pre", "input").from_node = "P.A.pre";
    p.edge_into("P.A.pre", "input").from_output = "output";
    expect_error([&] { p.build(); },
                 "from_topology: predecode_window node 'P.A.pre' is fed by "
                 "'P.A.pre.output', which is not a window port of an ingest "
                 "node");
  }
  {
    predecoded_pattern p({"P.A"});
    p.edge_into("P.A", "input").index_offset = -1;
    expect_error([&] { p.build(); },
                 "has a nonzero index_offset: a window is fed by the same "
                 "instance of its predecode_window node");
  }
} // end - TEST(WindowedGraph, RejectsAMisplacedPredecodeWindow)

// The pattern's corrections, which get_obs_corrections() returns, never
// include the logical value; get_logical_measurements() returns the
// corrected logical value, null until FINAL and again once the shot is
// consumed. The logical output is last, pending until FINAL, and not a
// one-shot outcome.
TEST(WindowedGraph, PatternKeepsTheLogicalMeasurementsApart) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  const cudaqx::heterogeneous_map params{{"commit_rounds", std::size_t{2}},
                                         {"buffer_rounds", std::size_t{1}},
                                         {"gap_rounds", std::size_t{3}}};
  constexpr std::size_t R = 30;
  parallel_window_reference reference(spec, lowered_graph(spec, params), R,
                                      "single_error_lut");
  std::vector<task_graph_node_config> nodes;
  std::vector<std::uint8_t> measurements;
  std::vector<std::uint8_t> frame;
  std::vector<std::uint8_t> logical; ///< The corrected logical value
  const uint8_t *corrections = nullptr;

  nodes.push_back(pattern_node(spec, params, 1));
  auto graph =
      decoding_task_graph::from_topology(std::move(nodes), pattern_edges(), {});
  // A fault the frame corrects, so corrected and raw logical values differ.
  for (std::size_t c = 0; c < reference.model().h.size(); ++c) {
    measurements =
        memory_measurements(tmpl, R, detectors_of(reference.model(), c));
    frame = reference.decode(detectors_of(reference.model(), c)).frame;
    if (frame == std::vector<std::uint8_t>{1})
      break;
  }
  ASSERT_EQ(frame, std::vector<std::uint8_t>{1});
  logical = raw_logical(tmpl, R, measurements);
  logical.at(0) ^= 1;
  ASSERT_EQ(graph->output_names().size(), 1u);
  EXPECT_NE(graph->output_names()[0], "logical");
  EXPECT_EQ(graph->get_num_observables(), 1u);
  EXPECT_EQ(graph->get_num_logical_measurements(), 1u);

  // Mid-shot: no logical measurements, and the output says so.
  const auto readout = tmpl.measurement_offset(R - 1, R);
  graph->enqueue_syndrome(measurements.data(), readout, round_type::BULK);
  EXPECT_EQ(graph->get_logical_measurements(), nullptr);
  {
    const auto &result = graph->streaming_result();
    ASSERT_EQ(result.outputs.size(), 2u);
    EXPECT_EQ(result.outputs.back().name, "logical");
    EXPECT_EQ(result.outputs.back().value_offset, 1u);
    EXPECT_EQ(result.outputs.back().status,
              task_graph_streaming_status::pending);
    EXPECT_EQ(result.values.size(), 2u);
  }
  graph->enqueue_syndrome(measurements.data() + readout,
                          measurements.size() - readout, round_type::FINAL);
  corrections = graph->get_obs_corrections();
  EXPECT_EQ(std::vector<std::uint8_t>(corrections, corrections + 1), frame);
  EXPECT_EQ(logical_measurements(*graph), logical);
  {
    const auto &result = graph->streaming_result();
    EXPECT_EQ(result.status, task_graph_streaming_status::complete);
    EXPECT_EQ(result.outputs.back().status,
              task_graph_streaming_status::complete);
    EXPECT_EQ(result.outputs.back().coverage_end_round, R);
    EXPECT_EQ(result.values, (std::vector<std::uint8_t>{frame[0], logical[0]}));
  }
  graph->clear_corrections();
  EXPECT_EQ(graph->get_logical_measurements(), nullptr);

  // One-shot calls return the corrections alone.
  graph->reset_decoder();
  const auto outcomes = graph->run_all(measurement_results{measurements});
  ASSERT_EQ(outcomes.size(), 1u);
  EXPECT_EQ(outcomes[0].bits, frame);
  EXPECT_EQ(graph->run(measurement_results{measurements}).bits, frame);
} // end - TEST(WindowedGraph, PatternKeepsTheLogicalMeasurementsApart)

// Over mid_readout_spec, the pattern releases the mid-circuit readout
// mid-shot, once every correction that can flip it is committed, with its
// final value; the final readout is released only at FINAL. Synchronously,
// asynchronously, and with four copies of each layer.
TEST(WindowedGraph, PatternReleasesAMidCircuitReadoutMidShot) {
  auto spec = mid_readout_spec(5);
  spec.num_rounds.reset();
  const experiment_template tmpl(spec);
  const cudaqx::heterogeneous_map params{{"commit_rounds", std::size_t{2}},
                                         {"buffer_rounds", std::size_t{1}},
                                         {"gap_rounds", std::size_t{3}}};
  constexpr std::size_t R = 30;
  parallel_window_reference reference(spec, lowered_graph(spec, params), R,
                                      "single_error_lut");
  const auto &model = reference.model();
  const auto readout = tmpl.measurement_offset(R - 1, R);
  task_graph_options async;
  std::size_t flipped = 0; // shots whose mid-circuit value is flipped

  async.async_streaming = true;
  for (const auto &[options, copies] :
       {std::pair{task_graph_options{}, std::size_t{1}},
        std::pair{async, std::size_t{1}}, std::pair{async, std::size_t{4}}}) {
    SCOPED_TRACE(::testing::Message() << "async=" << options.async_streaming
                                      << " copies=" << copies);
    std::vector<task_graph_node_config> nodes;
    nodes.push_back(pattern_node(spec, params, copies));
    auto graph = decoding_task_graph::from_topology(std::move(nodes),
                                                    pattern_edges(), options);
    ASSERT_EQ(graph->get_num_logical_measurements(), 2u);
    for (std::size_t c = 0; c < model.h.size(); c += 3) {
      const auto detectors = detectors_of(model, c);
      const auto m = memory_measurements(tmpl, R, detectors);
      const auto frame = reference.decode(detectors).frame;
      const std::vector<std::uint8_t> want{
          static_cast<std::uint8_t>(m[tmpl.measurement_offset(2, R) + 1] ^
                                    frame.at(0)),
          static_cast<std::uint8_t>(m[readout] ^ m[readout + 2] ^ frame.at(1))};
      std::optional<std::size_t> released_at;
      flipped += frame[0];
      graph->reset_decoder();
      for (std::size_t r = 0; r < R; ++r) {
        const auto at = tmpl.measurement_offset(r, R);
        graph->enqueue_syndrome(
            m.data() + at, tmpl.measurement_offset(r + 1, R) - at,
            r + 1 == R ? round_type::FINAL : round_type::BULK);
        const auto *mid = graph->get_logical_measurements(0, 1);
        if (r + 1 < R)
          EXPECT_EQ(graph->get_logical_measurements(1, 1), nullptr);
        if (!mid) {
          EXPECT_FALSE(released_at) << "a released outcome was withdrawn";
          continue;
        }
        if (!released_at)
          released_at = r;
        EXPECT_EQ(*mid, want[0]) << "column " << c << ", round " << r;
      } // end - for(r)
      ASSERT_TRUE(released_at.has_value()) << "column " << c;
      EXPECT_LT(*released_at, R - 1)
          << "the mid-circuit readout waited for FINAL";
      EXPECT_EQ(logical_measurements(*graph), want) << "column " << c;
    } // end - for(c)
  } // end - for(options, copies)
  EXPECT_GT(flipped, 0u);
} // end - TEST(WindowedGraph, PatternReleasesAMidCircuitReadoutMidShot)

// A shot cancelled by reset_decoder() after its mid-circuit readout was
// released keeps nothing released: the next shot starts with every flag
// clear and releases its own values. Synchronously and asynchronously.
TEST(WindowedGraph, ACancelledShotKeepsNoRelease) {
  auto spec = mid_readout_spec(5);
  spec.num_rounds.reset();
  const experiment_template tmpl(spec);
  const cudaqx::heterogeneous_map params{{"commit_rounds", std::size_t{2}},
                                         {"buffer_rounds", std::size_t{1}},
                                         {"gap_rounds", std::size_t{3}}};
  constexpr std::size_t R = 30;
  parallel_window_reference reference(spec, lowered_graph(spec, params), R,
                                      "single_error_lut");
  const auto &model = reference.model();
  const auto readout = tmpl.measurement_offset(R - 1, R);
  const auto cancelled = memory_measurements(tmpl, R, detectors_of(model, 0));
  const auto detectors = detectors_of(model, 3);
  const auto m = memory_measurements(tmpl, R, detectors);
  const auto frame = reference.decode(detectors).frame;
  const std::vector<std::uint8_t> want{
      static_cast<std::uint8_t>(m[tmpl.measurement_offset(2, R) + 1] ^
                                frame.at(0)),
      static_cast<std::uint8_t>(m[readout] ^ m[readout + 2] ^ frame.at(1))};
  task_graph_options async;

  async.async_streaming = true;
  for (const auto &options : {task_graph_options{}, async}) {
    SCOPED_TRACE(options.async_streaming ? "async" : "sync");
    std::vector<task_graph_node_config> nodes;
    std::size_t r = 0;
    nodes.push_back(pattern_node(spec, params, 1));
    auto graph = decoding_task_graph::from_topology(std::move(nodes),
                                                    pattern_edges(), options);
    graph->reset_decoder();
    for (; r + 1 < R && !graph->get_logical_measurements(0, 1); ++r) {
      const auto at = tmpl.measurement_offset(r, R);
      graph->enqueue_syndrome(cancelled.data() + at,
                              tmpl.measurement_offset(r + 1, R) - at,
                              round_type::BULK);
    }
    ASSERT_LT(r + 1, R) << "the mid-circuit readout waited for FINAL";

    graph->reset_decoder();
    EXPECT_EQ(graph->get_logical_measurements(0, 1), nullptr);
    for (const auto released :
         graph->streaming_result().outputs.back().released)
      EXPECT_EQ(released, 0);
    for (r = 0; r < R; ++r) {
      const auto at = tmpl.measurement_offset(r, R);
      graph->enqueue_syndrome(
          m.data() + at, tmpl.measurement_offset(r + 1, R) - at,
          r + 1 == R ? round_type::FINAL : round_type::BULK);
      // The new shot's readout round, round 2, has not arrived yet.
      if (r < 2)
        EXPECT_EQ(graph->get_logical_measurements(0, 1), nullptr)
            << "round " << r;
    }
    EXPECT_EQ(logical_measurements(*graph), want);
  } // end - for(options)
} // end - TEST(WindowedGraph, ACancelledShotKeepsNoRelease)

// A shot started by clear_corrections() after FINAL, as a reset read starts
// one, releases nothing early: the consumed shot's coverage does not carry
// into it. Its mid-circuit readout waits for its own round, and every value
// is its own. Synchronously and asynchronously.
TEST(WindowedGraph, AShotAfterAConsumedOneReleasesOnItsOwn) {
  auto spec = mid_readout_spec(5);
  spec.num_rounds.reset();
  const experiment_template tmpl(spec);
  const cudaqx::heterogeneous_map params{{"commit_rounds", std::size_t{2}},
                                         {"buffer_rounds", std::size_t{1}},
                                         {"gap_rounds", std::size_t{3}}};
  constexpr std::size_t R = 30;
  parallel_window_reference reference(spec, lowered_graph(spec, params), R,
                                      "single_error_lut");
  const auto &model = reference.model();
  const auto readout = tmpl.measurement_offset(R - 1, R);
  const auto consumed = memory_measurements(tmpl, R, detectors_of(model, 0));
  const auto detectors = detectors_of(model, 3);
  const auto m = memory_measurements(tmpl, R, detectors);
  const auto frame = reference.decode(detectors).frame;
  const std::vector<std::uint8_t> want{
      static_cast<std::uint8_t>(m[tmpl.measurement_offset(2, R) + 1] ^
                                frame.at(0)),
      static_cast<std::uint8_t>(m[readout] ^ m[readout + 2] ^ frame.at(1))};
  task_graph_options async;
  const auto stream = [&](decoding_task_graph &graph,
                          const std::vector<std::uint8_t> &shot,
                          std::size_t r) {
    const auto at = tmpl.measurement_offset(r, R);
    graph.enqueue_syndrome(shot.data() + at,
                           tmpl.measurement_offset(r + 1, R) - at,
                           r + 1 == R ? round_type::FINAL : round_type::BULK);
  };

  async.async_streaming = true;
  for (const auto &options : {task_graph_options{}, async}) {
    SCOPED_TRACE(options.async_streaming ? "async" : "sync");
    std::vector<task_graph_node_config> nodes;
    nodes.push_back(pattern_node(spec, params, 1));
    auto graph = decoding_task_graph::from_topology(std::move(nodes),
                                                    pattern_edges(), options);
    graph->reset_decoder();
    for (std::size_t r = 0; r < R; ++r)
      stream(*graph, consumed, r);
    ASSERT_NE(graph->get_logical_measurements(), nullptr);
    graph->clear_corrections();
    for (std::size_t r = 0; r < R; ++r) {
      stream(*graph, m, r);
      // The new shot's readout round, round 2, has not arrived yet.
      if (r < 2)
        EXPECT_EQ(graph->get_logical_measurements(0, 1), nullptr)
            << "round " << r;
    }
    EXPECT_EQ(logical_measurements(*graph), want);
  } // end - for(options)
} // end - TEST(WindowedGraph, AShotAfterAConsumedOneReleasesOnItsOwn)

// A failed shot keeps nothing released, even what it released before
// failing: its logical measurements are not final. A FINAL record that ends
// the shot mid-round fails it after the mid-circuit readout is released.
TEST(WindowedGraph, AFailedShotKeepsNoRelease) {
  auto spec = mid_readout_spec(5);
  spec.num_rounds.reset();
  const experiment_template tmpl(spec);
  const cudaqx::heterogeneous_map params{{"commit_rounds", std::size_t{2}},
                                         {"buffer_rounds", std::size_t{1}},
                                         {"gap_rounds", std::size_t{3}}};
  constexpr std::size_t R = 30;
  const std::vector<std::uint8_t> round(
      tmpl.measurement_offset(1, R) - tmpl.measurement_offset(0, R), 0);
  std::vector<task_graph_node_config> nodes;
  std::size_t r = 0;

  nodes.push_back(pattern_node(spec, params, 1));
  auto graph =
      decoding_task_graph::from_topology(std::move(nodes), pattern_edges(), {});
  graph->reset_decoder();
  for (; r + 1 < R && !graph->get_logical_measurements(0, 1); ++r)
    graph->enqueue_syndrome(round.data(), round.size(), round_type::BULK);
  ASSERT_LT(r + 1, R) << "the mid-circuit readout waited for FINAL";
  EXPECT_ANY_THROW(graph->enqueue_syndrome(round.data(), 1, round_type::FINAL));
  ASSERT_EQ(graph->streaming_result().status,
            task_graph_streaming_status::failed);
  for (const auto released : graph->streaming_result().outputs.back().released)
    EXPECT_EQ(released, 0);
  graph->clear_corrections();
  EXPECT_EQ(graph->get_logical_measurements(0, 1), nullptr);
}

// The logical output is the one whose sink edge names it: a node called
// `logical`, wired to output under its own name, is a correction output.
TEST(WindowedGraph, ANodeNamedLogicalIsACorrectionOutput) {
  const auto g = sliding_graph(2, 5);
  std::vector<task_graph_node_config> nodes(2);

  nodes[0].id = "ingest";
  nodes[0].kind = "ingest";
  nodes[0].dem = wide_readout_spec();
  nodes[0].windows = {{"logical", g.layers.at(0).request, ""}};
  nodes[1].id = "logical";
  nodes[1].kind = "decode_window";
  nodes[1].decoder_type = "single_error_lut";
  nodes[1].node_params.insert("num_receives", std::size_t{1});
  auto graph = decoding_task_graph::from_topology(
      std::move(nodes),
      {{"measurements", "output", "ingest", "input"},
       {"ingest", "logical", "logical", "input"},
       {"logical", "forward", "logical", "receive_0", -1},
       {"logical", "output", "output", "input"}},
      {});
  EXPECT_EQ(graph->output_names(), std::vector<std::string>{"logical"});
  EXPECT_EQ(graph->get_num_logical_measurements(), 0u);
  expect_graph_streams(*graph, g, 0);
}

// A graph with a logical output refuses clear_corrections() until FINAL ends
// the shot; a graph without one still consumes mid-shot.
TEST(WindowedGraph, ALogicalShotIsConsumedOnlyOnceItEnds) {
  const cudaqx::heterogeneous_map params{{"commit_rounds", std::size_t{2}},
                                         {"buffer_rounds", std::size_t{1}},
                                         {"gap_rounds", std::size_t{3}}};
  constexpr std::size_t R = 20;
  for (const bool readout : {true, false}) {
    SCOPED_TRACE(readout ? "logical output" : "corrections alone");
    const auto spec =
        readout ? wide_readout_spec() : with_readout(wide_readout_spec(), {});
    const experiment_template tmpl(spec);
    const std::vector<std::uint8_t> m(tmpl.measurement_offset(R, R), 0);
    const auto last = tmpl.measurement_offset(R - 1, R);
    std::vector<task_graph_node_config> nodes;
    nodes.push_back(pattern_node(spec, params, 1));
    auto graph = decoding_task_graph::from_topology(std::move(nodes),
                                                    pattern_edges(), {});
    graph->enqueue_syndrome(m.data(), last, round_type::BULK);
    if (!readout) {
      EXPECT_NO_THROW(graph->clear_corrections());
      continue;
    }
    expect_throw<std::logic_error>([&] { graph->clear_corrections(); },
                                   "the shot has not ended");
    graph->enqueue_syndrome(m.data() + last, m.size() - last,
                            round_type::FINAL);
    EXPECT_NE(graph->get_logical_measurements(), nullptr);
    EXPECT_NO_THROW(graph->clear_corrections());
    EXPECT_EQ(graph->get_logical_measurements(), nullptr);
  } // end - for(readout)
} // end - TEST(WindowedGraph, ALogicalShotIsConsumedOnlyOnceItEnds)

// Over a template without a readout map, the pattern has no logical output,
// and asking for its logical measurements is refused.
TEST(WindowedGraph, PatternWithoutAReadoutMapHasNoLogicalOutput) {
  const auto spec = with_readout(wide_readout_spec(), {});
  const cudaqx::heterogeneous_map params{{"commit_rounds", std::size_t{2}},
                                         {"buffer_rounds", std::size_t{1}},
                                         {"gap_rounds", std::size_t{3}}};
  std::vector<task_graph_node_config> nodes;

  nodes.push_back(pattern_node(spec, params, 1));
  auto graph =
      decoding_task_graph::from_topology(std::move(nodes), pattern_edges(), {});
  EXPECT_EQ(graph->get_num_logical_measurements(), 0u);
  EXPECT_EQ(graph->streaming_result().outputs.size(), 1u);
  expect_throw<std::logic_error>(
      [&] { graph->get_logical_measurements(); },
      "get_logical_measurements: the graph has no logical output");
  expect_graph_streams(*graph, lowered_graph(spec, params), 0);
}

// Over a template with a readout map, `output` must be set:
// corrections_and_logical wires the logical output, which refuses a mid-shot
// clear_corrections(); corrections returns corrections alone, which may be
// consumed mid-shot. corrections_and_logical needs a readout map, and
// corrected_logical is refused, pointing at the logical output.
TEST(WindowedGraph, PatternOutputChoosesTheLogicalOutput) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  constexpr std::size_t R = 10;
  const std::vector<std::uint8_t> round(
      tmpl.measurement_offset(1, R) - tmpl.measurement_offset(0, R), 0);
  cudaqx::heterogeneous_map params{{"commit_rounds", std::size_t{2}},
                                   {"buffer_rounds", std::size_t{1}},
                                   {"gap_rounds", std::size_t{3}}};
  std::vector<task_graph_node_config> nodes;
  const auto build = [&](const dem_chunks_spec &dem) {
    nodes.clear();
    nodes.push_back(pattern_node(dem, params, 1));
    return decoding_task_graph::from_topology(std::move(nodes), pattern_edges(),
                                              {});
  };
  const auto mid_shot = [&](decoding_task_graph &graph) {
    graph.reset_decoder();
    for (std::size_t r = 0; r < 3; ++r)
      graph.enqueue_syndrome(round.data(), round.size(), round_type::BULK);
  };

  // Unset, as pattern_node() would not leave it.
  nodes.push_back(pattern_node(arbitrary_memory_spec(5), params, 1));
  nodes.back().dem = spec;
  expect_throw<std::invalid_argument>(
      [&] {
        decoding_task_graph::from_topology(std::move(nodes), pattern_edges(),
                                           {});
      },
      "has a readout map (m2o_sparse), so it needs `output`");

  params.insert("output", std::string("corrections_and_logical"));
  auto wired = build(spec);
  EXPECT_EQ(wired->get_num_logical_measurements(), 1u);
  mid_shot(*wired);
  EXPECT_THROW(wired->clear_corrections(), std::logic_error);
  expect_throw<std::invalid_argument>(
      [&] { build(arbitrary_memory_spec(5)); },
      "no phase of its template has m2o_sparse");

  params.insert("output", std::string("corrections"));
  auto graph = build(spec);
  EXPECT_EQ(graph->get_num_logical_measurements(), 0u);
  expect_graph_streams(*graph, lowered_graph(spec, params), 0);
  mid_shot(*graph);
  EXPECT_NO_THROW(graph->clear_corrections());

  params.insert("output", std::string("corrected_logical"));
  expect_throw<std::runtime_error>([&] { build(spec); },
                                   "output: corrected_logical is replaced by "
                                   "output: corrections_and_logical");
} // end - TEST(WindowedGraph, PatternOutputChoosesTheLogicalOutput)

// A hand-written windowed graph wires its own logical output (a sliding
// window XORed with a logical_readout node), under any name, and streams as
// the reference decodes.
TEST(WindowedGraph, StreamsAHandWiredLogicalOutput) {
  const auto g = sliding_graph(2, 5);
  std::vector<task_graph_node_config> nodes(4);
  task_graph_options async;
  async.async_streaming = true;

  nodes[0].id = "ingest";
  nodes[0].kind = "ingest";
  nodes[0].dem = wide_readout_spec();
  nodes[0].windows = {{"W", g.layers.at(0).request, ""}};
  nodes[1].id = "W";
  nodes[1].kind = "decode_window";
  nodes[1].decoder_type = "single_error_lut";
  nodes[1].node_params.insert("num_receives", std::size_t{1});
  nodes[2].id = "R";
  nodes[2].kind = "logical_readout";
  nodes[2].dem = wide_readout_spec();
  nodes[3].id = "L";
  nodes[3].kind = "xor";
  for (const auto &[name, options] :
       std::vector<std::pair<std::string, task_graph_options>>{
           {"logical", {}}, {"logical", async}, {"measured", {}}}) {
    std::vector<task_graph_node_config> copies;
    for (const auto &node : nodes) {
      auto &copy = copies.emplace_back();
      copy.id = node.id;
      copy.kind = node.kind;
      copy.dem = node.dem;
      copy.windows = node.windows;
      copy.decoder_type = node.decoder_type;
      copy.node_params = node.node_params;
    }
    auto graph = decoding_task_graph::from_topology(
        std::move(copies),
        {{"measurements", "output", "ingest", "input"},
         {"measurements", "output", "R", "input"},
         {"ingest", "W", "W", "input"},
         {"W", "forward", "W", "receive_0", -1},
         {"W", "output", "L", "a"},
         {"R", "output", "L", "b"},
         {"W", "output", "output", "corrections"},
         {"L", "output", "output", name}},
        options);
    SCOPED_TRACE(name + (options.async_streaming ? " async" : " sync"));
    EXPECT_EQ(graph->output_names(), std::vector<std::string>{"corrections"});
    ASSERT_EQ(graph->get_num_logical_measurements(), 1u);
    expect_graph_streams(*graph, g, 0);
  }
} // end - TEST(WindowedGraph, StreamsAHandWiredLogicalOutput)

// Building checks the logical output, the one a logical_readout node
// reaches: one readout, reaching one output, beside a correction output (to
// stream, one carrying the corrections it applies); an output reached by no
// readout carries corrections, whatever its name; a readout reaching no
// output warns; and a logical_readout node needs dem_chunks.
TEST(WindowedGraph, ChecksTheLogicalOutputWhenBuilt) {
  namespace logging = cudaq::qec::detail;
  std::mutex mutex;
  const auto spec = wide_readout_spec();
  const cudaqx::heterogeneous_map params{
      {"commit_rounds", std::size_t{2}},
      {"buffer_rounds", std::size_t{1}},
      {"gap_rounds", std::size_t{3}},
      {"output", std::string("corrections")}};
  // The pattern, wiring no logical output of its own, logical_readout nodes
  // R and S, given dem_chunks or else flat matrices, and @p edges past the
  // pattern's.
  const auto build = [&](std::vector<task_graph_edge> edges,
                         bool readout_dem = true) {
    std::vector<task_graph_node_config> nodes;
    auto all = pattern_edges();
    nodes.push_back(pattern_node(spec, params, 1));
    for (const std::string id : {"R", "S"}) {
      auto &readout = nodes.emplace_back();
      readout.id = id;
      readout.kind = "logical_readout";
      if (readout_dem) {
        readout.dem = spec;
      } else {
        readout.d_sparse = {{0}};
        readout.o_sparse = {{0}};
      }
      all.push_back({"measurements", "output", id, "input"});
    }
    all.insert(all.end(), edges.begin(), edges.end());
    return decoding_task_graph::from_topology(std::move(nodes), all, {});
  };

  // R and S reach no output, so they warn, and the graph has no logical one.
  std::vector<std::string> warnings;
  logging::forwarder_config config;
  config.callback = [&](logging::forwarded_log_record &&record) {
    std::lock_guard<std::mutex> lock(mutex);
    if (record.level == logging::log_level::warn &&
        record.message.find("reaches no output") != std::string::npos)
      warnings.push_back(record.message);
  };
  logging::set_forwarder(std::move(config));
  auto plain = build({{"P", "output", "output", "logical"}});
  logging::flush_logs();
  logging::clear_forwarder();
  EXPECT_EQ(plain->output_names(),
            (std::vector<std::string>{"P.sum", "logical"}));
  EXPECT_EQ(plain->get_num_logical_measurements(), 0u);
  EXPECT_EQ(warnings,
            (std::vector<std::string>{
                "decoding_task_graph: node 'R' reads the logical value but "
                "reaches no output, so it runs for nothing",
                "decoding_task_graph: node 'S' reads the logical value but "
                "reaches no output, so it runs for nothing"}));
  auto raw = build({{"R", "output", "output", "raw"}});
  EXPECT_EQ(raw->output_names(), std::vector<std::string>{"P.sum"});
  EXPECT_EQ(raw->get_num_logical_measurements(), 1u);
  EXPECT_NE(raw->streaming_incompatibility_reason().find(
                "graph output 'raw' is reached by no streaming node but its "
                "logical_readout node"),
            std::string::npos)
      << raw->streaming_incompatibility_reason();

  expect_error(
      [&] {
        build({{"R", "output", "output", "logical"},
               {"R", "output", "output", "raw"}});
      },
      "node 'R' reads the logical value into outputs 'logical' and 'raw'; a "
      "graph has one logical output");
  expect_error(
      [&] {
        build({{"R", "output", "output", "logical"},
               {"R", "output", "output", "logical"}});
      },
      "node 'R' reads the logical value into output 'logical' by two edges; "
      "a graph has one logical output");
  // The corrections the logical output applies must also reach a correction
  // output, here P's, which only reaches the logical one through L. Only
  // streaming serves the logical output, so the graph builds but cannot
  // stream.
  {
    std::vector<task_graph_node_config> nodes;
    nodes.push_back(pattern_node(spec, params, 1));
    nodes.push_back(pattern_node(spec, params, 1));
    nodes.back().id = "Q";
    auto &readout = nodes.emplace_back();
    readout.id = "R";
    readout.kind = "logical_readout";
    readout.dem = spec;
    auto &combine = nodes.emplace_back();
    combine.id = "L";
    combine.kind = "xor";
    const auto unreturned = decoding_task_graph::from_topology(
        std::move(nodes),
        {{"measurements", "output", "P", "input"},
         {"measurements", "output", "Q", "input"},
         {"measurements", "output", "R", "input"},
         {"P", "output", "L", "a"},
         {"R", "output", "L", "b"},
         {"L", "output", "output", "logical"},
         {"Q", "output", "output", "corrections"}},
        {});
    EXPECT_FALSE(unreturned->supports_streaming());
    EXPECT_NE(unreturned->streaming_incompatibility_reason().find(
                  "graph output 'logical' applies the corrections of node "
                  "'P."),
              std::string::npos)
        << unreturned->streaming_incompatibility_reason();
  }
  expect_error(
      [&] {
        build({{"R", "output", "output", "logical"},
               {"S", "output", "output", "raw"}});
      },
      "nodes 'R' and 'S' both read the logical value");
  // A pattern wiring its own readout beside a hand-wired one, whatever the
  // latter's output is called.
  expect_error(
      [&] {
        std::vector<task_graph_node_config> nodes;
        nodes.push_back(pattern_node(spec, {{"commit_rounds", std::size_t{2}},
                                            {"buffer_rounds", std::size_t{1}},
                                            {"gap_rounds", std::size_t{3}}}));
        auto &readout = nodes.emplace_back();
        readout.id = "R";
        readout.kind = "logical_readout";
        readout.dem = spec;
        auto edges = pattern_edges();
        edges.push_back({"measurements", "output", "R", "input"});
        edges.push_back({"R", "output", "output", "measured"});
        decoding_task_graph::from_topology(std::move(nodes), edges, {});
      },
      "nodes 'P.readout' and 'R' both read the logical value",
      "a parallel_window with output: corrections_and_logical wires its own");
  expect_error(
      [&] {
        std::vector<task_graph_node_config> nodes;
        auto &readout = nodes.emplace_back();
        readout.id = "R";
        readout.kind = "logical_readout";
        readout.dem = spec;
        decoding_task_graph::from_topology(
            std::move(nodes),
            {{"measurements", "output", "R", "input"},
             {"R", "output", "output", "measured"}},
            {});
      },
      "output 'measured' is the graph's only output");
  expect_error(
      [&] { build({{"R", "output", "output", "logical"}}, false); },
      "node 'R': a logical_readout node reads its template from dem_chunks");
} // end - TEST(WindowedGraph, ChecksTheLogicalOutputWhenBuilt)

// Records of 1000 rounds, each completing many interleaved A and B windows,
// stream as the reference decodes them with layout @p commit and @p buffer:
// synchronous or asynchronous, with a fixed or an open shot length.
static void expect_large_records_stream(std::size_t commit,
                                        std::size_t buffer) {
  constexpr std::size_t rounds = 1001;
  auto spec = wide_readout_spec();
  spec.num_rounds = rounds;
  const experiment_template tmpl(spec);
  const cudaqx::heterogeneous_map params{{"commit_rounds", commit},
                                         {"buffer_rounds", buffer}};
  parallel_window_reference reference(spec, lowered_graph(spec, params), rounds,
                                      "single_error_lut");
  std::vector<std::uint8_t> detectors(reference.model().row.back(), 0);
  // Nonzero corrections from separated A-prefix, B-bulk and A-terminal cores.
  for (const auto round : {0u, 41u, 997u}) {
    const auto flipped = detectors_of(reference.model(), rep5_checks * round);
    for (std::size_t i = 0; i < detectors.size(); ++i)
      detectors[i] ^= flipped[i];
  }
  const auto measurements = memory_measurements(tmpl, rounds, detectors);
  const auto expected = reference.decode(detectors).frame;
  ASSERT_EQ(expected, std::vector<std::uint8_t>{1});
  const auto readout = tmpl.measurement_offset(rounds - 1, rounds);
  const auto logical = raw_logical(tmpl, rounds, measurements);
  for (const bool open : {false, true})
    for (const bool asynchronous : {false, true})
      for (const std::size_t copies : {1u, 4u}) {
        if (!asynchronous && copies != 1)
          continue;
        SCOPED_TRACE(::testing::Message()
                     << "open=" << open << " async=" << asynchronous
                     << " copies=" << copies);
        auto configured = spec;
        if (open)
          configured.num_rounds.reset();
        std::vector<task_graph_node_config> nodes;
        nodes.push_back(pattern_node(configured, params, copies));
        auto edges = pattern_edges();
        edges.push_back({"P", "output", "output", "copy"});
        task_graph_options options;
        options.async_streaming = asynchronous;
        options.async_num_workers = 2 * copies;
        options.async_queue_capacity = 2;
        auto graph = decoding_task_graph::from_topology(
            std::move(nodes), std::move(edges), options);
        // Reuse the same deployment and record contexts across packet sizes
        // and epochs; the large record contains 1,000 regular rounds.
        for (const std::size_t packet_rounds : {7u, 1000u, 7u, 1000u}) {
          SCOPED_TRACE(packet_rounds);
          graph->reset_decoder();
          const auto packet = packet_rounds * rep5_checks;
          for (std::size_t at = 0; at < readout; at += packet)
            graph->enqueue_syndrome(measurements.data() + at,
                                    std::min(packet, readout - at),
                                    round_type::BULK);
          graph->enqueue_syndrome(measurements.data() + readout,
                                  measurements.size() - readout,
                                  round_type::FINAL);
          const auto result = graph->streaming_result();
          ASSERT_EQ(result.status, task_graph_streaming_status::complete)
              << result.error;
          // The two correction outputs, then the logical one.
          ASSERT_EQ(result.outputs.size(), 3);
          EXPECT_EQ(result.values,
                    (std::vector<std::uint8_t>{
                        expected[0], expected[0],
                        static_cast<std::uint8_t>(expected[0] ^ logical[0])}));
          for (const auto &sink : result.outputs) {
            EXPECT_EQ(sink.coverage_begin_round, 0);
            EXPECT_EQ(sink.coverage_end_round, rounds);
          }
        }
      } // end - for(copies)
} // end - expect_large_records_stream()

// A record can contain many interleaved A/B commits. Retiring every A delta
// before the B deltas must not make the bounded output stager grow with it.
TEST(WindowedGraph, LargeRecordsRetireInterleavedLayersInRoundOrder) {
  expect_large_records_stream(4, 2);
}

// The executor takes a long record in records of one ingest chunk, a period
// of rounds of the widest round, the readout's 5 measurements. With commit 3
// and buffer 1 a chunk is 25 bytes, which cuts 4-measurement rounds, as a
// node metering its own chunks accepts.
TEST(WindowedGraph, LargeRecordsCutMidRoundStream) {
  expect_large_records_stream(3, 1);
}

// describe_schedule() of the pattern's topology lists exactly the
// reference's windows at every shot length up to 30: each instance's node,
// k, rounds, zones, ports and dependencies. Each node builds a decoder per
// copy for the bulk variant, one copy synchronously and four with
// max_in_flight 4 asynchronously, and one for each prefix or terminal
// variant, which its copies share. Each variant's and the template's sha256
// is the one a store built from the same template and requests records, and
// distinct variants have distinct hashes. A topology without windows lists
// none.
TEST(WindowedGraph, DescribesItsSchedule) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  const cudaqx::heterogeneous_map params{
      {"commit_rounds", std::size_t{2}},
      {"buffer_rounds", std::size_t{1}},
      {"gap_rounds", std::size_t{3}},
      {"output", std::string("corrections")}};
  const auto g = lowered_graph(spec, params);
  data_artifact_store store; // the same template and requests, held apart
  const auto context = store.add_template(spec);
  task_graph_options async;
  const auto recorded = [&](const std::string &kind,
                            const std::string &sha256) {
    return std::any_of(store.records().begin(), store.records().end(),
                       [&](const data_artifact_record &r) {
                         return r.kind == kind && r.sha256 == sha256;
                       });
  };
  for (const auto &layer : g.layers)
    store.add_windows(context, layer.request);
  async.async_streaming = true;
  for (const auto &[options, copies] :
       {std::pair{task_graph_options{}, std::size_t{1}},
        std::pair{async, std::size_t{4}}}) {
    SCOPED_TRACE(std::to_string(copies) + " copies");
    for (auto R = tmpl.min_rounds(); R <= 30; ++R) {
      SCOPED_TRACE("R=" + std::to_string(R));
      const parallel_window_reference reference(spec, g, R, "single_error_lut");
      std::vector<task_graph_node_config> nodes;
      nodes.push_back(pattern_node(spec, params, copies));
      const auto schedule =
          describe_schedule(std::move(nodes), pattern_edges(), options, R);
      std::set<std::pair<std::string, variant_key>> variants;
      EXPECT_EQ(schedule.num_rounds, R);
      ASSERT_EQ(schedule.windows.size(), reference.windows().size());
      for (const auto &rw : reference.windows()) {
        const auto w =
            std::find_if(schedule.windows.begin(), schedule.windows.end(),
                         [&](const scheduled_window &s) {
                           return s.node == "P." + rw.node && s.k == rw.k;
                         });
        ASSERT_NE(w, schedule.windows.end()) << rw.node << "[" << rw.k << "]";
        EXPECT_EQ(w->rounds, rw.rounds);
        EXPECT_EQ(w->commit, rw.commit);
        EXPECT_EQ(w->buffers, rw.buffers);
        EXPECT_EQ(w->input.exists, rw.input_exists);
        EXPECT_EQ(w->output.exists, rw.output_exists);
        ASSERT_EQ(w->inputs.size(), rw.inputs.size());
        for (std::size_t i = 0; i < rw.inputs.size(); ++i) {
          EXPECT_EQ(w->inputs[i].from_node, "P." + rw.inputs[i].from_node);
          EXPECT_EQ(w->inputs[i].k, rw.inputs[i].k);
          EXPECT_EQ(w->inputs[i].to_input, rw.inputs[i].to_input);
          EXPECT_EQ(w->inputs[i].exists, rw.inputs[i].exists);
        }
        variants.insert({w->node, w->variant});
      }
      ASSERT_EQ(schedule.decoders.size(), variants.size());
      std::set<std::string> hashes;
      for (const auto &d : schedule.decoders) {
        const auto &layer = d.node == "P.A" ? g.layers[0] : g.layers[1];
        EXPECT_TRUE(variants.count({d.node, d.variant})) << d.node;
        EXPECT_EQ(d.decoders, d.variant.bulk() ? copies : 1u) << d.node;
        EXPECT_EQ(d.sha256,
                  store.window_sha256(*context, layer.request, d.variant));
        EXPECT_TRUE(recorded("window", d.sha256)) << d.node;
        hashes.insert(d.sha256);
      }
      EXPECT_EQ(hashes.size(), schedule.decoders.size());
      ASSERT_EQ(schedule.templates.size(), 1u);
      EXPECT_EQ(schedule.templates.at("P.ingest"),
                store.template_sha256(*context));
      EXPECT_TRUE(recorded("dem_chunks", schedule.templates.at("P.ingest")));
      EXPECT_EQ(
          schedule.unfinalized_rows,
          (std::map<std::string, std::vector<std::size_t>>{{"P.ingest", {}}}));
    } // end - for(R)
  } // end - for(options, copies)
  std::vector<task_graph_node_config> plain(2);
  plain[0].id = "A";
  plain[0].kind = "xor";
  plain[1].id = "B";
  plain[1].kind = "xor";
  EXPECT_TRUE(describe_schedule(std::move(plain),
                                {{"measurements", "output", "A", "a"},
                                 {"measurements", "output", "A", "b"},
                                 {"A", "output", "B", "a"},
                                 {"A", "output", "B", "b"},
                                 {"B", "output", "output", "input"}},
                                {}, 10)
                  .windows.empty());
} // end - TEST(WindowedGraph, DescribesItsSchedule)

namespace {

// A guard window W over wide_readout_spec(), written by hand: ingest's one
// layer feeds W, with no edge between W's windows, and @p max_in_flight
// copies of W.
std::vector<task_graph_node_config> guard_nodes(const window_request &request,
                                                std::size_t max_in_flight = 1) {
  std::vector<task_graph_node_config> nodes(2);
  nodes[0].id = "ingest";
  nodes[0].kind = "ingest";
  nodes[0].dem = wide_readout_spec();
  nodes[0].windows = {{"W", request, ""}};
  nodes[1].id = "W";
  nodes[1].kind = "decode_window";
  nodes[1].decoder_type = "single_error_lut";
  nodes[1].max_in_flight = max_in_flight;
  return nodes;
}

std::vector<task_graph_edge> guard_edges() {
  return {{"measurements", "output", "ingest", "input"},
          {"ingest", "W", "W", "input"},
          {"W", "output", "output", "input"}};
}

// The warnings about unchecked seams that building @p nodes logs.
std::vector<std::string>
unchecked_seam_warnings(std::vector<task_graph_node_config> nodes,
                        const std::vector<task_graph_edge> &edges) {
  namespace logging = cudaq::qec::detail;
  std::mutex mutex;
  std::vector<std::string> warnings;
  logging::forwarder_config config;
  config.callback = [&](logging::forwarded_log_record &&record) {
    std::lock_guard<std::mutex> lock(mutex);
    if (record.level == logging::log_level::warn &&
        record.message.find("unchecked_seams") != std::string::npos)
      warnings.push_back(record.message);
  };
  logging::set_forwarder(std::move(config));
  decoding_task_graph::from_topology(std::move(nodes), edges);
  logging::flush_logs();
  logging::clear_forwarder();
  return warnings;
}

} // namespace

// A guard layout builds once its seams are unchecked, and is refused as
// exact, naming the row without a finalizer.
TEST(WindowedGraph, BuildsAGuardLayoutOnlyWithUncheckedSeams) {
  auto exact = guard(2, 1, 1);
  exact.soundness = soundness_class::exact;
  EXPECT_NO_THROW(decoding_task_graph::from_topology(
      guard_nodes(guard(2, 1, 1)), guard_edges()));
  expect_error(
      [&] {
        decoding_task_graph::from_topology(guard_nodes(exact), guard_edges());
      },
      "F1: row", "has no finalizer; held by W[");
}

// The schedule lists the rows no window finalizes: every row of the first
// round of each commit zone but W[0]'s, where W[k-1]'s trailing buffer and
// W[k]'s lead buffer meet.
TEST(WindowedGraph, DescribesTheRowsItLeavesUnfinalized) {
  const experiment_template tmpl(wide_readout_spec());
  for (auto R = tmpl.min_rounds(); R <= 20; ++R) {
    SCOPED_TRACE("R=" + std::to_string(R));
    std::vector<std::size_t> expected;
    for (std::size_t q = 2; q < R; q += 2)
      for (auto row = tmpl.row_offset(q, R); row < tmpl.row_offset(q + 1, R);
           ++row)
        expected.push_back(row);
    const auto schedule =
        describe_schedule(guard_nodes(guard(2, 1, 1)), guard_edges(), {}, R);
    EXPECT_EQ(schedule.unfinalized_rows,
              (std::map<std::string, std::vector<std::size_t>>{
                  {"ingest", expected}}));
  }
}

// Building a graph with an unchecked layer warns, naming its ingest node and
// layer, how many rows of its longest probe shot no window finalizes: the
// rows of rounds 2, 4, ..., 12 of 13 rounds, 4 rows a round. A graph with
// only exact layers does not warn.
TEST(WindowedGraph, WarnsOfTheRowsItLeavesUnchecked) {
  std::vector<task_graph_node_config> exact;
  exact.push_back(
      pattern_node(wide_readout_spec(), {{"commit_rounds", std::size_t{2}},
                                         {"buffer_rounds", std::size_t{1}},
                                         {"gap_rounds", std::size_t{3}}}));
  EXPECT_EQ(
      unchecked_seam_warnings(guard_nodes(guard(2, 1, 1)), guard_edges()),
      std::vector<std::string>{
          "task graph: ingest node 'ingest', unchecked_seams layers 'W': 24 "
          "of the 52 detector rows of the 13-round probe shot have no "
          "finalizer, so verify_residual does not cover the committed "
          "correction there"});
  EXPECT_TRUE(
      unchecked_seam_warnings(std::move(exact), pattern_edges()).empty());
}

// A guard window, whose windows decode apart, streams as the reference
// decodes it: synchronously, asynchronously, and with four copies of W
// decoding at once, in records of a round or of 5 measurements. Its open
// input takes boundary columns, or truncates the previous round's crossing
// faults, with no prior. Every shot's last window is cut short; an odd
// length cuts its commit zone too.
TEST(WindowedGraph, StreamsAGuardWindowAsTheReference) {
  task_graph_options async;
  async.async_streaming = true;
  const auto last =
      schedule_windows(
          std::make_shared<const experiment_template>(wide_readout_spec()),
          guard_graph(2, 1, 1).layers, {}, 21)
          .windows.back();
  EXPECT_EQ(last.rounds, (round_range{19, 21}));
  EXPECT_EQ(last.commit, (round_range{20, 21}));
  for (const bool truncate : {false, true}) {
    SCOPED_TRACE(truncate ? "truncate" : "columns");
    auto g = guard_graph(2, 1, 1);
    if (truncate)
      g.layers[0].request.input = {port_disposition::open, std::nullopt,
                                   input_boundary::truncate};
    for (const std::size_t record : {std::size_t{0}, std::size_t{5}}) {
      SCOPED_TRACE("record " + std::to_string(record));
      for (const auto &[options, copies] :
           {std::pair{task_graph_options{}, std::size_t{1}},
            std::pair{async, std::size_t{1}},
            std::pair{async, std::size_t{4}}}) {
        SCOPED_TRACE((options.async_streaming ? "async, " : "sync, ") +
                     std::to_string(copies) + " copies");
        expect_graph_streams(*decoding_task_graph::from_topology(
                                 guard_nodes(g.layers[0].request, copies),
                                 guard_edges(), options),
                             g, record);
      }
    } // end - for(record)
  } // end - for(truncate)
} // end - TEST(WindowedGraph, StreamsAGuardWindowAsTheReference)

// A shot's closure says whether every window's solution was checked and
// held: not_checked without verify_residual; closed with report when every
// solution satisfies its window, as a lookup table's single faults do; and
// open when one does not, as a blind decoder's on a shot with flips, which
// still completes. Graph and output agree.
class WindowedGraphClosure : public testing::TestWithParam<bool> {};

TEST_P(WindowedGraphClosure, ReportsTheShotsClosure) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  constexpr std::size_t R = 20;
  task_graph_options options;
  options.async_streaming = GetParam();
  const auto closure_of = [&](const std::string &verify,
                              const std::string &decoder,
                              const std::vector<std::uint8_t> &detectors) {
    cudaqx::heterogeneous_map params{{"commit_rounds", std::size_t{2}},
                                     {"buffer_rounds", std::size_t{1}},
                                     {"gap_rounds", std::size_t{3}},
                                     {"output", std::string("corrections")}};
    if (!verify.empty())
      params.insert("verify_residual", verify);
    std::vector<task_graph_node_config> nodes;
    nodes.push_back(pattern_node(spec, params, 1, decoder));
    auto graph = decoding_task_graph::from_topology(std::move(nodes),
                                                    pattern_edges(), options);
    stream_shot(*graph, memory_measurements(tmpl, R, detectors),
                graph->get_num_msyn_per_round());
    const auto &result = graph->streaming_result();
    EXPECT_EQ(result.status, task_graph_streaming_status::complete);
    EXPECT_EQ(result.outputs.at(0).closure, result.closure);
    return result.closure;
  };
  const parallel_window_reference reference(
      spec,
      lowered_graph(spec, {{"commit_rounds", std::size_t{2}},
                           {"buffer_rounds", std::size_t{1}},
                           {"gap_rounds", std::size_t{3}}}),
      R, "single_error_lut");
  const auto flips = detectors_of(reference.model(), 3);
  ASSERT_GT(std::count(flips.begin(), flips.end(), 1), 0);
  EXPECT_EQ(closure_of("", "single_error_lut", flips),
            task_graph_closure::not_checked);
  EXPECT_EQ(closure_of("none", "single_error_lut", flips),
            task_graph_closure::not_checked);
  EXPECT_EQ(closure_of("report", "single_error_lut", flips),
            task_graph_closure::closed);
  EXPECT_EQ(closure_of("report", "blind_decoder", flips),
            task_graph_closure::open);
  // A shot read and consumed hands the next one a closure of its own: a
  // blind decoder's quiet shot after an open one is closed.
  cudaqx::heterogeneous_map params{{"commit_rounds", std::size_t{2}},
                                   {"buffer_rounds", std::size_t{1}},
                                   {"gap_rounds", std::size_t{3}},
                                   {"output", std::string("corrections")},
                                   {"verify_residual", std::string("report")}};
  std::vector<task_graph_node_config> nodes;
  nodes.push_back(pattern_node(spec, params, 1, "blind_decoder"));
  auto graph = decoding_task_graph::from_topology(std::move(nodes),
                                                  pattern_edges(), options);
  const auto record = graph->get_num_msyn_per_round();
  const std::vector<std::uint8_t> quiet(flips.size(), 0);
  for (const auto &[detectors, want] :
       {std::pair{flips, task_graph_closure::open},
        std::pair{quiet, task_graph_closure::closed}}) {
    const auto m = memory_measurements(tmpl, R, detectors);
    for (std::size_t at = 0; at < m.size(); at += record) {
      const auto len = std::min(record, m.size() - at);
      graph->enqueue_syndrome(m.data() + at, len,
                              at + len == m.size() ? round_type::FINAL
                                                   : round_type::BULK);
    }
    EXPECT_EQ(graph->streaming_result().closure, want);
    graph->clear_corrections();
  }
} // end - TEST_P(WindowedGraphClosure, ReportsTheShotsClosure)

INSTANTIATE_TEST_SUITE_P(Executors, WindowedGraphClosure, testing::Bool());

// The one-shot paths run a windowed graph's shot through its stream: run,
// run_all, run_batch and run_async give the reference's frame for single
// faults at every shot length up to 24, synchronously and asynchronously
// with four copies, report that every window converged, and leave the
// graph reset for the next call or stream.
TEST(WindowedGraph, RunsOneShotsThroughItsStream) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  const cudaqx::heterogeneous_map params{
      {"commit_rounds", std::size_t{2}},
      {"buffer_rounds", std::size_t{1}},
      {"gap_rounds", std::size_t{3}},
      {"output", std::string("corrections")}};
  const auto g = lowered_graph(spec, params);
  task_graph_options async;
  async.async_streaming = true;
  for (const auto &[options, copies] :
       {std::pair{task_graph_options{}, std::size_t{1}},
        std::pair{async, std::size_t{4}}}) {
    SCOPED_TRACE(std::to_string(copies) + " copies");
    std::vector<task_graph_node_config> nodes;
    nodes.push_back(pattern_node(spec, params, copies));
    auto graph = decoding_task_graph::from_topology(std::move(nodes),
                                                    pattern_edges(), options);
    for (auto R = tmpl.min_rounds(); R <= 24; ++R) {
      SCOPED_TRACE("R=" + std::to_string(R));
      parallel_window_reference reference(spec, g, R, "single_error_lut");
      const auto &s = reference.model();
      std::vector<measurement_results> shots;
      std::vector<std::vector<std::uint8_t>> wants;
      for (std::size_t c = R % 7; c < s.h.size(); c += 7) {
        const auto detectors = detectors_of(s, c);
        const measurement_results m{memory_measurements(tmpl, R, detectors)};
        const auto want = reference.decode(detectors).frame;
        const auto run = graph->run(m);
        EXPECT_EQ(run.bits, want) << "column " << c;
        EXPECT_TRUE(run.converged);
        EXPECT_EQ(graph->run_all(m).at(0).bits, want) << "column " << c;
        EXPECT_EQ(graph->run_async(m).get().bits, want) << "column " << c;
        shots.push_back(m);
        wants.push_back(want);
      }
      const auto batch = graph->run_batch(shots);
      ASSERT_EQ(batch.size(), wants.size());
      for (std::size_t i = 0; i < batch.size(); ++i)
        EXPECT_EQ(batch[i].bits, wants[i]) << "shot " << i;
      EXPECT_EQ(graph->streaming_result().generation, 0u);
    } // end - for(R)
  } // end - for(options, copies)
} // end - TEST(WindowedGraph, RunsOneShotsThroughItsStream)

// A one-shot call refuses while a streaming shot is open, or while a
// completed shot is unread, rather than discard it, and runs once the
// shot is consumed or the graph reset. converged is false when a window's
// decoder did not converge.
TEST(WindowedGraph, OneShotsWaitForAnOpenShot) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  constexpr std::size_t R = 20;
  const cudaqx::heterogeneous_map params{
      {"commit_rounds", std::size_t{2}},
      {"buffer_rounds", std::size_t{1}},
      {"gap_rounds", std::size_t{3}},
      {"output", std::string("corrections")}};
  std::vector<task_graph_node_config> nodes;
  nodes.push_back(pattern_node(spec, params, 1, "blind_decoder"));
  auto graph =
      decoding_task_graph::from_topology(std::move(nodes), pattern_edges());
  const std::vector<std::uint8_t> quiet(tmpl.measurement_offset(R, R), 0);
  const measurement_results m{quiet};
  const auto refuses = [&] {
    try {
      graph->run(m);
      ADD_FAILURE() << "a one-shot call discarded an open shot";
    } catch (const std::logic_error &e) {
      EXPECT_NE(std::string(e.what()).find("shot in progress"),
                std::string::npos)
          << e.what();
    }
  };
  graph->enqueue_syndrome(quiet.data(), 1, round_type::BULK);
  refuses();
  graph->reset_decoder();
  EXPECT_TRUE(graph->run(m).converged);
  stream_shot(*graph, quiet, graph->get_num_msyn_per_round());
  refuses(); // complete, but not read and consumed
  graph->clear_corrections();
  blind_decoder::converges = false;
  EXPECT_FALSE(graph->run(m).converged);
  blind_decoder::converges = true;
} // end - TEST(WindowedGraph, OneShotsWaitForAnOpenShot)

// A decoder that counts its constructions and finds no fault.
class counted_decoder final : public decoder {
public:
  static inline std::atomic<std::size_t> built{0};

  counted_decoder(decoder_init inputs, decoder_output_request output)
      : decoder(inputs, output) {
    ++built;
  }

  decoder_result decode(const std::vector<float_t> &) override {
    decoder_result result;
    result.converged = true;
    result.result.assign(get_block_size(), 0.0);
    return result;
  }

  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      counted_decoder,
      static std::unique_ptr<decoder> create(
          decoder_init inputs, std::optional<decoder_output_request> output,
          const cudaqx::heterogeneous_map &) {
        return std::make_unique<counted_decoder>(
            std::move(inputs), output.value_or(decoder_output_request{
                                   decode_result_type::errors}));
      })
};
CUDAQ_EXT_PT_REGISTER_TYPE(counted_decoder)

// A node's copies share one core, with a slot per copy: each layer builds a
// bulk decoder per copy and one decoder for each prefix and terminal
// variant, not every variant's decoders per copy.
TEST(WindowedGraph, CopiesShareTheirPrefixAndTerminalDecoders) {
  const auto spec = wide_readout_spec();
  const cudaqx::heterogeneous_map params{
      {"commit_rounds", std::size_t{2}},
      {"buffer_rounds", std::size_t{1}},
      {"gap_rounds", std::size_t{3}},
      {"output", std::string("corrections")}};
  const auto g = lowered_graph(spec, params);
  data_artifact_store store;
  const auto context = store.add_template(spec);
  task_graph_options async;
  async.async_streaming = true;
  for (const std::size_t copies : {1, 4}) {
    SCOPED_TRACE(std::to_string(copies) + " copies");
    std::vector<task_graph_node_config> nodes;
    std::size_t want = 0; // bulk per copy, each other variant once
    for (const auto &layer : g.layers) {
      store.add_windows(context, layer.request);
      for (const auto &[key, window] :
           store.find_windows(*context, layer.request))
        want += key.bulk() ? copies : 1;
    }
    nodes.push_back(pattern_node(spec, params, copies, "counted_decoder"));
    counted_decoder::built = 0;
    const auto graph = decoding_task_graph::from_topology(
        std::move(nodes), pattern_edges(), async);
    EXPECT_EQ(counted_decoder::built.load(), want);
  }
}

// Join tables are preallocated for the most a record can publish: the
// pattern streamed in whole-round records, each readying several windows,
// with four copies of each layer, never grows one.
TEST(WindowedGraph, JoinTablesHoldWhatARecordPublishes) {
  namespace logging = cudaq::qec::detail;
  std::mutex mutex;
  std::vector<std::string> warnings;
  logging::forwarder_config config;
  task_graph_options async;
  config.callback = [&](logging::forwarded_log_record &&record) {
    std::lock_guard<std::mutex> lock(mutex);
    if (record.level == logging::log_level::warn)
      warnings.push_back(record.message);
  };
  async.async_streaming = true;
  logging::set_forwarder(std::move(config));
  EXPECT_NO_THROW(expect_pattern_streams(async, 4, 0));
  logging::flush_logs();
  logging::clear_forwarder();
  for (const auto &warning : warnings)
    EXPECT_EQ(warning.find("join table"), std::string::npos) << warning;
}

// The pattern P with @p copies of each layer, built asynchronously with
// @p workers, or the default pool when zero; returns the warnings about
// copies that cannot run concurrently and the graph's thread count.
static std::pair<std::vector<std::string>, std::size_t>
pooled_pattern_warnings(std::size_t copies, std::size_t workers) {
  namespace logging = cudaq::qec::detail;
  std::mutex mutex;
  std::vector<std::string> warnings;
  logging::forwarder_config config;
  task_graph_options options;
  std::vector<task_graph_node_config> nodes;
  const cudaqx::heterogeneous_map params{{"commit_rounds", std::size_t{4}},
                                         {"buffer_rounds", std::size_t{2}}};
  std::size_t threads = 0;
  config.callback = [&](logging::forwarded_log_record &&record) {
    std::lock_guard<std::mutex> lock(mutex);
    if (record.level == logging::log_level::warn &&
        record.message.find("never run concurrently") != std::string::npos)
      warnings.push_back(record.message);
  };
  options.async_streaming = true;
  if (workers != 0)
    options.async_num_workers = workers;
  nodes.push_back(pattern_node(wide_readout_spec(), params, copies));
  logging::set_forwarder(std::move(config));
  threads = decoding_task_graph::from_topology(std::move(nodes),
                                               pattern_edges(), options)
                ->async_thread_count();
  logging::flush_logs();
  logging::clear_forwarder();
  return {warnings, threads};
} // end - pooled_pattern_warnings()

// Records pipeline, so every copy of both layers can fire at once, one copy
// each included, and an indexed fire always leaves one worker for ingestion
// and deliveries. The default pool holds both: 2 x copies and that worker,
// then the coordinator, up to the machine's threads.
TEST(WindowedGraph, DefaultAsyncPoolRunsEveryCopyBesideIngest) {
  const std::size_t hardware =
      std::max(1u, std::thread::hardware_concurrency());
  for (const std::size_t copies : {std::size_t{1}, std::size_t{4}}) {
    SCOPED_TRACE(::testing::Message() << "copies " << copies);
    const auto workers = 2 * copies + 1;
    const auto [warnings, threads] = pooled_pattern_warnings(copies, 0);
    EXPECT_EQ(threads, std::min(workers, hardware) + 1);
    if (hardware >= workers)
      EXPECT_TRUE(warnings.empty()) << warnings.front();
  }
}

// An explicit pool smaller than the copies plus the worker fires leave free
// says that some copies can never run concurrently.
TEST(WindowedGraph, PoolTooSmallForEveryCopyWarns) {
  EXPECT_EQ(pooled_pattern_warnings(4, 8).first.size(), 1u);
  EXPECT_TRUE(pooled_pattern_warnings(4, 9).first.empty());
  EXPECT_EQ(pooled_pattern_warnings(1, 2).first.size(), 1u);
  EXPECT_TRUE(pooled_pattern_warnings(1, 3).first.empty());
}

// A sliding window, whose sends feed its own next instance, streams as the
// reference decodes in the same ways: a window waits for its predecessor's
// delta however many copies could fire.
TEST(WindowedGraph, StreamsASlidingWindowAsTheReference) {
  task_graph_options async;
  async.async_streaming = true;
  for (const std::size_t record : {std::size_t{0}, std::size_t{5}}) {
    SCOPED_TRACE("record " + std::to_string(record));
    EXPECT_NO_THROW(expect_sliding_streams({}, 1, record));
    EXPECT_NO_THROW(expect_sliding_streams(async, 1, record));
    EXPECT_NO_THROW(expect_sliding_streams(async, 4, record));
  }
} // end - TEST(WindowedGraph, StreamsASlidingWindowAsTheReference)

// ---------------------------------------------------------------------------
// Windowed graphs under concurrency, load and failure
// ---------------------------------------------------------------------------

// single_error_lut whose decode() sleeps a random time up to max_delay_us,
// notes the most decodes running at once for each window size (a layer's
// bulk windows share one), counts decodes during which a test's record
// count advanced, and throws while fail is set, so tests can reorder,
// overlap and fail fires. While held, a decode that has started waits at a
// gate until released, so a test can know decodes are in flight rather than
// hope to catch one.
class jitter_lut final : public decoder {
public:
  static inline std::atomic<int> max_delay_us = 0;
  static inline std::atomic<bool> fail = false;
  static inline std::atomic<std::size_t> running = 0; ///< Decodes now
  static inline std::atomic<std::size_t> records = 0; ///< A test's count
  /// Decodes during which records advanced.
  static inline std::atomic<std::size_t> spanned_records = 0;

  jitter_lut(decoder_init inputs, decoder_output_request output,
             const cudaqx::heterogeneous_map &params)
      : decoder(inputs, output),
        inner_(get_decoder("single_error_lut", inputs, output, params)) {}

  decoder_result decode(const std::vector<float_t> &syndrome) override {
    thread_local std::mt19937 rng(
        std::hash<std::thread::id>{}(std::this_thread::get_id()));
    const auto size = syndrome.size();
    const std::size_t before = records;
    if (fail)
      throw std::runtime_error("jitter_lut: decode failed");
    ++running;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto now = ++at_once_[size];
      peak_[size] = std::max(peak_[size], now);
    }
    {
      std::unique_lock<std::mutex> lock(gate_mutex_);
      gate_.wait(lock, [] { return !held_; });
    }
    if (const int most = max_delay_us; most > 0)
      std::this_thread::sleep_for(
          std::chrono::microseconds(rng() % static_cast<unsigned>(most)));
    auto result = inner_->decode(syndrome);
    spanned_records += records > before;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      --at_once_[size];
    }
    --running;
    return result;
  }

  /// The most decodes of one window size that ran at once.
  static std::size_t peak_of_one_size() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::size_t most = 0;
    for (const auto &[size, peak] : peak_)
      most = std::max(most, peak);
    return most;
  }
  /// Decodes that start from now on wait at the gate.
  static void hold() {
    std::lock_guard<std::mutex> lock(gate_mutex_);
    held_ = true;
  }
  /// Let every waiting and later decode through.
  static void release() {
    {
      std::lock_guard<std::mutex> lock(gate_mutex_);
      held_ = false;
    }
    gate_.notify_all();
  }
  /// Release the gate from another thread once @p ready() holds, or after
  /// ten seconds, so a test blocked joining held decodes still ends.
  template <typename Ready>
  static std::thread release_when(Ready ready) {
    return std::thread([ready] {
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(10);
      while (!ready() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      release();
    });
  }
  static void reset() {
    release();
    std::lock_guard<std::mutex> lock(mutex_);
    at_once_.clear();
    peak_.clear();
    max_delay_us = 0;
    fail = false;
    records = 0;
    spanned_records = 0;
  }

  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      jitter_lut,
      static std::unique_ptr<decoder> create(
          decoder_init inputs, std::optional<decoder_output_request> output,
          const cudaqx::heterogeneous_map &params) {
        return std::make_unique<jitter_lut>(
            std::move(inputs),
            output.value_or(decoder_output_request{decode_result_type::errors}),
            params);
      })

private:
  std::unique_ptr<decoder> inner_;
  static inline std::mutex mutex_;
  static inline std::map<std::size_t, std::size_t> at_once_;
  static inline std::map<std::size_t, std::size_t> peak_;
  static inline std::mutex gate_mutex_;
  static inline std::condition_variable gate_;
  static inline bool held_ = false;
};
CUDAQ_EXT_PT_REGISTER_TYPE(jitter_lut)

namespace {

// The pattern's parameters for these tests: output corrections.
cudaqx::heterogeneous_map load_params() {
  return {{"commit_rounds", std::size_t{2}},
          {"buffer_rounds", std::size_t{1}},
          {"gap_rounds", std::size_t{3}},
          {"output", std::string("corrections")}};
}

// The pattern over wide_readout_spec() with @p copies of each layer, an
// asynchronous graph with @p workers pool threads (automatic for 0).
std::unique_ptr<decoding_task_graph> load_graph(std::size_t copies,
                                                const std::string &decoder,
                                                std::size_t workers = 0) {
  task_graph_options options;
  std::vector<task_graph_node_config> nodes;
  options.async_streaming = true;
  if (workers)
    options.async_num_workers = workers;
  nodes.push_back(
      pattern_node(wide_readout_spec(), load_params(), copies, decoder));
  return decoding_task_graph::from_topology(std::move(nodes), pattern_edges(),
                                            options);
}

} // namespace

// Sampled shots of many faults at long lengths stream asynchronously, with
// four copies of each layer, as the reference decodes them.
TEST(WindowedGraph, StreamsSampledShotsAtLongLengths) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  const auto g = lowered_graph(spec, load_params());
  auto graph = load_graph(4, "single_error_lut");
  for (const std::size_t R : {37, 100, 257}) {
    SCOPED_TRACE("R=" + std::to_string(R));
    parallel_window_reference reference(spec, g, R, "single_error_lut");
    const auto &s = reference.model();
    const auto [detectors, errors] = dem_sampler::cpu::sample_dem(
        s.dem.detector_error_matrix, 100, s.dem.error_rates, 43 + R);
    for (std::size_t i = 0; i < 100; ++i) {
      const auto shot = row_of(detectors, i);
      EXPECT_EQ(stream_shot(*graph, memory_measurements(tmpl, R, shot),
                            graph->get_num_msyn_per_round()),
                reference.decode(shot).frame)
          << "shot " << i;
    }
  }
}

// Decodes overlap ingestion and each other: records are taken while windows
// decode, and two copies of one layer decode at once; the shot still
// decodes as the reference does. Decodes are held at the gate until two of
// one layer are in flight, so the overlap is certain, not a scheduling
// accident.
TEST(WindowedGraph, DecodesOverlapIngestionAndEachOther) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  constexpr std::size_t R = 40;
  parallel_window_reference reference(spec, lowered_graph(spec, load_params()),
                                      R, "single_error_lut");
  const auto shot = detectors_of(reference.model(), 5);
  const auto m = memory_measurements(tmpl, R, shot);
  jitter_lut::reset();
  jitter_lut::max_delay_us = 3000;
  jitter_lut::hold();
  auto releaser = jitter_lut::release_when(
      [] { return jitter_lut::peak_of_one_size() > 1; });
  auto graph = load_graph(4, "jitter_lut", 8);
  // Records of a period of rounds: held decodes keep their records in
  // flight, and the queue holds few.
  const auto record = graph->get_num_msyn_per_decode();
  graph->reset_decoder();
  for (std::size_t at = 0; at < m.size(); at += record) {
    const auto len = std::min(record, m.size() - at);
    const bool last = at + len == m.size();
    graph->enqueue_syndrome(m.data() + at, len,
                            last ? round_type::FINAL : round_type::BULK);
    ++jitter_lut::records;
    // Records arrive at a pace, as rounds do, not all at once.
    std::this_thread::sleep_for(std::chrono::microseconds(500));
  }
  const auto &result = graph->streaming_result();
  releaser.join();
  EXPECT_EQ(std::vector<std::uint8_t>(result.values.begin(),
                                      result.values.begin() +
                                          graph->get_num_observables()),
            reference.decode(shot).frame);
  EXPECT_GT(jitter_lut::spanned_records, 0u)
      << "no record was taken while a window decoded";
  EXPECT_GT(jitter_lut::peak_of_one_size(), 1u)
      << "no two windows of one layer decoded at once";
  jitter_lut::reset();
} // end - TEST(WindowedGraph, DecodesOverlapIngestionAndEachOther)

// Streams an R-round shot one round per record, as a client enqueues
// rounds, through the pattern with @p params, four copies of each layer,
// eight workers and a queue of @p queue records (the graph's own size for
// 0), with decodes held until two windows of one layer are in flight.
// Returns whether they were; the shot decodes as the reference does either
// way.
bool windows_overlap_round_by_round(const cudaqx::heterogeneous_map &params,
                                    std::size_t queue, std::size_t R) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  parallel_window_reference reference(spec, lowered_graph(spec, params), R,
                                      "single_error_lut");
  const auto shot = detectors_of(reference.model(), 5);
  const auto m = memory_measurements(tmpl, R, shot);
  task_graph_options options;
  options.async_streaming = true;
  options.async_num_workers = 8;
  options.async_queue_capacity = queue;
  std::vector<task_graph_node_config> nodes;
  nodes.push_back(pattern_node(spec, params, 4, "jitter_lut"));
  auto graph = decoding_task_graph::from_topology(std::move(nodes),
                                                  pattern_edges(), options);
  // A nonzero queue is taken as given; 0 sizes it from the windows, past
  // the 32 slots a graph without windows gets.
  if (queue != 0)
    EXPECT_EQ(graph->async_queue_capacity(), queue);
  else
    EXPECT_GT(graph->async_queue_capacity(), 32u);
  jitter_lut::reset();
  jitter_lut::hold();
  auto releaser = jitter_lut::release_when(
      [] { return jitter_lut::peak_of_one_size() > 1; });
  const auto round = graph->get_num_msyn_per_round();
  for (std::size_t at = 0; at < m.size(); at += round) {
    const auto len = std::min(round, m.size() - at);
    graph->enqueue_syndrome(m.data() + at, len,
                            at + len == m.size() ? round_type::FINAL
                                                 : round_type::BULK);
  }
  const auto &result = graph->streaming_result();
  releaser.join();
  EXPECT_EQ(std::vector<std::uint8_t>(result.values.begin(),
                                      result.values.begin() +
                                          graph->get_num_observables()),
            reference.decode(shot).frame);
  const bool overlapped = jitter_lut::peak_of_one_size() > 1;
  jitter_lut::reset();
  return overlapped;
} // end - windows_overlap_round_by_round()

// A window decoding does not hold back the rounds behind it: with rounds
// enqueued one at a time, the next window of the layer is ingested and
// decodes while the first is held.
TEST(WindowedGraph, WindowsOverlapWhenRoundsArriveOneAtATime) {
  EXPECT_TRUE(windows_overlap_round_by_round(load_params(), 32, 60))
      << "no two windows of one layer decoded at once";
}

// Windows 32 rounds apart need more rounds queued than the 32 a graph
// without windows gets: left 0, the queue holds one window period more than
// a layer's copies span, so its windows still overlap.
TEST(WindowedGraph, WindowsOverlapAcrossLongPeriodsByDefault) {
  auto params = load_params();
  params.insert("gap_rounds", std::size_t{30});
  EXPECT_TRUE(windows_overlap_round_by_round(params, 0, 200))
      << "no two windows of one layer decoded at once";
}

// Streamed faster than they decode, so records are admitted together, with
// four copies per layer finishing in random order, the pattern and a
// sliding window count completed_operations exactly as synchronously.
TEST(WindowedGraph, AsyncCountsCompletedOperationsAsSyncDoes) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  constexpr std::size_t R = 40;
  parallel_window_reference reference(spec, lowered_graph(spec, load_params()),
                                      R, "single_error_lut");
  const auto m =
      memory_measurements(tmpl, R, detectors_of(reference.model(), 5));
  task_graph_options async_options;
  std::vector<task_graph_node_config> nodes;
  async_options.async_streaming = true;
  async_options.async_num_workers = 8;
  nodes.push_back(pattern_node(spec, load_params()));
  const std::array<std::pair<std::unique_ptr<decoding_task_graph>,
                             std::unique_ptr<decoding_task_graph>>,
                   2>
      graphs{std::pair{decoding_task_graph::from_topology(std::move(nodes),
                                                          pattern_edges(), {}),
                       load_graph(4, "jitter_lut", 8)},
             std::pair{sliding_topology({}, 1),
                       sliding_topology(async_options, 4, "jitter_lut")}};
  // Streams the shot in records of @p record measurements; returns the count.
  const auto count = [&](decoding_task_graph &graph, std::size_t record) {
    graph.reset_decoder();
    for (std::size_t at = 0; at < m.size(); at += record) {
      const auto len = std::min(record, m.size() - at);
      graph.enqueue_syndrome(m.data() + at, len,
                             at + len == m.size() ? round_type::FINAL
                                                  : round_type::BULK);
    }
    return graph.streaming_result().completed_operations;
  };
  jitter_lut::reset();
  jitter_lut::max_delay_us = 300;
  for (std::size_t g = 0; g < graphs.size(); ++g)
    for (const std::size_t record :
         {std::size_t{1}, std::size_t{4}, std::size_t{7}}) {
      const auto want = count(*graphs[g].first, record);
      for (int shot = 0; shot < 10; ++shot) {
        SCOPED_TRACE(::testing::Message() << "graph " << g << ", record "
                                          << record << ", shot " << shot);
        EXPECT_EQ(count(*graphs[g].second, record), want);
      }
    }
  jitter_lut::reset();
} // end - TEST(WindowedGraph, AsyncCountsCompletedOperationsAsSyncDoes)

// Read mid-shot, with decodes finishing in random order, the output's
// coverage is [0, frontier) and never shrinks, and its value is exactly the
// reference windows committed below the frontier, folded.
TEST(WindowedGraph, MidShotReadsMatchTheirCoverage) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  constexpr std::size_t R = 40;
  parallel_window_reference reference(spec, lowered_graph(spec, load_params()),
                                      R, "single_error_lut");
  const auto &s = reference.model();
  jitter_lut::reset();
  jitter_lut::max_delay_us = 500;
  auto graph = load_graph(4, "jitter_lut");
  const auto record = graph->get_num_msyn_per_round();
  for (std::size_t c = 0; c < s.h.size(); c += 9) {
    SCOPED_TRACE("column " + std::to_string(c));
    const auto shot = detectors_of(s, c);
    const auto want = reference.decode(shot);
    const auto m = memory_measurements(tmpl, R, shot);
    std::uint64_t frontier = 0;
    graph->reset_decoder();
    for (std::size_t at = 0; at < m.size(); at += record) {
      const auto len = std::min(record, m.size() - at);
      graph->enqueue_syndrome(m.data() + at, len,
                              at + len == m.size() ? round_type::FINAL
                                                   : round_type::BULK);
      const auto &result = graph->streaming_result();
      const auto &output = result.outputs.at(0);
      std::vector<std::uint8_t> folded(want.frame.size(), 0);
      EXPECT_EQ(output.coverage_begin_round, 0u);
      EXPECT_GE(output.coverage_end_round, frontier) << "the frontier shrank";
      frontier = output.coverage_end_round;
      for (std::size_t i = 0; i < reference.windows().size(); ++i)
        if (static_cast<std::uint64_t>(reference.windows()[i].commit.end) <=
            frontier)
          for (std::size_t j = 0; j < folded.size(); ++j)
            folded[j] ^= want.windows[i].frame[j];
      EXPECT_EQ(std::vector<std::uint8_t>(result.values.begin(),
                                          result.values.begin() +
                                              graph->get_num_observables()),
                folded)
          << "at frontier " << frontier;
    } // end - for(at)
    EXPECT_EQ(frontier, R);
  } // end - for(c)
  jitter_lut::reset();
} // end - TEST(WindowedGraph, MidShotReadsMatchTheirCoverage)

// Reset and destruction join decodes in flight, and a graph reset with
// decodes in flight decodes its next shot as the reference does.
TEST(WindowedGraph, ResetAndDestructionJoinDecodesInFlight) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  constexpr std::size_t R = 40;
  parallel_window_reference reference(spec, lowered_graph(spec, load_params()),
                                      R, "single_error_lut");
  const auto shot = detectors_of(reference.model(), 4);
  const auto m = memory_measurements(tmpl, R, shot);
  // Feeds the shot's first half, none of it FINAL, with decodes held at the
  // gate, and waits until one is in flight there.
  const auto feed_half = [&](decoding_task_graph &graph) {
    // Records of a period of rounds, as held decodes keep theirs in flight.
    const auto record = graph.get_num_msyn_per_decode();
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    graph.reset_decoder();
    jitter_lut::hold();
    for (std::size_t at = 0; at + record < m.size() / 2; at += record)
      graph.enqueue_syndrome(m.data() + at, record, round_type::BULK);
    while (jitter_lut::running == 0 &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
    EXPECT_GT(jitter_lut::running, 0u) << "no window was decoding";
  };
  // Releases the gate a little later, once the caller is likely joining.
  const auto release_soon = [] {
    return jitter_lut::release_when([start = std::chrono::steady_clock::now()] {
      return std::chrono::steady_clock::now() - start >
             std::chrono::milliseconds(20);
    });
  };
  jitter_lut::reset();
  jitter_lut::max_delay_us = 2000;
  {
    auto graph = load_graph(4, "jitter_lut", 8);
    feed_half(*graph);
    auto releaser = release_soon();
    graph.reset(); // destroyed with decodes in flight
    releaser.join();
  }
  auto graph = load_graph(4, "jitter_lut", 8);
  feed_half(*graph);
  auto releaser = release_soon();
  graph->reset_decoder();
  releaser.join();
  EXPECT_EQ(jitter_lut::running, 0u) << "a reset left decodes running";
  EXPECT_EQ(stream_shot(*graph, m, graph->get_num_msyn_per_round()),
            reference.decode(shot).frame);
  jitter_lut::reset();
} // end - TEST(WindowedGraph, ResetAndDestructionJoinDecodesInFlight)

// A decode that fails on a pool thread surfaces on a later call, as an
// error naming it, and reset_decoder() recovers the graph.
TEST(WindowedGraph, AFailedDecodeSurfacesAndAResetRecovers) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  constexpr std::size_t R = 30;
  parallel_window_reference reference(spec, lowered_graph(spec, load_params()),
                                      R, "single_error_lut");
  const auto shot = detectors_of(reference.model(), 2);
  const auto m = memory_measurements(tmpl, R, shot);
  jitter_lut::reset();
  auto graph = load_graph(4, "jitter_lut");
  jitter_lut::fail = true;
  try {
    stream_shot(*graph, m, graph->get_num_msyn_per_round());
    graph->streaming_result();
    ADD_FAILURE() << "a failed decode went unreported";
  } catch (const std::exception &e) {
    EXPECT_NE(std::string(e.what()).find("jitter_lut: decode failed"),
              std::string::npos)
        << e.what();
  }
  jitter_lut::fail = false;
  graph->reset_decoder();
  EXPECT_EQ(stream_shot(*graph, m, graph->get_num_msyn_per_round()),
            reference.decode(shot).frame);
  jitter_lut::reset();
} // end - TEST(WindowedGraph, AFailedDecodeSurfacesAndAResetRecovers)

// One one-shot call runs on a graph at a time: while one decodes, another
// is refused as concurrent, rather than its rounds mixed into the first's
// stream; once the first returns, the next runs.
TEST(WindowedGraph, OneShotCallsRunOneAtATime) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  constexpr std::size_t R = 30;
  parallel_window_reference reference(spec, lowered_graph(spec, load_params()),
                                      R, "single_error_lut");
  const auto shot = detectors_of(reference.model(), 2);
  const measurement_results m{memory_measurements(tmpl, R, shot)};
  const auto want = reference.decode(shot).frame;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  jitter_lut::reset();
  jitter_lut::hold();
  auto graph = load_graph(1, "jitter_lut", 2);
  auto first = graph->run_async(m);
  while (jitter_lut::running == 0 &&
         std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  EXPECT_GT(jitter_lut::running, 0u) << "the first call was not decoding";
  try {
    graph->run(m);
    ADD_FAILURE() << "a concurrent one-shot call ran";
  } catch (const std::logic_error &e) {
    EXPECT_NE(std::string(e.what()).find("another one-shot call is running"),
              std::string::npos)
        << e.what();
  }
  jitter_lut::release();
  EXPECT_EQ(first.get().bits, want);
  EXPECT_EQ(graph->run(m).bits, want);
  jitter_lut::reset();
} // end - TEST(WindowedGraph, OneShotCallsRunOneAtATime)

// A one-shot call that fails mid-shot leaves the graph ready for the next:
// a blind decoder under verify_residual fail rejects a shot with flips, and
// a quiet shot then runs.
TEST(WindowedGraph, AFailedOneShotLeavesTheGraphReady) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  constexpr std::size_t R = 20;
  auto params = load_params();
  std::vector<task_graph_node_config> nodes;
  params.insert("verify_residual", std::string("fail"));
  parallel_window_reference reference(spec, lowered_graph(spec, load_params()),
                                      R, "single_error_lut");
  const auto flips = detectors_of(reference.model(), 3);
  const std::vector<std::uint8_t> quiet(flips.size(), 0);
  nodes.push_back(pattern_node(spec, params, 1, "blind_decoder"));
  auto graph =
      decoding_task_graph::from_topology(std::move(nodes), pattern_edges());
  EXPECT_THROW(
      graph->run(measurement_results{memory_measurements(tmpl, R, flips)}),
      std::runtime_error);
  const auto ran =
      graph->run(measurement_results{memory_measurements(tmpl, R, quiet)});
  EXPECT_EQ(ran.bits,
            std::vector<std::uint8_t>(graph->get_num_observables(), 0));
} // end - TEST(WindowedGraph, AFailedOneShotLeavesTheGraphReady)

// A one-shot call with no measurements has no FINAL round to end its shot,
// so it is refused rather than read before the shot completes; the graph
// then runs a shot as before.
TEST(WindowedGraph, OneShotsRefuseAnEmptyShot) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  constexpr std::size_t R = 20;
  std::vector<task_graph_node_config> nodes;
  nodes.push_back(pattern_node(spec, load_params(), 1, "single_error_lut"));
  auto graph =
      decoding_task_graph::from_topology(std::move(nodes), pattern_edges());
  expect_error([&] { graph->run(measurement_results{}); },
               "decoding_task_graph::run: a one-shot call needs the shot's "
               "measurements");
  const std::vector<std::uint8_t> quiet(tmpl.measurement_offset(R, R), 0);
  EXPECT_EQ(graph->run(measurement_results{quiet}).bits,
            std::vector<std::uint8_t>(graph->get_num_observables(), 0));
} // end - TEST(WindowedGraph, OneShotsRefuseAnEmptyShot)

// An enqueue that is rejected opens no shot, and one whose shot fails
// leaves nothing to keep, so neither makes one-shot calls refuse: a null
// record on an asynchronous graph, and a failing decode on a synchronous one.
TEST(WindowedGraph, RejectedOrFailedEnqueuesLeaveOneShotsReady) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  constexpr std::size_t R = 30;
  parallel_window_reference reference(spec, lowered_graph(spec, load_params()),
                                      R, "single_error_lut");
  const auto shot = detectors_of(reference.model(), 2);
  const auto measurements = memory_measurements(tmpl, R, shot);
  const measurement_results m{measurements};
  const auto want = reference.decode(shot).frame;
  jitter_lut::reset();
  auto asynchronous = load_graph(1, "jitter_lut");
  EXPECT_THROW(asynchronous->enqueue_syndrome(nullptr, 3, round_type::BULK),
               std::invalid_argument);
  EXPECT_EQ(asynchronous->run(m).bits, want);

  std::vector<task_graph_node_config> nodes;
  nodes.push_back(pattern_node(spec, load_params(), 1, "jitter_lut"));
  auto synchronous =
      decoding_task_graph::from_topology(std::move(nodes), pattern_edges());
  jitter_lut::fail = true;
  EXPECT_ANY_THROW(stream_shot(*synchronous, measurements,
                               synchronous->get_num_msyn_per_round()));
  jitter_lut::fail = false;
  EXPECT_EQ(synchronous->run(m).bits, want);
  jitter_lut::reset();
} // end - TEST(WindowedGraph, RejectedOrFailedEnqueuesLeaveOneShotsReady)

// A reset_decoder() overlapping a one-shot call cancels the call's shot, and
// the call reports that rather than returning the cleared result as its
// decode: the first window's decode is held at the gate while another thread
// resets the graph. The graph then runs the shot as the reference does.
TEST(WindowedGraph, AnOverlappingResetFailsTheOneShotCall) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  constexpr std::size_t R = 30;
  parallel_window_reference reference(spec, lowered_graph(spec, load_params()),
                                      R, "single_error_lut");
  // A reset shot reads zero, so take the first fault whose shot decodes to
  // something else.
  std::vector<std::uint8_t> shot;
  std::vector<std::uint8_t> want;
  for (std::size_t c = 0; c < reference.model().h.size(); ++c) {
    shot = detectors_of(reference.model(), c);
    want = reference.decode(shot).frame;
    if (want != std::vector<std::uint8_t>(want.size(), 0))
      break;
  }
  ASSERT_NE(want, std::vector<std::uint8_t>(want.size(), 0));
  const measurement_results m{memory_measurements(tmpl, R, shot)};
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  jitter_lut::reset();
  jitter_lut::hold();
  // A queue that holds the whole shot, so the call submits its FINAL round
  // and waits there, on the held decode, for the shot to complete.
  task_graph_options options;
  options.async_streaming = true;
  options.async_num_workers = 2;
  options.async_queue_capacity = 256;
  std::vector<task_graph_node_config> nodes;
  nodes.push_back(pattern_node(spec, load_params(), 1, "jitter_lut"));
  auto graph = decoding_task_graph::from_topology(std::move(nodes),
                                                  pattern_edges(), options);
  auto call = graph->run_async(m);
  while (jitter_lut::running == 0 &&
         std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  EXPECT_GT(jitter_lut::running, 0u) << "the call was not decoding";
  // The reset joins the held decode, so the gate opens from another thread.
  auto releaser =
      jitter_lut::release_when([start = std::chrono::steady_clock::now()] {
        return std::chrono::steady_clock::now() - start >
               std::chrono::milliseconds(20);
      });
  // The reset cancels the call's stream even when its guard then finds the
  // call resetting too and refuses it; either way the call's shot is gone.
  try {
    graph->reset_decoder();
  } catch (const std::logic_error &) {
  }
  releaser.join();
  try {
    (void)call.get();
    ADD_FAILURE() << "the call returned a decode of a shot another call reset";
  } catch (const std::logic_error &e) {
    EXPECT_NE(
        std::string(e.what()).find("another call reset or cleared the graph"),
        std::string::npos)
        << e.what();
  }
  EXPECT_EQ(graph->run(m).bits, want);
  jitter_lut::reset();
} // end - TEST(WindowedGraph, AnOverlappingResetFailsTheOneShotCall)

// A solution verify_residual fail rejects is raised outside the fire, as a
// failed decode is: synchronously and asynchronously, a blind decoder's
// shot with flips fails the graph, naming the window and its row, and
// reset_decoder() recovers it for a quiet shot.
TEST(WindowedGraph, ARejectedSolutionFailsTheGraph) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  constexpr std::size_t R = 20;
  const parallel_window_reference reference(
      spec, lowered_graph(spec, load_params()), R, "single_error_lut");
  const auto flips = detectors_of(reference.model(), 3);
  const std::vector<std::uint8_t> quiet(flips.size(), 0);
  auto params = load_params();
  params.insert("verify_residual", std::string("fail"));
  for (const bool async : {false, true}) {
    SCOPED_TRACE(async ? "async" : "sync");
    task_graph_options options;
    std::vector<task_graph_node_config> nodes;
    options.async_streaming = async;
    nodes.push_back(pattern_node(spec, params, 2, "blind_decoder"));
    auto graph = decoding_task_graph::from_topology(std::move(nodes),
                                                    pattern_edges(), options);
    const auto record = graph->get_num_msyn_per_round();
    try {
      stream_shot(*graph, memory_measurements(tmpl, R, flips), record);
      graph->streaming_result();
      ADD_FAILURE() << "a rejected solution went unreported";
    } catch (const std::runtime_error &e) {
      const std::string what = e.what();
      EXPECT_NE(what.find("'s solution does not satisfy its detectors "
                          "(verify_residual: fail): H e first differs from "
                          "d at its "),
                std::string::npos)
          << what;
    }
    graph->reset_decoder();
    EXPECT_EQ(stream_shot(*graph, memory_measurements(tmpl, R, quiet), record),
              std::vector<std::uint8_t>(graph->get_num_observables(), 0));
  } // end - for(async)
} // end - TEST(WindowedGraph, ARejectedSolutionFailsTheGraph)

// Concurrency is invisible to the result: with decodes finishing in random
// order, every number of copies and pool threads decodes single faults as
// the reference does.
TEST(WindowedGraph, ConcurrencyIsInvisibleToTheResult) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  const auto g = lowered_graph(spec, load_params());
  jitter_lut::reset();
  jitter_lut::max_delay_us = 200;
  for (const std::size_t copies : {1, 2, 4, 8})
    for (const std::size_t workers : {1, 2, 4, 8}) {
      SCOPED_TRACE(std::to_string(copies) + " copies, " +
                   std::to_string(workers) + " workers");
      auto graph = load_graph(copies, "jitter_lut", workers);
      for (const std::size_t R : {tmpl.min_rounds(), std::size_t{20}}) {
        parallel_window_reference reference(spec, g, R, "single_error_lut");
        const auto &s = reference.model();
        for (std::size_t c = R % 5; c < s.h.size(); c += 11) {
          const auto shot = detectors_of(s, c);
          EXPECT_EQ(stream_shot(*graph, memory_measurements(tmpl, R, shot),
                                graph->get_num_msyn_per_round()),
                    reference.decode(shot).frame)
              << "R=" << R << ", column " << c;
        }
      }
    } // end - for(workers)
  jitter_lut::reset();
} // end - TEST(WindowedGraph, ConcurrencyIsInvisibleToTheResult)

// With one copy of each layer and slow decoders, a window waiting on
// another's sends never stops the rest: every window completes within a
// watchdog's time, and the shot decodes as the reference does.
TEST(WindowedGraph, OneCopyPerLayerNeverDeadlocks) {
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  constexpr std::size_t R = 60;
  parallel_window_reference reference(spec, lowered_graph(spec, load_params()),
                                      R, "single_error_lut");
  const auto shot = detectors_of(reference.model(), 6);
  const auto m = memory_measurements(tmpl, R, shot);
  jitter_lut::reset();
  jitter_lut::max_delay_us = 1000;
  auto graph = load_graph(1, "jitter_lut", 2);
  auto run = std::async(std::launch::async, [&] {
    return stream_shot(*graph, m, graph->get_num_msyn_per_round());
  });
  ASSERT_EQ(run.wait_for(std::chrono::seconds(60)), std::future_status::ready)
      << "the shot did not complete";
  EXPECT_EQ(run.get(), reference.decode(shot).frame);
  jitter_lut::reset();
} // end - TEST(WindowedGraph, OneCopyPerLayerNeverDeadlocks)

// Wire snapshots and join payloads are sized at construction. Record
// contexts can still warm up their staged correction buffers. Sync uses the
// same contexts each shot, while async can spread that growth over more
// shots as different contexts hold the staged corrections.
TEST(WindowedGraph, StreamsAllocatingNothingBeyondTheDecoders) {
  if (QEC_TEST_SANITIZED)
    GTEST_SKIP() << "a sanitizer's allocator replaces the counting operator "
                    "new";
  const auto spec = wide_readout_spec();
  const experiment_template tmpl(spec);
  constexpr std::size_t R = 40;
  parallel_window_reference reference(spec, lowered_graph(spec, load_params()),
                                      R, "single_error_lut");
  const auto shot = detectors_of(reference.model(), 5);
  const auto want = reference.decode(shot).frame;
  const auto m = memory_measurements(tmpl, R, shot);
  task_graph_options async;
  async.async_streaming = true;
  for (const auto &[options, copies] :
       {std::pair{task_graph_options{}, std::size_t{1}},
        std::pair{async, std::size_t{4}}}) {
    SCOPED_TRACE(std::to_string(copies) + " copies");
    std::vector<task_graph_node_config> nodes;
    std::vector<std::size_t> extra; // beyond the decoders, by shot
    nodes.push_back(
        pattern_node(spec, load_params(), copies, "allocation_counting_lut"));
    auto graph = decoding_task_graph::from_topology(std::move(nodes),
                                                    pattern_edges(), options);
    const auto record = graph->get_num_msyn_per_round();
    const auto stream = [&] {
      for (std::size_t at = 0; at < m.size(); at += record) {
        const auto len = std::min(record, m.size() - at);
        graph->enqueue_syndrome(m.data() + at, len,
                                at + len == m.size() ? round_type::FINAL
                                                     : round_type::BULK);
      }
      graph->streaming_result();
    };
    for (int run = 0; run < (options.async_streaming ? 30 : 8); ++run) {
      graph->reset_decoder();
      allocation_counting_lut::decode_allocations = 0;
      const auto all = allocation_counter::on_every_thread_during(stream);
      const auto &values = graph->streaming_result().values;
      ASSERT_EQ(std::vector<std::uint8_t>(values.begin(),
                                          values.begin() + want.size()),
                want);
      ASSERT_GE(all, allocation_counting_lut::decode_allocations.load());
      extra.push_back(all - allocation_counting_lut::decode_allocations);
    }
    if (!options.async_streaming) {
      for (std::size_t run = 4; run < extra.size(); ++run)
        EXPECT_EQ(extra[run], 0u)
            << "shot " << run << " allocated beyond its decoders";
      continue;
    }
    const auto total = [](auto first, auto last) {
      return std::accumulate(first, last, std::size_t{0});
    };
    const auto later = extra.begin() + 10;
    EXPECT_NE(std::count(later, extra.end(), 0u), 0)
        << "no later shot allocated only the decoders'";
    EXPECT_LT(total(later, extra.end()), total(extra.begin(), later))
        << "the graph kept allocating shot after shot";
  } // end - for(options, copies)
} // end - TEST(WindowedGraph, StreamsAllocatingNothingBeyondTheDecoders)

// A phase may have no faults: its round's detectors are never flipped, as a
// circuit's prep round's may not be. A template whose first round has none
// validates, and the pattern over it, synchronously and asynchronously,
// decodes every single fault at every shot length up to 30 as the reference
// does.
TEST(WindowedGraph, AZeroFaultPhaseStreams) {
  auto spec = wide_readout_spec();
  auto &init = phase_of(spec, phase_name::dem_init);
  const cudaqx::heterogeneous_map params{
      {"commit_rounds", std::size_t{2}},
      {"buffer_rounds", std::size_t{1}},
      {"gap_rounds", std::size_t{3}},
      {"output", std::string("corrections")}};
  init.num_faults = 0;
  init.error_rates.clear();
  init.H_sparse = {-1, -1, -1, -1}; // its four detectors
  init.O_sparse = {-1};
  ASSERT_NO_THROW(spec.validate());
  const experiment_template tmpl(spec);
  const auto g = lowered_graph(spec, params);
  for (const bool async : {false, true}) {
    SCOPED_TRACE(async ? "async" : "sync");
    task_graph_options options;
    std::vector<task_graph_node_config> nodes;
    options.async_streaming = async;
    nodes.push_back(pattern_node(spec, params, async ? 4 : 1));
    auto graph = decoding_task_graph::from_topology(std::move(nodes),
                                                    pattern_edges(), options);
    const auto record = graph->get_num_msyn_per_round();
    for (auto R = tmpl.min_rounds(); R <= 30; ++R) {
      parallel_window_reference reference(spec, g, R, "single_error_lut");
      const auto &s = reference.model();
      for (std::size_t c = 0; c < s.h.size(); ++c) {
        const auto detectors = detectors_of(s, c);
        EXPECT_EQ(stream_shot(*graph, memory_measurements(tmpl, R, detectors),
                              record),
                  reference.decode(detectors).frame)
            << "R=" << R << ", column " << c;
      }
    }
  } // end - for(async)
} // end - TEST(WindowedGraph, AZeroFaultPhaseStreams)

// ---------------------------------------------------------------------------
// Accuracy on the surface code
// ---------------------------------------------------------------------------

namespace {

// The pattern's layout for distance @p d: commit and buffer zones of d
// rounds, and a gap of 3d, as TracksMonolithicMatching lays windows out.
cudaqx::heterogeneous_map surface_params(std::size_t d) {
  return {{"commit_rounds", d},
          {"buffer_rounds", d},
          {"gap_rounds", 3 * d},
          {"output", std::string("corrections")}};
}

// The pattern over @p spec decoding with pymatching, with @p copies of each
// layer, asynchronous when @p async.
std::unique_ptr<decoding_task_graph>
surface_graph(const dem_chunks_spec &spec,
              const cudaqx::heterogeneous_map &params, std::size_t copies,
              bool async) {
  task_graph_options options;
  std::vector<task_graph_node_config> nodes;
  options.async_streaming = async;
  nodes.push_back(pattern_node(spec, params, copies, "pymatching"));
  nodes.back().params = matching;
  return decoding_task_graph::from_topology(std::move(nodes), pattern_edges(),
                                            options);
}

// Observables monolithic matching over the whole shot @p s predicts.
std::vector<std::uint8_t>
monolithic_observables(decoder &monolithic, const pw_reference::shot &s,
                       const std::vector<std::uint8_t> &syndrome) {
  const auto out =
      monolithic.decode(std::vector<float_t>(syndrome.begin(), syndrome.end()));
  std::vector<std::uint8_t> matched(out.result.size());
  for (std::size_t j = 0; j < matched.size(); ++j)
    matched[j] = convert_soft_to_hard(out.result[j]);
  return observables_of(s, matched);
}

} // namespace

// The parallel_window pattern, streamed asynchronously with four copies of
// each layer, decodes sampled surface-code memory as accurately as matching
// over the whole shot: for the Z and the X checks at d = 3 and 5, its
// logical error rate is within 0.03 of matching's over 5000 sampled shots,
// and both are right on the empty shot and on every single fault, which
// sampling at these sizes seldom reaches. The rates are near 0.10 at d = 3
// and 0.05 at d = 5, and on this sample differ by at most 2 shots.
TEST(WindowedGraph, SurfaceCodeTracksMonolithicMatching) {
  constexpr std::size_t shots = 5000; // the plan's sample size
  constexpr double tolerance = 0.03;  // the plan's logical error rate band
  constexpr double p = 0.01;          // well below threshold
  for (const std::size_t d : {3, 5})
    for (const bool x_checks : {false, true}) {
      SCOPED_TRACE("d=" + std::to_string(d) + (x_checks ? ", X" : ", Z"));
      const auto spec = surface_memory_spec(d, p, x_checks);
      const auto params = surface_params(d);
      const experiment_template tmpl(spec);
      const std::size_t R = 8 * d + 1; // two periods of the layout
      parallel_window_reference reference(spec, lowered_graph(spec, params), R,
                                          "pymatching", matching);
      const auto &s = reference.model();
      const auto monolithic = make_decoder(s.h, s.row.back(), s.dem.error_rates,
                                           "pymatching", matching);
      auto graph = surface_graph(spec, params, 4, true);
      const auto record = graph->get_num_msyn_per_round();
      const auto [detectors, errors] = dem_sampler::cpu::sample_dem(
          s.dem.detector_error_matrix, shots, s.dem.error_rates, 29 + d);
      std::size_t windowed_wrong = 0;
      std::size_t monolithic_wrong = 0;
      const auto windowed_of = [&](const std::vector<std::uint8_t> &syndrome) {
        return stream_shot(*graph, memory_measurements(tmpl, R, syndrome),
                           record);
      };
      for (std::size_t c = 0; c <= s.h.size(); ++c) {
        std::vector<std::uint8_t> fault(s.h.size(), 0);
        if (c < s.h.size())
          fault[c] = 1; // the last pass is the empty shot
        const auto syndrome = syndrome_of(s, fault);
        const auto truth = observables_of(s, fault);
        ASSERT_EQ(windowed_of(syndrome), truth) << "column " << c;
        ASSERT_EQ(monolithic_observables(*monolithic, s, syndrome), truth)
            << "column " << c;
      }
      for (std::size_t i = 0; i < shots; ++i) {
        const auto syndrome = row_of(detectors, i);
        const auto truth = observables_of(s, row_of(errors, i));
        windowed_wrong += windowed_of(syndrome) != truth;
        monolithic_wrong +=
            monolithic_observables(*monolithic, s, syndrome) != truth;
      }
      const auto rate = [&](std::size_t wrong) {
        return static_cast<double>(wrong) / static_cast<double>(shots);
      };
      EXPECT_NEAR(rate(windowed_wrong), rate(monolithic_wrong), tolerance)
          << "windowed " << windowed_wrong << ", monolithic "
          << monolithic_wrong << " of " << shots;
      EXPECT_GT(monolithic_wrong, 0u) << "no logical error to compare";
    } // end - for(x_checks)
} // end - TEST(WindowedGraph, SurfaceCodeTracksMonolithicMatching)

// The pattern's paths agree on sampled surface-code shots: synchronous and
// asynchronous streaming, and the one-shot run, give the same frame.
TEST(WindowedGraph, SurfaceCodePathsAgree) {
  constexpr std::size_t shots = 200;
  constexpr std::size_t d = 3;
  constexpr double p = 0.02; // enough faults that frames vary
  const auto spec = surface_memory_spec(d, p);
  const auto params = surface_params(d);
  const experiment_template tmpl(spec);
  const std::size_t R = 8 * d + 1;
  parallel_window_reference reference(spec, lowered_graph(spec, params), R,
                                      "pymatching", matching);
  const auto &s = reference.model();
  auto sync = surface_graph(spec, params, 1, false);
  auto async = surface_graph(spec, params, 4, true);
  auto one_shot = surface_graph(spec, params, 1, false);
  const auto record = sync->get_num_msyn_per_round();
  const auto [detectors, errors] = dem_sampler::cpu::sample_dem(
      s.dem.detector_error_matrix, shots, s.dem.error_rates, 31);
  std::size_t ones = 0;
  for (std::size_t i = 0; i < shots; ++i) {
    const auto m = memory_measurements(tmpl, R, row_of(detectors, i));
    const auto want = stream_shot(*sync, m, record);
    EXPECT_EQ(stream_shot(*async, m, record), want) << "shot " << i;
    EXPECT_EQ(one_shot->run(measurement_results{m}).bits, want) << "shot " << i;
    ones += std::count(want.begin(), want.end(), 1);
  }
  EXPECT_GT(ones, 0u) << "every frame was 0";
} // end - TEST(WindowedGraph, SurfaceCodePathsAgree)

// ---------------------------------------------------------------------------
// What a window tells a decoder that asks about its columns
//
// A decoder that relates columns to each other, as correlated matching does,
// asks by listing truncated_columns in its parameter schema (see
// decoder_takes_window_columns). It is then given the observables of its
// columns and told which the window cut and which are not faults.
// ---------------------------------------------------------------------------

namespace {

// What a window decoder was made with.
struct window_description {
  bool has_observable_model = false;
  std::size_t num_columns = 0;
  std::size_t num_observables = 0;
  std::vector<std::vector<sparse_binary_matrix::index_type>> observables;
  bool has_truncated_columns = false;
  bool has_virtual_columns = false;
  std::vector<std::size_t> truncated_columns;
  std::vector<std::size_t> virtual_columns;
};

// The description of the probe made last.
window_description last_window_description;

void record_window_description(const decoder_init &inputs,
                               const cudaqx::heterogeneous_map &params) {
  window_description d;
  d.has_observable_model = inputs.has_observable_model();
  d.num_columns = inputs.num_error_mechanisms();
  d.num_observables = inputs.num_observables();
  if (d.has_observable_model)
    d.observables = inputs.observable_flips_matrix().to_nested_csc();
  d.has_truncated_columns = params.contains("truncated_columns");
  d.has_virtual_columns = params.contains("virtual_columns");
  if (d.has_truncated_columns)
    d.truncated_columns =
        params.get<std::vector<std::size_t>>("truncated_columns");
  if (d.has_virtual_columns)
    d.virtual_columns = params.get<std::vector<std::size_t>>("virtual_columns");
  last_window_description = std::move(d);
} // end - record_window_description()

// Records what it is made with, and asks about its window in its schema.
class window_asking_probe final : public decoder {
public:
  window_asking_probe(decoder_init inputs,
                      const cudaqx::heterogeneous_map &params)
      : decoder(std::move(inputs),
                decoder_output_request{decode_result_type::errors}) {
    record_window_description(get_inputs(), params);
  }

  decoder_result decode(const std::vector<float_t> &) override {
    return {true, std::vector<float_t>(block_size, 0.0)};
  }

  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      window_asking_probe,
      static std::unique_ptr<decoder> create(
          decoder_init inputs, std::optional<decoder_output_request>,
          const cudaqx::heterogeneous_map &params) {
        return std::make_unique<window_asking_probe>(std::move(inputs), params);
      })
};
CUDAQ_EXT_PT_REGISTER_TYPE(window_asking_probe)

struct window_asking_probe_schema_registrar {
  window_asking_probe_schema_registrar() {
    using k = decoding::config::param_kind;
    decoding::config::register_decoder_schema(
        {"window_asking_probe", {{"truncated_columns", k::f64_vec}}});
  }
};
window_asking_probe_schema_registrar register_window_asking_probe_schema;

// Records what it is made with, and has no schema, so asks nothing.
class window_silent_probe final : public decoder {
public:
  window_silent_probe(decoder_init inputs,
                      const cudaqx::heterogeneous_map &params)
      : decoder(std::move(inputs),
                decoder_output_request{decode_result_type::errors}) {
    record_window_description(get_inputs(), params);
  }

  decoder_result decode(const std::vector<float_t> &) override {
    return {true, std::vector<float_t>(block_size, 0.0)};
  }

  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      window_silent_probe,
      static std::unique_ptr<decoder> create(
          decoder_init inputs, std::optional<decoder_output_request>,
          const cudaqx::heterogeneous_map &params) {
        return std::make_unique<window_silent_probe>(std::move(inputs), params);
      })
};
CUDAQ_EXT_PT_REGISTER_TYPE(window_silent_probe)

// The integers [begin, end).
std::vector<std::size_t> column_range_of(std::size_t begin, std::size_t end) {
  std::vector<std::size_t> out(end - begin);
  std::iota(out.begin(), out.end(), begin);
  return out;
}

// Phenomenological memory over both check types of the distance-d surface
// code, with a Y fault on each data qubit beside its X and its Z fault. A Y
// fault flips the qubit's Z checks and its X checks, so its column touches
// up to four detectors: a correlated mechanism. Faults are ordered X, Z, Y,
// then one measurement fault per check; checks are the Z checks, then the X
// checks. Observable 0 is logical Z, flipped by X and Y faults on its
// support, and observable 1 logical X, flipped by Z and Y faults.
//
// With @p y_crosses_round a bulk Y fault strikes between the two kinds of
// check: the Z checks see it in its own round and the X checks in the next,
// so its column crosses a round. A window that ends between the two cuts
// it, and one that imports the next round's rows holds only half of what
// explains it. The readout round reads the data, so its Y faults are seen at
// once.
//
// Without @p y_faults the Y columns are left out and their rate is folded
// into the X and Z faults of the same round, which is what uncorrelated
// matching can take. The windows cannot take the late half of a crossing Y
// as a column of its own: it is parallel to the next round's Z fault, in
// another zone, which commitment validation rejects.
dem_chunks_spec both_basis_surface_spec(std::size_t distance, double p,
                                        bool y_faults,
                                        bool y_crosses_round = false) {
  cudaqx::heterogeneous_map options;
  options.insert("distance", distance);
  const auto matrices =
      css_matrices_from_code(*code::get("surface_code", options));
  const auto z_checks = matrices.hz.to_nested_csr();
  const auto x_checks = matrices.hx.to_nested_csr();
  const auto logical_z = matrices.lz.to_nested_csr();
  const auto logical_x = matrices.lx.to_nested_csr();
  const auto n = static_cast<std::int64_t>(matrices.hz.num_cols());
  const auto num_z = static_cast<std::int64_t>(z_checks.size());
  const auto m = num_z + static_cast<std::int64_t>(x_checks.size());
  const auto num_data = (y_faults ? 3 : 2) * n;
  const double folded = p + p - 2 * p * p;
  dem_chunks_spec spec;
  dem_chunk_spec bulk;
  dem_chunk_spec readout;
  std::vector<std::int64_t> bulk_rows;
  std::vector<std::int64_t> next_rows;
  std::vector<std::int64_t> readout_rows;
  std::vector<std::int64_t> observables;
  // The data faults that flip check i in their own round: X faults for a Z
  // check, Z faults for an X check, and with @p y the Y fault of each of its
  // qubits.
  const auto data_faults = [&](std::int64_t i, bool y) {
    const auto &qubits = i < num_z ? z_checks[i] : x_checks[i - num_z];
    std::vector<std::int64_t> faults;
    for (const auto q : qubits)
      faults.push_back((i < num_z ? 0 : n) + q);
    if (y)
      for (const auto q : qubits)
        faults.push_back(2 * n + q);
    return faults;
  };
  // The data faults that flip a logical supported on @p qubits, whose
  // single-type faults start at column @p first.
  const auto logical_faults = [&](const auto &qubits, std::int64_t first) {
    for (const auto q : qubits)
      observables.push_back(first + q);
    if (y_faults)
      for (const auto q : qubits)
        observables.push_back(2 * n + q);
    observables.push_back(-1);
  };
  for (std::int64_t i = 0; i < m; ++i) {
    // A bulk X check sees a crossing Y fault a round late.
    const bool late = y_faults && y_crosses_round && i >= num_z;
    const auto at_once = data_faults(i, y_faults);
    const auto own_round = data_faults(i, y_faults && !late);
    readout_rows.insert(readout_rows.end(), at_once.begin(), at_once.end());
    readout_rows.push_back(-1);
    bulk_rows.insert(bulk_rows.end(), own_round.begin(), own_round.end());
    bulk_rows.insert(bulk_rows.end(), {num_data + i, -1});
    if (late)
      for (const auto q : x_checks[i - num_z])
        next_rows.push_back(2 * n + q);
    next_rows.insert(next_rows.end(), {num_data + i, -1});
  }
  logical_faults(logical_z[0], 0);
  logical_faults(logical_x[0], n);
  bulk.num_faults = num_data + m;
  bulk.error_rates.assign(2 * n, y_faults ? p : folded);
  bulk.error_rates.resize(num_data + m, p);
  bulk.O_sparse = observables;
  bulk.seam_specs = {{seam_name::prev_round, {bulk_rows, {}}},
                     {seam_name::next_round, {next_rows, {}}}};
  readout.num_faults = num_data;
  readout.error_rates.assign(2 * n, y_faults ? p : folded);
  readout.error_rates.resize(num_data, p);
  readout.O_sparse = observables;
  readout.seam_specs = {{seam_name::prev_round, {readout_rows, {}}}};
  spec.seam = {seam_name::next_round, seam_name::prev_round};
  spec.phases = {{phase_name::dem_bulk, bulk},
                 {phase_name::dem_final, readout}};
  spec.connections = {{phase_name::dem_bulk, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_final}};
  return spec;
} // end - both_basis_surface_spec()

const cudaqx::heterogeneous_map correlated_matching{
    {"enable_correlations", true}};

// Independent merging, which correlated matching uses, so that the two
// decoders of a comparison differ in the correlations alone.
const cudaqx::heterogeneous_map independent_matching{
    {"merge_strategy", std::string{"independent"}}};

} // namespace

// A window records the fault columns that reach past its rows. Checked
// against the whole shot: a column is cut exactly when it has fewer rows in
// the window than in the shot.
TEST(DecodingWindow, RecordsTheFaultColumnsItCuts) {
  const auto spec = arbitrary_memory_spec(5);
  const auto tmpl = std::make_shared<const experiment_template>(spec);
  const std::size_t R = 15;
  const auto shot = make_whole_shot(spec, R);
  const auto &whole = shot.model.detector_error_matrix;
  std::size_t cut = 0;
  std::size_t windows_cut = 0;
  std::size_t windows_whole = 0;
  for (const auto &request : sweep_requests()) {
    const auto instances = window_instances(request, R);
    for (auto k = instances.begin; k < instances.end; ++k) {
      const auto w = window_from_dem_chunks(tmpl, request, k, R);
      const auto model = dense(w);
      std::vector<std::size_t> expected;
      SCOPED_TRACE("k=" + std::to_string(k));
      for (std::size_t g = 0; g < w.num_fault_columns; ++g) {
        const auto column =
            shot.column[w.rounds.begin] + w.fault_column_sources[g].front();
        std::size_t in_shot = 0;
        std::size_t in_window = 0;
        for (std::size_t r = 0; r < whole.shape()[0]; ++r)
          in_shot += whole.at({r, column});
        for (std::size_t r = 0; r < model.detector_error_matrix.shape()[0]; ++r)
          in_window += model.detector_error_matrix.at({r, g});
        if (in_window != in_shot)
          expected.push_back(g);
      }
      EXPECT_EQ(w.truncated_fault_columns, expected);
      cut += expected.size();
      ++(expected.empty() ? windows_whole : windows_cut);
    } // end - for(k)
  }
  // Both kinds of window occur, so neither answer is vacuous.
  EXPECT_GT(cut, 0u);
  EXPECT_GT(windows_cut, 0u);
  EXPECT_GT(windows_whole, 0u);
} // end - TEST(DecodingWindow, RecordsTheFaultColumnsItCuts)

// A decoder that asks is given the observables of its columns, the cut
// columns (the truncated fault columns and every crossing column) and the
// columns that are not faults (the virtual-outcome columns).
TEST(DecodingWindow, MakeWindowDecoderDescribesTheWindowToADecoderThatAsks) {
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  const std::size_t R = 20;
  auto truncate = layered(2, 2, 3).a;
  truncate.input = {port_disposition::open, std::nullopt,
                    input_boundary::truncate};
  std::size_t with_virtual = 0;
  std::size_t with_crossing = 0;
  std::size_t with_cut_faults = 0;
  for (const auto &request : {layered(2, 2, 3).a, truncate}) {
    const auto instances = window_instances(request, R);
    for (auto k = instances.begin; k < instances.end; ++k) {
      const auto w = window_from_dem_chunks(tmpl, request, k, R);
      const auto F = w.num_fault_columns;
      const auto V = w.num_virtual_outcome_columns;
      const auto C = w.num_crossing_columns;
      auto observables = w.model.o.to_nested_csc();
      auto truncated = w.truncated_fault_columns;
      const auto crossing = column_range_of(F + V, F + V + C);
      SCOPED_TRACE("k=" + std::to_string(k));
      observables.resize(F + V + C);
      truncated.insert(truncated.end(), crossing.begin(), crossing.end());
      last_window_description = {};
      ASSERT_NE(make_window_decoder(w, "window_asking_probe"), nullptr);
      const auto &d = last_window_description;
      EXPECT_TRUE(d.has_observable_model);
      EXPECT_EQ(d.num_columns, F + V + C);
      EXPECT_EQ(d.num_observables, w.model.o.num_rows());
      EXPECT_EQ(d.observables, observables);
      EXPECT_TRUE(d.has_truncated_columns);
      EXPECT_EQ(d.truncated_columns, truncated);
      EXPECT_TRUE(d.has_virtual_columns);
      EXPECT_EQ(d.virtual_columns, column_range_of(F, F + V));
      with_virtual += V > 0;
      with_crossing += C > 0;
      with_cut_faults += !w.truncated_fault_columns.empty();
    } // end - for(k)
  }
  // Each kind of column occurs in some window.
  EXPECT_GT(with_virtual, 0u);
  EXPECT_GT(with_crossing, 0u);
  EXPECT_GT(with_cut_faults, 0u);
} // end - TEST(MakeWindowDecoderDescribesTheWindowToADecoderThatAsks)

// A decoder that does not ask is made as before: no observable model and no
// parameter beyond the caller's, which it may reject as unknown.
TEST(DecodingWindow, MakeWindowDecoderLeavesOtherDecodersAsTheyWere) {
  const auto tmpl =
      std::make_shared<const experiment_template>(arbitrary_memory_spec(5));
  const auto w = window_from_dem_chunks(tmpl, layered(2, 2, 3).a, 1, 20);
  last_window_description = {};
  ASSERT_NE(make_window_decoder(w, "window_silent_probe"), nullptr);
  EXPECT_FALSE(last_window_description.has_observable_model);
  EXPECT_FALSE(last_window_description.has_truncated_columns);
  EXPECT_FALSE(last_window_description.has_virtual_columns);
  EXPECT_EQ(last_window_description.num_columns, w.num_decoder_columns());
}

// With correlated mechanisms that cross a round, the windows of the
// parallel_window pattern exercise every rule of correlated matching on a
// window, and each one builds.
//
// A window with open ports cuts the columns that cross its last round and
// adds virtual-outcome columns at its first, and names both to the decoder.
//
// A window with a closed output imports the rows past its last round but not
// the faults of those rounds. A wide column of its last round reaches into
// the imported rows, and the part of it that lies there is an edge that no
// column of the window provides: the decoder adds it as a remnant edge.
TEST(DecodingWindow, CorrelatedMatchingBuildsForEveryWindowOfACrossingModel) {
  constexpr std::size_t d = 3;
  const auto spec = both_basis_surface_spec(d, 0.006, true, true);
  const auto tmpl = std::make_shared<const experiment_template>(spec);
  const std::size_t R = 8 * d + 1;
  const auto graph = lowered_graph(spec, surface_params(d));
  const auto whole = pw_reference::whole_shot(spec, R);
  std::size_t with_cut_wide = 0;
  std::size_t with_virtual = 0;
  std::size_t with_wide_into_imports = 0;
  for (const auto &layer : graph.layers) {
    const auto instances = window_instances(layer.request, R);
    for (auto k = instances.begin; k < instances.end; ++k) {
      const auto w = window_from_dem_chunks(tmpl, layer.request, k, R);
      const auto columns = w.model.h.to_nested_csc();
      bool wide_into_imports = false;
      bool cut_wide = false;
      SCOPED_TRACE(layer.node + " k=" + std::to_string(k));
      for (std::size_t c = 0; c < w.num_fault_columns; ++c)
        wide_into_imports |=
            columns[c].size() > 2 && columns[c].back() >= w.num_own_rows;
      for (const auto c : w.truncated_fault_columns)
        cut_wide |= whole.h[whole.column[w.rounds.begin] + c].size() > 2;
      EXPECT_NE(make_window_decoder(w, "pymatching", correlated_matching),
                nullptr);
      with_cut_wide += cut_wide;
      with_virtual += w.num_virtual_outcome_columns > 0;
      with_wide_into_imports += wide_into_imports;
    } // end - for(k)
  }
  EXPECT_GT(with_cut_wide, 0u);
  EXPECT_GT(with_virtual, 0u);
  EXPECT_GT(with_wide_into_imports, 0u);
} // end - TEST(CorrelatedMatchingBuildsForEveryWindowOfACrossingModel)

// The parallel_window pattern decodes a model with correlated mechanisms
// when its decoder is correlated matching. On the distance-5 surface code
// with Y faults that cross a round, streamed asynchronously with four copies
// of each layer: it is right on the empty shot and on every single fault,
// wide ones included; its logical error rate over sampled shots is within
// 0.03 of correlated matching over the whole shot; and it is well below that
// of the same pattern with uncorrelated matching, which is given each Y
// folded into the X and Z faults of its round (see both_basis_surface_spec).
TEST(WindowedGraph, CorrelatedMatchingDecodesCorrelatedFaults) {
  constexpr std::size_t d = 5;
  constexpr std::size_t shots = 3000; // about 190 correlated failures
  constexpr double tolerance = 0.03;  // as SurfaceCodeTracksMonolithicMatching
  constexpr double p = 0.006;         // enough failures to compare rates
  const auto spec = both_basis_surface_spec(d, p, true, true);
  const auto graphlike = both_basis_surface_spec(d, p, false);
  const auto params = surface_params(d);
  const experiment_template tmpl(spec);
  const std::size_t R = 8 * d + 1; // two periods of the layout
  const auto s = pw_reference::whole_shot(spec, R);
  auto monolithic = get_decoder(
      "pymatching",
      decoder_init(sparse_binary_matrix(s.dem.detector_error_matrix),
                   sparse_binary_matrix(s.dem.observables_flips_matrix),
                   s.dem.error_rates),
      decoder_output_request{decode_result_type::errors}, correlated_matching);
  const auto graph_with = [&](const dem_chunks_spec &model,
                              const cudaqx::heterogeneous_map &decoder_params) {
    task_graph_options options;
    std::vector<task_graph_node_config> nodes;
    options.async_streaming = true;
    nodes.push_back(pattern_node(model, params, 4, "pymatching"));
    nodes.back().params = decoder_params;
    return decoding_task_graph::from_topology(std::move(nodes), pattern_edges(),
                                              options);
  };
  auto correlated = graph_with(spec, correlated_matching);
  auto uncorrelated = graph_with(graphlike, independent_matching);
  const auto record = correlated->get_num_msyn_per_round();
  const auto [detectors, errors] = dem_sampler::cpu::sample_dem(
      s.dem.detector_error_matrix, shots, s.dem.error_rates, 41);
  std::size_t correlated_wrong = 0;
  std::size_t uncorrelated_wrong = 0;
  std::size_t monolithic_wrong = 0;
  std::size_t wide = 0;
  const auto streamed = [&](decoding_task_graph &graph,
                            const std::vector<std::uint8_t> &syndrome) {
    return stream_shot(graph, memory_measurements(tmpl, R, syndrome), record);
  };
  // Without the option the pattern cannot take the wide columns at all.
  EXPECT_THROW(graph_with(spec, independent_matching), std::exception);
  for (std::size_t c = 0; c <= s.h.size(); ++c) {
    std::vector<std::uint8_t> fault(s.h.size(), 0);
    if (c < s.h.size())
      fault[c] = 1; // the last pass is the empty shot
    const auto syndrome = syndrome_of(s, fault);
    const auto truth = observables_of(s, fault);
    wide += c < s.h.size() && s.h[c].size() > 2;
    ASSERT_EQ(streamed(*correlated, syndrome), truth) << "column " << c;
    ASSERT_EQ(monolithic_observables(*monolithic, s, syndrome), truth)
        << "column " << c;
  }
  EXPECT_GT(wide, 0u) << "the model has no correlated mechanism";
  for (std::size_t i = 0; i < shots; ++i) {
    const auto syndrome = row_of(detectors, i);
    const auto truth = observables_of(s, row_of(errors, i));
    correlated_wrong += streamed(*correlated, syndrome) != truth;
    uncorrelated_wrong += streamed(*uncorrelated, syndrome) != truth;
    monolithic_wrong +=
        monolithic_observables(*monolithic, s, syndrome) != truth;
  }
  const auto rate = [&](std::size_t wrong) {
    return static_cast<double>(wrong) / static_cast<double>(shots);
  };
  EXPECT_NEAR(rate(correlated_wrong), rate(monolithic_wrong), tolerance)
      << "windowed " << correlated_wrong << ", monolithic " << monolithic_wrong
      << " of " << shots;
  // The gap is about a third of the uncorrelated failures; ask for a tenth.
  EXPECT_LT(correlated_wrong + uncorrelated_wrong / 10, uncorrelated_wrong)
      << "correlated " << correlated_wrong << ", uncorrelated "
      << uncorrelated_wrong << " of " << shots;
  EXPECT_GT(monolithic_wrong, 0u) << "no logical error to compare";
} // end - TEST(WindowedGraph, CorrelatedMatchingDecodesCorrelatedFaults)

// ---------------------------------------------------------------------------
// One-round models
// ---------------------------------------------------------------------------

namespace {

// The observable flip a graph over one_round_spec() gives for each of the
// four shots of its two checks, 10, 11, 01 and 00: data qubit 0, 1, 2 or
// none flipped, of which only qubit 0 flips the observable.
const std::vector<std::uint8_t> one_round_flips{1, 0, 0, 0};

// The flips @p graph decodes those four shots to, each streamed a
// measurement at a time with the last FINAL.
std::vector<std::uint8_t> stream_one_round_shots(decoding_task_graph &graph) {
  std::vector<std::uint8_t> flips;
  for (const std::vector<std::uint8_t> shot :
       {std::vector<std::uint8_t>{1, 0}, {1, 1}, {0, 1}, {0, 0}}) {
    graph.enqueue_syndrome(&shot[0], 1, round_type::BULK);
    graph.enqueue_syndrome(&shot[1], 1, round_type::FINAL);
    flips.push_back(graph.get_obs_corrections()[0]);
    graph.clear_corrections();
  }
  return flips;
}

// An ingest layer and a decode_window node over one_round_spec() with
// windows @p request, and W's own forward send when @p forward.
std::unique_ptr<decoding_task_graph>
one_round_graph(const window_request &request, bool forward,
                const task_graph_options &options) {
  std::vector<task_graph_node_config> nodes(2);
  std::vector<task_graph_edge> edges{
      {"measurements", "output", "ingest", "input"},
      {"ingest", "W", "W", "input"},
      {"W", "output", "output", "input"}};
  nodes[0].id = "ingest";
  nodes[0].kind = "ingest";
  nodes[0].dem = one_round_spec();
  nodes[0].windows = {{"W", request, ""}};
  nodes[1].id = "W";
  nodes[1].kind = "decode_window";
  nodes[1].decoder_type = "single_error_lut";
  if (forward) {
    nodes[1].node_params.insert("num_receives", std::size_t{1});
    edges.push_back({"W", "forward", "W", "receive_0", -1});
  }
  return decoding_task_graph::from_topology(std::move(nodes), std::move(edges),
                                            options);
} // end - one_round_graph()

} // namespace

// A model of one round, a phase with no connection, decodes as one window
// that spans the shot and is closed at both ends: synchronously and
// asynchronously, with the shot's two measurements in separate records.
TEST(WindowedGraph, AOneRoundModelDecodesAsOneWindow) {
  window_request whole;
  task_graph_options async;
  whole.period = 1;
  whole.commit = round_range{0, 1};
  whole.input = {port_disposition::closed, std::nullopt};
  whole.output = {port_disposition::closed, std::nullopt};
  async.async_streaming = true;
  for (const auto &options : {task_graph_options{}, async}) {
    SCOPED_TRACE(options.async_streaming ? "async" : "sync");
    auto graph = one_round_graph(whole, /*forward=*/false, options);
    ASSERT_TRUE(graph->supports_streaming())
        << graph->streaming_incompatibility_reason();
    EXPECT_EQ(stream_one_round_shots(*graph), one_round_flips);
  }
} // end - TEST(WindowedGraph, AOneRoundModelDecodesAsOneWindow)

// A layout whose windows reach past a one-round model is clipped to it: a
// sequential window committing one round and reading the next decodes the
// one round there is.
TEST(WindowedGraph, ALayoutIsClippedToAOneRoundModel) {
  auto graph = one_round_graph(sliding(1, 2), /*forward=*/true, {});
  EXPECT_EQ(stream_one_round_shots(*graph), one_round_flips);
}

// ---------------------------------------------------------------------------
// Flat matrices into ingest
// ---------------------------------------------------------------------------

namespace {

// The window spanning a whole-shot model: its one phase, closed at both
// ends.
window_request whole_shot_window() {
  window_request whole;
  whole.period = 1;
  whole.commit = round_range{0, 1};
  whole.input = {port_disposition::closed, std::nullopt};
  whole.output = {port_disposition::closed, std::nullopt};
  return whole;
}

// An ingest node on flat matrices @p d, @p o and @p h with priors @p rates,
// feeding one decode_window node whose one window spans the shot.
std::vector<task_graph_node_config> flat_ingest_nodes(
    std::vector<std::vector<uint32_t>> d, std::vector<std::vector<uint32_t>> o,
    std::vector<std::vector<uint32_t>> h, std::vector<double> rates) {
  std::vector<task_graph_node_config> nodes(2);
  nodes[0].id = "ingest";
  nodes[0].kind = "ingest";
  nodes[0].d_sparse = std::move(d);
  nodes[0].o_sparse = std::move(o);
  nodes[0].h_sparse = std::move(h);
  nodes[0].error_rates = std::move(rates);
  nodes[0].windows = {{"W", whole_shot_window(), ""}};
  nodes[1].id = "W";
  nodes[1].kind = "decode_window";
  nodes[1].decoder_type = "single_error_lut";
  return nodes;
} // end - flat_ingest_nodes()

// The edges of flat_ingest_nodes().
std::vector<task_graph_edge> flat_ingest_edges() {
  return {{"measurements", "output", "ingest", "input"},
          {"ingest", "W", "W", "input"},
          {"W", "output", "output", "input"}};
}

} // namespace

// Flat matrices are one phase holding the whole shot: the D, O, H and
// priors of one_round_spec() give its one phase back. An ingest node on
// them decodes one window spanning the shot.
TEST(WindowedGraph, IngestTakesFlatMatricesAsTheWholeShot) {
  const std::vector<std::vector<uint32_t>> d{{0}, {1}};
  const std::vector<std::vector<uint32_t>> o{{0}};
  const std::vector<std::vector<uint32_t>> h{{0, 1}, {1, 2}};
  const std::vector<double> rates{0.01, 0.02, 0.03};
  EXPECT_EQ(whole_shot_spec_from_flat(d, o, h, rates, "test"),
            one_round_spec());
  task_graph_options async;
  async.async_streaming = true;
  for (const auto &options : {task_graph_options{}, async}) {
    SCOPED_TRACE(options.async_streaming ? "async" : "sync");
    auto graph = decoding_task_graph::from_topology(
        flat_ingest_nodes(d, o, h, rates), flat_ingest_edges(), options);
    EXPECT_EQ(stream_one_round_shots(*graph), one_round_flips);
  }
  // Its schedule is one window on that template.
  const auto schedule = describe_schedule(flat_ingest_nodes(d, o, h, rates),
                                          flat_ingest_edges(), {}, 1);
  EXPECT_EQ(schedule.windows.size(), 1u);
} // end - TEST(WindowedGraph, IngestTakesFlatMatricesAsTheWholeShot)

// The flat matrices of a whole memory experiment, five rounds of the
// repetition code closed into D, O and H, decode through ingest and one
// window as the single_window node kind decodes the experiment: every
// single fault gives the same observable flip.
TEST(WindowedGraph, FlatMatricesDecodeAsTheSingleWindowKind) {
  constexpr std::size_t R = 5; // the fixture's rounds
  auto spec = arbitrary_memory_spec(R);
  spec.num_rounds = R;
  const experiment_template tmpl(spec);
  const auto d = dem_chunks_to_d_sparse(spec);
  const auto closed = decoder_init::from_dem_chunks_closed(
      spec, sparse_binary_matrix::from_nested_csr(
                static_cast<uint32_t>(d.size()),
                static_cast<uint32_t>(tmpl.measurement_offset(R, R)), d));
  const auto h = closed.detector_error_matrix().to_nested_csr();
  const auto columns = closed.detector_error_matrix().to_nested_csc();
  std::vector<task_graph_node_config> kind(1);
  kind[0].id = "sw";
  kind[0].kind = "single_window";
  kind[0].dem = spec;
  kind[0].decoder_type = "single_error_lut";
  auto by_kind = decoding_task_graph::from_topology(
      std::move(kind), {{"measurements", "output", "sw", "input"},
                        {"sw", "output", "output", "input"}});
  auto by_ingest = decoding_task_graph::from_topology(
      flat_ingest_nodes(d, closed.observable_flips_matrix().to_nested_csr(), h,
                        closed.error_rates()),
      flat_ingest_edges());
  std::size_t flipped = 0;
  for (std::size_t fault = 0; fault < columns.size(); ++fault) {
    std::vector<std::uint8_t> detectors(h.size(), 0);
    measurement_results shot;
    for (const auto row : columns[fault])
      detectors[row] = 1;
    shot.bits = memory_measurements(tmpl, R, detectors);
    const auto want = by_kind->run(shot).bits;
    EXPECT_EQ(by_ingest->run(shot).bits, want) << "fault " << fault;
    flipped += want.at(0);
  }
  EXPECT_GT(flipped, 0u) << "no fault flipped the observable";
} // end - TEST(WindowedGraph, FlatMatricesDecodeAsTheSingleWindowKind)

// Flat matrices need H and priors, which the windows' decoders are built
// from, and must agree in shape; each mistake is named.
TEST(WindowedGraph, FlatMatricesIntoIngestAreChecked) {
  const std::vector<std::vector<uint32_t>> d{{0}, {1}};
  const std::vector<std::vector<uint32_t>> o{{0}};
  const std::vector<std::vector<uint32_t>> h{{0, 1}, {1, 2}};
  const std::vector<double> rates{0.01, 0.02, 0.03};
  // Expect building the graph on these matrices to fail with @p text.
  const auto rejects = [&](std::vector<std::vector<uint32_t>> dd,
                           std::vector<std::vector<uint32_t>> oo,
                           std::vector<std::vector<uint32_t>> hh,
                           std::vector<double> rr, const std::string &text) {
    try {
      decoding_task_graph::from_topology(
          flat_ingest_nodes(std::move(dd), std::move(oo), std::move(hh),
                            std::move(rr)),
          flat_ingest_edges());
      ADD_FAILURE() << "expected: " << text;
    } catch (const std::invalid_argument &e) {
      EXPECT_NE(std::string(e.what()).find(text), std::string::npos)
          << e.what();
    }
  };
  rejects(d, o, {}, rates,
          "node 'ingest' of kind 'ingest' takes flat matrices as one phase "
          "holding the whole shot, which needs h_sparse and error_rates");
  rejects(d, o, h, {}, "needs h_sparse and error_rates");
  rejects(d, o, {{0, 1}}, rates,
          "d_sparse has 2 detector rows and the model 1");
  rejects(d, o, h, {0.01, 0.02},
          "h_sparse names fault column 2, but error_rates has 2 entries");
  rejects(d, {{3}}, h, rates,
          "o_sparse names fault column 3, but error_rates has 3 entries");
  rejects({{}, {}}, o, h, rates, "d_sparse reads no measurement");
} // end - TEST(WindowedGraph, FlatMatricesIntoIngestAreChecked)

// ---------------------------------------------------------------------------
// Stim DEMs into ingest
// ---------------------------------------------------------------------------

namespace {

// one_round_spec()'s model as Stim DEM text: its three faults, with their
// priors, detectors and observable.
const std::string one_round_stim_dem = "error(0.01) D0 L0\n"
                                       "error(0.02) D0 D1\n"
                                       "error(0.03) D1\n";

// An ingest node on Stim DEM @p text with measurement map @p d, feeding one
// decode_window node whose one window spans the shot.
std::vector<task_graph_node_config>
stim_ingest_nodes(const std::string &text,
                  std::vector<std::vector<uint32_t>> d) {
  auto nodes = flat_ingest_nodes(std::move(d), {}, {}, {});
  nodes[0].stim_dem = text;
  return nodes;
}

} // namespace

// A Stim DEM gives H, O and the priors, and the node's d_sparse the
// measurement map it does not carry. An ingest node takes the two as one
// phase holding the whole shot, and decodes as the single_window node kind
// decodes the same text and map.
TEST(WindowedGraph, IngestTakesAStimDemAsTheWholeShot) {
  const std::vector<std::vector<uint32_t>> d{{0}, {1}};
  std::vector<task_graph_node_config> kind(1);
  kind[0].id = "sw";
  kind[0].kind = "single_window";
  kind[0].stim_dem = one_round_stim_dem;
  kind[0].d_sparse = d;
  // The kind builds its inner decoder from the text and projects with its
  // own O.
  kind[0].o_sparse = {{0}};
  kind[0].decoder_type = "single_error_lut";
  auto by_kind = decoding_task_graph::from_topology(
      std::move(kind), {{"measurements", "output", "sw", "input"},
                        {"sw", "output", "output", "input"}});
  task_graph_options async;
  async.async_streaming = true;
  for (const auto &options : {task_graph_options{}, async}) {
    SCOPED_TRACE(options.async_streaming ? "async" : "sync");
    auto by_ingest = decoding_task_graph::from_topology(
        stim_ingest_nodes(one_round_stim_dem, d), flat_ingest_edges(), options);
    EXPECT_EQ(stream_one_round_shots(*by_ingest), one_round_flips);
  }
  for (const std::vector<std::uint8_t> bits :
       {std::vector<std::uint8_t>{1, 0}, {1, 1}, {0, 1}, {0, 0}}) {
    measurement_results shot;
    shot.bits = bits;
    auto by_ingest = decoding_task_graph::from_topology(
        stim_ingest_nodes(one_round_stim_dem, d), flat_ingest_edges());
    EXPECT_EQ(by_ingest->run(shot).bits, by_kind->run(shot).bits);
  }
  // The schedule is one window, as for the matrices.
  EXPECT_EQ(describe_schedule(stim_ingest_nodes(one_round_stim_dem, d),
                              flat_ingest_edges(), {}, 1)
                .windows.size(),
            1u);
} // end - TEST(WindowedGraph, IngestTakesAStimDemAsTheWholeShot)

// The text is the whole model, so matrices beside it are refused, and the
// measurement map must have the text's detectors.
TEST(WindowedGraph, AStimDemIntoIngestIsChecked) {
  // Expect building @p nodes to fail with @p text.
  const auto rejects = [](std::vector<task_graph_node_config> nodes,
                          const std::string &text) {
    try {
      decoding_task_graph::from_topology(std::move(nodes), flat_ingest_edges());
      ADD_FAILURE() << "expected: " << text;
    } catch (const std::invalid_argument &e) {
      EXPECT_NE(std::string(e.what()).find(text), std::string::npos)
          << e.what();
    }
  };
  auto with_h = stim_ingest_nodes(one_round_stim_dem, {{0}, {1}});
  with_h[0].h_sparse = {{0, 1}, {1, 2}};
  rejects(std::move(with_h),
          "node 'ingest' of kind 'ingest' takes its whole model from "
          "stim_dem, so it cannot also set h_sparse, o_sparse or error_rates");
  rejects(stim_ingest_nodes(one_round_stim_dem, {{0}}),
          "d_sparse has 1 detector rows and the model 2");
} // end - TEST(WindowedGraph, AStimDemIntoIngestIsChecked)

// ---------------------------------------------------------------------------
// Flat matrices split into rounds
// ---------------------------------------------------------------------------

namespace {

// A memory experiment as flat matrices: D, O, H and the priors.
struct flat_model {
  std::vector<std::vector<uint32_t>> d, o, h;
  std::vector<double> rates;
};

// @p spec closed over @p R rounds, as flat matrices.
flat_model flat_model_of(dem_chunks_spec spec, std::size_t R) {
  flat_model model;
  spec.num_rounds = R;
  const experiment_template tmpl(spec);
  model.d = dem_chunks_to_d_sparse(spec);
  const auto closed = decoder_init::from_dem_chunks_closed(
      spec, sparse_binary_matrix::from_nested_csr(
                static_cast<uint32_t>(model.d.size()),
                static_cast<uint32_t>(tmpl.measurement_offset(R, R)), model.d));
  model.h = closed.detector_error_matrix().to_nested_csr();
  model.o = closed.observable_flips_matrix().to_nested_csr();
  model.rates = closed.error_rates();
  return model;
}

// The nodes of an ingest node on @p model, whose @p rounds parameters state
// its rounds, feeding decode_window node W the windows of @p g's layer; W
// receives the window before's forward send when @p g has that edge.
std::vector<task_graph_node_config>
split_flat_nodes(const flat_model &model,
                 const cudaqx::heterogeneous_map &rounds,
                 const window_graph &g) {
  std::vector<task_graph_node_config> nodes(2);
  nodes[0].id = "ingest";
  nodes[0].kind = "ingest";
  nodes[0].d_sparse = model.d;
  nodes[0].o_sparse = model.o;
  nodes[0].h_sparse = model.h;
  nodes[0].error_rates = model.rates;
  nodes[0].node_params = rounds;
  nodes[0].windows = {{"W", g.layers.at(0).request, ""}};
  nodes[1].id = "W";
  nodes[1].kind = "decode_window";
  nodes[1].decoder_type = "single_error_lut";
  if (!g.edges.empty())
    nodes[1].node_params.insert("num_receives", std::size_t{1});
  return nodes;
}

// The edges of split_flat_nodes() for layout @p g.
std::vector<task_graph_edge> split_flat_edges(const window_graph &g) {
  auto edges = flat_ingest_edges();
  edges.insert(edges.end(), g.edges.begin(), g.edges.end());
  return edges;
}

// The rounds of wide_readout_spec(): four checks a round, then the readout
// round's five data qubits, the last of which no detector reads, so the
// matrices alone show four. The readout round's width places it, and a
// shot may have any length.
cudaqx::heterogeneous_map wide_rounds_of_any_length() {
  return {{"num_syndromes_per_round", std::size_t{4}},
          {"num_final_measurements", std::size_t{5}}};
}

// The same rounds with their number, @p R, which every shot then has.
cudaqx::heterogeneous_map wide_rounds(std::size_t R) {
  auto rounds = wide_rounds_of_any_length();
  rounds.insert("num_rounds", R);
  return rounds;
}

} // namespace

// Flat matrices whose node states their rounds are split into a phase per
// round, the repeating ones as one bulk phase, so windows slide over them
// and a shot may have any length: the matrices of an eight-round experiment
// with a wider readout round stream as the reference decodes the model they
// came from, at every length, under a sequential and a guard layout. The
// readout round's width, without the number of rounds, places it.
TEST(WindowedGraph, FlatMatricesSplitIntoRoundsSlideOverAnyShot) {
  const auto model = flat_model_of(wide_readout_spec(), 8);
  const auto rounds = wide_rounds_of_any_length();
  const auto spec =
      spec_from_flat(model.d, model.o, model.h, model.rates, rounds, "test");
  task_graph_options async;
  async.async_streaming = true;
  // The first round, the bulk and the readout round.
  EXPECT_EQ(spec.phases.size(), 3u);
  EXPECT_TRUE(spec.has_repeating_phase());
  EXPECT_FALSE(spec.num_rounds.has_value());
  EXPECT_EQ(spec.measurements_per_round, std::optional<uint64_t>{4});
  for (const auto &options : {task_graph_options{}, async}) {
    SCOPED_TRACE(options.async_streaming ? "async" : "sync");
    const auto g = sliding_graph(2, 5);
    auto graph = decoding_task_graph::from_topology(
        split_flat_nodes(model, rounds, g), split_flat_edges(g), options);
    expect_graph_streams(*graph, g, 0);
  }
  const auto guard = guard_graph(2, 1, 1);
  auto independent = decoding_task_graph::from_topology(
      split_flat_nodes(model, rounds, guard), split_flat_edges(guard), async);
  expect_graph_streams(*independent, guard, 5);
  // Without its rounds the model is the whole shot.
  EXPECT_EQ(spec_from_flat(model.d, model.o, model.h, model.rates, {}, "test"),
            whole_shot_spec_from_flat(model.d, model.o, model.h, model.rates,
                                      "test"));
} // end - TEST(WindowedGraph, FlatMatricesSplitIntoRoundsSlideOverAnyShot)

// A node that states num_rounds gives the model that length, as a
// dem_chunks model states its own: the split is the one the readout round's
// width gives, with num_rounds kept, and the graph decodes shots of that
// length as the reference decodes the model the matrices came from.
TEST(WindowedGraph, FlatMatricesThatStateNumRoundsKeepTheShotLength) {
  constexpr std::size_t R = 8; // the matrices' rounds
  const auto spec = wide_readout_spec();
  const auto model = flat_model_of(spec, R);
  const experiment_template tmpl(spec);
  const auto g = sliding_graph(2, 5);
  auto of_any_length = spec_from_flat(model.d, model.o, model.h, model.rates,
                                      wide_rounds_of_any_length(), "test");
  const auto stated = spec_from_flat(model.d, model.o, model.h, model.rates,
                                     wide_rounds(R), "test");
  std::size_t flipped = 0; // shots whose expected value is not zero
  EXPECT_FALSE(of_any_length.num_rounds.has_value());
  EXPECT_EQ(stated.num_rounds, std::optional<uint64_t>{R});
  of_any_length.num_rounds = R;
  EXPECT_EQ(of_any_length, stated);
  auto graph = decoding_task_graph::from_topology(
      split_flat_nodes(model, wide_rounds(R), g), split_flat_edges(g));
  parallel_window_reference reference(spec, g, R, "single_error_lut");
  const auto &s = reference.model();
  for (std::size_t c = 0; c < s.h.size(); ++c) {
    const auto detectors = detectors_of(s, c);
    const auto want = reference.decode(detectors).frame;
    flipped += std::count(want.begin(), want.end(), 1) != 0;
    EXPECT_EQ(stream_shot(*graph, memory_measurements(tmpl, R, detectors),
                          graph->get_num_msyn_per_round()),
              want)
        << "column " << c;
  }
  EXPECT_GT(flipped, 0u);
} // end - TEST(WindowedGraph, FlatMatricesThatStateNumRoundsKeepTheShotLength)

// With rounds of one width, num_syndromes_per_round alone gives them. The
// matrices of a six-round experiment then decode as the model they came
// from, under one sequential layout: every single fault of shots of three
// to twelve rounds gets the same correction.
TEST(WindowedGraph, FlatMatricesOfEqualRoundsSplitByTheirWidth) {
  const auto spec = arbitrary_memory_spec(5);
  const auto model = flat_model_of(spec, 6);
  const auto g = sliding_graph(2, 4);
  const experiment_template tmpl(spec);
  std::vector<task_graph_node_config> chunked(2);
  std::size_t corrected = 0; // shots whose correction is not zero
  chunked[0].id = "ingest";
  chunked[0].kind = "ingest";
  chunked[0].dem = spec;
  chunked[0].windows = {{"W", g.layers.at(0).request, ""}};
  chunked[1].id = "W";
  chunked[1].kind = "decode_window";
  chunked[1].decoder_type = "single_error_lut";
  chunked[1].node_params.insert("num_receives", std::size_t{1});
  auto by_chunks = decoding_task_graph::from_topology(std::move(chunked),
                                                      split_flat_edges(g));
  auto by_matrices = decoding_task_graph::from_topology(
      split_flat_nodes(model, {{"num_syndromes_per_round", std::size_t{4}}}, g),
      split_flat_edges(g));
  for (std::size_t R = 3; R <= 12; ++R) {
    const auto shot = flat_model_of(spec, R);
    SCOPED_TRACE("R=" + std::to_string(R));
    for (std::size_t fault = 0; fault < shot.rates.size(); ++fault) {
      std::vector<std::uint8_t> detectors(shot.h.size(), 0);
      for (std::size_t row = 0; row < shot.h.size(); ++row)
        detectors[row] = std::find(shot.h[row].begin(), shot.h[row].end(),
                                   fault) != shot.h[row].end();
      const auto measurements = memory_measurements(tmpl, R, detectors);
      const auto want = stream_shot(*by_chunks, measurements, 4);
      EXPECT_EQ(stream_shot(*by_matrices, measurements, 4), want)
          << "fault " << fault;
      corrected += std::count(want.begin(), want.end(), 1) != 0;
    }
  } // end - for(R)
  EXPECT_GT(corrected, 0u);
} // end - TEST(WindowedGraph, FlatMatricesOfEqualRoundsSplitByTheirWidth)

// A model split into rounds still decodes as one window: a window that
// commits as many rounds as the shot has spans it, and corrects every
// single fault as the whole-shot form of the same matrices does.
TEST(WindowedGraph, FlatMatricesSplitIntoRoundsStillDecodeAsOneWindow) {
  constexpr std::size_t R = 6; // the shot's rounds
  const auto spec = arbitrary_memory_spec(5);
  const auto model = flat_model_of(spec, R);
  const auto g = sliding_graph(R, R + 1);
  const experiment_template tmpl(spec);
  const cudaqx::heterogeneous_map rounds{
      {"num_syndromes_per_round", std::size_t{4}}};
  auto whole = decoding_task_graph::from_topology(
      flat_ingest_nodes(model.d, model.o, model.h, model.rates),
      flat_ingest_edges());
  auto split = decoding_task_graph::from_topology(
      split_flat_nodes(model, rounds, g), split_flat_edges(g));
  std::size_t corrected = 0; // shots whose correction is not zero
  EXPECT_EQ(describe_schedule(split_flat_nodes(model, rounds, g),
                              split_flat_edges(g), {}, R)
                .windows.size(),
            1u);
  for (std::size_t fault = 0; fault < model.rates.size(); ++fault) {
    std::vector<std::uint8_t> detectors(model.h.size(), 0);
    measurement_results shot;
    for (std::size_t row = 0; row < model.h.size(); ++row)
      detectors[row] = std::find(model.h[row].begin(), model.h[row].end(),
                                 fault) != model.h[row].end();
    shot.bits = memory_measurements(tmpl, R, detectors);
    const auto want = whole->run(shot).bits;
    EXPECT_EQ(split->run(shot).bits, want) << "fault " << fault;
    corrected += std::count(want.begin(), want.end(), 1) != 0;
  }
  EXPECT_GT(corrected, 0u);
} // end - TEST(FlatMatricesSplitIntoRoundsStillDecodeAsOneWindow)

// The rounds a node states must fit its matrices, which must split at
// them, and a template gives its rounds itself; each mistake is named.
TEST(WindowedGraph, FlatMatricesSplitIntoRoundsAreChecked) {
  const auto model = flat_model_of(wide_readout_spec(), 8);
  const auto g = sliding_graph(2, 5);
  // Building the graph on @p matrices with @p rounds.
  const auto build = [&](const flat_model &matrices,
                         const cudaqx::heterogeneous_map &rounds) {
    return [&, matrices, rounds] {
      decoding_task_graph::from_topology(split_flat_nodes(matrices, rounds, g),
                                         split_flat_edges(g));
    };
  };
  auto no_priors = model;
  no_priors.rates.clear();
  // Rounds of four measurements, @p rounds of them when not zero, the last
  // of @p last when not zero.
  const auto stated = [](std::size_t rounds, std::size_t last) {
    cudaqx::heterogeneous_map params{
        {"num_syndromes_per_round", std::size_t{4}}};
    if (rounds != 0)
      params.insert("num_rounds", rounds);
    if (last != 0)
      params.insert("num_final_measurements", last);
    return params;
  };
  expect_error(build(model, {{"num_syndromes_per_round", std::size_t{3}}}),
               "node 'ingest' of kind 'ingest': num_syndromes_per_round 3 "
               "does not divide the 32 measurements d_sparse reads; give "
               "num_final_measurements for a last round of another width");
  expect_error(build(model, stated(10, 0)),
               "num_rounds 10 of 4 measurements leave the last round none "
               "of the 32 that d_sparse reads");
  expect_error(build(model, {{"num_rounds", std::size_t{8}}}),
               "num_rounds needs num_syndromes_per_round");
  expect_error(build(model, {{"num_final_measurements", std::size_t{5}}}),
               "num_final_measurements needs num_syndromes_per_round");
  expect_error(build(model, stated(0, 3)),
               "a last round of 3 measurements starts at no round of 4: "
               "d_sparse reads 32 measurements");
  expect_error(build(model, stated(8, 3)),
               "num_final_measurements is 3, but d_sparse reads 4 "
               "measurements of the last round");
  expect_error(build(no_priors, wide_rounds(8)),
               "takes flat matrices split into rounds, which needs h_sparse "
               "and error_rates");
  // Rounds of five measurements do not line up with the model's four, so
  // no two of them are alike.
  expect_error(build(model, {{"num_syndromes_per_round", std::size_t{5}},
                             {"num_rounds", std::size_t{7}},
                             {"num_final_measurements", std::size_t{3}}}),
               "node 'ingest' of kind 'ingest'", "found no repeating round");
  // Three rounds have no two alike.
  expect_error(build(flat_model_of(wide_readout_spec(), 3), wide_rounds(3)),
               "found no repeating round");
  expect_error(
      [&] {
        auto nodes = split_flat_nodes(model, wide_rounds(8), g);
        nodes[0].dem = wide_readout_spec();
        decoding_task_graph::from_topology(std::move(nodes),
                                           split_flat_edges(g));
      },
      "states the rounds of flat matrices, but has a dem_chunks template");
} // end - TEST(WindowedGraph, FlatMatricesSplitIntoRoundsAreChecked)

// A Stim DEM is split into rounds as the matrices it holds are: the text of
// the eight-round experiment, with its measurement map, streams as the
// reference decodes the model.
TEST(WindowedGraph, AStimDemSplitsIntoRounds) {
  const auto model = flat_model_of(wide_readout_spec(), 8);
  const auto g = sliding_graph(2, 5);
  std::string text;
  char prior[32];
  for (std::size_t fault = 0; fault < model.rates.size(); ++fault) {
    std::snprintf(prior, sizeof(prior), "%.17g", model.rates[fault]);
    text += std::string("error(") + prior + ")";
    for (std::size_t row = 0; row < model.h.size(); ++row)
      if (std::find(model.h[row].begin(), model.h[row].end(), fault) !=
          model.h[row].end())
        text += " D" + std::to_string(row);
    for (std::size_t row = 0; row < model.o.size(); ++row)
      if (std::find(model.o[row].begin(), model.o[row].end(), fault) !=
          model.o[row].end())
        text += " L" + std::to_string(row);
    text += "\n";
  }
  auto nodes =
      split_flat_nodes({model.d, {}, {}, {}}, wide_rounds_of_any_length(), g);
  nodes[0].stim_dem = text;
  auto graph =
      decoding_task_graph::from_topology(std::move(nodes), split_flat_edges(g));
  expect_graph_streams(*graph, g, 0);
} // end - TEST(WindowedGraph, AStimDemSplitsIntoRounds)

} // namespace cudaq::qec
