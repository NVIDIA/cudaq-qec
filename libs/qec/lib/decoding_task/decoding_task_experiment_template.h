/* -*- C++ -*-
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Internal header: experiment_template, a dem_chunks_spec viewed as a shot of
// any length. It gives the phase, chunk and row, column and measurement
// offsets of any round without expanding the whole shot, for the decoding
// windows built on it. Never included from a public header.

#pragma once

#include "cuda-qx/core/heterogeneous_map.h"
#include "cudaq/qec/extended_dem.h"
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cudaq::qec {

/// A dem_chunks_spec as a shot of R rounds: prefix phases, then the repeating
/// phase, then suffix phases. Round r is chunk r; its detector rows are that
/// chunk's to_seam band, so a fault touches at most its own round and the
/// next. A spec without a repeating phase admits only its own chain length.
/// Without D_sparse rows every round has the same detectors.
class experiment_template {
public:
  /// @param spec The experiment. num_rounds, when set on a repeating spec,
  /// must be one the spec admits; queries take their own shot length.
  /// @throws std::invalid_argument if the spec is invalid, if num_rounds is
  /// below min_rounds(), if a chunk spans other than one round, if a suffix
  /// phase other than the last differs from bulk in measurement width, or if
  /// rounds differ in detectors without D_sparse rows.
  explicit experiment_template(dem_chunks_spec spec);

  /// The validated spec.
  const dem_chunks_spec &spec() const { return spec_; }
  /// Whether the spec has a repeating phase, so admits any R >= min_rounds().
  bool repeats() const { return repeats_; }
  /// Rounds before the repeating phase; every round when it does not repeat.
  std::size_t prefix_rounds() const { return prefix_.size(); }
  /// Rounds after the repeating phase.
  std::size_t suffix_rounds() const { return suffix_.size(); }
  /// Shortest shot the spec admits.
  std::size_t min_rounds() const { return min_rounds_; }
  /// Rounds a fault reaches past its own: 1 if some fault touches the next
  /// round, else 0.
  std::size_t max_span() const { return max_span_; }
  /// Observables every phase carries.
  std::size_t num_observables() const { return num_observables_; }
  /// The last phase's m2o_sparse; empty if it has none.
  const std::vector<std::int64_t> &readout() const {
    return spec_.get_phase(last_).m2o_sparse;
  }
  /// Whether any phase carries m2o_sparse.
  bool has_readout() const { return spec_.has_readout(); }
  /// Whether the last phase carries m2o_sparse and no other does, so the
  /// readout round reads every observable a shot reads.
  bool reads_only_at_end() const {
    for (const auto &e : spec_.phases)
      if (e.id != last_ && !e.spec.m2o_sparse.empty())
        return false;
    return !readout().empty();
  }
  /// The m2o_sparse of round @p r's phase in an @p R-round shot; may be
  /// empty.
  const std::vector<std::int64_t> &readout_of(std::size_t r,
                                              std::size_t R) const {
    return spec_.get_phase(phase(r, R)).m2o_sparse;
  }

  // The rounds of an R-round shot are [0, R). phase() and chunk() take r < R;
  // the offsets take r <= R, where R gives the shot's total. All throw
  // std::invalid_argument for other r, or if the spec does not admit R.

  /// Phase of round r.
  phase_id phase(std::size_t r, std::size_t R) const;
  /// Chunk r, carrying from_seam unless it ends the shot.
  const extended_dem &chunk(std::size_t r, std::size_t R) const;
  /// Detector rows before round r.
  std::size_t row_offset(std::size_t r, std::size_t R) const;
  /// Fault columns before round r.
  std::size_t column_offset(std::size_t r, std::size_t R) const;
  /// Measurements before round r in the stream: each round's count when the
  /// spec carries D_sparse rows, else one per detector (the memory
  /// convention). Throws if a phase with D_sparse rows has no count.
  std::size_t measurement_offset(std::size_t r, std::size_t R) const;

private:
  /// A phase's chunk inside the shot and at its end, with its sizes.
  struct phase_chunks {
    extended_dem inner;
    extended_dem last;
    std::size_t rows = 0;
    std::size_t faults = 0;
    std::optional<std::size_t> measurements; ///< Width in the stream
  };
  /// Throws if the spec does not admit an R-round shot, or if r > last.
  void check_round(std::size_t r, std::size_t last, std::size_t R) const;
  /// Throws unless phase @p id's round and outgoing seam are as wide as the
  /// first phase's round, recorded in @p uniform, which a spec without
  /// D_sparse rows needs.
  void check_uniform_round(
      phase_id id, const phase_chunks &p,
      std::optional<std::pair<phase_id, std::size_t>> &uniform) const;
  /// Sum of size(phase) over rounds [0, r) of an R-round shot.
  template <typename Size>
  std::size_t sum_before(std::size_t r, std::size_t R, Size size) const;

  dem_chunks_spec spec_;
  bool repeats_ = false;
  std::vector<phase_id> prefix_;
  std::vector<phase_id> suffix_;
  phase_id bulk_;
  phase_id last_;
  std::size_t min_rounds_ = 0;
  std::size_t max_span_ = 0;
  std::size_t num_observables_ = 0;
  std::map<phase_id, phase_chunks> phases_;
  /// Detector rows before each prefix round and each suffix round, from the
  /// start of the prefix and of the suffix, and of a bulk round, so
  /// row_offset(), which a decode_window fire checks against, is O(1).
  std::vector<std::size_t> prefix_rows_;
  std::vector<std::size_t> suffix_rows_;
  std::size_t bulk_rows_ = 0;
};

/// The model flat matrices describe: one phase holding the whole shot, with
/// no connections, so one window spans it. The shot may be many rounds of an
/// experiment; dem_chunks counts the phase as one.
/// @param d_sparse The measurements each detector reads, a row a detector.
/// @param o_sparse The fault columns each observable reads; may be empty.
/// @param h_sparse The fault columns that flip each detector.
/// @param error_rates Each fault column's prior.
/// @param what The caller's name for the model, which starts each message.
/// @throws std::invalid_argument naming @p what if h_sparse or error_rates
/// is empty, d_sparse and h_sparse differ in rows, no detector reads a
/// measurement, or a row names a fault column past error_rates.
dem_chunks_spec
whole_shot_spec_from_flat(const std::vector<std::vector<uint32_t>> &d_sparse,
                          const std::vector<std::vector<uint32_t>> &o_sparse,
                          const std::vector<std::vector<uint32_t>> &h_sparse,
                          const std::vector<double> &error_rates,
                          const std::string &what);

/// whole_shot_spec_from_flat() for a model given as Stim DEM text, which
/// carries H, O and the priors; @p d_sparse is the measurement map it does
/// not carry.
/// @throws std::invalid_argument as whole_shot_spec_from_flat() does, or if
/// the text does not parse.
dem_chunks_spec whole_shot_spec_from_stim_dem(
    const std::string &stim_dem,
    const std::vector<std::vector<uint32_t>> &d_sparse,
    const std::string &what);

/// Whether a node's @p params state the rounds of its flat matrices:
/// num_syndromes_per_round, num_rounds or num_final_measurements.
bool states_flat_rounds(const cudaqx::heterogeneous_map &params);

/// The model flat matrices describe for a node with @p params. With
/// num_syndromes_per_round the shot is split into its rounds
/// (details::split_rounds()): every round holds that many measurements, or
/// with num_final_measurements every round but the last, which holds that
/// many. The rounds that repeat become one bulk phase, so the model admits
/// shots of any length. num_rounds is the model's num_rounds, the length of
/// every shot; it also places a last round of another width, which then
/// holds num_final_measurements or, by default, the rest of those d_sparse
/// reads. Without num_syndromes_per_round the model is
/// whole_shot_spec_from_flat()'s.
/// @throws std::invalid_argument naming @p what as
/// whole_shot_spec_from_flat() and details::split_rounds() do, or if
/// num_rounds or num_final_measurements is set without
/// num_syndromes_per_round, the rounds do not fit the measurements d_sparse
/// reads, or the model has more than 64 observables.
dem_chunks_spec
spec_from_flat(const std::vector<std::vector<uint32_t>> &d_sparse,
               const std::vector<std::vector<uint32_t>> &o_sparse,
               const std::vector<std::vector<uint32_t>> &h_sparse,
               const std::vector<double> &error_rates,
               const cudaqx::heterogeneous_map &params,
               const std::string &what);

/// spec_from_flat() for a model given as Stim DEM text, as
/// whole_shot_spec_from_stim_dem() is whole_shot_spec_from_flat()'s.
/// @throws std::invalid_argument as spec_from_flat() does, or if the text
/// does not parse.
dem_chunks_spec
spec_from_stim_dem(const std::string &stim_dem,
                   const std::vector<std::vector<uint32_t>> &d_sparse,
                   const cudaqx::heterogeneous_map &params,
                   const std::string &what);

} // namespace cudaq::qec
