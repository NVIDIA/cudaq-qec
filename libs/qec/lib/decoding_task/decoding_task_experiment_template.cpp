/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// experiment_template: splits a dem_chunks_spec into prefix, repeating and
// suffix phases once, prebuilds each phase's chunk, and answers per-round
// questions in closed form, so no query expands the whole shot.

#include "decoding_task_experiment_template.h"
#include "sparse_dem_from_stim_text.h"
#include "cudaq/qec/dem_chunks_memory.h"
#include "cudaq/qec/sparse_binary_matrix.h"
#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

namespace cudaq::qec {

// Whether some fault of chunk c touches its from_seam band, the next round,
// whether or not it touches its own round too.
static bool reaches_next_round(const extended_dem &c, seam_id from) {
  if (!c.has_seam(from))
    return false;
  const auto band = c.get_seam(from);
  const auto h = c.H.to_csc();
  return std::any_of(h.indices().begin(), h.indices().end(), [&](auto row) {
    return row >= band.row_begin && row < band.row_end;
  });
}

// Takes the phase layout from the spec, then builds each phase's chunk twice:
// inside the shot, and ending it without from_seam. A spec without a
// repeating phase is all prefix.
experiment_template::experiment_template(dem_chunks_spec spec)
    : spec_(std::move(spec)) {
  const auto to = spec_.seam.to_seam;
  const auto from = spec_.seam.from_seam;
  std::optional<std::pair<phase_id, std::size_t>> uniform;
  std::set<phase_id> chain;
  spec_.validate();
  repeats_ = spec_.has_repeating_phase();
  if (repeats_) {
    auto layout = spec_.layout();
    prefix_ = std::move(layout.prefix);
    bulk_ = layout.repeating;
    suffix_ = std::move(layout.suffix);
    last_ = suffix_.empty() ? bulk_ : suffix_.back();
    min_rounds_ = std::max<uint64_t>(2, spec_.minimum_rounds());
  } else {
    prefix_ = spec_.phase_sequence();
    last_ = prefix_.back();
    min_rounds_ = prefix_.size();
  }
  if (repeats_ && spec_.num_rounds && *spec_.num_rounds < min_rounds_)
    throw std::invalid_argument("experiment_template: num_rounds " +
                                std::to_string(*spec_.num_rounds) +
                                " is below the " + std::to_string(min_rounds_) +
                                " rounds the phase chain needs");
  num_observables_ = spec_.num_observables();
  chain.insert(prefix_.begin(), prefix_.end());
  chain.insert(suffix_.begin(), suffix_.end());
  if (repeats_)
    chain.insert(bulk_);

  // A phase no connection reaches is in no shot, so it is not built.
  for (const auto &entry : spec_.phases) {
    if (!chain.count(entry.id))
      continue;
    const auto context = "dem_chunks." + entry.id.name();
    phase_chunks p{dem_chunk_from_spec(entry.spec, {to, from}, context),
                   dem_chunk_from_spec(entry.spec, {to}, context)};
    // Zone edges must fall on chunk edges, so a chunk is one round: its
    // detectors are its to_seam band, with no interior rows of later rounds.
    if (p.inner.num_interior_rows() != 0)
      throw std::invalid_argument("experiment_template: phase '" +
                                  entry.id.name() +
                                  "' spans more than one round");
    p.rows = spec_.detectors_of(entry.spec, context);
    p.faults = p.inner.num_faults();
    // The round's width in the stream: its count with D_sparse rows, else
    // one measurement per detector, the memory convention, which ignores
    // any count.
    if (!spec_.has_D_sparse())
      p.measurements = p.rows;
    else if (entry.spec.num_measurements || spec_.measurements_per_round)
      p.measurements = spec_.measurements_of(entry.spec);
    if (reaches_next_round(p.inner, from))
      max_span_ = 1;
    if (!spec_.has_D_sparse())
      check_uniform_round(entry.id, p, uniform);
    phases_.emplace(entry.id, std::move(p));
  } // end - for(entry)

  // A round arriving before FINAL is read at the bulk width, so only the
  // shot's last phase may differ from it.
  for (std::size_t i = 0; repeats_ && i + 1 < suffix_.size(); ++i)
    if (phases_.at(suffix_[i]).measurements != phases_.at(bulk_).measurements)
      throw std::invalid_argument(
          "experiment_template: suffix phase '" + suffix_[i].name() +
          "' precedes FINAL, so it needs the bulk measurement width");

  prefix_rows_.assign(1, 0);
  for (const auto &id : prefix_)
    prefix_rows_.push_back(prefix_rows_.back() + phases_.at(id).rows);
  suffix_rows_.assign(1, 0);
  for (const auto &id : suffix_)
    suffix_rows_.push_back(suffix_rows_.back() + phases_.at(id).rows);
  if (repeats_)
    bulk_rows_ = phases_.at(bulk_).rows;
} // end - experiment_template::experiment_template()

// Detector k of a round without D_sparse rows differences measurement k of
// that round and of the one before, the memory convention of
// dem_chunks_to_d_sparse(), which needs every seam band as wide as the first
// phase's round. A wider round would read its own measurements as the
// previous round's.
void experiment_template::check_uniform_round(
    phase_id id, const phase_chunks &p,
    std::optional<std::pair<phase_id, std::size_t>> &uniform) const {
  const auto from = spec_.seam.from_seam;
  const std::size_t next =
      p.inner.has_seam(from) ? p.inner.get_seam(from).num_rows() : 0;
  const auto fail = [&](const std::string &what) {
    throw std::invalid_argument(
        "experiment_template: without D_sparse rows every round needs the "
        "same detectors, so a round's measurements line up with the last "
        "round's; phase '" +
        id.name() + "' has " + std::to_string(p.rows) +
        " detectors a round, but " + what);
  };
  if (!uniform)
    uniform = std::pair{id, p.rows};
  if (p.rows != uniform->second)
    fail("phase '" + uniform->first.name() + "' has " +
         std::to_string(uniform->second));
  if (next != 0 && next != p.rows)
    fail("its outgoing seam reaches " + std::to_string(next));
} // end - experiment_template::check_uniform_round()

// Rejects shot lengths the spec does not admit, and rounds past last. Checks
// R first, so last = R - 1 cannot wrap unchecked.
void experiment_template::check_round(std::size_t r, std::size_t last,
                                      std::size_t R) const {
  if (R < min_rounds_)
    throw std::invalid_argument("experiment_template: a " + std::to_string(R) +
                                "-round shot is shorter than the minimum of " +
                                std::to_string(min_rounds_));
  if (!repeats_ && R != min_rounds_)
    throw std::invalid_argument(
        "experiment_template: a spec without a repeating phase admits only " +
        std::to_string(min_rounds_) + "-round shots, not " + std::to_string(R));
  if (r > last)
    throw std::invalid_argument(
        "experiment_template: round " + std::to_string(r) + " is past " +
        std::to_string(last) + " in a " + std::to_string(R) + "-round shot");
} // end - experiment_template::check_round()

// Prefix rounds count from the start, suffix rounds from the end.
phase_id experiment_template::phase(std::size_t r, std::size_t R) const {
  const auto tail = R - suffix_.size();
  check_round(r, R - 1, R);
  if (r < prefix_.size())
    return prefix_[r];
  return r < tail ? bulk_ : suffix_[r - tail];
}

// The shot's last chunk has no next round, so it carries no from_seam.
const extended_dem &experiment_template::chunk(std::size_t r,
                                               std::size_t R) const {
  const auto &p = phases_.at(phase(r, R));
  return r + 1 < R ? p.inner : p.last;
}

// O(prefix + suffix): the bulk rounds contribute one multiplied term.
template <typename Size>
std::size_t experiment_template::sum_before(std::size_t r, std::size_t R,
                                            Size size) const {
  const auto tail = R - suffix_.size();
  std::size_t total = 0;
  check_round(r, R, R);
  for (std::size_t i = 0; i < std::min(r, prefix_.size()); ++i)
    total += size(phases_.at(prefix_[i]));
  if (repeats_ && r > prefix_.size())
    total += (std::min(r, tail) - prefix_.size()) * size(phases_.at(bulk_));
  for (std::size_t i = tail; i < r; ++i)
    total += size(phases_.at(suffix_[i - tail]));
  return total;
} // end - experiment_template::sum_before()

// Detector rows before round r: sum_before() over the sums the constructor
// precomputed.
std::size_t experiment_template::row_offset(std::size_t r,
                                            std::size_t R) const {
  const auto tail = R - suffix_.size();
  std::size_t total = 0;
  check_round(r, R, R);
  total = prefix_rows_[std::min(r, prefix_.size())];
  if (repeats_ && r > prefix_.size())
    total += (std::min(r, tail) - prefix_.size()) * bulk_rows_;
  if (r > tail)
    total += suffix_rows_[r - tail];
  return total;
}

// Fault columns before round r.
std::size_t experiment_template::column_offset(std::size_t r,
                                               std::size_t R) const {
  return sum_before(r, R, [](const phase_chunks &p) { return p.faults; });
}

// Measurements before round r; every phase it sums needs a count.
std::size_t experiment_template::measurement_offset(std::size_t r,
                                                    std::size_t R) const {
  return sum_before(r, R, [](const phase_chunks &p) {
    if (!p.measurements)
      throw std::invalid_argument(
          "experiment_template: a phase has no measurement count "
          "(num_measurements / measurements_per_round)");
    return *p.measurements;
  });
}

namespace {

// Check that flat matrices agree in shape, and return the measurements
// d_sparse reads: the highest index a detector reads, plus one, since
// sparse rows carry no width of their own.
// @throws std::invalid_argument naming @p what if d_sparse and h_sparse
// differ in rows, a row names a fault column past error_rates, or no
// detector reads a measurement.
uint64_t flat_measurements(const std::vector<std::vector<uint32_t>> &d_sparse,
                           const std::vector<std::vector<uint32_t>> &o_sparse,
                           const std::vector<std::vector<uint32_t>> &h_sparse,
                           const std::vector<double> &error_rates,
                           const std::string &what) {
  uint64_t measurements = 0;
  if (d_sparse.size() != h_sparse.size())
    throw std::invalid_argument(
        what + ": d_sparse has " + std::to_string(d_sparse.size()) +
        " detector rows and the model " + std::to_string(h_sparse.size()));
  for (const auto *rows : {&h_sparse, &o_sparse})
    for (const auto &row : *rows)
      for (const auto column : row)
        if (column >= error_rates.size())
          throw std::invalid_argument(
              what + ": " + (rows == &h_sparse ? "h_sparse" : "o_sparse") +
              " names fault column " + std::to_string(column) +
              ", but error_rates has " + std::to_string(error_rates.size()) +
              " entries");
  for (const auto &row : d_sparse)
    for (const auto measurement : row)
      measurements = std::max<uint64_t>(measurements, measurement + 1);
  if (measurements == 0)
    throw std::invalid_argument(what + ": d_sparse reads no measurement");
  return measurements;
} // end - flat_measurements()

} // namespace

// One phase with no connections: its rows and columns are the matrices'.
dem_chunks_spec
whole_shot_spec_from_flat(const std::vector<std::vector<uint32_t>> &d_sparse,
                          const std::vector<std::vector<uint32_t>> &o_sparse,
                          const std::vector<std::vector<uint32_t>> &h_sparse,
                          const std::vector<double> &error_rates,
                          const std::string &what) {
  // Rows as a -1-terminated list, the phases' form.
  const auto flat = [](const std::vector<std::vector<uint32_t>> &rows) {
    std::vector<std::int64_t> out;
    for (const auto &row : rows) {
      out.insert(out.end(), row.begin(), row.end());
      out.push_back(-1);
    }
    return out;
  };
  dem_chunks_spec spec;
  dem_chunk_spec shot;
  spec.seam = {seam_name::next_round, seam_name::prev_round};
  if (h_sparse.empty() || error_rates.empty())
    throw std::invalid_argument(
        what +
        " takes flat matrices as one phase holding the whole shot, which "
        "needs h_sparse and error_rates to build its window's decoder");
  shot.num_measurements =
      flat_measurements(d_sparse, o_sparse, h_sparse, error_rates, what);
  shot.num_faults = error_rates.size();
  shot.seam_specs = {{spec.seam.to_seam, {flat(h_sparse), {}}}};
  shot.O_sparse = flat(o_sparse);
  shot.error_rates = error_rates;
  shot.D_sparse = flat(d_sparse);
  spec.phases = {{phase_id::from_name("shot"), std::move(shot)}};
  spec.validate();
  return spec;
} // end - whole_shot_spec_from_flat()

// Parsed straight to sparse matrices, so no dense H is built.
dem_chunks_spec whole_shot_spec_from_stim_dem(
    const std::string &stim_dem,
    const std::vector<std::vector<uint32_t>> &d_sparse,
    const std::string &what) {
  const auto parsed = details::sparse_dem_from_stim_text(stim_dem);
  return whole_shot_spec_from_flat(
      d_sparse, parsed.observables_flips_matrix.to_nested_csr(),
      parsed.detector_error_matrix.to_nested_csr(), parsed.error_rates, what);
}

bool states_flat_rounds(const cudaqx::heterogeneous_map &params) {
  return params.contains("num_syndromes_per_round") ||
         params.contains("num_rounds") ||
         params.contains("num_final_measurements");
}

// The split takes each fault's detectors and observables, where the
// matrices list each detector's and observable's faults. Without
// num_rounds the last round starts at the first round boundary that leaves
// it no more than num_final_measurements of those d_sparse reads, and the
// shot's length, which the split keeps, is dropped: the bulk repeats, so
// the model admits any. With num_rounds the model keeps it, as a
// dem_chunks model that states its num_rounds does.
dem_chunks_spec
spec_from_flat(const std::vector<std::vector<uint32_t>> &d_sparse,
               const std::vector<std::vector<uint32_t>> &o_sparse,
               const std::vector<std::vector<uint32_t>> &h_sparse,
               const std::vector<double> &error_rates,
               const cudaqx::heterogeneous_map &params,
               const std::string &what) {
  // A fault's observables are one bit each in the split's model.
  constexpr std::size_t max_observables =
      std::numeric_limits<std::uint64_t>::digits;
  details::round_split_model model;
  const bool states_rounds = params.contains("num_rounds");
  const bool states_last = params.contains("num_final_measurements");
  std::size_t before_last = 0; // rounds before the last
  if (!params.contains("num_syndromes_per_round")) {
    for (const char *key : {"num_rounds", "num_final_measurements"})
      if (params.contains(key))
        throw std::invalid_argument(
            what + ": " + key +
            " needs num_syndromes_per_round, the measurements in each round "
            "before the last");
    return whole_shot_spec_from_flat(d_sparse, o_sparse, h_sparse, error_rates,
                                     what);
  }
  const auto per_round = params.get<std::size_t>("num_syndromes_per_round");
  if (h_sparse.empty() || error_rates.empty())
    throw std::invalid_argument(
        what + " takes flat matrices split into rounds, which needs "
               "h_sparse and error_rates to build its windows' decoders");
  const std::size_t read =
      flat_measurements(d_sparse, o_sparse, h_sparse, error_rates, what);
  if (o_sparse.size() > max_observables)
    throw std::invalid_argument(
        what + ": flat matrices split into rounds have at most " +
        std::to_string(max_observables) + " observables; o_sparse has " +
        std::to_string(o_sparse.size()));
  if (per_round == 0)
    throw std::invalid_argument(what +
                                ": num_syndromes_per_round must be at least 1");
  if (!states_rounds && !states_last) {
    if (read % per_round != 0)
      throw std::invalid_argument(
          what + ": num_syndromes_per_round " + std::to_string(per_round) +
          " does not divide the " + std::to_string(read) +
          " measurements d_sparse reads; give num_final_measurements for a "
          "last round of another width");
    model.round_widths.assign(read / per_round, per_round);
  } else {
    if (states_rounds) {
      const auto rounds = params.get<std::size_t>("num_rounds");
      if (rounds == 0 || rounds - 1 > (read - 1) / per_round)
        throw std::invalid_argument(
            what + ": num_rounds " + std::to_string(rounds) + " of " +
            std::to_string(per_round) +
            " measurements leave the last round none of the " +
            std::to_string(read) + " that d_sparse reads");
      before_last = rounds - 1;
    } else {
      const auto stated = params.get<std::size_t>("num_final_measurements");
      if (read > stated)
        before_last = (read - stated + per_round - 1) / per_round;
      if (before_last * per_round >= read)
        throw std::invalid_argument(
            what + ": a last round of " + std::to_string(stated) +
            " measurements starts at no round of " + std::to_string(per_round) +
            ": d_sparse reads " + std::to_string(read) + " measurements");
    }
    // The last round holds the rest of what d_sparse reads, or, stated,
    // also measurements no detector reads, which the matrices cannot show.
    const std::size_t rest = read - before_last * per_round;
    const auto last = params.get<std::size_t>("num_final_measurements", rest);
    if (last < rest)
      throw std::invalid_argument(
          what + ": num_final_measurements is " + std::to_string(last) +
          ", but d_sparse reads " + std::to_string(rest) +
          " measurements of the last round");
    model.round_widths.assign(before_last, per_round);
    model.round_widths.push_back(last);
  } // end - else
  model.error_rates = error_rates;
  model.num_observables = o_sparse.size();
  model.fault_detectors.resize(error_rates.size());
  model.fault_observables.assign(error_rates.size(), 0);
  for (std::size_t detector = 0; detector < h_sparse.size(); ++detector)
    for (const auto fault : h_sparse[detector])
      model.fault_detectors[fault].push_back(detector);
  for (std::size_t observable = 0; observable < o_sparse.size(); ++observable)
    for (const auto fault : o_sparse[observable])
      model.fault_observables[fault] |= std::uint64_t{1} << observable;
  // The split takes each detector's measurements ascending, each once. One
  // that a row repeats cancels in pairs, as in a plain flat decoder's map;
  // `read` counted them before they cancel.
  for (const auto &row :
       sparse_binary_matrix::from_nested_csr(d_sparse.size(), read, d_sparse)
           .canonicalize()
           .to_nested_csr())
    model.detector_measurements.emplace_back(row.begin(), row.end());
  auto spec = details::split_rounds(model, what);
  if (!states_rounds)
    spec.num_rounds.reset();
  return spec;
} // end - spec_from_flat()

// Parsed straight to sparse matrices, as for the whole shot.
dem_chunks_spec
spec_from_stim_dem(const std::string &stim_dem,
                   const std::vector<std::vector<uint32_t>> &d_sparse,
                   const cudaqx::heterogeneous_map &params,
                   const std::string &what) {
  const auto parsed = details::sparse_dem_from_stim_text(stim_dem);
  return spec_from_flat(d_sparse,
                        parsed.observables_flips_matrix.to_nested_csr(),
                        parsed.detector_error_matrix.to_nested_csr(),
                        parsed.error_rates, params, what);
}

} // namespace cudaq::qec
