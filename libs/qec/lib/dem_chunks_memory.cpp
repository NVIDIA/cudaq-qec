/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Memory-circuit-specific DEM functions.
//
// dem_chunks_to_d_sparse encodes the XOR-of-consecutive-rounds detector
// convention used by CSS memory experiments. Not valid for circuits whose
// detectors are not pairs of adjacent syndrome rounds.
//
// details::split_rounds splits a memory-like model into one phase per round
// and collapses its repeating rounds into a bulk phase.

#include "cudaq/qec/dem_chunks_memory.h"
#include "cudaq/qec/pcm_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace cudaq::qec {

// D_sparse[det_id] = measurement bit positions that XOR-combine to form that
// detector under the memory-experiment convention:
//   det k       (r=0): {k}               — vs. zero initial state
//   det r*d+k (r>0): {(r-1)*d+k, r*d+k} — consecutive syndrome XOR
std::vector<std::vector<uint32_t>>
dem_chunks_to_d_sparse(const std::vector<extended_dem> &dem_chunks,
                       seam_id from_seam, seam_id to_seam) {
  if (dem_chunks.empty())
    throw std::invalid_argument(
        "dem_chunks_to_d_sparse: dem_chunks must be non-empty");

  uint32_t d = 0;
  if (dem_chunks[0].has_seam(to_seam))
    d = dem_chunks[0].get_seam(to_seam).num_rows();
  if (d == 0 && dem_chunks[0].has_seam(from_seam))
    d = dem_chunks[0].get_seam(from_seam).num_rows();
  if (d == 0)
    throw std::invalid_argument(
        "dem_chunks_to_d_sparse: chunk 0 has no seam rows on either side, "
        "so its rounds cannot be counted");

  // dem_chunks_to_rounds validates seam widths and contractibility.
  const std::size_t T = dem_chunks_to_rounds(dem_chunks, from_seam, to_seam);
  const std::size_t n_det = T * static_cast<std::size_t>(d);

  if (T > 0) {
    const auto max_bit = static_cast<std::size_t>(T - 1) * d + (d - 1);
    if (max_bit > std::numeric_limits<uint32_t>::max())
      throw std::overflow_error(
          "dem_chunks_to_d_sparse: measurement bit index exceeds uint32_t max");
  }

  std::vector<std::vector<uint32_t>> d_sparse(n_det);
  for (std::size_t r = 0; r < T; ++r) {
    for (uint32_t k = 0; k < d; ++k) {
      const std::size_t det = r * d + k;
      if (r == 0) {
        d_sparse[det].assign(1, k);
      } else {
        d_sparse[det] = {static_cast<uint32_t>((r - 1) * d + k),
                         static_cast<uint32_t>(r * d + k)};
      }
    }
  } // end - for(r)
  return d_sparse;
} // end - dem_chunks_to_d_sparse()

namespace {

// Expanded per distinct phase rather than per round: the only thing the
// expansion is consulted for below is a phase's detector count, which is its
// to_seam rows plus its interior rows. Neither depends on where the phase
// sits, so expanding every round would build a chain proportional to
// num_rounds to read a handful of per-phase constants -- the cost the chunk
// form exists to avoid.
std::map<phase_id, uint64_t> detectors_per_phase(const dem_chunks_spec &spec) {
  std::map<phase_id, uint64_t> detectors;
  for (const auto &entry : spec.phases)
    detectors[entry.id] =
        spec.detectors_of(entry.spec, "dem_chunks." + entry.id.name());
  return detectors;
}

} // namespace

std::vector<std::vector<uint32_t>>
dem_chunks_to_d_sparse(const dem_chunks_spec &spec) {
  const seam_id to_seam = spec.seam.to_seam;
  if (!spec.has_D_sparse()) {
    // Validate both bulk joins on a compact chain, then extend the memory
    // convention's D directly. No full-shot fault-model chain is needed.
    const auto chain = dem_chunks_to_compact_chain(spec);
    auto rows =
        dem_chunks_to_d_sparse(chain.chunks, spec.seam.from_seam, to_seam);
    if (chain.elided_rounds() == 0)
      return rows;
    const auto &first = chain.chunks.front();
    uint32_t width =
        first.has_seam(to_seam) ? first.get_seam(to_seam).num_rows() : 0;
    if (width == 0)
      width = first.get_seam(spec.seam.from_seam).num_rows();
    const uint64_t compact_rounds = rows.size() / width;
    // Reuse the memory convention's round count, including structural
    // zero-row leading seams, rather than assuming every chunk adds a round.
    const uint64_t rounds_per_bulk = dem_chunk_rounds(
        chain.chunks[chain.repeating], spec.seam.from_seam, to_seam);
    if (rounds_per_bulk == 0)
      return rows;
    const uint64_t max_rounds =
        (uint64_t{std::numeric_limits<uint32_t>::max()} + 1) / width;
    if (compact_rounds > max_rounds ||
        chain.elided_rounds() > (max_rounds - compact_rounds) / rounds_per_bulk)
      throw std::overflow_error(
          "dem_chunks_to_d_sparse: measurement bit index exceeds uint32_t max");
    const uint64_t rounds =
        compact_rounds + chain.elided_rounds() * rounds_per_bulk;
    rows.resize(static_cast<std::size_t>(rounds * width));
    for (uint64_t r = compact_rounds; r < rounds; ++r)
      for (uint32_t k = 0; k < width; ++k)
        rows[r * width + k] = {static_cast<uint32_t>((r - 1) * width + k),
                               static_cast<uint32_t>(r * width + k)};
    return rows;
  }
  spec.validate();
  const auto sequence = spec.phase_sequence();
  const auto detectors_of = detectors_per_phase(spec);

  std::vector<std::vector<uint32_t>> d_sparse;
  uint64_t previous_start = 0, previous_count = 0, start = 0;
  for (std::size_t i = 0; i < sequence.size(); ++i) {
    const auto &phase = spec.get_phase(sequence[i]);
    const uint64_t count = spec.measurements_of(phase);
    const std::string context = "dem_chunks_to_d_sparse: chunk " +
                                std::to_string(i) + " (phase '" +
                                sequence[i].name() + "')";
    const uint64_t detectors = detectors_of.at(sequence[i]);
    const uint64_t first_row = d_sparse.size();
    std::vector<uint32_t> row;
    for (const std::int64_t value : phase.D_sparse) {
      if (value == -1) {
        d_sparse.push_back(std::move(row));
        row.clear();
        continue;
      }
      const auto index = static_cast<uint64_t>(value);
      uint64_t measurement = previous_start + index;
      if (index >= previous_count) {
        if (index - previous_count >= count)
          throw std::invalid_argument(
              context + ": D_sparse index " + std::to_string(index) +
              " exceeds the " + std::to_string(previous_count) + " + " +
              std::to_string(count) + " measurements it may name");
        measurement = start + (index - previous_count);
      }
      if (measurement > std::numeric_limits<uint32_t>::max())
        throw std::overflow_error(context +
                                  ": measurement index exceeds uint32_t max");
      row.push_back(static_cast<uint32_t>(measurement));
    }
    if (d_sparse.size() - first_row != detectors)
      throw std::invalid_argument(context + ": D_sparse has " +
                                  std::to_string(d_sparse.size() - first_row) +
                                  " rows but the chunk contributes " +
                                  std::to_string(detectors) + " detectors");
    previous_start = start;
    previous_count = count;
    start += count;
  }
  return d_sparse;
} // end - dem_chunks_to_d_sparse(spec)

// Summed over the expanded sequence rather than over the distinct phases: a
// repeating phase contributes its count once per round it is visited.
std::optional<std::uint64_t>
dem_chunks_measurement_count(const dem_chunks_spec &spec) {
  std::uint64_t total = 0;
  if (!spec.has_D_sparse())
    return std::nullopt;
  for (const auto id : spec.phase_sequence()) {
    const auto &phase = spec.get_phase(id);
    if (!phase.num_measurements && !spec.measurements_per_round)
      return std::nullopt;
    total += spec.measurements_of(phase);
  }
  return total;
} // end - dem_chunks_measurement_count()

} // namespace cudaq::qec

namespace cudaq::qec::details {
namespace {

/// A fault within its round: the detectors it flips there and in the next
/// round, by their index in each, and its observables.
struct local_fault {
  double probability = 0.0;
  std::vector<std::int64_t> rows, next_rows;
  std::uint64_t observables = 0;

  auto key() const { return std::tie(rows, next_rows, observables); }
};

} // namespace

// Rounds are compared with the middle one outward, so the bulk is the
// longest run of equal rounds around it. Each round's columns are ordered
// as pcm_is_sorted() expects, so equal rounds list their faults alike.
dem_chunks_spec split_rounds(const round_split_model &model,
                             const std::string &what) {
  const auto index_max =
      std::numeric_limits<sparse_binary_matrix::index_type>::max();
  const auto fail = [&](const std::string &reason) {
    throw std::invalid_argument(what + ": " + reason);
  };
  const auto round_count = model.round_widths.size();
  const auto detectors = model.detector_measurements.size();
  const auto faults = model.fault_detectors.size();
  const auto observables = model.num_observables;
  // offsets[r] is the first measurement of round r; the last is their count.
  std::vector<std::size_t> offsets(round_count + 1, 0);
  if (round_count < 2)
    fail("a model needs at least two rounds to split");
  if (std::find(model.round_widths.begin(), model.round_widths.end(), 0) !=
      model.round_widths.end())
    fail("every round needs at least one measurement");
  std::partial_sum(model.round_widths.begin(), model.round_widths.end(),
                   offsets.begin() + 1);
  for (const auto &row : model.detector_measurements) {
    if (!std::is_sorted(row.begin(), row.end()) ||
        std::adjacent_find(row.begin(), row.end()) != row.end())
      fail("m2d rows must have sorted unique indices");
    for (const auto measurement : row)
      if (measurement >= offsets.back())
        fail("m2d measurement index is out of range");
  }
  for (const auto probability : model.error_rates)
    if (!std::isfinite(probability) || probability < 0.0 || probability > 1.0)
      fail("fault probabilities must be finite and in [0,1]");

  const auto measurements_of = [&](std::size_t round) {
    return model.round_widths[round];
  };
  // The round holding a measurement: the last whose first index is not
  // past it.
  const auto measurement_round = [&](std::size_t measurement) {
    return static_cast<std::size_t>(
        std::upper_bound(offsets.begin(), offsets.end(), measurement) -
        offsets.begin() - 1);
  };
  std::vector<std::size_t> detector_round(detectors), local_detector(detectors);
  // The trailing sentinel is the nonexistent next detector round of FINAL.
  std::vector<std::size_t> widths(round_count + 1, 0);
  std::vector<std::vector<std::int64_t>> local_d(round_count);
  for (std::size_t detector = 0; detector < detectors; ++detector) {
    const auto &row = model.detector_measurements[detector];
    if (row.empty())
      fail("a detector reads no measurements");
    const auto round = measurement_round(row.back());
    detector_round[detector] = round;
    local_detector[detector] = widths[round]++;
    for (const auto measurement : row) {
      const auto at = measurement_round(measurement);
      const auto offset = offsets[at];
      if (at + 1 == round)
        local_d[round].push_back(measurement - offset);
      else if (at == round)
        local_d[round].push_back(measurement - offset +
                                 (round > 0 ? measurements_of(round - 1) : 0));
      else
        fail("a detector reads measurements more than one round before "
             "its latest measurement");
    }
    local_d[round].push_back(-1);
  }
  if (!std::is_sorted(detector_round.begin(), detector_round.end()))
    fail("detectors must be numbered round by round");

  std::vector<std::vector<local_fault>> rounds(round_count);
  for (std::size_t fault = 0; fault < faults; ++fault) {
    if (model.fault_detectors[fault].empty())
      fail("every fault must flip a detector");
    const auto round = detector_round[model.fault_detectors[fault].front()];
    local_fault local;
    local.probability = model.error_rates[fault];
    local.observables = model.fault_observables[fault];
    for (const auto detector : model.fault_detectors[fault]) {
      const auto at = detector_round[detector];
      if (at != round && at != round + 1)
        fail("a fault spans more than two consecutive detector rounds");
      (at == round ? local.rows : local.next_rows)
          .push_back(static_cast<std::int64_t>(local_detector[detector]));
    }
    rounds[round].push_back(std::move(local));
  }
  for (std::size_t round = 0; round < round_count; ++round) {
    auto &local_faults = rounds[round];
    if (local_faults.empty())
      fail("phase " + std::to_string(round) +
           " has no faults; zero-fault phases are not supported by "
           "extended_dem on this framework revision");
    std::sort(local_faults.begin(), local_faults.end(),
              [](const local_fault &a, const local_fault &b) {
                return a.key() < b.key();
              });
    std::vector<local_fault> merged;
    for (auto &fault : local_faults) {
      if (!merged.empty() && merged.back().key() == fault.key()) {
        auto &probability = merged.back().probability;
        probability = probability * (1 - fault.probability) +
                      fault.probability * (1 - probability);
      } else {
        merged.push_back(std::move(fault));
      }
    }
    const auto block = static_cast<std::uint32_t>(
        std::max<std::size_t>({widths[round], widths[round + 1], 1}));
    std::vector<std::vector<std::uint32_t>> local_rows;
    local_rows.reserve(merged.size());
    for (const auto &fault : merged) {
      auto &rows =
          local_rows.emplace_back(fault.rows.begin(), fault.rows.end());
      for (const auto row : fault.next_rows) {
        if (static_cast<std::uint64_t>(block) + row > index_max)
          throw std::overflow_error(what +
                                    ": local fault index exceeds uint32");
        rows.push_back(block + static_cast<std::uint32_t>(row));
      }
    }
    local_faults.clear();
    for (const auto index : get_sorted_pcm_column_indices(local_rows, block))
      local_faults.push_back(std::move(merged[index]));
  }

  const auto same_phase = [&](std::size_t a, std::size_t b) {
    if (widths[a] != widths[b] || widths[a + 1] != widths[b + 1] ||
        measurements_of(a) != measurements_of(b) || (a > 0) != (b > 0) ||
        (a > 0 && measurements_of(a - 1) != measurements_of(b - 1)) ||
        local_d[a] != local_d[b] || rounds[a].size() != rounds[b].size())
      return false;
    for (std::size_t i = 0; i < rounds[a].size(); ++i) {
      const auto &x = rounds[a][i], &y = rounds[b][i];
      if (x.key() != y.key() || !details::memory_dem_probabilities_equivalent(
                                    x.probability, y.probability))
        return false;
    }
    return true;
  };
  const auto middle = round_count / 2;
  auto bulk_first = middle, bulk_last = middle;
  while (bulk_first > 0 && same_phase(bulk_first - 1, middle))
    --bulk_first;
  while (bulk_last + 1 < round_count && same_phase(bulk_last + 1, middle))
    ++bulk_last;
  if (bulk_first == bulk_last)
    fail("found no repeating round; characterize more extraction "
         "rounds or use a circuit with a stationary bulk");

  const auto chunk_of = [&](std::size_t round) {
    const auto &local_faults = rounds[round];
    const auto seam_rows = [&](std::size_t count, bool next) {
      std::vector<std::vector<std::int64_t>> by_row(count);
      for (std::size_t i = 0; i < local_faults.size(); ++i)
        for (const auto row :
             next ? local_faults[i].next_rows : local_faults[i].rows)
          by_row[row].push_back(static_cast<std::int64_t>(i));
      std::vector<std::int64_t> sparse;
      for (const auto &row : by_row) {
        sparse.insert(sparse.end(), row.begin(), row.end());
        sparse.push_back(-1);
      }
      return sparse;
    };
    dem_chunk_spec chunk;
    chunk.num_faults = local_faults.size();
    chunk.error_rates.reserve(local_faults.size());
    for (const auto &fault : local_faults)
      chunk.error_rates.push_back(fault.probability);
    chunk.seam_specs.push_back(
        {seam_name::prev_round, {seam_rows(widths[round], false), {}}});
    if (round + 1 < round_count)
      chunk.seam_specs.push_back(
          {seam_name::next_round, {seam_rows(widths[round + 1], true), {}}});
    for (std::size_t observable = 0; observable < observables; ++observable) {
      for (std::size_t i = 0; i < local_faults.size(); ++i)
        if ((local_faults[i].observables >> observable) & 1)
          chunk.O_sparse.push_back(static_cast<std::int64_t>(i));
      chunk.O_sparse.push_back(-1);
    }
    chunk.D_sparse = local_d[round];
    if (measurements_of(round) != measurements_of(middle))
      chunk.num_measurements = measurements_of(round);
    return chunk;
  };

  dem_chunks_spec result;
  result.seam = {seam_name::next_round, seam_name::prev_round};
  result.num_rounds = round_count;
  result.measurements_per_round = measurements_of(middle);
  std::vector<phase_id> chain;
  const auto add_phase = [&](const std::string &name, std::size_t round) {
    const auto id = phase_id::from_name(name);
    result.phases.push_back({id, chunk_of(round)});
    chain.push_back(id);
  };
  for (std::size_t round = 0; round < bulk_first; ++round)
    add_phase("before" + std::to_string(round), round);
  add_phase("bulk", middle);
  for (auto round = bulk_last + 1; round < round_count; ++round)
    add_phase("after" + std::to_string(round - bulk_last - 1), round);
  for (std::size_t i = 0; i + 1 < chain.size(); ++i)
    result.connections.push_back({chain[i], chain[i + 1]});
  result.connections.push_back({chain[bulk_first], chain[bulk_first]});
  result.validate();
  return result;
} // end - split_rounds()

} // namespace cudaq::qec::details
