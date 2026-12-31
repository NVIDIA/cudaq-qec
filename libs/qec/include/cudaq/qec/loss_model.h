/* -*- C++ -*-
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace cudaq::qec {

/// @brief Pauli envelope of a circuit with atom loss, in sparse element form.
///
/// Element column c is one envelope element (m, j): one pair of detector flips
/// and observable flips that a loss of the measured atom m can cause, with the
/// weight -ln Pr[pair | atom m is lost]. Each sparse field lists one row after
/// the other, and the value -1 ends each row.
struct pauli_envelope_model {
  /// Count of the detectors. It is the count of the rows of `H_sparse`.
  std::size_t num_detectors = 0;
  /// Count of the observables. It is the count of the rows of `O_sparse`.
  std::size_t num_observables = 0;
  /// Count of the measurements. It is the count of the rows of `R_sparse`.
  std::size_t num_measurements = 0;
  /// Row u lists the element columns that flip detector u.
  std::vector<std::int64_t> H_sparse;
  /// Row v lists the element columns that flip observable v.
  std::vector<std::int64_t> O_sparse;
  /// Row m lists the element columns of the atom that measurement m reads.
  std::vector<std::int64_t> R_sparse;
  /// Weight of each element column.
  std::vector<double> weight_vec;
  /// Member-wise comparison.
  bool operator==(const pauli_envelope_model &other) const {
    return num_detectors == other.num_detectors &&
           num_observables == other.num_observables &&
           num_measurements == other.num_measurements &&
           H_sparse == other.H_sparse && O_sparse == other.O_sparse &&
           R_sparse == other.R_sparse && weight_vec == other.weight_vec;
  }
  /// Negation of the member-wise comparison.
  bool operator!=(const pauli_envelope_model &other) const {
    return !(*this == other);
  }
};

/// @brief Flips of one Pauli operator. Sparse: each field lists the indices of
/// the flipped detectors or observables.
struct pauli_flips {
  /// Indices of the detectors that the Pauli operator flips.
  std::vector<std::uint32_t> detectors;
  /// Indices of the observables that the Pauli operator flips.
  std::vector<std::uint32_t> observables;
  /// Member-wise comparison.
  bool operator==(const pauli_flips &other) const {
    return detectors == other.detectors && observables == other.observables;
  }
  /// Negation of the member-wise comparison.
  bool operator!=(const pauli_flips &other) const { return !(*this == other); }
};

/// @brief One place in the circuit where an atom can leave.
struct loss_location {
  /// Probability that the atom leaves here, if it is still present.
  double probability = 0.0;
  /// Indices into `atom_record::paulis`: the Pauli operators of the envelope
  /// of a loss at this location.
  std::vector<std::uint32_t> paulis;
  /// Member-wise comparison.
  bool operator==(const loss_location &other) const {
    return probability == other.probability && paulis == other.paulis;
  }
  /// Negation of the member-wise comparison.
  bool operator!=(const loss_location &other) const {
    return !(*this == other);
  }
};

/// @brief One measured atom that can report a loss.
struct atom_record {
  /// The measurement that reads the atom. It is the index of its loss flag.
  std::uint32_t measurement = 0;
  /// Flips of the single Pauli operators on the atom. Each loss location
  /// refers to this list by index.
  std::vector<pauli_flips> paulis;
  /// The possible loss locations of the atom, in circuit order.
  std::vector<loss_location> loss_locations;
  /// Member-wise comparison.
  bool operator==(const atom_record &other) const {
    return measurement == other.measurement && paulis == other.paulis &&
           loss_locations == other.loss_locations;
  }
  /// Negation of the member-wise comparison.
  bool operator!=(const atom_record &other) const { return !(*this == other); }
};

/// @brief Pauli envelope of a circuit with atom loss, in location form.
struct loss_location_model {
  /// Count of the measurements. It is the length of the loss flag vector.
  std::size_t num_measurements = 0;
  /// The measured atoms that can report a loss, in any order.
  std::vector<atom_record> atoms;
  /// Member-wise comparison.
  bool operator==(const loss_location_model &other) const {
    return num_measurements == other.num_measurements && atoms == other.atoms;
  }
  /// Negation of the member-wise comparison.
  bool operator!=(const loss_location_model &other) const {
    return !(*this == other);
  }
};

/// @brief Convert the location form to the sparse element form.
///
/// A loss at a location selects one XOR sum of the Pauli flips of the
/// location, each with equal probability. The locations of an atom mix with
/// the probability of a first loss at each location. Element columns are in
/// the order of the measurement, then of the weight, then of the detector
/// list, then of the observable list.
/// @param model The location form.
/// @param num_detectors Count of the detectors of the lossless detector error
/// model. It is the count of the rows of `H_sparse`.
/// @param num_observables Count of the observables of the lossless detector
/// error model. It is the count of the rows of `O_sparse`.
/// @param max_span_rank Largest count of independent Pauli flips of one
/// location. A location with rank n gives 2^n pairs.
/// @throws std::invalid_argument if the model is not valid or a location
/// exceeds @p max_span_rank.
inline pauli_envelope_model pauli_envelope_from_locations(
    const loss_location_model &model, std::size_t num_detectors,
    std::size_t num_observables, std::size_t max_span_rank = 12) {
  // A pair as one sorted list: detector u is u, observable v is
  // num_detectors + v.
  using flip_list = std::vector<std::uint32_t>;
  const auto fail = [](std::uint32_t measurement, const std::string &what) {
    throw std::invalid_argument("loss model, atom of measurement " +
                                std::to_string(measurement) + ": " + what);
  };

  std::vector<const atom_record *> atoms;
  atoms.reserve(model.atoms.size());
  for (const auto &atom : model.atoms)
    atoms.push_back(&atom);
  std::sort(atoms.begin(), atoms.end(),
            [](const atom_record *a, const atom_record *b) {
              return a->measurement < b->measurement;
            });

  std::vector<std::vector<std::int64_t>> h_rows(num_detectors);
  std::vector<std::vector<std::int64_t>> o_rows(num_observables);
  std::vector<std::vector<std::int64_t>> r_rows(model.num_measurements);
  pauli_envelope_model out;
  out.num_detectors = num_detectors;
  out.num_observables = num_observables;
  out.num_measurements = model.num_measurements;

  for (std::size_t a = 0; a < atoms.size(); ++a) {
    const atom_record &atom = *atoms[a];
    const std::uint32_t m = atom.measurement;
    if (m >= model.num_measurements)
      fail(m, "the measurement is outside num_measurements");
    if (a > 0 && atoms[a - 1]->measurement == m)
      fail(m, "two atoms have this measurement");
    if (atom.loss_locations.empty())
      fail(m, "the atom has no loss location");

    std::vector<flip_list> pool;
    pool.reserve(atom.paulis.size());
    for (const auto &pauli : atom.paulis) {
      flip_list joint;
      for (auto u : pauli.detectors) {
        if (u >= num_detectors)
          fail(m, "a detector index is outside the detectors");
        joint.push_back(u);
      }
      for (auto v : pauli.observables) {
        if (v >= num_observables)
          fail(m, "an observable index is outside the observables");
        joint.push_back(static_cast<std::uint32_t>(num_detectors) + v);
      }
      std::sort(joint.begin(), joint.end());
      if (std::adjacent_find(joint.begin(), joint.end()) != joint.end())
        fail(m, "a Pauli operator lists one index twice");
      pool.push_back(std::move(joint));
    }

    // Probability of a first loss at each location.
    std::vector<double> first;
    first.reserve(atom.loss_locations.size());
    double present = 1.0, total = 0.0;
    for (const auto &location : atom.loss_locations) {
      if (!(location.probability >= 0.0 && location.probability <= 1.0))
        fail(m, "a loss probability is outside the range 0 to 1");
      first.push_back(present * location.probability);
      present *= 1.0 - location.probability;
    }
    for (double f : first)
      total += f;
    if (!(total > 0.0))
      fail(m, "no loss location has a probability above 0");

    std::map<flip_list, double> probability;
    for (std::size_t k = 0; k < atom.loss_locations.size(); ++k) {
      if (first[k] == 0.0)
        continue;
      // All XOR sums of the Pauli flips of this location.
      std::vector<flip_list> span{flip_list{}};
      std::set<flip_list> seen{flip_list{}};
      std::size_t rank = 0;
      for (auto index : atom.loss_locations[k].paulis) {
        if (index >= pool.size())
          fail(m, "a loss location names a Pauli operator that does not exist");
        const flip_list &pauli = pool[index];
        if (seen.count(pauli))
          continue;
        if (++rank > max_span_rank)
          fail(m, "a loss location exceeds the span rank limit");
        const std::size_t count = span.size();
        for (std::size_t i = 0; i < count; ++i) {
          flip_list sum;
          std::set_symmetric_difference(span[i].begin(), span[i].end(),
                                        pauli.begin(), pauli.end(),
                                        std::back_inserter(sum));
          seen.insert(sum);
          span.push_back(std::move(sum));
        }
      }
      const double share = first[k] / total / static_cast<double>(span.size());
      for (const auto &element : span)
        probability[element] += share;
    }

    // (weight, detectors, observables), in the fixed order of the columns.
    using element = std::tuple<double, flip_list, flip_list>;
    std::vector<element> elements;
    elements.reserve(probability.size());
    for (const auto &[joint, p] : probability) {
      flip_list detectors, observables;
      for (auto index : joint) {
        if (index < num_detectors)
          detectors.push_back(index);
        else
          observables.push_back(index -
                                static_cast<std::uint32_t>(num_detectors));
      }
      elements.emplace_back(-std::log(p), std::move(detectors),
                            std::move(observables));
    }
    std::sort(elements.begin(), elements.end());
    for (const auto &[weight, detectors, observables] : elements) {
      const auto column = static_cast<std::int64_t>(out.weight_vec.size());
      out.weight_vec.push_back(weight);
      r_rows[m].push_back(column);
      for (auto u : detectors)
        h_rows[u].push_back(column);
      for (auto v : observables)
        o_rows[v].push_back(column);
    }
  }

  const auto flatten = [](const std::vector<std::vector<std::int64_t>> &rows) {
    std::vector<std::int64_t> flat;
    for (const auto &row : rows) {
      flat.insert(flat.end(), row.begin(), row.end());
      flat.push_back(-1);
    }
    return flat;
  };
  out.H_sparse = flatten(h_rows);
  out.O_sparse = flatten(o_rows);
  out.R_sparse = flatten(r_rows);
  return out;
}

} // namespace cudaq::qec
