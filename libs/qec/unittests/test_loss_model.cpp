/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cudaq/qec/loss_model.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cudaq::qec {
namespace {

using sparse_rows = std::vector<std::vector<std::int64_t>>;

/// Split a sparse field at each -1 row terminator.
sparse_rows rows_of(const std::vector<std::int64_t> &flat) {
  sparse_rows rows;
  std::vector<std::int64_t> row;
  for (auto value : flat) {
    if (value == -1) {
      rows.push_back(std::move(row));
      row.clear();
    } else {
      row.push_back(value);
    }
  }
  EXPECT_TRUE(row.empty()) << "the last row has no -1 terminator";
  return rows;
}

/// The pair of one element column: (detectors, observables).
std::pair<std::vector<std::size_t>, std::vector<std::size_t>>
flips_of(const pauli_envelope_model &model, std::int64_t column) {
  const auto rows_with = [column](const std::vector<std::int64_t> &flat) {
    std::vector<std::size_t> hits;
    const sparse_rows rows = rows_of(flat);
    for (std::size_t r = 0; r < rows.size(); ++r)
      for (auto c : rows[r])
        if (c == column)
          hits.push_back(r);
    return hits;
  };
  return {rows_with(model.H_sparse), rows_with(model.O_sparse)};
}

/// Sum of the probabilities exp(-weight) over the given element columns.
double probability_sum(const pauli_envelope_model &model,
                       const std::vector<std::int64_t> &columns) {
  double sum = 0.0;
  for (auto c : columns)
    sum += std::exp(-model.weight_vec[c]);
  return sum;
}

/// One atom with one loss location of probability 0.5 that lists each Pauli.
atom_record one_location_atom(std::uint32_t measurement,
                              std::vector<pauli_flips> paulis) {
  atom_record atom;
  atom.measurement = measurement;
  loss_location location;
  location.probability = 0.5;
  for (std::uint32_t i = 0; i < paulis.size(); ++i)
    location.paulis.push_back(i);
  atom.paulis = std::move(paulis);
  atom.loss_locations = {location};
  return atom;
}

/// One atom with `rank` independent Pauli operators in one loss location.
loss_location_model model_of_rank(std::uint32_t rank) {
  std::vector<pauli_flips> paulis;
  for (std::uint32_t u = 0; u < rank; ++u)
    paulis.push_back(pauli_flips{{u}, {}});
  loss_location_model model;
  model.num_measurements = 1;
  model.atoms = {one_location_atom(0, std::move(paulis))};
  return model;
}

/// A valid model with 2 measurements, for 2 detectors and 1 observable.
loss_location_model valid_model() {
  loss_location_model model;
  model.num_measurements = 2;
  model.atoms = {
      one_location_atom(0, {pauli_flips{{0}, {0}}, pauli_flips{{1}, {}}}),
      one_location_atom(1, {pauli_flips{{0, 1}, {}}})};
  return model;
}

/// The message of the std::invalid_argument that the conversion throws.
std::string conversion_error(const loss_location_model &model,
                             std::size_t num_detectors = 2,
                             std::size_t num_observables = 1,
                             std::size_t max_span_rank = 12) {
  try {
    pauli_envelope_from_locations(model, num_detectors, num_observables,
                                  max_span_rank);
  } catch (const std::invalid_argument &e) {
    return e.what();
  }
  ADD_FAILURE() << "the conversion did not throw std::invalid_argument";
  return "";
}

void expect_error(const std::string &message, const std::string &expected) {
  EXPECT_NE(message.find(expected), std::string::npos)
      << "message: \"" << message << "\"";
}

// A model of 3 atoms with two loss locations on atom 1 converts to 6 element
// columns with known rows and weights.
TEST(LossModelConversion, ThreeAtomExample) {
  loss_location_model model;
  model.num_measurements = 3;
  atom_record atom0;
  atom0.measurement = 0;
  atom0.paulis = {pauli_flips{{0}, {0}}};
  atom0.loss_locations = {loss_location{0.001, {0}}};
  atom_record atom1;
  atom1.measurement = 1;
  atom1.paulis = {pauli_flips{{0, 1}, {}}};
  atom1.loss_locations = {loss_location{0.001, {0}}, loss_location{0.001, {}}};
  atom_record atom2;
  atom2.measurement = 2;
  atom2.paulis = {pauli_flips{{1}, {}}};
  atom2.loss_locations = {loss_location{0.002, {0}}};
  model.atoms = {atom0, atom1, atom2};

  const pauli_envelope_model out = pauli_envelope_from_locations(model, 2, 1);

  EXPECT_EQ(out.num_detectors, 2u);
  EXPECT_EQ(out.num_observables, 1u);
  EXPECT_EQ(out.num_measurements, 3u);
  EXPECT_EQ(out.H_sparse, (std::vector<std::int64_t>{1, 3, -1, 3, 5, -1}));
  EXPECT_EQ(out.O_sparse, (std::vector<std::int64_t>{1, -1}));
  EXPECT_EQ(out.R_sparse,
            (std::vector<std::int64_t>{0, 1, -1, 2, 3, -1, 4, 5, -1}));

  // Each printed weight has 6 significant digits, so the tolerance is half a
  // unit of its last digit.
  ASSERT_EQ(out.weight_vec.size(), 6u);
  EXPECT_NEAR(out.weight_vec[0], 0.693147, 5e-7);
  EXPECT_NEAR(out.weight_vec[1], 0.693147, 5e-7);
  EXPECT_NEAR(out.weight_vec[2], 0.287849, 5e-7);
  EXPECT_NEAR(out.weight_vec[3], 1.38579, 5e-6);
  EXPECT_NEAR(out.weight_vec[4], 0.693147, 5e-7);
  EXPECT_NEAR(out.weight_vec[5], 0.693147, 5e-7);

  // Probability of each element, given the loss of its atom.
  const std::vector<double> expected{0.5, 0.5, 0.749875, 0.250125, 0.5, 0.5};
  for (std::size_t c = 0; c < expected.size(); ++c)
    EXPECT_NEAR(std::exp(-out.weight_vec[c]), expected[c], 5e-7) << c;
}

// One atom of a d = 3 surface code memory circuit: 12 loss locations with
// probability 0.001 and 7 Pauli operators.
TEST(LossModelConversion, SurfaceCodeAtom) {
  atom_record atom;
  atom.measurement = 20;
  atom.paulis = {pauli_flips{{12}, {}},     pauli_flips{{15, 21}, {}},
                 pauli_flips{{12, 13}, {}}, pauli_flips{{14, 20}, {}},
                 pauli_flips{{15, 20}, {}}, pauli_flips{{8, 21}, {}},
                 pauli_flips{{8}, {0}}};
  const std::vector<std::vector<std::uint32_t>> lists{
      {0, 1, 2}, {3, 0, 1, 2}, {4, 0, 1, 2}, {1, 0, 2}, {1, 0, 2}, {1, 0, 2},
      {1, 0, 2}, {1, 2},       {5, 2},       {6, 2},    {2},       {2}};
  for (const auto &list : lists)
    atom.loss_locations.push_back(loss_location{0.001, list});
  loss_location_model model;
  model.num_measurements = 42;
  model.atoms = {atom};

  const pauli_envelope_model out = pauli_envelope_from_locations(model, 24, 1);

  ASSERT_EQ(out.weight_vec.size(), 28u);
  const sparse_rows r_rows = rows_of(out.R_sparse);
  ASSERT_EQ(r_rows.size(), 42u);
  for (std::size_t m = 0; m < r_rows.size(); ++m)
    EXPECT_EQ(r_rows[m].size(), m == 20 ? 28u : 0u) << m;
  EXPECT_NEAR(probability_sum(out, r_rows[20]), 1.0, 1e-12);

  using flips = std::vector<std::size_t>;
  EXPECT_EQ(flips_of(out, 0), std::make_pair(flips{}, flips{}));
  EXPECT_EQ(flips_of(out, 1), std::make_pair(flips{12, 13}, flips{}));
  EXPECT_NEAR(out.weight_vec[0], 1.5707, 5e-5);
  EXPECT_NEAR(out.weight_vec[1], 1.5707, 5e-5);
  for (std::size_t c = 2; c < out.weight_vec.size(); ++c)
    EXPECT_GT(out.weight_vec[c], out.weight_vec[1]) << c;
}

TEST(LossModelConversion, AtomsAreInMeasurementOrder) {
  loss_location_model sorted;
  sorted.num_measurements = 4;
  sorted.atoms = {one_location_atom(0, {pauli_flips{{0}, {}}}),
                  one_location_atom(1, {pauli_flips{{1}, {}}}),
                  one_location_atom(3, {pauli_flips{{}, {0}}})};
  loss_location_model shuffled = sorted;
  shuffled.atoms = {sorted.atoms[2], sorted.atoms[0], sorted.atoms[1]};

  const pauli_envelope_model out =
      pauli_envelope_from_locations(shuffled, 2, 1);

  EXPECT_EQ(out, pauli_envelope_from_locations(sorted, 2, 1));
  // Measurement 2 has no atom, so its row is empty.
  EXPECT_EQ(out.R_sparse,
            (std::vector<std::int64_t>{0, 1, -1, 2, 3, -1, -1, 4, 5, -1}));
  EXPECT_EQ(out.H_sparse, (std::vector<std::int64_t>{1, -1, 3, -1}));
  EXPECT_EQ(out.O_sparse, (std::vector<std::int64_t>{5, -1}));
}

TEST(LossModelConversion, ElementsAreInWeightThenFlipOrder) {
  // Location 0 gives 8 pairs with equal probability. Location 1 adds
  // probability to the pair without any flip and to the pair (D1).
  atom_record atom;
  atom.measurement = 0;
  atom.paulis = {pauli_flips{{1}, {}}, pauli_flips{{}, {0}},
                 pauli_flips{{0}, {}}};
  atom.loss_locations = {loss_location{0.25, {0, 1, 2}},
                         loss_location{0.25, {0}}};
  loss_location_model model;
  model.num_measurements = 1;
  model.atoms = {atom};

  const pauli_envelope_model out = pauli_envelope_from_locations(model, 2, 1);

  using flips = std::vector<std::size_t>;
  const std::vector<std::pair<flips, flips>> expected{
      {{}, {}},   {{1}, {}},    {{}, {0}},     {{0}, {}},
      {{0}, {0}}, {{0, 1}, {}}, {{0, 1}, {0}}, {{1}, {0}}};
  ASSERT_EQ(out.weight_vec.size(), expected.size());
  for (std::size_t c = 0; c < expected.size(); ++c)
    EXPECT_EQ(flips_of(out, static_cast<std::int64_t>(c)), expected[c]) << c;

  EXPECT_EQ(out.weight_vec[0], out.weight_vec[1]);
  EXPECT_LT(out.weight_vec[1], out.weight_vec[2]);
  for (std::size_t c = 3; c < expected.size(); ++c)
    EXPECT_EQ(out.weight_vec[c], out.weight_vec[2]) << c;

  // first = (0.25, 0.1875), so pi = (4/7, 3/7).
  EXPECT_NEAR(std::exp(-out.weight_vec[0]), 4.0 / 7 / 8 + 3.0 / 7 / 2, 1e-15);
  EXPECT_NEAR(std::exp(-out.weight_vec[2]), 4.0 / 7 / 8, 1e-15);
}

TEST(LossModelConversion, DependentPaulisDoNotRaiseRank) {
  // Pauli 2 has the flips of Pauli 0, and Pauli 3 is the XOR sum of Pauli 0
  // and Pauli 1.
  loss_location_model model;
  model.num_measurements = 1;
  model.atoms = {
      one_location_atom(0, {pauli_flips{{0}, {0}}, pauli_flips{{1}, {}},
                            pauli_flips{{0}, {0}}, pauli_flips{{1, 0}, {0}}})};
  loss_location_model independent;
  independent.num_measurements = 1;
  independent.atoms = {
      one_location_atom(0, {pauli_flips{{0}, {0}}, pauli_flips{{1}, {}}})};

  const pauli_envelope_model out =
      pauli_envelope_from_locations(model, 2, 1, 2);

  EXPECT_EQ(out.weight_vec.size(), 4u);
  for (double weight : out.weight_vec)
    EXPECT_DOUBLE_EQ(weight, std::log(4.0));
  EXPECT_EQ(out, pauli_envelope_from_locations(independent, 2, 1, 2));
  expect_error(conversion_error(model, 2, 1, 1), "span rank limit");

  // A location that lists one Pauli operator twice has the same span.
  model.atoms[0].loss_locations[0].paulis = {0, 1, 0, 1};
  EXPECT_EQ(out, pauli_envelope_from_locations(model, 2, 1, 2));
}

TEST(LossModelConversion, ZeroProbabilityLocationContributesNothing) {
  atom_record atom;
  atom.measurement = 0;
  atom.paulis = {pauli_flips{{0}, {}}, pauli_flips{{1}, {0}}};
  atom.loss_locations = {loss_location{0.0, {0, 1}}, loss_location{0.3, {0}},
                         loss_location{0.0, {1}}};
  loss_location_model model;
  model.num_measurements = 1;
  model.atoms = {atom};
  loss_location_model reduced = model;
  reduced.atoms[0].loss_locations = {loss_location{0.3, {0}}};

  const pauli_envelope_model out = pauli_envelope_from_locations(model, 2, 1);

  EXPECT_EQ(out, pauli_envelope_from_locations(reduced, 2, 1));
  EXPECT_EQ(out.H_sparse, (std::vector<std::int64_t>{1, -1, -1}));
  EXPECT_EQ(out.O_sparse, (std::vector<std::int64_t>{-1}));
  EXPECT_EQ(out.R_sparse, (std::vector<std::int64_t>{0, 1, -1}));
  ASSERT_EQ(out.weight_vec.size(), 2u);
  EXPECT_DOUBLE_EQ(out.weight_vec[0], std::log(2.0));
  EXPECT_DOUBLE_EQ(out.weight_vec[1], std::log(2.0));
}

TEST(LossModelConversion, LocationAfterCertainLossContributesNothing) {
  // The atom always leaves at location 0, so it never reaches location 1.
  atom_record atom;
  atom.measurement = 0;
  atom.paulis = {pauli_flips{{0}, {}}, pauli_flips{{1}, {}}};
  atom.loss_locations = {loss_location{1.0, {0}}, loss_location{0.5, {1}}};
  loss_location_model model;
  model.num_measurements = 1;
  model.atoms = {atom};

  const pauli_envelope_model out = pauli_envelope_from_locations(model, 2, 0);

  EXPECT_EQ(out.H_sparse, (std::vector<std::int64_t>{1, -1, -1}));
  EXPECT_EQ(out.O_sparse, std::vector<std::int64_t>{});
  EXPECT_EQ(out.weight_vec.size(), 2u);
}

TEST(LossModelConversion, EmptyPauliListGivesOnlyTheElementWithoutFlip) {
  atom_record atom;
  atom.measurement = 1;
  atom.paulis = {pauli_flips{{0}, {0}}};
  atom.loss_locations = {loss_location{0.2, {}}, loss_location{0.7, {}}};
  loss_location_model model;
  model.num_measurements = 2;
  model.atoms = {atom};

  const pauli_envelope_model out = pauli_envelope_from_locations(model, 2, 1);

  EXPECT_EQ(out.H_sparse, (std::vector<std::int64_t>{-1, -1}));
  EXPECT_EQ(out.O_sparse, (std::vector<std::int64_t>{-1}));
  EXPECT_EQ(out.R_sparse, (std::vector<std::int64_t>{-1, 0, -1}));
  ASSERT_EQ(out.weight_vec.size(), 1u);
  EXPECT_NEAR(out.weight_vec[0], 0.0, 1e-15);
}

TEST(LossModelConversion, ModelWithoutAtomsGivesEmptyRows) {
  loss_location_model model;
  model.num_measurements = 3;

  const pauli_envelope_model out = pauli_envelope_from_locations(model, 2, 1);

  EXPECT_EQ(out.num_detectors, 2u);
  EXPECT_EQ(out.num_observables, 1u);
  EXPECT_EQ(out.num_measurements, 3u);
  EXPECT_EQ(out.H_sparse, (std::vector<std::int64_t>{-1, -1}));
  EXPECT_EQ(out.O_sparse, (std::vector<std::int64_t>{-1}));
  EXPECT_EQ(out.R_sparse, (std::vector<std::int64_t>{-1, -1, -1}));
  EXPECT_TRUE(out.weight_vec.empty());
}

TEST(LossModelConversion, ProbabilitiesOfEachAtomSumToOne) {
  atom_record atom0;
  atom0.measurement = 0;
  atom0.paulis = {pauli_flips{{0}, {}}, pauli_flips{{1}, {0}},
                  pauli_flips{{0, 1}, {}}};
  atom0.loss_locations = {loss_location{0.01, {0, 1}}, loss_location{0.2, {2}},
                          loss_location{0.5, {}}, loss_location{1.0, {1, 2}}};
  loss_location_model model;
  model.num_measurements = 2;
  model.atoms = {atom0, one_location_atom(1, {pauli_flips{{1}, {}}})};

  const pauli_envelope_model out = pauli_envelope_from_locations(model, 2, 1);

  const sparse_rows r_rows = rows_of(out.R_sparse);
  ASSERT_EQ(r_rows.size(), 2u);
  EXPECT_EQ(r_rows[0].size(), 6u);
  EXPECT_EQ(r_rows[1].size(), 2u);
  for (const auto &row : r_rows)
    EXPECT_NEAR(probability_sum(out, row), 1.0, 1e-12);
}

TEST(LossModelConversion, ValidModelDoesNotThrow) {
  EXPECT_NO_THROW(pauli_envelope_from_locations(valid_model(), 2, 1));
}

TEST(LossModelConversion, ThrowsForMeasurementOutsideRange) {
  loss_location_model model = valid_model();
  model.atoms[1].measurement = 2;
  expect_error(conversion_error(model), "atom of measurement 2");
  expect_error(conversion_error(model), "outside num_measurements");
}

TEST(LossModelConversion, ThrowsForTwoAtomsWithOneMeasurement) {
  loss_location_model model = valid_model();
  model.atoms[1].measurement = 0;
  expect_error(conversion_error(model), "two atoms have this measurement");
}

TEST(LossModelConversion, ThrowsForAtomWithoutLossLocation) {
  loss_location_model model = valid_model();
  model.atoms[0].loss_locations.clear();
  expect_error(conversion_error(model), "no loss location");
}

TEST(LossModelConversion, ThrowsForDetectorOutsideRange) {
  loss_location_model model = valid_model();
  model.atoms[1].paulis[0].detectors = {0, 2};
  expect_error(conversion_error(model), "detector index is outside");
  EXPECT_NO_THROW(pauli_envelope_from_locations(model, 3, 1));
}

TEST(LossModelConversion, ThrowsForObservableOutsideRange) {
  loss_location_model model = valid_model();
  model.atoms[0].paulis[0].observables = {1};
  expect_error(conversion_error(model), "observable index is outside");
  EXPECT_NO_THROW(pauli_envelope_from_locations(model, 2, 2));
}

TEST(LossModelConversion, ThrowsForIndexTwiceInPauli) {
  loss_location_model model = valid_model();
  model.atoms[1].paulis[0].detectors = {1, 0, 1};
  expect_error(conversion_error(model), "lists one index twice");

  model = valid_model();
  model.atoms[0].paulis[0].observables = {0, 0};
  expect_error(conversion_error(model), "lists one index twice");
}

TEST(LossModelConversion, ThrowsForProbabilityOutsideRange) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (double probability : {-0.1, 1.5, nan}) {
    loss_location_model model = valid_model();
    model.atoms[0].loss_locations[0].probability = probability;
    expect_error(conversion_error(model), "outside the range 0 to 1");
  }
}

TEST(LossModelConversion, ThrowsIfAllProbabilitiesAreZero) {
  loss_location_model model = valid_model();
  model.atoms[1].loss_locations = {loss_location{0.0, {0}},
                                   loss_location{0.0, {}}};
  expect_error(conversion_error(model), "no loss location has a probability");
}

TEST(LossModelConversion, ThrowsForPauliIndexOutsideList) {
  loss_location_model model = valid_model();
  model.atoms[0].loss_locations[0].paulis = {0, 2};
  expect_error(conversion_error(model), "Pauli operator that does not exist");
}

TEST(LossModelConversion, ThrowsForRankAboveLimit) {
  // Atom 0 of the valid model has one location of rank 2.
  expect_error(conversion_error(valid_model(), 2, 1, 1), "span rank limit");
  EXPECT_NO_THROW(pauli_envelope_from_locations(valid_model(), 2, 1, 2));
}

TEST(LossModelConversion, DefaultRankLimitIsTwelve) {
  const loss_location_model rank12 = model_of_rank(12);

  const pauli_envelope_model out = pauli_envelope_from_locations(rank12, 13, 0);
  EXPECT_EQ(out.weight_vec.size(), 4096u);
  EXPECT_NEAR(probability_sum(out, rows_of(out.R_sparse)[0]), 1.0, 1e-12);
  EXPECT_EQ(out, pauli_envelope_from_locations(rank12, 13, 0, 12));

  expect_error(conversion_error(rank12, 13, 0, 11), "span rank limit");
  expect_error(conversion_error(model_of_rank(13), 13, 0), "span rank limit");
}

TEST(LossModelTypes, PauliEnvelopeModelEquality) {
  pauli_envelope_model a;
  a.num_detectors = 2;
  a.num_observables = 1;
  a.num_measurements = 1;
  a.H_sparse = {0, -1, -1};
  a.O_sparse = {-1};
  a.R_sparse = {0, -1};
  a.weight_vec.push_back(0.5);
  EXPECT_EQ(a, pauli_envelope_model(a));
  EXPECT_EQ(pauli_envelope_model{}, pauli_envelope_model{});

  pauli_envelope_model b = a;
  b.num_detectors = 3;
  EXPECT_NE(a, b);
  b = a;
  b.num_observables = 2;
  EXPECT_NE(a, b);
  b = a;
  b.num_measurements = 2;
  EXPECT_NE(a, b);
  b = a;
  b.H_sparse = {-1, 0, -1};
  EXPECT_NE(a, b);
  b = a;
  b.O_sparse = {0, -1};
  EXPECT_NE(a, b);
  b = a;
  b.R_sparse = {-1};
  EXPECT_NE(a, b);
  b = a;
  b.weight_vec[0] = 0.25;
  EXPECT_NE(a, b);
}

TEST(LossModelTypes, PauliFlipsEquality) {
  const pauli_flips a{{0, 1}, {0}};
  EXPECT_EQ(a, pauli_flips(a));
  EXPECT_EQ(pauli_flips{}, pauli_flips{});
  EXPECT_NE(a, (pauli_flips{{0}, {0}}));
  EXPECT_NE(a, (pauli_flips{{0, 1}, {}}));
  // The comparison is on the lists, not on the sets.
  EXPECT_NE(a, (pauli_flips{{1, 0}, {0}}));
}

TEST(LossModelTypes, LossLocationEquality) {
  const loss_location a{0.25, {0, 2}};
  EXPECT_EQ(a, loss_location(a));
  EXPECT_EQ(loss_location{}, loss_location{});
  EXPECT_NE(a, (loss_location{0.5, {0, 2}}));
  EXPECT_NE(a, (loss_location{0.25, {0}}));
}

TEST(LossModelTypes, AtomRecordEquality) {
  atom_record a;
  a.measurement = 3;
  a.paulis = {pauli_flips{{0}, {}}};
  a.loss_locations = {loss_location{0.25, {0}}};
  EXPECT_EQ(a, atom_record(a));
  EXPECT_EQ(atom_record{}, atom_record{});

  atom_record b = a;
  b.measurement = 4;
  EXPECT_NE(a, b);
  b = a;
  b.paulis[0].observables = {0};
  EXPECT_NE(a, b);
  b = a;
  b.loss_locations[0].probability = 0.5;
  EXPECT_NE(a, b);
}

TEST(LossModelTypes, LossLocationModelEquality) {
  const loss_location_model a = valid_model();
  EXPECT_EQ(a, loss_location_model(a));
  EXPECT_EQ(loss_location_model{}, loss_location_model{});

  loss_location_model b = a;
  b.num_measurements = 3;
  EXPECT_NE(a, b);
  b = a;
  b.atoms.pop_back();
  EXPECT_NE(a, b);
  b = a;
  b.atoms[1].measurement = 0;
  EXPECT_NE(a, b);
}

TEST(LossModelTypes, DefaultValues) {
  EXPECT_EQ(loss_location{}.probability, 0.0);
  EXPECT_EQ(atom_record{}.measurement, 0u);
  EXPECT_EQ(loss_location_model{}.num_measurements, 0u);
  const pauli_envelope_model model;
  EXPECT_EQ(model.num_detectors, 0u);
  EXPECT_EQ(model.num_observables, 0u);
  EXPECT_EQ(model.num_measurements, 0u);
  EXPECT_TRUE(model.H_sparse.empty());
  EXPECT_TRUE(model.weight_vec.empty());
}

} // namespace
} // namespace cudaq::qec
