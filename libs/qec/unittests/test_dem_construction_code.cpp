/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Tests for css_matrices_from_code() and the dem_from_css_matrices(code&,...)
// overload. These require the
// full cudaq-qec library (code objects depend on the CUDA-Q framework), so they
// live in a separate executable from the matrix-level tests in
// test_dem_construction.cpp.

#include "cuda-qx/core/heterogeneous_map.h"
#include "cudaq/qec/code_matrices.h"
#include "cudaq/qec/dem_construction.h"
#include "cudaq/qec/dem_construction_code.h"
#include "cudaq/qec/detector_error_model.h"
#include "cudaq/qec/experiments.h"
#include <cstdint>
#include <gtest/gtest.h>
#include <string>
#include <utility>
#include <vector>

namespace cudaq::qec {
namespace {

// css_matrices_from_code() on the d=3 repetition code must return:
//   hz: 2x3 sparse matrix matching H_Z = [[1,1,0],[0,1,1]]
//   hx: 0x3 (no X stabilizers)
//   lz: 1x3 matching L_Z = [[1,0,0]]
//   lx: 1x3 (all zeros for this pure-Z code)
TEST(DemConstructionCode, CssMatricesFromCode_Repetition3_Dimensions) {
  cudaqx::heterogeneous_map opts;
  opts.insert("distance", std::size_t{3});
  auto rep = code::get("repetition", opts);

  auto m = css_matrices_from_code(*rep);

  EXPECT_EQ(m.hz.num_rows(), 2u);
  EXPECT_EQ(m.hz.num_cols(), 3u);
  EXPECT_EQ(m.hx.num_rows(), 0u);
  EXPECT_EQ(m.lz.num_rows(), 1u);
  EXPECT_EQ(m.lz.num_cols(), 3u);
}

// The hz matrix from the repetition code must encode Z0Z1 and Z1Z2.
// hz[:,0] = {0}, hz[:,1] = {0,1}, hz[:,2] = {1}.
TEST(DemConstructionCode, CssMatricesFromCode_Repetition3_HzEntries) {
  cudaqx::heterogeneous_map opts;
  opts.insert("distance", std::size_t{3});
  auto rep = code::get("repetition", opts);

  auto m = css_matrices_from_code(*rep);
  auto hz_dense = m.hz.to_dense();

  EXPECT_EQ(hz_dense.at({0, 0}), 1u); // Z0Z1: qubit 0
  EXPECT_EQ(hz_dense.at({0, 1}), 1u); // Z0Z1: qubit 1
  EXPECT_EQ(hz_dense.at({0, 2}), 0u);
  EXPECT_EQ(hz_dense.at({1, 0}), 0u);
  EXPECT_EQ(hz_dense.at({1, 1}), 1u); // Z1Z2: qubit 1
  EXPECT_EQ(hz_dense.at({1, 2}), 1u); // Z1Z2: qubit 2
}

// The full dem_from_css_matrices(code, noise) overload must produce the same
// DEM as dem_from_css_matrices(css_matrices_from_code(code), noise).
TEST(DemConstructionCode, CodeOverload_MatchesMatrixOverload) {
  cudaqx::heterogeneous_map opts;
  opts.insert("distance", std::size_t{3});
  auto rep = code::get("repetition", opts);

  css_noise_params noise;
  noise.px = 0.01;

  auto from_code = dem_from_css_matrices(*rep, noise);
  auto from_matrices =
      dem_from_css_matrices(css_matrices_from_code(*rep), noise);

  ASSERT_EQ(from_code.num_detectors(), from_matrices.num_detectors());
  ASSERT_EQ(from_code.num_observables(), from_matrices.num_observables());
  ASSERT_EQ(from_code.num_error_mechanisms(),
            from_matrices.num_error_mechanisms());

  const auto &d1 = from_code.detector_error_matrix;
  const auto &d2 = from_matrices.detector_error_matrix;
  for (std::size_t r = 0; r < from_code.num_detectors(); ++r)
    for (std::size_t c = 0; c < from_code.num_error_mechanisms(); ++c)
      EXPECT_EQ(d1.at({r, c}), d2.at({r, c})) << "r=" << r << " c=" << c;

  for (std::size_t i = 0; i < from_code.num_error_mechanisms(); ++i)
    EXPECT_DOUBLE_EQ(from_code.error_rates[i], from_matrices.error_rates[i]);
} // end - CodeOverload_MatchesMatrixOverload

// Probability that an odd number of the two independent faults occurs.
double xor_rate(double a, double b) { return a + b - 2.0 * a * b; }

// Two-qubit Pauli channel with one nonzero term, e.g. "IX".
cudaq::pauli2 single_term_pauli2(const std::string &term, double p) {
  const std::string paulis = "IXYZ";
  std::vector<double> probs(15, 0.0);
  probs[4 * paulis.find(term[0]) + paulis.find(term[1]) - 1] = p;
  return cudaq::pauli2(probs);
}

// Phenomenological noise for memory_circuit that matches css_noise_params:
//   - state prep fault on each data qubit (on the X gate of prep1 or the H
//     gate of prepp), at the rate of the round-0 data faults of the basis;
//   - X, Y, Z faults on each data qubit after its last CX of every round;
//   - a flip of each ancilla measurement at rate pm;
//   - a flip of each data readout, so that the readout band has rate pm.
cudaq::noise_model memory_noise(const code &c, const css_noise_params &p,
                                bool z_basis) {
  const auto sx = c.get_stabilizer_schedule_x();
  const auto sz = c.get_stabilizer_schedule_z();
  const std::size_t n = c.get_num_data_qubits();
  const std::size_t nx = c.get_num_ancilla_x_qubits();
  const std::size_t nz = c.get_num_ancilla_z_qubits();
  // The data faults after the last round act as readout faults.
  const double prep = xor_rate(z_basis ? p.px : p.pz, p.py);
  const double readout = (p.pm - prep) / (1.0 - 2.0 * prep);

  cudaq::noise_model noise;
  // Qubit order of memory_circuit: data, X ancillas, Z ancillas.
  for (std::size_t q = 0; q < n; ++q) {
    std::size_t last_step = 0;
    std::vector<std::size_t> qubits;
    bool data_is_second = false;
    for (std::size_t i = 0; i < nx; ++i)
      if (sx.at({i, q}) > last_step) {
        last_step = sx.at({i, q});
        qubits = {n + i, q}; // CX(X ancilla -> data)
        data_is_second = true;
      }
    for (std::size_t i = 0; i < nz; ++i)
      if (sz.at({i, q}) > last_step) {
        last_step = sz.at({i, q});
        qubits = {q, n + nx + i}; // CX(data -> Z ancilla)
        data_is_second = false;
      }
    const std::pair<char, double> terms[] = {
        {'X', p.px}, {'Y', p.py}, {'Z', p.pz}};
    for (const auto &[pauli, rate] : terms) {
      const std::string term =
          data_is_second ? std::string{'I', pauli} : std::string{pauli, 'I'};
      noise.add_channel("x", qubits, single_term_pauli2(term, rate));
    }
    if (z_basis)
      noise.add_channel("x", {q}, cudaq::bit_flip_channel(prep));
    else
      noise.add_channel("h", {q}, cudaq::phase_flip_channel(prep));
    noise.add_channel("mz", {q}, cudaq::bit_flip_channel(readout));
  }
  for (std::size_t a = n; a < n + nx + nz; ++a)
    noise.add_channel("mz", {a}, cudaq::bit_flip_channel(p.pm));
  return noise;
}

// After canonicalization, dem_from_css_matrices() must equal
// dem_from_memory_circuit() for the same phenomenological noise: the same
// detector rows, observable rows, columns, and rates.
TEST(DemConstructionCode, MatchesMemoryCircuitDem_SurfaceCode) {
  css_noise_params p;
  p.px = 0.002;
  p.py = 0.001;
  p.pz = 0.003;
  p.pm = 0.007;

  for (std::size_t distance : {3u, 5u}) {
    cudaqx::heterogeneous_map opts;
    opts.insert("distance", distance);
    auto surf = code::get("surface_code", opts);
    const std::size_t nx = surf->get_num_ancilla_x_qubits();
    const std::size_t nz = surf->get_num_ancilla_z_qubits();

    for (bool z_basis : {true, false})
      for (std::size_t rounds : {1u, 2u, 3u}) {
        SCOPED_TRACE("distance=" + std::to_string(distance) +
                     " z_basis=" + std::to_string(z_basis) +
                     " rounds=" + std::to_string(rounds));

        auto css = dem_from_css_matrices(*surf, p, rounds, z_basis);
        css.canonicalize_for_rounds_with_boundary(
            static_cast<uint32_t>(nx + nz),
            static_cast<uint32_t>(z_basis ? nz : nx),
            /*remove_zero_syndrome_errors=*/true);

        auto noise = memory_noise(*surf, p, z_basis);
        auto mem = dem_from_memory_circuit(
            *surf, z_basis ? operation::prep1 : operation::prepp, rounds,
            noise);

        ASSERT_EQ(css.num_detectors(), mem.num_detectors());
        ASSERT_EQ(css.num_observables(), mem.num_observables());
        ASSERT_EQ(css.num_error_mechanisms(), mem.num_error_mechanisms());

        std::size_t mismatches = 0;
        for (std::size_t c = 0; c < css.num_error_mechanisms(); ++c) {
          for (std::size_t r = 0; r < css.num_detectors(); ++r)
            mismatches += css.detector_error_matrix.at({r, c}) !=
                          mem.detector_error_matrix.at({r, c});
          for (std::size_t r = 0; r < css.num_observables(); ++r)
            mismatches += css.observables_flips_matrix.at({r, c}) !=
                          mem.observables_flips_matrix.at({r, c});
          EXPECT_NEAR(css.error_rates[c], mem.error_rates[c], 1e-9)
              << "col=" << c;
        }
        EXPECT_EQ(mismatches, 0u);
      }
  }
} // end - MatchesMemoryCircuitDem_SurfaceCode

} // namespace
} // namespace cudaq::qec
