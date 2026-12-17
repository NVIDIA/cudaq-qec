/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Constructs the detector_error_model of a T-round memory experiment from
// CSS matrices and phenomenological noise, in the dem_from_memory_circuit
// layout.

#include "cudaq/qec/dem_construction.h"
#include "dem_construction_utils.h"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace cudaq::qec {

using namespace cudaq::qec::detail;

detector_error_model dem_from_css_matrices(const css_code_matrices &code,
                                           const css_noise_params &noise,
                                           std::size_t num_rounds,
                                           bool z_basis) {
  if (num_rounds == 0)
    throw std::invalid_argument("num_rounds must be >= 1");

  // Checked before the n == 0 early-out below so that a malformed rate is
  // reported even when the code matrices describe no qubits to apply it to.
  validate_noise_rates(noise);

  detector_error_model result;
  const std::size_t n = resolve_num_qubits(code);

  if (n == 0) {
    // All matrices have zero columns. A matrix with rows but zero columns
    // indicates a malformed input (e.g. 2×0 hz) rather than a trivially
    // empty code, so reject it rather than silently returning an empty DEM.
    auto check_zero_rows = [](const sparse_binary_matrix &m, const char *name) {
      if (m.num_rows() > 0)
        throw std::invalid_argument(
            std::string(name) + " has " + std::to_string(m.num_rows()) +
            " rows but zero columns; all matrices must be empty when "
            "num_qubits cannot be determined");
    };
    check_zero_rows(code.hz, "hz");
    check_zero_rows(code.hx, "hx");
    check_zero_rows(code.lz, "lz");
    check_zero_rows(code.lx, "lx");
    if (!noise.px_per_qubit.empty() || !noise.py_per_qubit.empty() ||
        !noise.pz_per_qubit.empty())
      throw std::invalid_argument(
          "per-qubit noise vectors are non-empty but all code matrices have "
          "zero columns");
    return result;
  }

  if (n != 0) {
    // Validate hz even though n may have been resolved from hz itself:
    // if n came from a different matrix while hz has rows but zero columns,
    // this catches the inconsistency that would otherwise produce an all-empty
    // Z-type detector block with no error or exception.
    check_num_cols(code.hz, n, "hz");
    check_num_cols(code.hx, n, "hx");
    check_num_cols(code.lz, n, "lz");
    check_num_cols(code.lx, n, "lx");
    check_per_qubit_size(noise.px_per_qubit, n, "px_per_qubit");
    check_per_qubit_size(noise.py_per_qubit, n, "py_per_qubit");
    check_per_qubit_size(noise.pz_per_qubit, n, "pz_per_qubit");

    // Per-qubit CSC column lists, padded so hz_csc[q] etc. are always valid.
    // hz_csc[q] = Z-check rows triggered by an X fault on qubit q.
    // hx_csc[q] = X-check rows triggered by a Z fault on qubit q.
    // lz_csc[q] = Z-obs rows flipped by an X fault on qubit q.
    // lx_csc[q] = X-obs rows flipped by a Z fault on qubit q.
    const auto hz_csc = padded_nested_csc(code.hz, n);
    const auto hx_csc = padded_nested_csc(code.hx, n);
    const auto lz_csc = padded_nested_csc(code.lz, n);
    const auto lx_csc = padded_nested_csc(code.lx, n);

    const std::size_t nz = static_cast<std::size_t>(code.hz.num_rows());
    const std::size_t nx = static_cast<std::size_t>(code.hx.num_rows());
    const std::size_t kz = static_cast<std::size_t>(code.lz.num_rows());
    const std::size_t kx = static_cast<std::size_t>(code.lx.num_rows());
    const std::size_t d = nz + nx; // detector rows per round = total checks

    // pm_per_check holds the d checks, then the n data readouts.
    check_rate_vector_size(noise.pm_per_check, d + n, "pm_per_check",
                           "n_measurements");

    // Detector bands: basis checks for round 0, [Z][X] for each later round,
    // and basis checks for the data readout.
    const std::size_t n_fixed = z_basis ? nz : nx;
    const std::size_t n_detectors = 2 * n_fixed + (num_rounds - 1) * d;
    const std::size_t n_observables = z_basis ? kz : kx;

    const auto x_qubits = active_qubits(noise.px, noise.px_per_qubit, n);
    const auto z_qubits = active_qubits(noise.pz, noise.pz_per_qubit, n);
    const auto y_qubits = active_qubits(noise.py, noise.py_per_qubit, n);
    // Measurement errors: one column per active check (0..d-1) per round.
    // Check index k < nz is a Z-type check; k >= nz is an X-type check.
    const auto m_checks = active_checks(noise.pm, noise.pm_per_check, d);

    const std::size_t per_round =
        x_qubits.size() + z_qubits.size() + y_qubits.size() + m_checks.size();
    // Data qubits with a nonzero readout rate.
    std::vector<std::size_t> readout_qubits;
    for (std::size_t q = 0; q < n; ++q)
      if (check_rate(noise.pm, noise.pm_per_check, d + q) > 0.0)
        readout_qubits.push_back(q);

    // Upper bound: a fault that fires no detector and flips no observable
    // gets no column.
    const std::size_t max_errors =
        num_rounds * per_round + readout_qubits.size();

    result.detector_error_matrix =
        cudaqx::tensor<uint8_t>({n_detectors, max_errors});
    result.observables_flips_matrix =
        cudaqx::tensor<uint8_t>({n_observables, max_errors});
    result.error_rates.reserve(max_errors);

    std::size_t col = 0;
    bool touched = false;

    // Flip the detector of check k (Z checks first) in a band. Band 0 and
    // band num_rounds hold only the checks of the memory basis.
    auto flip_detector = [&](std::size_t band, std::size_t k) {
      std::size_t row = n_fixed + (band - 1) * d + k;
      if (band == 0 || band == num_rounds) {
        if (z_basis != (k < nz))
          return;
        row = (band == 0 ? 0 : n_fixed + (num_rounds - 1) * d) +
              (z_basis ? k : k - nz);
      }
      result.detector_error_matrix.at({row, col}) ^= 1;
      touched = true;
    };
    auto flip_observables = [&](const auto &rows) {
      for (auto row : rows) {
        result.observables_flips_matrix.at({row, col}) ^= 1;
        touched = true;
      }
    };
    auto end_column = [&](double rate) {
      if (!touched)
        return;
      result.error_rates.push_back(rate);
      ++col;
      touched = false;
    };
    // An X-type fault on qubit q, seen by the Z checks of a band.
    auto x_part = [&](std::size_t band, std::size_t q) {
      for (auto row : hz_csc[q])
        flip_detector(band, row);
      if (z_basis)
        flip_observables(lz_csc[q]);
    };
    // A Z-type fault on qubit q, seen by the X checks of a band.
    auto z_part = [&](std::size_t band, std::size_t q) {
      for (auto row : hx_csc[q])
        flip_detector(band, nz + row);
      if (!z_basis)
        flip_observables(lx_csc[q]);
    };

    for (std::size_t r = 0; r < num_rounds; ++r) {
      // A data fault before the round-r measurement persists, so it fires
      // only band r. The faults before round 0 act as state prep faults.
      for (const std::size_t q : x_qubits) {
        x_part(r, q);
        end_column(qubit_rate(noise.px, noise.px_per_qubit, q));
      }
      for (const std::size_t q : z_qubits) {
        z_part(r, q);
        end_column(qubit_rate(noise.pz, noise.pz_per_qubit, q));
      }
      for (const std::size_t q : y_qubits) {
        x_part(r, q);
        z_part(r, q);
        end_column(qubit_rate(noise.py, noise.py_per_qubit, q));
      }
      // A measurement fault on check k flips only the round-r outcome, so
      // it fires bands r and r+1. No observable flips.
      for (const std::size_t k : m_checks) {
        flip_detector(r, k);
        flip_detector(r + 1, k);
        end_column(check_rate(noise.pm, noise.pm_per_check, k));
      }
    } // end - for(r)

    // Data readout faults: a flip of the readout of qubit q fires the
    // readout band and flips the observables that contain q.
    for (const std::size_t q : readout_qubits) {
      if (z_basis)
        x_part(num_rounds, q);
      else
        z_part(num_rounds, q);
      end_column(check_rate(noise.pm, noise.pm_per_check, d + q));
    }

    // Remove the unused columns.
    if (col < max_errors) {
      cudaqx::tensor<uint8_t> dets({n_detectors, col});
      cudaqx::tensor<uint8_t> obs({n_observables, col});
      // Row-major storage: keep the first col entries of each row.
      for (std::size_t i = 0; i < n_detectors; ++i)
        std::copy_n(result.detector_error_matrix.data() + i * max_errors, col,
                    dets.data() + i * col);
      for (std::size_t i = 0; i < n_observables; ++i)
        std::copy_n(result.observables_flips_matrix.data() + i * max_errors,
                    col, obs.data() + i * col);
      result.detector_error_matrix = std::move(dets);
      result.observables_flips_matrix = std::move(obs);
    }
  } // end - if (n != 0)

  return result;
} // end - dem_from_css_matrices()

} // namespace cudaq::qec
