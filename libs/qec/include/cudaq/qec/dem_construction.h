/* -*- C++ -*-
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// This file declares dem_from_css_matrices(), which builds a T-round
// detector_error_model directly from CSS generator matrices and a noise
// model, without requiring a stabilizer circuit or Stim round-trip.
// The DEM describes a memory experiment in one basis (z_basis): state prep,
// num_rounds rounds, data readout. It holds only the observables of that
// basis. A measurement error rate (pm / pm_per_check) adds measurement fault
// columns per round and the data readout fault columns.

#pragma once

#include "cudaq/qec/code_matrices.h"
#include "cudaq/qec/detector_error_model.h"

namespace cudaq::qec {

/// @brief Build a T-round detector_error_model from CSS generator matrices
/// and a depolarizing (optionally phenomenological) noise model.
///
/// Models T independent syndrome measurement rounds. Detectors are syndrome
/// *differences* between consecutive rounds: detector[r] fires when the
/// syndrome in round r differs from the syndrome in round r-1 (round 0 is
/// compared to the zero initial state). A data-qubit fault in round r occurs
/// before that round's measurement and persists, so it changes the syndrome
/// in round r and every later round together: it fires only the round-r
/// detector band. A measurement error on a check in round r flips only that
/// round's outcome, so it fires the check's detector in rounds r and r+1.
///
/// The rows follow dem_from_memory_circuit(): state prep in the memory basis
/// (Z if z_basis, else X), T rounds, then a data readout in that basis. The
/// round-0 band and the readout band (band T) hold only the F checks of the
/// memory basis; a detector row that a band does not hold is skipped. The
/// round-0 data faults act as state prep faults. A data readout fault on a
/// qubit, at the measurement rate, fires band T and flips the observables that
/// contain the qubit. A fault that fires no detector and flips no observable
/// gets no column. The columns are not canonicalized.
///
/// @param code       CSS code matrices. All non-empty matrices must share the
///                   same num_cols() value (n_qubits). Default-constructed
///                   (zero-row, zero-column) matrices are treated as empty.
/// @param noise      Noise rates applied identically to every round.
///                   Per-element vectors override the scalar rates; elements
///                   with effective rate 0 produce no column.
/// @param num_rounds Number of syndrome measurement rounds T (default 1,
///                   must be >= 1).
/// @param z_basis    Memory basis: Z if true (default), X if false.
/// @return           detector_error_model with:
///   - detector_error_matrix: [(2*F + (T-1)*d) x e] where
///       d = hz.num_rows() + hx.num_rows(),
///       F = hz.num_rows() (Z basis) or hx.num_rows() (X basis),
///       e <= T * (|active_X| + |active_Z| + |active_Y| + |active_checks|)
///            + n_qubits.
///     |active_checks| is the number of checks with a nonzero measurement
///     error rate, and is 0 unless pm or pm_per_check is set.
///     Round r (1 <= r <= T-1) occupies rows F+(r-1)*d .. F+r*d-1. Within
///     each such round:
///       rows 0 .. hz.num_rows()-1 are Z-type detectors (X and Y faults);
///       rows hz.num_rows() .. d-1 are X-type detectors (Z and Y faults).
///     A measurement-error column touches the one detector row of its own
///     check in rounds r and r+1, whichever type that check is.
///   - observables_flips_matrix: [k x e],
///       k = lz.num_rows() (Z basis) or lx.num_rows() (X basis).
///     Faults in any round flip the same observable rows (the logical
///     measurement is taken once at the end of the experiment). Measurement
///     errors flip no observable.
///   - error_rates: column layout is
///     [round 0 faults | ... | round T-1 faults | data readout faults];
///     within each round:
///     [active X qubits | active Z qubits | active Y qubits |
///      active checks], each in ascending index order.
/// @throws std::invalid_argument if num_rounds is 0, if two non-empty
///         matrices have inconsistent num_cols() values, if a per-qubit rate
///         vector length does not equal n_qubits, if pm_per_check's length
///         does not equal d + n_qubits, or if any rate is not a probability in
///         [0, 1].
detector_error_model dem_from_css_matrices(const css_code_matrices &code,
                                           const css_noise_params &noise,
                                           std::size_t num_rounds = 1,
                                           bool z_basis = true);

} // namespace cudaq::qec
