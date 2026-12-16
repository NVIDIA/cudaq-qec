/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Correlated matching with the pymatching decoder: a detector error matrix
// with one column wider than two detectors, decoded with enable_correlations.
// Shown in the pymatching API documentation and run as a test, so it returns
// non-zero when the result is not the expected one.

// [Begin Documentation]
// Compile and run with:
// nvq++ -lcudaq-qec -lcudaq-qec-decoders pymatching_correlated.cpp
// ./a.out

#include "cudaq/qec/decoder.h"

#include <cstdint>
#include <iostream>
#include <vector>

int main() {
  // One row per detector, one column per error mechanism. Column 4 fires all
  // four detectors: it is one correlated mechanism, which the decoder splits
  // into the D0-D1 edge (column 0) and the D2-D3 edge (column 3).
  // clang-format off
  const std::vector<uint8_t> h_data{1, 1, 0, 0, 1,   // D0
                                    1, 0, 1, 0, 1,   // D1
                                    0, 0, 0, 1, 1,   // D2
                                    0, 0, 0, 1, 1};  // D3
  // clang-format on
  // Only the D0 boundary edge (column 1) flips the observable.
  const std::vector<uint8_t> o_data{0, 1, 0, 0, 0};
  const std::vector<double> error_rates{0.001, 0.3, 0.3, 0.15, 0.1};
  cudaqx::tensor<uint8_t> H;
  cudaqx::tensor<uint8_t> O;
  cudaqx::heterogeneous_map params;

  H.copy(h_data.data(), {4, 5});
  O.copy(o_data.data(), {1, 5});
  params.insert("enable_correlations", true);

  cudaq::qec::decoder_init inputs(cudaq::qec::sparse_binary_matrix(H),
                                  cudaq::qec::sparse_binary_matrix(O),
                                  error_rates);
  auto decoder = cudaq::qec::get_decoder(
      "pymatching", inputs, cudaq::qec::decode_result_type::observables,
      params);

  // Every detector fires. On their own, D0 and D1 are cheaper to explain with
  // their two boundary edges, which flips the observable. Matching D2-D3 makes
  // the correlated mechanism likely, so the second pass explains D0 and D1
  // with the D0-D1 edge instead and the observable is not flipped.
  auto result = decoder->decode({1.0, 1.0, 1.0, 1.0});
  std::cout << "observable flip: " << result.result[0] << "\n";

  return result.converged && result.result[0] == 0.0 ? 0 : 1;
}
