/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 - 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "cudaq/qec/stabilizer_utils.h"

namespace cudaq::qec {
// Sort the stabilizers by the occurrence of 'Z' first, then by 'X'.
// An earlier occurrence is considered "less".
// Example: a = "ZZX", b = "XXZ" -> a < b
static bool spinOpComparatorStr(const std::string &astr,
                                const std::string &bstr) {
  auto zIdxA = astr.find_first_of("Z");
  auto zIdxB = bstr.find_first_of("Z");
  if (zIdxA == std::string::npos) {
    if (zIdxB != std::string::npos)
      return false;

    // No Z in either, must both contain a X
    auto xIdxA = astr.find_first_of("X");
    return xIdxA < bstr.find_first_of("X");
  }

  // First contains a Z
  if (zIdxB == std::string::npos)
    return true;

  return zIdxA < zIdxB;
}

static bool spinOpComparator(const cudaq::spin_op_term &a,
                             const cudaq::spin_op_term &b) {
  auto astr = a.get_pauli_word();
  auto bstr = b.get_pauli_word();
  return spinOpComparatorStr(astr, bstr);
}

static bool isStabilizerSorted(const std::vector<cudaq::spin_op_term> &ops) {
  return std::is_sorted(ops.begin(), ops.end(), spinOpComparator);
}

void sortStabilizerOps(std::vector<cudaq::spin_op_term> &ops) {
  std::sort(ops.begin(), ops.end(), spinOpComparator);
}

// Need to push into the form
// H = [ H_Z | 0   ]
//     [ 0   | H_X ]
cudaqx::tensor<uint8_t>
to_parity_matrix(const std::vector<cudaq::spin_op_term> &stabilizers,
                 stabilizer_type type) {
  if (stabilizers.empty())
    return cudaqx::tensor<uint8_t>();

  std::vector<std::string> stab_strings;
  for (auto &s : stabilizers)
    stab_strings.emplace_back(s.get_pauli_word());
  std::sort(stab_strings.begin(), stab_strings.end(), spinOpComparatorStr);

  auto numQubits = stab_strings[0].size();
  auto numStabilizers = stab_strings.size();
  if (type == stabilizer_type::XZ) {
    // Symplectic [Z | X] form: Y sets the bit in both halves
    cudaqx::tensor<uint8_t> t({numStabilizers, 2 * numQubits});
    for (std::size_t row = 0; row < numStabilizers; row++) {
      for (std::size_t i = 0; i < numQubits; i++) {
        const char op = stab_strings[row][i];
        if (op == 'Z' || op == 'Y')
          t.at({row, i}) = 1;
        if (op == 'X' || op == 'Y')
          t.at({row, i + numQubits}) = 1;
      }
    }

    return t;
  }

  // Keep the rows that have a Z (or X) component, wherever they are sorted
  const char pauli = type == stabilizer_type::Z ? 'Z' : 'X';
  const char paulis[] = {pauli, 'Y', '\0'};
  std::vector<std::size_t> rows;
  for (std::size_t row = 0; row < numStabilizers; row++)
    if (stab_strings[row].find_first_of(paulis) != std::string::npos)
      rows.push_back(row);

  if (rows.empty())
    return cudaqx::tensor<uint8_t>();

  cudaqx::tensor<uint8_t> ret({rows.size(), numQubits});
  for (std::size_t row = 0; row < rows.size(); row++) {
    for (std::size_t i = 0; i < numQubits; i++) {
      const char op = stab_strings[rows[row]][i];
      if (op == pauli || op == 'Y')
        ret.at({row, i}) = 1;
    }
  }

  return ret;
}

cudaqx::tensor<uint8_t> to_parity_matrix(const std::vector<std::string> &words,
                                         stabilizer_type type) {

  std::vector<cudaq::spin_op_term> ops;
  for (auto &os : words)
    ops.emplace_back(cudaq::spin_op::from_word(os));
  sortStabilizerOps(ops);
  return to_parity_matrix(ops, type);
}
} // namespace cudaq::qec
