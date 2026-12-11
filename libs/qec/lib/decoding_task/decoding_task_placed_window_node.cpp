/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// A decode_window node for a window placed by its configuration; see the
// header.

#include "decoding_task_placed_window_node.h"
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace cudaq::qec {

namespace {

using index_type = sparse_binary_matrix::index_type;

// Rows of column indices as columns of row indices. Throws, for @p what,
// if a row names a column that does not exist or names one twice.
std::vector<std::vector<index_type>>
columns_of(const std::vector<std::vector<std::uint32_t>> &rows,
           std::size_t num_columns, const std::string &what) {
  std::vector<std::vector<index_type>> columns(num_columns);
  for (std::size_t r = 0; r < rows.size(); ++r)
    for (const auto c : rows[r]) {
      if (c >= num_columns)
        throw std::invalid_argument(what + " names column " +
                                    std::to_string(c) + ", but there are " +
                                    std::to_string(num_columns));
      if (!columns[c].empty() && columns[c].back() == r)
        throw std::invalid_argument(what + " names column " +
                                    std::to_string(c) + " twice in row " +
                                    std::to_string(r));
      columns[c].push_back(static_cast<index_type>(r));
    }
  return columns;
}

} // namespace

// The committed columns come first in a registry, so the commit zone's
// columns are [0, committed). Every column is a decoder column. The window
// has no rounds, template or measurement maps of its own: its node holds
// where its rows lie.
decoding_window make_placed_window(const experimental::placed_window &placed,
                                   const std::string &where) {
  decoding_window w;
  const auto rows = placed.checks.size();
  const auto columns = placed.priors.size();
  if (rows == 0 || columns == 0)
    throw std::invalid_argument(where + ": a placed window needs a row and "
                                        "a column");
  if (placed.committed > columns)
    throw std::invalid_argument(where + ": the placed window commits " +
                                std::to_string(placed.committed) +
                                " columns, but has " + std::to_string(columns));
  for (const auto p : placed.priors)
    if (!(p >= 0.0 && p <= 1.0))
      throw std::invalid_argument(where + ": a prior of the placed window "
                                          "is not between zero and one");
  for (const auto &row : placed.observables)
    for (const auto c : row)
      if (c >= placed.committed)
        throw std::invalid_argument(
            where + ": an observable of the placed window names column " +
            std::to_string(c) + ", which is not committed");
  w.model.h =
      sparse_binary_matrix::from_nested_csc(
          static_cast<index_type>(rows), static_cast<index_type>(columns),
          columns_of(placed.checks, columns,
                     where + ": the placed window's checks"))
          .canonicalize();
  w.model.o = sparse_binary_matrix::from_nested_csc(
                  static_cast<index_type>(placed.observables.size()),
                  static_cast<index_type>(columns),
                  columns_of(placed.observables, columns,
                             where + ": the placed window's observables"))
                  .canonicalize();
  w.model.priors = placed.priors;
  w.num_own_rows = rows;
  w.num_fault_columns = columns;
  w.commit_columns = {0, placed.committed};
  window_send delta;
  delta.id = "delta";
  delta.mode = send_mode::delta;
  for (std::size_t r = 0; r < rows; ++r)
    delta.rows.push_back(r);
  w.sends.push_back(std::move(delta));
  return w;
} // end - make_placed_window()

placed_window_node::placed_window_node(
    std::string id, const experimental::placed_window &placed,
    const std::string &decoder_name, const cudaqx::heterogeneous_map &params,
    std::size_t num_receives, verify_residual_mode verify)
    : id_(std::move(id)), placed_(placed),
      window_(make_placed_window(placed, "decode_window node '" + id_ + "'")),
      verify_(verify) {
  const auto where = "decode_window node '" + id_ + "'";
  const auto rows = placed_.checks.size();
  if (placed_.measurements.size() != rows || placed_.constants.size() != rows)
    throw std::invalid_argument(where +
                                ": the placed window needs the "
                                "measurements and the constant of "
                                "each of its " +
                                std::to_string(rows) + " rows");
  for (const auto &row : placed_.measurements)
    for (const auto m : row)
      num_measurements_ =
          std::max(num_measurements_, static_cast<std::size_t>(m) + 1);
  if (placed_.receives.size() != num_receives)
    throw std::invalid_argument(
        where + ": num_receives is " + std::to_string(num_receives) +
        ", but the placed window maps the rows of " +
        std::to_string(placed_.receives.size()) + " receives");
  for (const auto &receive : placed_.receives)
    for (const auto r : receive)
      if (r < -1 || r >= static_cast<std::int64_t>(rows))
        throw std::invalid_argument(where +
                                    ": a receive of the placed "
                                    "window names row " +
                                    std::to_string(r) + ", but it has " +
                                    std::to_string(rows));
  inputs_.push_back("input");
  for (std::size_t i = 0; i < num_receives; ++i)
    inputs_.push_back("receive_" + std::to_string(i));
  decoder_ = make_window_decoder(window_, decoder_name, params);
  workspace_ = make_window_workspace(window_);
  detectors_.assign(rows, 0);
} // end - placed_window_node()

// The detectors are the parities of the window's measurements, with each
// received delta added on the rows it names. Then the window is solved and
// committed as a layer's window is.
void placed_window_node::execute_indexed(
    const std::vector<edge_value> &inputs,
    std::vector<edge_value> &outputs) const {
  const auto where = "decode_window node '" + id_ + "'";
  const auto &m = inputs[0].get<measurement_results>().bits;
  if (m.size() < num_measurements_)
    throw std::invalid_argument(
        where + ": the shot has " + std::to_string(m.size()) +
        " measurements, but the placed window reads measurement " +
        std::to_string(num_measurements_ - 1));
  for (std::size_t r = 0; r < detectors_.size(); ++r) {
    std::uint8_t parity = placed_.constants[r] & 1;
    for (const auto i : placed_.measurements[r])
      parity ^= m[i] & 1;
    detectors_[r] = parity;
  }
  for (std::size_t i = 0; i < placed_.receives.size(); ++i) {
    const auto &delta = inputs[1 + i].get<detection_events>().bits;
    const auto &rows = placed_.receives[i];
    if (delta.size() != rows.size())
      throw std::invalid_argument(where + ": receive_" + std::to_string(i) +
                                  " carries " + std::to_string(delta.size()) +
                                  " rows, but the placed window maps " +
                                  std::to_string(rows.size()));
    for (std::size_t j = 0; j < rows.size(); ++j)
      if (rows[j] >= 0 && delta[j] > 0.5)
        detectors_[rows[j]] ^= 1;
  }
  solve_window(window_, decoder_.get(), detectors_, workspace_);
  const auto &solution = workspace_.solution;
  if (verify_ == verify_residual_mode::fail && !solution.satisfied) {
    std::size_t missed = 0;
    while (workspace_.explained[missed] == (detectors_[missed] & 1))
      ++missed;
    throw std::runtime_error(
        where +
        ": the solution does not satisfy the placed window's "
        "detectors (verify_residual: fail): H e first differs from "
        "d at its row " +
        std::to_string(missed));
  }
  logical_outcome frame;
  frame.bits = solution.outputs.frame;
  frame.converged = solution.converged;
  outputs[0] = std::move(frame);
  detection_events delta;
  delta.bits.assign(solution.outputs.sends[0].begin(),
                    solution.outputs.sends[0].end());
  outputs[1] = std::move(delta);
} // end - execute_indexed()

std::optional<edge_value_type>
placed_window_node::output_type(std::size_t slot) const {
  if (slot == 0)
    return logical_outcome_type;
  if (slot == 1)
    return detection_events_type;
  return std::nullopt;
}

bool placed_window_node::accepts_input_type(std::size_t slot,
                                            edge_value_type type) const {
  if (slot == 0)
    return type == measurement_results_type;
  return slot < inputs_.size() && type == detection_events_type;
}

std::optional<std::size_t>
placed_window_node::output_value_size(std::size_t slot) const {
  if (slot == 0)
    return placed_.observables.size();
  if (slot == 1)
    return placed_.checks.size();
  return std::nullopt;
}

// A receive carries one value per row of the sending window.
void placed_window_node::validate_input_shape(
    std::size_t slot, edge_value_type,
    std::optional<std::size_t> producer_size) const {
  if (slot == 0 || slot >= inputs_.size() || !producer_size)
    return;
  const auto mapped = placed_.receives[slot - 1].size();
  if (*producer_size != mapped)
    throw std::invalid_argument(
        "decode_window node '" + id_ + "': " + inputs_[slot] + " carries " +
        std::to_string(*producer_size) + " rows, but the placed window maps " +
        std::to_string(mapped));
}

} // namespace cudaq::qec
