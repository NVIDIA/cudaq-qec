/* -*- C++ -*-
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The windows of a task graph's schedule as plain data, for tools that
// compare them with windows built elsewhere.

#pragma once

#include "cudaq/qec/decoding_task_graph.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cudaq::qec::experimental {

/// One window of a topology's schedule, as built for a shot of a given
/// length, with its rows and columns named in the shot's numbering.
struct exported_window {
  struct input {
    std::string from_node;
    std::int64_t k = 0;
    std::string to_input;
    bool exists = false;
  };

  std::string node;
  std::int64_t k = 0;
  std::int64_t first_round = 0, end_round = 0;
  std::int64_t first_commit_round = 0, end_commit_round = 0;
  /// The rows each decoder column flips, by window row.
  std::vector<std::vector<std::uint32_t>> checks;
  /// The observables each column flips; the logical-error columns come last
  /// and are no decoder columns.
  std::vector<std::vector<std::uint32_t>> observables;
  std::vector<double> priors; ///< One per column of `observables`
  /// The shot's detector of each window row: own rows, then imported ones.
  std::vector<std::size_t> detectors;
  /// The shot's faults of each fault column; they have the same effect.
  std::vector<std::vector<std::size_t>> faults;
  std::size_t num_fault_columns = 0;
  std::size_t num_virtual_outcome_columns = 0;
  std::size_t num_crossing_columns = 0;
  std::size_t num_logical_error_columns = 0;
  /// The fault columns [first, end) are the committed ones.
  std::size_t first_commit_column = 0, end_commit_column = 0;
  /// The shot's first fault that could be a crossing column, and one past
  /// the last: the faults of the round before the window.
  std::size_t first_crossing_fault = 0, end_crossing_fault = 0;
  std::vector<input> inputs;
};

/// Every window of a topology's schedule for a shot of `num_rounds` rounds,
/// and the shot they are numbered in.
struct window_export {
  std::size_t num_rounds = 0;
  std::size_t num_detectors = 0;
  std::size_t num_faults = 0;
  std::size_t num_measurements = 0;
  std::size_t num_observables = 0;
  /// Each detector, and each observable's raw value, as the measurements
  /// whose parity it is and a constant.
  std::vector<std::vector<std::uint32_t>> detector_measurements;
  std::vector<std::uint8_t> detector_constants;
  std::vector<std::vector<std::uint32_t>> observable_measurements;
  std::vector<std::uint8_t> observable_constants;
  /// The detectors each fault of the shot flips, and its observables.
  std::vector<std::vector<std::uint32_t>> fault_detectors;
  std::vector<std::vector<std::uint32_t>> fault_observables;
  std::vector<double> fault_priors;
  std::vector<exported_window> windows;
};

/// Builds the windows that `decoding_task_graph::from_topology()` would
/// decode a shot of `num_rounds` rounds with, without building a decoder.
window_export export_windows(std::vector<task_graph_node_config> nodes,
                             std::vector<task_graph_edge> edges,
                             std::size_t num_rounds);

} // namespace cudaq::qec::experimental
