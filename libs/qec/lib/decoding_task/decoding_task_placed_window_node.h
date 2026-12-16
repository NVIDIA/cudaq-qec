/* -*- C++ -*-
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Internal header: a decode_window node whose window was built elsewhere
// and placed in a program, as a window registry holds it. It decodes the
// window once per complete shot with the code a layer's windows are decoded
// with: solve_window() and commit_window() on a decoding_window. Where a
// layer's window finds its rows by its rounds, a placed window is told its
// rows: the measurements each is the parity of, and, per receive, which of
// its rows each row of the sending window is. It reads no ingest node, no
// template and no rounds, so it does not stream. Never included from a
// public header.

#pragma once

#include "cuda-qx/core/heterogeneous_map.h"
#include "decoding_task_decoding_window.h"
#include "decoding_task_graph_node.h"
#include "decoding_task_window_kind_params.h"
#include "cudaq/qec/window_request.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cudaq::qec {

/// The window of @p placed as a layer's window is held: its checks and
/// priors, the observables its committed columns flip, the committed
/// columns first, and one send, `delta`, of every row.
/// @throws std::invalid_argument, naming @p where, if @p placed does not
/// fit together.
decoding_window make_placed_window(const experimental::placed_window &placed,
                                   const std::string &where);

/// Inputs: `input`, the shot's measurements, then `receive_0` ... , each the
/// `delta` of another placed window. Outputs: `output`, the flips of the
/// program's observables that the committed columns make, and `delta`, what
/// the committed columns do to the window's rows. Not thread-safe: a graph
/// enters one node object from one thread at a time, and builds a copy per
/// decode in flight.
class placed_window_node final : public task_graph_node {
public:
  /// @param id The node's id, which errors name.
  /// @param placed The window and where its rows lie.
  /// @param decoder_name The inner decoder, built from the window's checks
  /// and priors.
  /// @param params The inner decoder's parameters.
  /// @param num_receives The receive ports; @p placed maps the rows of each.
  /// @param verify What a decode does with a solution that does not
  /// reproduce its detectors: `fail` throws, naming the first such row.
  /// @throws std::invalid_argument as make_placed_window() and
  /// make_window_decoder() do, or if @p placed does not map the rows of
  /// exactly @p num_receives receives.
  placed_window_node(std::string id, const experimental::placed_window &placed,
                     const std::string &decoder_name,
                     const cudaqx::heterogeneous_map &params,
                     std::size_t num_receives, verify_residual_mode verify);

  /// inputs[0] = measurement_results; inputs[1 + i] = detection_events, the
  /// delta of receive i. outputs[0] = logical_outcome; outputs[1] =
  /// detection_events, one per row.
  /// @throws std::invalid_argument if an input has the wrong size;
  /// std::runtime_error under verify_residual fail when the solution does
  /// not reproduce the detectors.
  void execute_indexed(const std::vector<edge_value> &inputs,
                       std::vector<edge_value> &outputs) const override;

  std::vector<std::string> inputs() const override { return inputs_; }
  std::vector<std::string> outputs() const override {
    return {"output", "delta"};
  }
  std::optional<edge_value_type> output_type(std::size_t slot) const override;
  bool accepts_input_type(std::size_t slot,
                          edge_value_type type) const override;
  std::optional<std::size_t> output_value_size(std::size_t slot) const override;
  void
  validate_input_shape(std::size_t slot, edge_value_type type,
                       std::optional<std::size_t> producer_size) const override;

  /// The window as it is decoded.
  const decoding_window &window() const { return window_; }

private:
  std::string id_;
  experimental::placed_window placed_;
  decoding_window window_;
  verify_residual_mode verify_ = verify_residual_mode::none;
  std::size_t num_measurements_ = 0; ///< One past the last one read
  std::vector<std::string> inputs_;
  // A decode's buffers, reused shot to shot.
  std::unique_ptr<decoder> decoder_;
  mutable window_workspace workspace_;
  mutable std::vector<std::uint8_t> detectors_;
};

} // namespace cudaq::qec
