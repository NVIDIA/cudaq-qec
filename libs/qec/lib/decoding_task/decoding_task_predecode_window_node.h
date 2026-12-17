/* -*- C++ -*-
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Internal header: the predecode_window node, which stands in front of a
// layer's decode_window node in a windowed graph. Its instance k fires once
// its window and the sends its receives name are joined, predecodes the
// received window, and publishes it with what its predecoder found for the
// decode_window node to finish. It commits nothing: the layer's frame
// update and sends remain the decode_window node's. Never included from a
// public header.

#pragma once

#include "decoding_task_graph_node.h"
#include "decoding_task_predecode_window_core.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cudaq::qec {

/// Joins its inputs by index, as a decode_window node does: input 0 is the
/// window, required, and input 1 + i is receive_i's send, absent where its
/// producer instance does not exist. It keeps no state across fires, so an
/// executor may run copies of it at once, which share one core, a slot
/// each. Not thread-safe: one thread at a time calls every member of a copy.
class predecode_window_node final : public task_graph_node,
                                    public streaming_task_graph_node,
                                    public indexed_join_node,
                                    public decoder_backed_task_graph_node {
public:
  /// Copy @p slot of a node whose copies share @p core, one slot each.
  /// @param num_receives Receive ports: receive_0 ... receive_{n-1}.
  /// @param guaranteed By receive, the first instance from which it is
  /// guaranteed, as first_guaranteed_receive() gives it; none by default.
  /// @throws std::invalid_argument if @p core has no slot @p slot.
  predecode_window_node(
      std::shared_ptr<predecode_window_core> core, std::size_t slot,
      std::size_t num_receives,
      std::vector<std::optional<std::int64_t>> guaranteed = {});

  /// Whether an instance exists only with input @p slot: its window.
  bool requires_input(std::size_t slot) const override { return slot == 0; }
  /// Whether receive slot - 1 of instance @p k is guaranteed, from the
  /// first instance the build gave it, if any.
  bool input_guaranteed(std::size_t slot, std::int64_t k) const override;
  /// Fire instance @p k: its window on inputs[0] and each receive's send,
  /// or null. Publishes the received window, predecoded, and returns true.
  /// @throws std::invalid_argument if there is not one input per port, the
  /// window is absent, or an input holds another type, or as
  /// predecode_window_core::fire() does. A fire that throws publishes
  /// nothing.
  bool fire(std::int64_t k,
            const std::vector<const edge_value *> &inputs) override;
  /// The index of the instance last fired, while its publication stands.
  std::optional<std::int64_t> published_index(std::size_t slot) const override;
  /// Every publication reports its coverage exactly: it carries no delta
  /// and none.
  bool exact_interval_coverage() const override { return true; }
  bool has_one_shot_path() const override { return false; }

  /// @throws std::logic_error: the node joins by index; it has no one-shot
  /// path.
  void execute_indexed(const std::vector<edge_value> &inputs,
                       std::vector<edge_value> &outputs) const override;
  std::vector<std::string> inputs() const override { return inputs_; }
  std::vector<std::string> outputs() const override { return {"output"}; }
  std::optional<edge_value_type> output_type(std::size_t slot) const override;
  bool accepts_input_type(std::size_t slot,
                          edge_value_type type) const override;
  streaming_task_graph_node *streaming() override { return this; }
  indexed_join_node *indexed_join() override { return this; }
  decoder_backed_task_graph_node *decoder_backed() override { return this; }
  const decoder_backed_task_graph_node *decoder_backed() const override {
    return this;
  }
  /// A new shot, as reset_streaming_state() starts it.
  void reset_decoder() override { reset_streaming_state(); }
  /// The device the core's decoders are pinned to, which the graph's device
  /// is resolved from; none when they are not pinned.
  std::optional<int> cuda_device_id() const override {
    return core_->cuda_device_id();
  }
  /// None: the node has a decoder for each variant and slot, not one.
  decoder *inner_decoder() const override { return nullptr; }

  /// @throws std::logic_error: the node takes windows, not raw
  /// measurements.
  bool enqueue(const uint8_t *msyn, std::size_t len, round_type type) override;
  /// The last fire's predecode result on `output`.
  const edge_value *streaming_output(std::size_t slot) const override;
  /// A copy buffer with room for the largest result of any variant.
  edge_value streaming_output_buffer(std::size_t slot) const override;
  /// A received window carries no correction.
  const uint8_t *corrections() const override { return nullptr; }
  void clear_corrections() override {}
  void reset_streaming_state() override;
  /// It reads no raw measurements.
  std::size_t num_msyn_per_decode() const override { return 0; }
  /// None: a received window carries no correction.
  std::size_t num_observables() const override { return 0; }
  bool supports_streaming_input(std::size_t slot) const override {
    return slot < inputs_.size();
  }
  /// The output follows the window input's schedule, which only orders the
  /// graph's compile: publications follow window indices, not rounds.
  std::optional<window_spec> derive_streaming_schedule(
      std::size_t output_slot,
      const std::vector<input_schedule> &inputs) const override;

private:
  std::shared_ptr<predecode_window_core> core_; ///< Shared by the copies
  std::size_t slot_ = 0;                        ///< This copy's slot
  std::vector<std::string> inputs_;
  // A fire's receives, as the core takes them, and pointers to the present
  // ones; sized at construction.
  std::vector<window_send_value> receives_;
  std::vector<const window_send_value *> received_;
  // The last fire's publication.
  bool published_ = false;
  std::int64_t index_ = 0;
  edge_value result_; ///< predecode_result
  /// By receive: the first instance whose receive is guaranteed, if any.
  std::vector<std::optional<std::int64_t>> guaranteed_;
};

/// What a predecoder returns, from a `residual_from` @p value: the one
/// place its spellings are listed, for the node's schema and factory and
/// for a pattern that passes the parameter on.
/// @param where What the error names: the node or the pattern.
/// @throws std::invalid_argument naming @p where if @p value is neither
/// `parity_check` nor `model`.
predecode_form parse_residual_from(const std::string &value,
                                   const std::string &where);

/// parse_residual_from() for a schema's validate hook, which reports a bad
/// parameter as validate_custom_args() does.
/// @throws std::runtime_error with parse_residual_from()'s message.
predecode_form validate_residual_from(const std::string &value,
                                      const std::string &where);

} // namespace cudaq::qec
