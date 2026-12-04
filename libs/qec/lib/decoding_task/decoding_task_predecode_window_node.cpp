/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The `predecode_window` node and its kind: takes whichever window its
// `input` carries, applies the deltas and residuals on its `receive_<i>`
// inputs, and publishes the received window on `output`, which feeds the
// `input` of its layer's decode_window node. Its kind builds it from the
// store, template and layer a windowed topology resolves. It has no
// predecoder yet, so it wraps no decoder.

#include "decoding_task_predecode_window_node.h"
#include "decoding_task_node_kind_registry.h"
#include <memory>
#include <stdexcept>
#include <string>

namespace cudaq::qec {

// One copy of the node, in one slot of the core its copies share. The
// result's detectors are reserved for the largest variant, so even the
// first fire allocates nothing.
predecode_window_node::predecode_window_node(
    std::shared_ptr<predecode_window_core> core, std::size_t slot,
    std::size_t num_receives,
    std::vector<std::optional<std::int64_t>> guaranteed)
    : core_(std::move(core)), slot_(slot), receives_(num_receives),
      received_(num_receives, nullptr), result_(predecode_result{}),
      guaranteed_(std::move(guaranteed)) {
  if (slot_ >= core_->num_slots())
    throw std::invalid_argument(
        "predecode_window: slot " + std::to_string(slot_) +
        " does not exist; there are " + std::to_string(core_->num_slots()));
  inputs_.push_back("input");
  for (std::size_t i = 0; i < num_receives; ++i)
    inputs_.push_back("receive_" + std::to_string(i));
  result_.get<predecode_result>().detectors.reserve(core_->max_rows());
} // end - predecode_window_node()

// Inputs are checked before the core fires, which checks the window and
// every received row before it writes the result. The publication is the
// node's own copy, which stands until its next fire.
bool predecode_window_node::fire(
    std::int64_t k, const std::vector<const edge_value *> &inputs) {
  const window_rows *window = nullptr;
  published_ = false;
  if (inputs.size() != inputs_.size())
    throw std::invalid_argument(
        "predecode_window: instance " + std::to_string(k) + " has " +
        std::to_string(inputs.size()) + " inputs, not the node's " +
        std::to_string(inputs_.size()));
  if (!inputs[0])
    throw std::invalid_argument("predecode_window: instance " +
                                std::to_string(k) +
                                " has no window on its input");
  window = inputs[0]->get_if<window_rows>();
  if (!window)
    throw std::invalid_argument("predecode_window: instance " +
                                std::to_string(k) +
                                "'s input 'input' holds no window_rows");
  for (std::size_t i = 0; i < receives_.size(); ++i) {
    received_[i] = nullptr;
    if (!inputs[1 + i])
      continue;
    const auto *send = inputs[1 + i]->get_if<window_send_payload>();
    if (!send)
      throw std::invalid_argument("predecode_window: instance " +
                                  std::to_string(k) + "'s input '" +
                                  inputs_[1 + i] + "' holds no window_send");
    receives_[i] = receive_of(*send);
    received_[i] = &receives_[i];
  } // end - for(i)
  core_->fire(slot_, *window, received_, result_.get<predecode_result>());
  index_ = k;
  published_ = true;
  return true;
} // end - fire()

std::optional<std::int64_t>
predecode_window_node::published_index(std::size_t) const {
  return published_ ? std::optional<std::int64_t>(index_) : std::nullopt;
}

// Input 0 is the window, which every instance has; receive i is input i + 1.
bool predecode_window_node::input_guaranteed(std::size_t slot,
                                             std::int64_t k) const {
  if (slot == 0 || slot > guaranteed_.size())
    return false;
  const auto &first = guaranteed_[slot - 1];
  return first && k >= *first;
}

// Windows are received as their instances' inputs join, never per shot.
void predecode_window_node::execute_indexed(const std::vector<edge_value> &,
                                            std::vector<edge_value> &) const {
  throw std::logic_error("predecode_window: the node joins its inputs by "
                         "index; it has no one-shot path");
}

// The received window, on `output` alone.
std::optional<edge_value_type>
predecode_window_node::output_type(std::size_t slot) const {
  if (slot == 0)
    return edge_value_type::of<predecode_result>();
  return std::nullopt;
}

// A window on `input`, a send on each receive.
bool predecode_window_node::accepts_input_type(std::size_t slot,
                                               edge_value_type type) const {
  if (slot == 0)
    return type == edge_value_type::of<window_rows>();
  return slot < inputs_.size() &&
         type == edge_value_type::of<window_send_payload>();
}

bool predecode_window_node::enqueue(const uint8_t *, std::size_t, round_type) {
  throw std::logic_error(
      "predecode_window: the node takes windows, not raw measurements");
}

// The window arrives on input 0; without it there is no schedule to hand on.
std::optional<window_spec> predecode_window_node::derive_streaming_schedule(
    std::size_t output_slot, const std::vector<input_schedule> &inputs) const {
  if (output_slot != 0)
    return std::nullopt;
  for (const auto &input : inputs)
    if (input.slot == 0)
      return input.schedule;
  return std::nullopt;
}

// Nothing stands before the first fire, or once one has thrown.
const edge_value *
predecode_window_node::streaming_output(std::size_t slot) const {
  return published_ && slot == 0 ? &result_ : nullptr;
}

// Allocate a snapshot for the largest window of any variant.
edge_value
predecode_window_node::streaming_output_buffer(std::size_t slot) const {
  predecode_result result;
  if (slot != 0)
    return {};
  result.detectors.resize(core_->max_rows());
  return edge_value{std::move(result)};
}

// A new shot: nothing is published.
void predecode_window_node::reset_streaming_state() { published_ = false; }

namespace {

/// num_receives creates the ports receive_0 ... receive_{n-1}. The windows
/// received at once are bounded by the node's max_in_flight.
decoding::config::decoder_schema predecode_window_params() {
  using decoding::config::param_kind;
  decoding::config::decoder_schema schema;
  schema.params.push_back({"num_receives", param_kind::uint64});
  return schema;
}

// Its window comes from its input, so it reads no DEM; until it runs a
// predecoder it wraps no decoder.
const bool registered = [] {
  task_graph_node_kind_spec spec;
  spec.name = "predecode_window";
  spec.requires_decoder = false;
  spec.requires_dem = false;
  register_node_kind(
      std::move(spec), predecode_window_params(),
      [](node_build_context &ctx) -> std::unique_ptr<task_graph_node> {
        if (!ctx.store || !ctx.context || !ctx.layer)
          throw std::logic_error("task graph node '" + ctx.id +
                                 "': a predecode_window node is built only "
                                 "within a windowed topology");
        // The node's copies share one core, a slot each: the first copy
        // builds it.
        std::shared_ptr<predecode_window_core> core;
        if (ctx.shared && *ctx.shared)
          core = std::static_pointer_cast<predecode_window_core>(*ctx.shared);
        else
          core = std::make_shared<predecode_window_core>(
              *ctx.store, ctx.context, *ctx.layer, ctx.copies);
        if (ctx.shared)
          *ctx.shared = core;
        return std::make_unique<predecode_window_node>(
            core, ctx.copy,
            ctx.node_params->get<std::size_t>("num_receives", 0),
            ctx.guaranteed_receives);
      });
  return true;
}();

} // namespace
} // namespace cudaq::qec
