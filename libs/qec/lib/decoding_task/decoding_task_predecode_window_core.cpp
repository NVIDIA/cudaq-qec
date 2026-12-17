/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The predecode_window node's core: a layer's variants with their
// predecoders, and the fire that receives and predecodes any instance of
// one. It checks and applies a window's receives with the functions the
// decode_window core uses, so the two cores take the same windows and the
// same sends. Construction sizes the scratch; a fire allocates nothing
// beyond its predecoder's result once its result has held a window.

#include "decoding_task_predecode_window_core.h"
#include <algorithm>
#include <stdexcept>

namespace cudaq::qec {

// A fault-column predecoder is built as a window's inner decoder is, and a
// model one with the window's observables. Almost every window of a shot
// is the bulk, so a fire's variant lookup tries it first.
predecode_window_core::predecode_window_core(
    const data_artifact_store &store,
    std::shared_ptr<const experiment_template> context, window_request request,
    const std::string &decoder_name, const cudaqx::heterogeneous_map &params,
    predecode_form form, predecode_variants which, std::size_t slots)
    : context_(std::move(context)), request_(std::move(request)), form_(form) {
  std::size_t imported = 0;
  if (slots == 0)
    throw std::invalid_argument("predecode_window: no slot to fire from");
  span_ = zone_span(request_);
  for (auto &[key, window] : store.find_windows(*context_, request_)) {
    const std::size_t rows = window->model.h.num_rows();
    const std::size_t columns = window->model.h.num_cols();
    const bool predecoded = !decoder_name.empty() &&
                            (which == predecode_variants::all || key.bulk());
    auto &v = variants_.emplace_back();
    v.key = key;
    v.window = window;
    for (std::size_t s = 0; predecoded && s < (key.bulk() ? slots : 1); ++s) {
      v.decoders.push_back(
          form_ == predecode_form::model
              ? make_window_model_predecoder(*window, decoder_name, params)
              : make_window_decoder(*window, decoder_name, params));
      v.syndromes.emplace_back(rows, 0);
      if (form_ == predecode_form::parity_check)
        v.fired.emplace_back().reserve(columns);
    }
    if (predecoded && form_ == predecode_form::model)
      v.reach = predecode_reach(*window);
    max_rows_ = std::max(max_rows_, rows);
    imported = std::max(imported, rows - window->num_own_rows);
  } // end - for(key)
  std::stable_partition(variants_.begin(), variants_.end(),
                        [](const variant &v) { return v.key.bulk(); });
  covered_.assign(slots, std::vector<std::uint8_t>(imported, 0));
  decoding_ = std::make_unique<claim_flag[]>(variants_.size());
} // end - predecode_window_core()

// A variant that is not predecoded has no predecoder to ask, nor has an
// empty window.
std::optional<int> predecode_window_core::cuda_device_id() const {
  for (const auto &v : variants_)
    for (const auto &dec : v.decoders)
      if (dec && dec->get_cuda_device_id() >= 0)
        return dec->get_cuda_device_id();
  return std::nullopt;
}

// The window and every received row are checked, and a prefix or terminal
// variant's one predecoder is claimed, before the result is touched, so a
// fire they reject changes nothing.
void predecode_window_core::fire(
    std::size_t slot, const window_rows &window,
    std::span<const window_send_value *const> receives,
    predecode_result &result) {
  // A C string: a fire that passes its checks builds no message.
  constexpr const char *kind = "predecode_window";
  std::size_t v = 0;
  // Frees a prefix or terminal variant's predecoder however the fire ends.
  struct free_on_exit {
    std::atomic<bool> *decoding = nullptr;
    ~free_on_exit() {
      if (decoding)
        *decoding = false;
    }
  } claim;
  if (slot >= covered_.size())
    throw std::invalid_argument(
        std::string(kind) + ": slot " + std::to_string(slot) +
        " does not exist; there are " + std::to_string(covered_.size()));
  while (v < variants_.size() && !(variants_[v].key == window.variant))
    ++v;
  if (v == variants_.size())
    throw std::invalid_argument(std::string(kind) + ": window " +
                                std::to_string(window.k) +
                                "'s variant is none of this layer's");
  auto &variant = variants_[v];
  const auto &w = *variant.window;
  // The bulk's predecoder is this slot's; another variant has one.
  const auto set = variant.key.bulk() ? slot : 0;
  check_layer_window(*context_, request_, span_, window.k, window.variant,
                     window.rounds, window.first_row, kind);
  check_receives(w, window, receives, covered_[slot], kind);
  if (!variant.key.bulk() && !variant.decoders.empty()) {
    if (decoding_[v].decoding.exchange(true))
      throw std::logic_error(std::string(kind) + ": window " +
                             std::to_string(window.k) +
                             "'s variant is predecoding in another slot; a "
                             "window fires from one slot at a time");
    claim.decoding = &decoding_[v].decoding;
  }

  result.k = window.k;
  result.rounds = window.rounds;
  result.variant = window.variant;
  result.first_row = window.first_row;
  result.detectors.resize(w.model.h.num_rows());
  apply_receives(w, window, receives, result.detectors);
  if (variant.decoders.empty()) {
    result.residual.clear();
    result.delta.clear();
    result.frame.clear();
  } else if (form_ == predecode_form::model) {
    predecode_window_model(w, variant.decoders[set].get(), result.detectors,
                           variant.reach, variant.syndromes[set],
                           result.residual, result.delta, result.frame);
  } else {
    predecode_window(w, variant.decoders[set].get(), result.detectors,
                     variant.syndromes[set], variant.fired[set],
                     result.residual, result.delta, result.frame);
  }
} // end - fire()

} // namespace cudaq::qec
