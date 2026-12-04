/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The predecode_window node's core: a layer's variants, and the fire that
// receives any instance of one. It checks and applies a window's receives
// with the functions the decode_window core uses, so the two cores take
// the same windows and the same sends. Construction sizes the scratch; a
// fire allocates nothing once its result has held a window.

#include "decoding_task_predecode_window_core.h"
#include <algorithm>
#include <stdexcept>
#include <string>

namespace cudaq::qec {

// Almost every window of a shot is the bulk, so a fire's variant lookup
// tries it first.
predecode_window_core::predecode_window_core(
    const data_artifact_store &store,
    std::shared_ptr<const experiment_template> context, window_request request,
    std::size_t slots)
    : context_(std::move(context)), request_(std::move(request)) {
  std::size_t imported = 0;
  if (slots == 0)
    throw std::invalid_argument("predecode_window: no slot to fire from");
  span_ = zone_span(request_);
  for (auto &[key, window] : store.find_windows(*context_, request_)) {
    const std::size_t rows = window->model.h.num_rows();
    variants_.push_back({key, window});
    max_rows_ = std::max(max_rows_, rows);
    imported = std::max(imported, rows - window->num_own_rows);
  }
  std::stable_partition(variants_.begin(), variants_.end(),
                        [](const variant &v) { return v.key.bulk(); });
  covered_.assign(slots, std::vector<std::uint8_t>(imported, 0));
} // end - predecode_window_core()

// The window and every received row are checked before the result is
// touched, so a rejected fire changes nothing.
void predecode_window_core::fire(
    std::size_t slot, const window_rows &window,
    std::span<const window_send_value *const> receives,
    predecode_result &result) {
  // A C string: a fire that passes its checks builds no message.
  constexpr const char *kind = "predecode_window";
  std::size_t v = 0;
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
  const auto &w = *variants_[v].window;
  check_layer_window(*context_, request_, span_, window.k, window.variant,
                     window.rounds, window.first_row, kind);
  check_receives(w, window, receives, covered_[slot], kind);

  result.k = window.k;
  result.rounds = window.rounds;
  result.variant = window.variant;
  result.first_row = window.first_row;
  result.detectors.resize(w.model.h.num_rows());
  apply_receives(w, window, receives, result.detectors);
} // end - fire()

} // namespace cudaq::qec
