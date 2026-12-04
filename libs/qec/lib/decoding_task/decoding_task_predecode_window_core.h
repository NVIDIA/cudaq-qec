/* -*- C++ -*-
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Internal header: the predecode_window node's core, apart from the
// executor. It holds the windows of its layer's variants, taken from the
// data artifact store, and fires any instance of a variant from its rows,
// as ingest hands them over, and the sends its receives name: it applies
// the receives and hands the window's detectors on for the layer's
// decode_window node to decode. It has no predecoder yet, so what it hands
// on is the received window. Fires into different slots may run at once.
// Never included from a public header.

#pragma once

#include "decoding_task_data_artifacts.h"
#include "decoding_task_decode_window_core.h"
#include "decoding_task_decoding_window.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace cudaq::qec {

/// Receives one layer's windows. Fires into different slots may run at once,
/// each on its own thread: a slot has its own scratch, and a fire writes
/// only the result its caller gives it. The copies of a
/// predecode_window_node, which the executor runs for concurrency, share one
/// core, a slot each.
class predecode_window_core {
public:
  /// @param store The store holding every variant of @p request on
  /// @p context.
  /// @param context The experiment template.
  /// @param request The layer's request.
  /// @param slots The fires that may run at once.
  /// @throws std::invalid_argument if @p slots is 0; std::logic_error if
  /// the store lacks a variant.
  predecode_window_core(const data_artifact_store &store,
                        std::shared_ptr<const experiment_template> context,
                        window_request request, std::size_t slots);

  /// Fire @p window from @p slot: check it and every received row, then
  /// write the window, its own rows after their deltas and its imported
  /// rows as their residuals set them, to @p result. A rejected fire leaves
  /// @p result as it was. Allocates nothing once @p result has held
  /// max_rows() detectors.
  /// @param receives One per receive port: the producer instance's send, or
  /// null when that instance does not exist.
  /// @throws std::invalid_argument if the slot does not exist, or as
  /// check_layer_window() and check_receives() do for a window that is not
  /// this layer's window k or receives what it does not take.
  void fire(std::size_t slot, const window_rows &window,
            std::span<const window_send_value *const> receives,
            predecode_result &result);

  /// The layer's request.
  const window_request &request() const { return request_; }
  /// The slots.
  std::size_t num_slots() const { return covered_.size(); }
  /// The most rows, own and imported, any variant has.
  std::size_t max_rows() const { return max_rows_; }

private:
  /// One variant's window.
  struct variant {
    variant_key key;
    std::shared_ptr<const decoding_window> window;
  };

  std::shared_ptr<const experiment_template> context_;
  window_request request_;
  round_range span_; ///< The rounds a window spans, from its anchor
  std::vector<variant> variants_; ///< The bulk first
  std::size_t max_rows_ = 0;
  /// Per slot, which imported rows a fire's residuals reach, checked before
  /// it writes.
  std::vector<std::vector<std::uint8_t>> covered_;
};

} // namespace cudaq::qec
