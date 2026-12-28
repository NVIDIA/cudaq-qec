/* -*- C++ -*-
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Internal header: the predecode_window node's core, apart from the
// executor. It holds the windows of its layer's variants, taken from the
// data artifact store, with a predecoder for each, and fires any instance
// of a variant from its rows, as ingest hands them over, and the sends its
// receives name: it applies the receives, predecodes the window, and hands
// on the detectors, what the predecoder commits of them and what it leaves
// for the layer's decode_window node to decode. Fires into different slots may
// run at once. Never included from a public header.

#pragma once

#include "cuda-qx/core/heterogeneous_map.h"
#include "decoding_task_data_artifacts.h"
#include "decoding_task_decode_window_core.h"
#include "decoding_task_decoding_window.h"
#include "cudaq/qec/decoder.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cudaq::qec {

/// What a predecode_window node's predecoder returns: the node's
/// `residual_from`.
enum class predecode_form {
  parity_check, ///< Fault columns; the residual is d XOR H e_p
  model,        ///< Observables, with residual_detectors beside them
};

/// Which of a layer's variants a predecode_window node predecodes: the
/// node's `variants`. A decoder with a fixed input shape fits the bulk
/// alone.
enum class predecode_variants {
  all,  ///< Every variant
  bulk, ///< The bulk; a prefix or terminal window is handed on as received
};

/// Predecodes one layer's windows. Fires from different slots may run at
/// once, as decode_window_core's may: a slot has its own bulk predecoder
/// and scratch, and a prefix or terminal variant's one predecoder fires
/// from one slot at a time. A fire writes only the result its caller gives
/// it. The copies of a predecode_window_node share one core, a slot each.
class predecode_window_core {
public:
  /// @param store The store holding every variant of @p request on
  /// @p context.
  /// @param context The experiment template.
  /// @param request The layer's request.
  /// @param decoder_name The predecoder: one built per slot for the bulk
  /// and one for each other variant that @p which names. Empty for none,
  /// so that every window is handed on as received.
  /// @param params The predecoder's parameters.
  /// @param form What the predecoder returns.
  /// @param which The variants to predecode.
  /// @param slots The fires that may run at once, each with its own bulk
  /// predecoder, so decoder memory grows with it.
  /// @throws std::invalid_argument if @p slots is 0, or as
  /// make_window_decoder() or make_window_model_predecoder() does;
  /// std::logic_error if the store lacks a variant.
  predecode_window_core(const data_artifact_store &store,
                        std::shared_ptr<const experiment_template> context,
                        window_request request, const std::string &decoder_name,
                        const cudaqx::heterogeneous_map &params,
                        predecode_form form, predecode_variants which,
                        std::size_t slots);

  /// Fire @p window from @p slot: check it and every received row, then
  /// write the window after its receives to @p result and predecode it
  /// (predecode_window() or predecode_window_model()). A fire its checks
  /// reject leaves @p result as it was; one whose predecoder throws leaves
  /// it unspecified. Allocates nothing beyond what the predecoder's
  /// decode() does, once @p result has held max_rows() detectors and
  /// num_observables() observables.
  /// @param receives One per receive port: the producer instance's send, or
  /// null when that instance does not exist.
  /// @throws std::invalid_argument if the slot does not exist, or as
  /// check_layer_window() and check_receives() do for a window that is not
  /// this layer's window k or receives what it does not take;
  /// std::logic_error if the window's variant is a prefix or terminal one
  /// that another slot is predecoding.
  void fire(std::size_t slot, const window_rows &window,
            std::span<const window_send_value *const> receives,
            predecode_result &result);

  /// The layer's request.
  const window_request &request() const { return request_; }
  /// The slots.
  std::size_t num_slots() const { return covered_.size(); }
  /// The CUDA device the predecoders are pinned to, if any: all are built
  /// from one set of parameters, so they share it.
  std::optional<int> cuda_device_id() const;
  /// The most rows, own and imported, any variant has.
  std::size_t max_rows() const { return max_rows_; }
  /// The observables of the layer's template.
  std::size_t num_observables() const { return context_->num_observables(); }

private:
  /// One variant's window, and its predecoders with a scratch input each:
  /// one per slot for the bulk, else one; none for a variant that is not
  /// predecoded. What else a predecoder's form needs is beside them.
  struct variant {
    variant_key key;
    std::shared_ptr<const decoding_window> window;
    std::vector<std::unique_ptr<decoder>> decoders;
    std::vector<std::vector<float_t>> syndromes;
    /// parity_check: scratch for the columns each predecoder finds.
    std::vector<std::vector<std::uint32_t>> fired;
    std::vector<std::uint8_t> reach; ///< model: predecode_reach()
  };

  std::shared_ptr<const experiment_template> context_;
  window_request request_;
  predecode_form form_ = predecode_form::parity_check;
  round_range span_; ///< The rounds a window spans, from its anchor
  std::vector<variant> variants_; ///< The bulk first
  std::size_t max_rows_ = 0;
  /// Per slot, which imported rows a fire's residuals reach, checked before
  /// it writes.
  std::vector<std::vector<std::uint8_t>> covered_;
  /// Per variant, whether a fire holds its one predecoder; set only for
  /// prefix and terminal variants. On a cache line of its own, as copies
  /// claim variants at once.
  struct alignas(64) claim_flag {
    std::atomic<bool> decoding{false};
  };
  std::unique_ptr<claim_flag[]> decoding_;
};

} // namespace cudaq::qec
