/* -*- C++ -*-
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Nominal I/O types for the decoder task graph.
//
// These are thin value types wrapping the arrays that flow between graph nodes,
// plus the metadata (tag, converged, opt_results) that the plain array-based
// realtime API cannot express.
//
// Storage note: all bit/result fields are currently std::vector (host memory).
// This is sufficient while graph nodes (apply_d_sparse, apply_o_sparse) run on
// CPU, since GPU decoders manage their own H→D copies inside decode().  When
// GPU-accelerated node execution is added, these fields should become
// cudaqx::tensor<T> so that nodes can write directly into pinned/device memory
// and avoid an extra copy on the hot path.

#pragma once

#include "cuda-qx/core/heterogeneous_map.h"
#include "cudaq/qec/decoder.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>
#include <typeinfo>
#include <vector>

namespace cudaq::qec {

// ---------------------------------------------------------------------------
// I/O types
// ---------------------------------------------------------------------------

/// Raw per-shot measurement record from the QPU.
struct measurement_results {
  std::vector<uint8_t> bits; ///< length = num_measurements

  /// Round tag identifying the shot, to be forwarded from the tag the decoder
  /// server receives with enqueue_syndromes. Not yet populated by the graph.
  uint64_t tag = 0;
};

/// Marker carried by every node's implicit `done` output, which fires when the
/// node has completed execution. It lets an edge express "after this node"
/// without an explicit data dependence. In streaming, indexed fires send
/// completions at their instance index. A streaming `done` wire connects
/// nodes that both join by index or both join by record, or an indexed node
/// to a record-joined input that accepts unordered completions.
struct completion {};

/// Aggregated detection events: s = D * m (mod 2).
/// Stored as float_t so it can be passed directly to decoder::decode().
struct detection_events {
  std::vector<float_t> bits; ///< length = num_detectors
};

/// Predicted error vector from a decoder.
struct error_pattern {
  bool converged = false;
  std::vector<float_t> result; ///< length = num_error_mechanisms

  /// Plugin-specific diagnostics, to be forwarded from decoder_result.
  std::optional<cudaqx::heterogeneous_map> opt_results;
};

/// Whether a shot's window solutions were checked against their detectors
/// and held: not_checked unless every window reaching the output checks its
/// solution (verify_residual); else closed when every solution satisfied
/// its window, and open when one did not. Each check is window-local, so
/// closed covers no row that no window finalizes (soundness_class).
enum class task_graph_closure { not_checked, closed, open };

/// Final observable correction. The role (L_raw, L_flip, or L_obs) is carried
/// by the graph topology, not the type.
struct logical_outcome {
  std::vector<uint8_t> bits; ///< length = num_observables
  bool converged = false;    ///< forwarded from error_pattern
};

// ---------------------------------------------------------------------------
// Edge-value type identity
// ---------------------------------------------------------------------------

/// Identity of an edge-value type: the C++ payload type.  Callers obtain one
/// from a type via of<T>() or from a registered name; several names may refer
/// to one type, and ports declared through any of them wire together.
class edge_value_type {
public:
  /// The identity of payload type `T`.
  template <typename T>
  static constexpr edge_value_type of() {
    return edge_value_type(&typeid(T));
  }

  /// The type registered under `name`.  Throws std::invalid_argument when no
  /// such name is registered.
  __attribute__((visibility("default"))) explicit edge_value_type(
      std::string_view name);

  bool operator==(const edge_value_type &other) const noexcept {
    return *info_ == *other.info_;
  }
  bool operator!=(const edge_value_type &other) const noexcept {
    return !(*this == other);
  }

  const std::type_info &info() const noexcept { return *info_; }

private:
  constexpr explicit edge_value_type(const std::type_info *info)
      : info_(info) {}
  const std::type_info *info_;
};

/// Ids of the built-in payloads above.
inline constexpr edge_value_type measurement_results_type =
    edge_value_type::of<measurement_results>();
inline constexpr edge_value_type detection_events_type =
    edge_value_type::of<detection_events>();
inline constexpr edge_value_type logical_outcome_type =
    edge_value_type::of<logical_outcome>();
inline constexpr edge_value_type completion_type =
    edge_value_type::of<completion>();

/// The bytes a copy of an edge-value payload of type `T` takes, itself and
/// what it owns. A graph counts it for the copies it reserves before a shot.
/// Specialize it, before registering `T`, for a type that owns heap storage;
/// otherwise a copy counts as sizeof(T).
template <typename T>
struct edge_value_storage {
  static std::size_t bytes(const T &) { return sizeof(T); }
};

/// The built-in payloads own their bits.
template <>
struct edge_value_storage<measurement_results> {
  static std::size_t bytes(const measurement_results &value) {
    return sizeof(value) + value.bits.size();
  }
};
template <>
struct edge_value_storage<detection_events> {
  static std::size_t bytes(const detection_events &value) {
    return sizeof(value) + value.bits.size() * sizeof(float_t);
  }
};
template <>
struct edge_value_storage<logical_outcome> {
  static std::size_t bytes(const logical_outcome &value) {
    return sizeof(value) + value.bits.size();
  }
};

// ---------------------------------------------------------------------------
// Primitive task functions
// ---------------------------------------------------------------------------

/// Dets: aggregate measurements into detection events via D_sparse (XOR).
/// d_sparse[i] lists the measurement indices that XOR to form detector i.
detection_events
apply_d_sparse(const measurement_results &m,
               const std::vector<std::vector<uint32_t>> &d_sparse);

/// Obs_flips: project an error pattern onto observable flips via O_sparse.
/// o_sparse[i] lists the fault-column indices whose flip toggles observable i.
/// Assumes the error pattern is in decode_to_errs form (result per fault
/// column).
logical_outcome
apply_o_sparse(const error_pattern &e,
               const std::vector<std::vector<uint32_t>> &o_sparse);

/// GF(2) XOR of two logical outcomes (L_raw ⊕ L_flip → L_obs).
logical_outcome xor_logical(const logical_outcome &a, const logical_outcome &b);

/// In-place GF(2) XOR: acc.bits ^= other.bits and acc.converged &=
/// other.converged, with no allocation. @throws std::invalid_argument if the
/// bit counts differ (acc is then unchanged).
void xor_logical_into(logical_outcome &acc, const logical_outcome &other);

} // namespace cudaq::qec

///@cond INTERNAL
template <>
struct std::hash<cudaq::qec::edge_value_type> {
  std::size_t operator()(cudaq::qec::edge_value_type t) const noexcept {
    return t.info().hash_code();
  }
};
///@endcond
