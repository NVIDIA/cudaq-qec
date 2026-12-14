/* -*- C++ -*-
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Internal header: what the window patterns (parallel_window,
// sliding_window_pattern) share. Each is written as one node, wired
// measurements -> <id> -> output, and lowers into an ingest node, its
// decode_window layers and, with a readout map, a logical_readout node; a
// pattern that names a predecoder puts a predecode_window node in front of
// each layer. Here are the parameters they have in common, a predecoder's
// among them, the default prior of an open input, and the handling of a
// pattern's outer edges and logical output.
// Never included from a public header.

#pragma once

#include "cuda-qx/core/heterogeneous_map.h"
#include "decoding_task_experiment_template.h"
#include "cudaq/qec/decoder_config_schema.h"
#include "cudaq/qec/decoding_task_graph.h"
#include "cudaq/qec/window_request.h"
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cudaq::qec {

/// Check that string parameter @p key of pattern @p kind, when set, is one
/// of @p choices.
/// @throws std::runtime_error naming @p kind, the key and the choices.
void check_pattern_choice(const std::string &kind,
                          const cudaqx::heterogeneous_map &p,
                          const std::string &key,
                          std::initializer_list<std::string_view> choices);

/// Append the parameters every window pattern takes to @p schema:
/// boundary_prior, output, input_boundary, merge_identical,
/// conflicting_parallel and verify_residual.
void add_window_pattern_params(decoding::config::decoder_schema &schema);

/// Check the parameters add_window_pattern_params() declares, for pattern
/// @p kind. Whether `output` is required needs the template; the lowering
/// checks.
/// @throws std::runtime_error naming @p kind and the parameter.
void check_window_pattern_params(const std::string &kind,
                                 const cudaqx::heterogeneous_map &p);

/// Append the parameters of a predecoder, a decoder that runs first on
/// every window, to @p schema: predecoder, predecoder_params, residual_from,
/// predecoder_variants and predecoder_max_in_flight.
void add_predecoder_params(decoding::config::decoder_schema &schema);

/// Check the parameters add_predecoder_params() declares, for pattern
/// @p kind: a predecoder declares residual_from, and the others are set
/// only with a predecoder, as are @p also, the pattern's own predecoder
/// parameters.
/// @throws std::runtime_error naming @p kind and the parameter.
void check_predecoder_params(const std::string &kind,
                             const cudaqx::heterogeneous_map &p,
                             std::initializer_list<std::string_view> also = {});

/// The predecode_window node @p id that pattern @p cfg, which names a
/// predecoder, puts in front of a layer: the predecoder with @p params, on
/// the entry's device, in predecoder_max_in_flight copies, by default the
/// pattern's max_in_flight. The caller gives it the layer's receives.
task_graph_node_config
predecode_node_config(const std::string &id, const task_graph_node_config &cfg,
                      const cudaqx::heterogeneous_map &params);

/// The column options @p params set: merge_identical and
/// conflicting_parallel.
experimental::window_request::column_options
window_pattern_columns(const cudaqx::heterogeneous_map &params);

/// The largest chance, over the detectors faults cross into from the round
/// before, that an odd number of those faults fire: the default prior of an
/// open input's boundary columns.
double crossing_prior(const experiment_template &t);

/// Set open input @p input of pattern @p kind from @p params: truncated, at
/// boundary_prior, or else at crossing_prior() of @p context.
/// @throws std::invalid_argument naming @p kind if the default prior is
/// needed and no fault crosses into the next round with a prior strictly
/// between 0 and 1.
void set_open_input(const std::string &kind,
                    const cudaqx::heterogeneous_map &params,
                    const experiment_template &context,
                    experimental::window_request::input_port &input);

/// What the edges naming a pattern node say of it.
struct pattern_outer_edges {
  std::pair<std::string, std::string> source; ///< What feeds its input
  bool feeds_output = false; ///< An edge from it reaches the graph's output
  bool has_logical = false;  ///< The graph already has a logical output
};

/// Move the edges of @p edges naming pattern @p id onto its lowered nodes:
/// the edge into its `input` onto @p ingest, and those from its `output`
/// onto @p result.
/// @param what The pattern, for error messages.
/// @throws std::invalid_argument naming the pattern unless exactly one edge
/// enters `input` and no edge names another port.
pattern_outer_edges move_pattern_edges(const std::string &what,
                                       const std::string &id,
                                       const std::string &ingest,
                                       const std::string &result,
                                       std::vector<task_graph_edge> &edges);

/// Whether a pattern wires the graph's logical output: its `output` is
/// corrections_and_logical. A template with a readout map needs `output`
/// set, so that the choice is stated.
/// @throws std::invalid_argument naming the pattern if `output` is unset
/// with a readout map, or is corrections_and_logical without one, with a
/// `logical` output of the graph's own, or with no edge taking the
/// corrections to the graph's output.
bool pattern_wires_logical(const std::string &what,
                           const cudaqx::heterogeneous_map &params,
                           const experiment_template &context,
                           const pattern_outer_edges &outer);

/// Append pattern @p id's logical output: <id>.readout, a logical_readout
/// node over @p dem fed by the pattern's source, and <id>.logical, the xor
/// of @p result's corrections and the readout, which feeds the graph's
/// `logical` output.
void append_logical_output(const std::string &id, const dem_chunks_spec &dem,
                           const pattern_outer_edges &outer,
                           const std::string &result,
                           std::vector<task_graph_node_config> &out,
                           std::vector<task_graph_edge> &edges);

} // namespace cudaq::qec
