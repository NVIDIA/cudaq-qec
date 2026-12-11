/* -*- C++ -*-
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Internal header: the `parallel_window` pattern's expansion. Written as one
// node P, wired measurements -> P -> output, the pattern stands for the
// parallel-window graph: P.ingest with layers A and B, the decode_window
// nodes P.A and P.B, and their xor P.sum, which carries the corrections; with
// a readout map, also P.readout and P.logical (P.sum xor P.readout), which
// feeds the graph's `logical` output. Its kind is registered as a pattern (see
// node_pattern), so the graph builder lowers it before any node is checked
// or built, and the expanded graph is validated as a hand-written one is.
// Never included from a public header.

#pragma once

#include "cuda-qx/core/heterogeneous_map.h"
#include "decoding_task_experiment_template.h"
#include "decoding_task_node_kind_registry.h"
#include "cudaq/qec/decoding_task_graph.h"
#include "cudaq/qec/window_request.h"
#include <utility>
#include <vector>

namespace cudaq::qec {

/// The pattern's layers: A commits commit_rounds between buffer_rounds on
/// each side, with an open input and forward and backward sends; B commits
/// the gap_rounds before A's commit zone, closed at both ports. Both share
/// the column options. A's open input with boundary columns takes
/// boundary_prior, or else, over the detectors faults cross into from the
/// round before, the largest chance that an odd number of them fire. With
/// `predecoder_reach: window`, A's forward send is a delta over its whole
/// trailing buffer and a third send, `lead`, a delta over its leading one.
/// @param params The pattern's parameters, which are checked against its
/// schema first.
/// @param context The template the windows are built on.
/// @throws std::runtime_error naming the parameter if one is invalid;
/// std::invalid_argument if A's input needs a prior and no fault crosses
/// into the next round with a prior strictly between 0 and 1, or if
/// `predecoder_reach: window` has gap_rounds below buffer_rounds.
std::pair<experimental::window_request, experimental::window_request>
parallel_window_requests(const cudaqx::heterogeneous_map &params,
                         const experiment_template &context);

/// Lower pattern @p cfg, of id P, into P.ingest, P.A, P.B and P.sum,
/// appended to @p out in that order, and their edges, appended to
/// @p edges. The edge into P's input feeds P.ingest instead, and the edges
/// from P's output leave P.sum, which carries the corrections. With
/// `predecoder`, a predecode_window node P.A.pre is added before P.A and
/// P.B.pre before P.B, with the predecoder and its parameters, a layer's
/// own (`predecoder_params_a`, `predecoder_params_b`) in place of the
/// shared ones: each reads its layer's window port, takes the layer's receives
/// and feeds its layer's node. With `predecoder_reach: window`, A's `lead` send
/// feeds a third receive of B's same instance. With `output:
/// corrections_and_logical`, P.readout and P.logical are added to feed the
/// graph's `logical` output; that needs a phase of the template with
/// m2o_sparse, an edge from P to the graph's output, and no `logical` output
/// of the graph's own. A template with a readout map needs `output` set.
/// The inner decoder, max_in_flight and verify_residual go to both layers.
/// @throws std::invalid_argument naming the pattern if it has no id or no
/// dem_chunks template, it carries a stim_dem, a built decoder or flat
/// matrices, it is not fed by exactly one edge into 'input', an edge names
/// another port, `output` is unset with a readout map or cannot be wired as
/// set, or as parallel_window_requests() does; std::runtime_error naming an
/// invalid parameter. Asks for no wiring.
node_pattern::wiring
lower_parallel_window(task_graph_node_config cfg,
                      std::vector<task_graph_node_config> &out,
                      std::vector<task_graph_edge> &edges);

} // namespace cudaq::qec
