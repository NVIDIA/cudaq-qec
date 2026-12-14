/* -*- C++ -*-
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Internal header: the `sliding_window_pattern` pattern. Written as one node
// P, wired measurements -> P -> output, it stands for a sliding-window graph:
// P.ingest, whose one layer W feeds decode_window node P.W, and, with a
// readout map, P.readout and P.logical (P.W xor P.readout), which feeds the
// graph's `logical` output. `handoff` chooses the layout: `forward` is the
// sequential window, each window receiving the one before's corrections;
// `none` is the guard window, whose windows are independent. With a
// `predecoder`, P.W.pre predecodes each window in front of P.W. Its kind is
// registered as a pattern (see node_pattern), so the graph builder lowers it
// before any node is checked or built.
// Never included from a public header.

#pragma once

#include "cuda-qx/core/heterogeneous_map.h"
#include "decoding_task_experiment_template.h"
#include "decoding_task_node_kind_registry.h"
#include "cudaq/qec/decoding_task_graph.h"
#include "cudaq/qec/window_request.h"
#include <vector>

namespace cudaq::qec {

/// The pattern's layer W: each window commits commit_rounds and reads
/// buffer_rounds after them, with an open output.
/// - `handoff: forward` (the default): a closed input and a forward send,
///   so each window decodes after the one before; `exact`.
/// - `handoff: none`: lead_rounds before the commit zone (default
///   buffer_rounds), an open input and no sends; `unchecked_seams`. The
///   input takes boundary_prior, or else crossing_prior() of @p context, or
///   is truncated.
/// @param params The pattern's parameters, which are checked against its
/// schema first.
/// @param context The template the windows are built on.
/// @throws std::runtime_error naming the parameter if one is invalid, or is
/// set with a hand-off it does not apply to (lead_rounds, boundary_prior
/// and input_boundary with forward); std::invalid_argument if an open input
/// needs a prior and no fault crosses into the next round with a prior
/// strictly between 0 and 1.
experimental::window_request
sliding_window_request(const cudaqx::heterogeneous_map &params,
                       const experiment_template &context);

/// Lower pattern @p cfg, of id P, into P.ingest and P.W, appended to @p out
/// in that order, and their edges, appended to @p edges. The edge into P's
/// input feeds P.ingest instead, and the edges from P's output leave P.W,
/// which carries the corrections. With `handoff: forward`, P.W takes one
/// receive, fed by its own forward send of the window before. With
/// `predecoder`, a predecode_window node P.W.pre is added before P.W, with
/// the predecoder and its parameters: it reads the layer's window port,
/// takes the layer's receive and feeds P.W. `output` is as
/// parallel_window's. The inner decoder, max_in_flight and verify_residual
/// go to P.W.
/// @throws std::invalid_argument naming the pattern if it has no id or no
/// dem_chunks template, it carries a stim_dem, a built decoder, flat
/// matrices or windows, it is not fed by exactly one edge into 'input', an
/// edge names another port, `output` is unset with a readout map or cannot
/// be wired as set, max_in_flight is above 1 with `handoff: forward`, or as
/// sliding_window_request() does; std::runtime_error naming an invalid
/// parameter. Asks for no wiring.
node_pattern::wiring
lower_sliding_window(task_graph_node_config cfg,
                     std::vector<task_graph_node_config> &out,
                     std::vector<task_graph_edge> &edges);

} // namespace cudaq::qec
