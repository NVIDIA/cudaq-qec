/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The `sliding_window_pattern` pattern: written as one node, wired
// measurements -> <id> -> output, it stands for the sliding-window graph of
// an ingest node and one decode_window layer W (plus a logical_readout node
// when its template has a readout map, and a predecode_window node in front
// of W when it names a predecoder). `handoff: forward` gives the sequential
// window and `handoff: none` the guard window. Its kind registers
// the parameters, so configurations that use it parse and validate, and is
// registered as a pattern: the graph builder lowers it into those nodes
// before anything is built, and a configuration declares its layer's
// windows.

#include "decoding_task_sliding_window_pattern.h"
#include "decoding_task_window_pattern_common.h"
#include "cudaq/qec/decoder_config_schema.h"
#include <stdexcept>
#include <string>
#include <utility>

namespace cudaq::qec {
namespace {

const std::string kind = "sliding_window_pattern";

/// Whether @p p asks for the sequential window, which is the default.
bool hands_forward(const cudaqx::heterogeneous_map &p) {
  return p.get<std::string>("handoff", "forward") == "forward";
}

/// The commit and buffer zones are required. lead_rounds and the open
/// input's parameters belong to `handoff: none`: a forward hand-off's input
/// is closed and its windows start at their commit zone, so those are
/// refused there instead of being dropped, as is a second copy of its
/// predecoder. `predecoder` names a decoder that runs first on every window,
/// and then needs `residual_from`.
decoding::config::decoder_schema sliding_window_params() {
  using decoding::config::param_kind;
  decoding::config::decoder_schema schema;
  schema.params.push_back({"commit_rounds", param_kind::uint64, true});
  schema.params.push_back({"buffer_rounds", param_kind::uint64, true});
  schema.params.push_back({"lead_rounds", param_kind::uint64});
  schema.params.push_back({"handoff", param_kind::string});
  add_window_pattern_params(schema);
  add_predecoder_params(schema);
  schema.validate = [](const cudaqx::heterogeneous_map &p) {
    check_window_pattern_params(kind, p);
    check_predecoder_params(kind, p);
    check_pattern_choice(kind, p, "handoff", {"forward", "none"});
    if (!hands_forward(p))
      return;
    if (p.get<std::size_t>("lead_rounds", 0) != 0)
      throw std::runtime_error(kind + ": lead_rounds is for handoff: none; a "
                                      "forward hand-off's windows start at "
                                      "their commit zone");
    for (const char *key : {"boundary_prior", "input_boundary"})
      if (p.contains(key))
        throw std::runtime_error(kind + ": " + key +
                                 " is for handoff: none; a forward "
                                 "hand-off's input is closed");
    if (p.get<std::size_t>("predecoder_max_in_flight", 1) > 1)
      throw std::runtime_error(kind + ": predecoder_max_in_flight above 1 is "
                                      "for handoff: none; a forward hand-off's "
                                      "windows decode one at a time");
  };
  return schema;
} // end - sliding_window_params()

// It reads the template and names the layer's inner decoder. Its lowering
// replaces it before the build, and its layer is window W.
const bool registered = [] {
  task_graph_node_kind_spec spec;
  node_pattern pattern;
  spec.name = kind;
  spec.requires_decoder = true;
  spec.requires_dem = true;
  spec.parameter_minimums = {{"commit_rounds", 1},
                             {"buffer_rounds", 1},
                             {"predecoder_max_in_flight", 1}};
  // A round count beyond the window round limit lies past any shot, and
  // within it the layer's rounds and period stay within int64.
  spec.parameter_maximums = {
      {"commit_rounds", experimental::window_round_limit},
      {"buffer_rounds", experimental::window_round_limit},
      {"lead_rounds", experimental::window_round_limit}};
  pattern.lower = lower_sliding_window;
  pattern.windows = [](const cudaqx::heterogeneous_map &params,
                       const experiment_template &context) {
    return node_pattern::window_layers{
        {"W", sliding_window_request(params, context)}};
  };
  register_pattern_kind(std::move(spec), sliding_window_params(),
                        std::move(pattern));
  return true;
}();

} // namespace

// The parameters are checked against the pattern's schema first, so the
// round counts are at least 1 and a forward hand-off sets nothing that
// belongs to an open input, whoever built them.
experimental::window_request
sliding_window_request(const cudaqx::heterogeneous_map &checked,
                       const experiment_template &context) {
  using namespace experimental;
  const auto *schema =
      decoding::config::find_decoder_schema(task_graph_node_schema_name(kind));
  auto params = checked;
  if (!schema)
    throw std::logic_error(kind + ": the pattern is registered without a "
                                  "parameter schema");
  decoding::config::materialize_default_args(*schema, params);
  decoding::config::validate_custom_args(*schema, params, kind + " parameters");
  const auto c =
      static_cast<std::int64_t>(params.get<std::size_t>("commit_rounds"));
  const auto b =
      static_cast<std::int64_t>(params.get<std::size_t>("buffer_rounds"));
  const auto lead = static_cast<std::int64_t>(
      params.get<std::size_t>("lead_rounds", static_cast<std::size_t>(b)));
  window_request w;

  w.period = c;
  w.commit = round_range{0, c};
  w.output.disposition = port_disposition::open;
  w.columns = window_pattern_columns(params);
  if (hands_forward(params)) {
    // Sequential: the window before closes the input with its send.
    w.buffers = {{c, c + b}};
    w.input.disposition = port_disposition::closed;
    w.sends = {{"forward", std::nullopt, {}}};
    return w;
  }
  // Guard: independent windows, so no window answers for the rows where two
  // meet.
  if (lead > 0)
    w.buffers.push_back({-lead, 0});
  w.buffers.push_back({c, c + b});
  set_open_input(kind, params, context, w.input);
  w.soundness = soundness_class::unchecked_seams;
  return w;
} // end - sliding_window_request()

// The parameters are checked first, as the builder checks every node's, so
// a configuration built in code is held to the parsed one's rules. The
// layer builds its decoders from the pattern's inner decoder recipe. A
// predecoder's node is listed before the layer's, as from_topology() needs.
node_pattern::wiring
lower_sliding_window(task_graph_node_config cfg,
                     std::vector<task_graph_node_config> &out,
                     std::vector<task_graph_edge> &edges) {
  const std::string id = cfg.id;
  const std::string what = "from_topology: " + kind + " '" + id + "'";
  const std::string ingest = id + ".ingest", w = id + ".W", pre = w + ".pre";
  const auto *schema =
      decoding::config::find_decoder_schema(task_graph_node_schema_name(kind));
  task_graph_node_config ingest_cfg;
  task_graph_node_config w_cfg;
  task_graph_node_config pre_cfg;
  if (id.empty())
    throw std::invalid_argument("from_topology: every node needs an id");
  if (!schema)
    throw std::logic_error(what + ": the pattern is registered without a "
                                  "parameter schema");
  decoding::config::materialize_default_args(*schema, cfg.node_params);
  decoding::config::validate_custom_args(*schema, cfg.node_params,
                                         what + " parameters");
  if (!cfg.dem)
    throw std::invalid_argument(what + " has no dem_chunks template");
  // The layer builds its decoders from its windows' models.
  if (!cfg.stim_dem.empty() || cfg.decoder_instance)
    throw std::invalid_argument(
        what + " takes no " +
        (cfg.decoder_instance ? "built decoder" : "stim_dem") +
        ": its layer builds its decoders from its windows");
  if (!cfg.d_sparse.empty() || !cfg.o_sparse.empty() || !cfg.h_sparse.empty())
    throw std::invalid_argument(what + " takes no flat matrices; its "
                                       "dem_chunks template gives its windows");
  // Its parameters give its layer's windows; any set here would be dropped.
  if (!cfg.windows.empty())
    throw std::invalid_argument(what + " takes no windows: its layer is W, "
                                       "from its parameters");
  const bool forward = hands_forward(cfg.node_params);
  // A window waits for the one before's send, so a second copy never fires.
  if (forward && cfg.max_in_flight > 1)
    throw std::invalid_argument(what +
                                " has handoff: forward, whose windows decode "
                                "one at a time, so max_in_flight must be 1");
  const experiment_template context(*cfg.dem);
  const auto request = sliding_window_request(cfg.node_params, context);
  const bool predecoded = cfg.node_params.contains("predecoder");
  // The first node of the layer: the one its window port and receive feed.
  const std::string first = predecoded ? pre : w;

  const auto outer = move_pattern_edges(what, id, ingest, w, edges);
  const bool wire_logical =
      pattern_wires_logical(what, cfg.node_params, context, outer);

  ingest_cfg.id = ingest;
  ingest_cfg.kind = "ingest";
  ingest_cfg.dem = cfg.dem;
  ingest_cfg.windows = {{"W", request, ""}};
  w_cfg.id = w;
  w_cfg.kind = "decode_window";
  w_cfg.decoder_type = cfg.decoder_type;
  w_cfg.params = cfg.params;
  // The layer is the node that fires as a pool; ingest keeps one copy.
  w_cfg.max_in_flight = cfg.max_in_flight;
  if (cfg.node_params.contains("verify_residual"))
    w_cfg.node_params.insert(
        "verify_residual", cfg.node_params.get<std::string>("verify_residual"));
  if (predecoded)
    pre_cfg =
        predecode_node_config(pre, cfg,
                              cfg.node_params.get<cudaqx::heterogeneous_map>(
                                  "predecoder_params", {}));
  // The layer's receive goes to its first node.
  if (forward)
    (predecoded ? pre_cfg : w_cfg)
        .node_params.insert("num_receives", std::size_t{1});
  out.push_back(std::move(ingest_cfg));
  if (predecoded)
    out.push_back(std::move(pre_cfg));
  out.push_back(std::move(w_cfg));

  edges.push_back({ingest, "W", first, "input"});
  if (predecoded)
    edges.push_back({pre, "output", w, "input"});
  // Window k receives window k - 1's forward send.
  if (forward)
    edges.push_back({w, "forward", first, "receive_0", -1});
  if (wire_logical)
    append_logical_output(id, *cfg.dem, outer, w, out, edges);
  return {};
} // end - lower_sliding_window()

} // namespace cudaq::qec
