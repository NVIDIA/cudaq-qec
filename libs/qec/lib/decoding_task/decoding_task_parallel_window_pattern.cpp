/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The `parallel_window` pattern: written as one node, wired measurements ->
// <id> -> output, it stands for the parallel-window graph of an ingest node,
// two decode_window layers A and B, and their xor (plus a logical_readout
// node when its template has a readout map, and a predecode_window node in
// front of each layer when it names a predecoder). Its kind registers the
// parameters, so configurations that use it parse and validate, and is
// registered as a pattern: the graph builder lowers it into those nodes
// before anything is built, and a configuration declares its layers'
// windows.

#include "decoding_task_parallel_window_pattern.h"
#include "decoding_task_node_kind_registry.h"
#include "decoding_task_predecode_window_node.h"
#include "decoding_task_window_kind_params.h"
#include "cudaq/qec/decoder_config_schema.h"
#include <algorithm>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace cudaq::qec {
namespace {

/// Throws std::runtime_error unless string parameter @p key, when set, is
/// one of @p choices.
void check_choice(const cudaqx::heterogeneous_map &p, const std::string &key,
                  std::initializer_list<std::string_view> choices) {
  std::string listed;
  if (!p.contains(key))
    return;
  const auto value = p.get<std::string>(key);
  for (const auto choice : choices) {
    if (value == choice)
      return;
    listed += (listed.empty() ? "" : " or ") + std::string(choice);
  }
  throw std::runtime_error("parallel_window: " + key + " must be " + listed +
                           "; got '" + value + "'");
}

/// Throws std::runtime_error if @p key is set without a predecoder.
void check_needs_predecoder(const cudaqx::heterogeneous_map &p,
                            const std::string &key) {
  if (p.contains(key) && !p.contains("predecoder"))
    throw std::runtime_error("parallel_window: " + key +
                             " is for a predecoder; set predecoder");
}

/// A's commit and buffer zones are required; B's gap defaults to
/// commit_rounds + 2 buffer_rounds. `predecoder` names a decoder that runs
/// first in each layer, and then needs `residual_from`. The rest pass
/// through to the layers.
decoding::config::decoder_schema parallel_window_params() {
  using decoding::config::param_kind;
  decoding::config::decoder_schema schema;
  schema.params.push_back({"commit_rounds", param_kind::uint64, true});
  schema.params.push_back({"buffer_rounds", param_kind::uint64, true});
  schema.params.push_back({"gap_rounds", param_kind::uint64});
  schema.params.push_back({"boundary_prior", param_kind::f64});
  schema.params.push_back({"output", param_kind::string});
  schema.params.push_back({"input_boundary", param_kind::string});
  schema.params.push_back({"merge_identical", param_kind::boolean});
  schema.params.push_back({"conflicting_parallel", param_kind::string});
  schema.params.push_back({"verify_residual", param_kind::string});
  schema.params.push_back({"predecoder", param_kind::string});
  schema.params.push_back({"predecoder_params", param_kind::discriminated,
                           false, "", "predecoder",
                           /*materialize_empty=*/false});
  schema.params.push_back({"predecoder_params_a", param_kind::discriminated,
                           false, "", "predecoder",
                           /*materialize_empty=*/false});
  schema.params.push_back({"predecoder_params_b", param_kind::discriminated,
                           false, "", "predecoder",
                           /*materialize_empty=*/false});
  schema.params.push_back({"residual_from", param_kind::string});
  schema.params.push_back({"predecoder_reach", param_kind::string});
  schema.params.push_back({"predecoder_variants", param_kind::string});
  schema.params.push_back({"predecoder_max_in_flight", param_kind::uint64});
  schema.validate = [](const cudaqx::heterogeneous_map &p) {
    // Whether `output` is required needs the template; the lowering checks.
    if (p.contains("output") &&
        p.get<std::string>("output") == "corrected_logical")
      throw std::runtime_error(
          "parallel_window: output: corrected_logical is replaced by output: "
          "corrections_and_logical, which also wires the graph's logical "
          "output; read it with get_logical_measurements()");
    check_choice(p, "output", {"corrections", "corrections_and_logical"});
    check_choice(p, "input_boundary", {"columns", "truncate"});
    check_choice(p, "conflicting_parallel", {"reject", "most_likely"});
    if (p.contains("boundary_prior")) {
      const auto prior = p.get<double>("boundary_prior");
      if (!(prior > 0.0 && prior < 1.0))
        throw std::runtime_error("parallel_window: boundary_prior must be "
                                 "strictly between 0 and 1");
      if (p.contains("input_boundary") &&
          p.get<std::string>("input_boundary") == "truncate")
        throw std::runtime_error("parallel_window: boundary_prior is for "
                                 "input_boundary columns; truncate keeps each "
                                 "crossing fault's own prior");
    }
    verify_residual_of(p, "parallel_window");
    // A predecoder must declare residual_from, which the predecode_window
    // nodes it is passed to check: asked here, so a rejection names the
    // pattern and not a node of its lowering.
    if (p.contains("predecoder") && !p.contains("residual_from"))
      throw std::runtime_error("parallel_window: a predecoder must declare "
                               "residual_from, which says what it returns");
    const auto form =
        p.contains("residual_from")
            ? validate_residual_from(p.get<std::string>("residual_from"),
                                     "parallel_window")
            : predecode_form::model;
    for (const auto *key :
         {"predecoder_params", "predecoder_params_a", "predecoder_params_b",
          "residual_from", "predecoder_reach", "predecoder_variants",
          "predecoder_max_in_flight"})
      check_needs_predecoder(p, key);
    check_choice(p, "predecoder_reach", {"commit", "window"});
    // A parity_check predecoder changes only what its window commits, so
    // widening A's sends for it would cost a gap constraint for nothing.
    if (form != predecode_form::model &&
        p.get<std::string>("predecoder_reach", "commit") == "window")
      throw std::runtime_error("parallel_window: predecoder_reach window is "
                               "for a predecoder with residual_from model");
    check_choice(p, "predecoder_variants", {"all", "bulk"});
  };
  return schema;
}

// It reads the template and names the layers' inner decoder. Its lowering
// replaces it before the build, and its layers are windows A and B.
const bool registered = [] {
  task_graph_node_kind_spec spec;
  node_pattern pattern;
  spec.name = "parallel_window";
  spec.requires_decoder = true;
  spec.requires_dem = true;
  spec.parameter_minimums = {{"commit_rounds", 1},
                             {"buffer_rounds", 1},
                             {"gap_rounds", 1},
                             {"predecoder_max_in_flight", 1}};
  // A round count beyond the window round limit lies past any shot, and
  // within it the layers' rounds and period stay within int64.
  spec.parameter_maximums = {
      {"commit_rounds", experimental::window_round_limit},
      {"buffer_rounds", experimental::window_round_limit},
      {"gap_rounds", experimental::window_round_limit}};
  pattern.lower = lower_parallel_window;
  pattern.windows = [](const cudaqx::heterogeneous_map &params,
                       const experiment_template &context) {
    auto [a, b] = parallel_window_requests(params, context);
    return node_pattern::window_layers{{"A", std::move(a)},
                                       {"B", std::move(b)}};
  };
  register_pattern_kind(std::move(spec), parallel_window_params(),
                        std::move(pattern));
  return true;
}();

// The largest chance, over the detectors faults cross into, that an odd
// number of those faults fire: each detector combines the priors of the
// faults that cross into it as merged columns do, p = p1 + p2 - 2 p1 p2, so
// a detector crossed by one fault keeps that fault's prior. The shot holds
// every pair of neighbouring phases, and a round's outgoing seam band holds
// the next round's rows its faults touch.
double crossing_prior(const experiment_template &t) {
  const auto R = t.repeats() ? t.min_rounds() + 2 : t.min_rounds();
  double largest = 0.0;
  for (std::size_t r = 0; r + 1 < R; ++r) {
    const auto &chunk = t.chunk(r, R);
    const auto columns = chunk.H.to_nested_csc();
    for (const auto &seam : chunk.seams) {
      std::vector<double> odd(seam.num_rows(), 0.0);
      if (seam.id != t.spec().seam.from_seam)
        continue;
      for (std::size_t c = 0; c < columns.size(); ++c)
        for (const auto row : columns[c])
          if (row >= seam.row_begin && row < seam.row_end) {
            const auto p = chunk.error_rates[c];
            auto &q = odd[row - seam.row_begin];
            q = q + p - 2 * q * p;
          }
      for (const auto q : odd)
        largest = std::max(largest, q);
    } // end - for(seam)
  } // end - for(r)
  return largest;
} // end - crossing_prior()

} // namespace

// The parameters are checked against the pattern's schema first, so the
// round counts are at least 1 and boundary_prior is not set with truncate,
// whoever built them.
std::pair<experimental::window_request, experimental::window_request>
parallel_window_requests(const cudaqx::heterogeneous_map &checked,
                         const experiment_template &context) {
  using namespace experimental;
  const auto *schema = decoding::config::find_decoder_schema(
      task_graph_node_schema_name("parallel_window"));
  auto params = checked;
  if (!schema)
    throw std::logic_error("parallel_window: the pattern is registered "
                           "without a parameter schema");
  decoding::config::materialize_default_args(*schema, params);
  decoding::config::validate_custom_args(*schema, params,
                                         "parallel_window parameters");
  const auto c_a =
      static_cast<std::int64_t>(params.get<std::size_t>("commit_rounds"));
  const auto b =
      static_cast<std::int64_t>(params.get<std::size_t>("buffer_rounds"));
  const auto c_b = static_cast<std::int64_t>(params.get<std::size_t>(
      "gap_rounds", static_cast<std::size_t>(c_a + 2 * b)));
  const bool truncate =
      params.get<std::string>("input_boundary", "columns") == "truncate";
  window_request a;
  window_request bb;
  window_request::column_options columns;
  columns.merge_identical = params.get<bool>("merge_identical", false);
  columns.conflicting_parallel =
      params.get<std::string>("conflicting_parallel", "reject") == "most_likely"
          ? parallel_resolution::most_likely
          : parallel_resolution::reject;

  a.period = c_a + c_b;
  a.commit = round_range{0, c_a};
  a.buffers = {{-b, 0}, {c_a, c_a + b}};
  a.input.disposition = port_disposition::open;
  if (truncate) {
    a.input.boundary = input_boundary::truncate;
  } else if (params.contains("boundary_prior")) {
    a.input.prior = params.get<double>("boundary_prior");
  } else {
    a.input.prior = crossing_prior(context);
    if (!(*a.input.prior > 0.0 && *a.input.prior < 1.0))
      throw std::invalid_argument(
          "parallel_window: no fault crosses into the next round with a "
          "prior strictly between 0 and 1, so A's open input has no default "
          "boundary_prior; set one");
  }
  a.output.disposition = port_disposition::open;
  a.sends = {{"forward", std::nullopt, {}}, {"backward", std::nullopt, {}}};
  // A predecoder that may change any row of A's window changes rows of its
  // buffers, which are B's: A hands B the whole of each. B's windows hold
  // them only when the gap is at least a buffer long.
  if (params.get<std::string>("predecoder_reach", "commit") == "window") {
    if (c_b < b)
      throw std::invalid_argument(
          "parallel_window: predecoder_reach window needs gap_rounds of at "
          "least buffer_rounds; got " +
          std::to_string(c_b) + " and " + std::to_string(b));
    a.sends = {{"forward", send_mode::delta, {{c_a, c_a + b}}},
               {"backward", std::nullopt, {}},
               {"lead", send_mode::delta, {{-b, 0}}}};
  }
  a.columns = columns;

  bb.period = c_a + c_b;
  bb.offset = -c_b;
  bb.commit = round_range{0, c_b};
  bb.input.disposition = port_disposition::closed;
  bb.output.disposition = port_disposition::closed;
  bb.columns = columns;
  return {a, bb};
} // end - parallel_window_requests()

// The parameters are checked first, as the builder checks every node's, so
// a configuration built in code is held to the parsed one's rules. The
// layers share the pattern's inner decoder recipe; each builds its own. A
// predecoder's node is listed before its layer's, as from_topology() needs.
node_pattern::wiring
lower_parallel_window(task_graph_node_config cfg,
                      std::vector<task_graph_node_config> &out,
                      std::vector<task_graph_edge> &edges) {
  const std::string id = cfg.id;
  const std::string what = "from_topology: parallel_window '" + id + "'";
  const std::string ingest = id + ".ingest", a = id + ".A", b = id + ".B",
                    sum = id + ".sum", readout = id + ".readout",
                    logical = id + ".logical", a_pre = a + ".pre",
                    b_pre = b + ".pre";
  const auto *schema = decoding::config::find_decoder_schema(
      task_graph_node_schema_name("parallel_window"));
  std::size_t inputs_seen = 0;
  std::pair<std::string, std::string> source; ///< What feeds P's input
  bool feeds_output = false; ///< An edge from P reaches the graph's output
  bool has_logical = false;  ///< The graph already has a logical output
  bool wire_logical = false;
  std::string output; ///< `output`, or its default without a readout map
  task_graph_node_config ingest_cfg;
  task_graph_node_config a_cfg;
  task_graph_node_config b_cfg;
  task_graph_node_config sum_cfg;
  task_graph_node_config readout_cfg;
  task_graph_node_config logical_cfg;
  task_graph_node_config a_pre_cfg;
  task_graph_node_config b_pre_cfg;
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
  // Each layer builds its decoders from its windows' models.
  if (!cfg.stim_dem.empty() || cfg.decoder_instance)
    throw std::invalid_argument(
        what + " takes no " +
        (cfg.decoder_instance ? "built decoder" : "stim_dem") +
        ": each layer builds its decoders from its windows");
  if (!cfg.d_sparse.empty() || !cfg.o_sparse.empty() || !cfg.h_sparse.empty())
    throw std::invalid_argument(what + " takes no flat matrices; its "
                                       "dem_chunks template gives its windows");
  // Its parameters give its layers' windows; any set here would be dropped.
  if (!cfg.windows.empty())
    throw std::invalid_argument(what + " takes no windows: its layers are A "
                                       "and B, from its parameters");
  const experiment_template context(*cfg.dem);
  const auto [request_a, request_b] =
      parallel_window_requests(cfg.node_params, context);
  const bool predecoded = cfg.node_params.contains("predecoder");
  // Whether A hands B both of its buffers; see parallel_window_requests().
  const bool wide = cfg.node_params.get<std::string>("predecoder_reach",
                                                     "commit") == "window";
  // The first node of each layer: the one its window port and receives feed.
  const std::string a_first = predecoded ? a_pre : a;
  const std::string b_first = predecoded ? b_pre : b;

  // The outer edges: exactly one into `input`, any number out of `output`.
  for (auto &e : edges) {
    if (e.to_node == id) {
      if (e.to_input != "input")
        throw std::invalid_argument(what + " has no input '" + e.to_input +
                                    "'");
      source = {e.from_node, e.from_output};
      e.to_node = ingest;
      ++inputs_seen;
    }
    if (e.from_node == id) {
      if (e.from_output != "output")
        throw std::invalid_argument(what + " has no output '" + e.from_output +
                                    "'");
      e.from_node = sum;
      feeds_output = feeds_output || e.to_node == "output";
    }
    has_logical = has_logical ||
                  (e.to_node == "output" && e.to_input == logical_output_name);
  }
  if (inputs_seen != 1)
    throw std::invalid_argument(what + " needs exactly one edge into 'input'");
  // With a readout map, `output` says whether the graph also returns the
  // logical measurements; without one there is nothing to choose.
  if (cfg.node_params.contains("output"))
    output = cfg.node_params.get<std::string>("output");
  else if (context.has_readout())
    throw std::invalid_argument(
        what + " has a readout map (m2o_sparse), so it needs `output`: "
               "corrections, or corrections_and_logical to also wire the "
               "graph's logical output, which get_logical_measurements() "
               "reads");
  wire_logical = output == "corrections_and_logical";
  if (wire_logical && !context.has_readout())
    throw std::invalid_argument(
        what + " has output: corrections_and_logical, but no phase of its "
               "template has m2o_sparse to read the logical value from");
  if (wire_logical && has_logical)
    throw std::invalid_argument(
        what + " has output: corrections_and_logical, but the graph names "
               "its own output 'logical'");
  if (wire_logical && !feeds_output)
    throw std::invalid_argument(
        what + " has output: corrections_and_logical, but no edge takes its "
               "corrections to the graph's output");

  if (wire_logical) {
    readout_cfg.id = readout;
    readout_cfg.kind = "logical_readout";
    readout_cfg.dem = cfg.dem;
    logical_cfg.id = logical;
    logical_cfg.kind = "xor";
    logical_cfg.node_params.insert("num_inputs", std::size_t{2});
  }
  ingest_cfg.id = ingest;
  ingest_cfg.kind = "ingest";
  ingest_cfg.dem = std::move(cfg.dem);
  ingest_cfg.windows = {{"A", request_a, ""}, {"B", request_b, ""}};
  for (auto *layer : {&a_cfg, &b_cfg}) {
    layer->kind = "decode_window";
    layer->decoder_type = cfg.decoder_type;
    layer->params = cfg.params;
    // The layers are the nodes that fire as pools; ingest and the sum keep
    // one copy.
    layer->max_in_flight = cfg.max_in_flight;
    if (cfg.node_params.contains("verify_residual"))
      layer->node_params.insert(
          "verify_residual",
          cfg.node_params.get<std::string>("verify_residual"));
  }
  a_cfg.id = a;
  b_cfg.id = b;
  // B's receives go to the first node of its layer.
  (predecoded ? b_pre_cfg : b_cfg)
      .node_params.insert("num_receives",
                          wide ? std::size_t{3} : std::size_t{2});
  sum_cfg.id = sum;
  sum_cfg.kind = "xor";
  sum_cfg.node_params.insert("num_inputs", std::size_t{2});
  out.push_back(std::move(ingest_cfg));
  if (predecoded) {
    a_pre_cfg.id = a_pre;
    b_pre_cfg.id = b_pre;
    for (auto *pre : {&a_pre_cfg, &b_pre_cfg}) {
      pre->kind = "predecode_window";
      pre->decoder_type = cfg.node_params.get<std::string>("predecoder");
      // A layer's own parameters stand in for the shared ones.
      pre->params = cfg.node_params.get<cudaqx::heterogeneous_map>(
          pre == &a_pre_cfg ? "predecoder_params_a" : "predecoder_params_b",
          cfg.node_params.get<cudaqx::heterogeneous_map>("predecoder_params",
                                                         {}));
      // The entry's device arrives among the inner decoder's parameters,
      // and the predecoder's parameters cannot name one, so the predecoder
      // takes it: a layer's two nodes share a device.
      if (cfg.params.contains("cuda_device_id"))
        pre->params.insert("cuda_device_id",
                           cfg.params.get<int>("cuda_device_id"));
      pre->max_in_flight = cfg.node_params.get<std::size_t>(
          "predecoder_max_in_flight", cfg.max_in_flight);
      pre->node_params.insert(
          "residual_from", cfg.node_params.get<std::string>("residual_from"));
      if (cfg.node_params.contains("predecoder_variants"))
        pre->node_params.insert("variants", cfg.node_params.get<std::string>(
                                                "predecoder_variants"));
    } // end - for(pre)
    out.push_back(std::move(a_pre_cfg));
  } // end - if(predecoded)
  out.push_back(std::move(a_cfg));
  if (predecoded)
    out.push_back(std::move(b_pre_cfg));
  out.push_back(std::move(b_cfg));
  out.push_back(std::move(sum_cfg));

  edges.push_back({ingest, "A", a_first, "input"});
  edges.push_back({ingest, "B", b_first, "input"});
  if (predecoded) {
    edges.push_back({a_pre, "output", a, "input"});
    edges.push_back({b_pre, "output", b, "input"});
  }
  edges.push_back({a, "forward", b_first, "receive_0", -1});
  edges.push_back({a, "backward", b_first, "receive_1"});
  if (wide)
    edges.push_back({a, "lead", b_first, "receive_2"});
  edges.push_back({a, "output", sum, "in_0"});
  edges.push_back({b, "output", sum, "in_1"});
  if (wire_logical) {
    out.push_back(std::move(readout_cfg));
    out.push_back(std::move(logical_cfg));
    edges.push_back({source.first, source.second, readout, "input"});
    edges.push_back({sum, "output", logical, "in_0"});
    edges.push_back({readout, "output", logical, "in_1"});
    edges.push_back({logical, "output", "output", logical_output_name});
  }
  return {};
} // end - lower_parallel_window()

} // namespace cudaq::qec
