/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// What the window patterns share: their common parameters, a predecoder's
// among them, the default prior of an open input, and the handling of a
// pattern's outer edges and logical output. See the header.

#include "decoding_task_window_pattern_common.h"
#include "decoding_task_graph_node.h"
#include "decoding_task_predecode_window_node.h"
#include "decoding_task_window_kind_params.h"
#include <algorithm>
#include <stdexcept>

namespace cudaq::qec {

// Lists the choices in the order given, joined by "or".
void check_pattern_choice(const std::string &kind,
                          const cudaqx::heterogeneous_map &p,
                          const std::string &key,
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
  throw std::runtime_error(kind + ": " + key + " must be " + listed +
                           "; got '" + value + "'");
} // end - check_pattern_choice()

// None is required; each pattern adds its own round counts first.
void add_window_pattern_params(decoding::config::decoder_schema &schema) {
  using decoding::config::param_kind;
  schema.params.push_back({"boundary_prior", param_kind::f64});
  schema.params.push_back({"output", param_kind::string});
  schema.params.push_back({"input_boundary", param_kind::string});
  schema.params.push_back({"merge_identical", param_kind::boolean});
  schema.params.push_back({"conflicting_parallel", param_kind::string});
  schema.params.push_back({"verify_residual", param_kind::string});
}

// boundary_prior belongs to boundary columns, so it is refused with a
// truncated input, which keeps each crossing fault's own prior.
void check_window_pattern_params(const std::string &kind,
                                 const cudaqx::heterogeneous_map &p) {
  if (p.contains("output") &&
      p.get<std::string>("output") == "corrected_logical")
    throw std::runtime_error(
        kind + ": output: corrected_logical is replaced by output: "
               "corrections_and_logical, which also wires the graph's logical "
               "output; read it with get_logical_measurements()");
  check_pattern_choice(kind, p, "output",
                       {"corrections", "corrections_and_logical"});
  check_pattern_choice(kind, p, "input_boundary", {"columns", "truncate"});
  check_pattern_choice(kind, p, "conflicting_parallel",
                       {"reject", "most_likely"});
  if (p.contains("boundary_prior")) {
    const auto prior = p.get<double>("boundary_prior");
    if (!(prior > 0.0 && prior < 1.0))
      throw std::runtime_error(kind + ": boundary_prior must be strictly "
                                      "between 0 and 1");
    if (p.contains("input_boundary") &&
        p.get<std::string>("input_boundary") == "truncate")
      throw std::runtime_error(kind +
                               ": boundary_prior is for input_boundary "
                               "columns; truncate keeps each crossing fault's "
                               "own prior");
  }
  verify_residual_of(p, kind);
} // end - check_window_pattern_params()

// The predecoder's own parameters are checked against its schema, which
// `predecoder` selects; unset, they are not materialized.
void add_predecoder_params(decoding::config::decoder_schema &schema) {
  using decoding::config::param_kind;
  schema.params.push_back({"predecoder", param_kind::string});
  schema.params.push_back({"predecoder_params", param_kind::discriminated,
                           false, "", "predecoder",
                           /*materialize_empty=*/false});
  schema.params.push_back({"residual_from", param_kind::string});
  schema.params.push_back({"predecoder_variants", param_kind::string});
  schema.params.push_back({"predecoder_max_in_flight", param_kind::uint64});
}

// residual_from is asked for here, though the predecode_window nodes it is
// passed to check it too, so that a rejection names the pattern and not a
// node of its lowering.
void check_predecoder_params(const std::string &kind,
                             const cudaqx::heterogeneous_map &p,
                             std::initializer_list<std::string_view> also) {
  // Throws if @p key is set without a predecoder.
  const auto needs_predecoder = [&](std::string_view key) {
    if (p.contains(std::string(key)) && !p.contains("predecoder"))
      throw std::runtime_error(kind + ": " + std::string(key) +
                               " is for a predecoder; set predecoder");
  };
  if (p.contains("predecoder") && !p.contains("residual_from"))
    throw std::runtime_error(kind +
                             ": a predecoder must declare "
                             "residual_from, which says what it returns");
  if (p.contains("residual_from"))
    (void)validate_residual_from(p.get<std::string>("residual_from"), kind);
  for (const std::string_view key :
       {"predecoder_params", "residual_from", "predecoder_variants",
        "predecoder_max_in_flight"})
    needs_predecoder(key);
  for (const auto key : also)
    needs_predecoder(key);
  check_pattern_choice(kind, p, "predecoder_variants", {"all", "bulk"});
} // end - check_predecoder_params()

// The entry's device arrives among the inner decoder's parameters, and the
// predecoder's parameters cannot name one, so the predecoder takes it: a
// layer's two nodes share a device.
task_graph_node_config
predecode_node_config(const std::string &id, const task_graph_node_config &cfg,
                      const cudaqx::heterogeneous_map &params) {
  task_graph_node_config pre;
  pre.id = id;
  pre.kind = "predecode_window";
  pre.decoder_type = cfg.node_params.get<std::string>("predecoder");
  pre.params = params;
  if (cfg.params.contains("cuda_device_id"))
    pre.params.insert("cuda_device_id", cfg.params.get<int>("cuda_device_id"));
  pre.max_in_flight = cfg.node_params.get<std::size_t>(
      "predecoder_max_in_flight", cfg.max_in_flight);
  pre.node_params.insert("residual_from",
                         cfg.node_params.get<std::string>("residual_from"));
  if (cfg.node_params.contains("predecoder_variants"))
    pre.node_params.insert(
        "variants", cfg.node_params.get<std::string>("predecoder_variants"));
  return pre;
} // end - predecode_node_config()

// Unset options keep the request's defaults.
experimental::window_request::column_options
window_pattern_columns(const cudaqx::heterogeneous_map &params) {
  experimental::window_request::column_options columns;
  columns.merge_identical = params.get<bool>("merge_identical", false);
  columns.conflicting_parallel =
      params.get<std::string>("conflicting_parallel", "reject") == "most_likely"
          ? experimental::parallel_resolution::most_likely
          : experimental::parallel_resolution::reject;
  return columns;
}

// Each detector combines the priors of the faults that cross into it as
// merged columns do, p = p1 + p2 - 2 p1 p2, so a detector crossed by one
// fault keeps that fault's prior. The shot holds every pair of neighbouring
// phases, and a round's outgoing seam band holds the next round's rows its
// faults touch.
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

// The parameters are checked first, so boundary_prior is not set with
// truncate.
void set_open_input(const std::string &kind,
                    const cudaqx::heterogeneous_map &params,
                    const experiment_template &context,
                    experimental::window_request::input_port &input) {
  input.disposition = experimental::port_disposition::open;
  if (params.get<std::string>("input_boundary", "columns") == "truncate") {
    input.boundary = experimental::input_boundary::truncate;
    return;
  }
  if (params.contains("boundary_prior")) {
    input.prior = params.get<double>("boundary_prior");
    return;
  }
  input.prior = crossing_prior(context);
  if (!(*input.prior > 0.0 && *input.prior < 1.0))
    throw std::invalid_argument(
        kind + ": no fault crosses into the next round with a prior strictly "
               "between 0 and 1, so the open input has no default "
               "boundary_prior; set one");
} // end - set_open_input()

// The outer edges: exactly one into `input`, any number out of `output`.
pattern_outer_edges move_pattern_edges(const std::string &what,
                                       const std::string &id,
                                       const std::string &ingest,
                                       const std::string &result,
                                       std::vector<task_graph_edge> &edges) {
  pattern_outer_edges outer;
  std::size_t inputs_seen = 0;
  for (auto &e : edges) {
    if (e.to_node == id) {
      if (e.to_input != "input")
        throw std::invalid_argument(what + " has no input '" + e.to_input +
                                    "'");
      outer.source = {e.from_node, e.from_output};
      e.to_node = ingest;
      ++inputs_seen;
    }
    if (e.from_node == id) {
      if (e.from_output != "output")
        throw std::invalid_argument(what + " has no output '" + e.from_output +
                                    "'");
      e.from_node = result;
      outer.feeds_output = outer.feeds_output || e.to_node == "output";
    }
    outer.has_logical =
        outer.has_logical ||
        (e.to_node == "output" && e.to_input == logical_output_name);
  } // end - for(e)
  if (inputs_seen != 1)
    throw std::invalid_argument(what + " needs exactly one edge into 'input'");
  return outer;
} // end - move_pattern_edges()

// With a readout map, `output` says whether the graph also returns the
// logical measurements; without one there is nothing to choose.
bool pattern_wires_logical(const std::string &what,
                           const cudaqx::heterogeneous_map &params,
                           const experiment_template &context,
                           const pattern_outer_edges &outer) {
  std::string output;
  if (params.contains("output"))
    output = params.get<std::string>("output");
  else if (context.has_readout())
    throw std::invalid_argument(
        what + " has a readout map (m2o_sparse), so it needs `output`: "
               "corrections, or corrections_and_logical to also wire the "
               "graph's logical output, which get_logical_measurements() "
               "reads");
  if (output != "corrections_and_logical")
    return false;
  if (!context.has_readout())
    throw std::invalid_argument(
        what + " has output: corrections_and_logical, but no phase of its "
               "template has m2o_sparse to read the logical value from");
  if (outer.has_logical)
    throw std::invalid_argument(
        what + " has output: corrections_and_logical, but the graph names "
               "its own output 'logical'");
  if (!outer.feeds_output)
    throw std::invalid_argument(
        what + " has output: corrections_and_logical, but no edge takes its "
               "corrections to the graph's output");
  return true;
} // end - pattern_wires_logical()

// The readout reads the raw measurements the pattern's ingest reads.
void append_logical_output(const std::string &id, const dem_chunks_spec &dem,
                           const pattern_outer_edges &outer,
                           const std::string &result,
                           std::vector<task_graph_node_config> &out,
                           std::vector<task_graph_edge> &edges) {
  const std::string readout = id + ".readout", logical = id + ".logical";
  task_graph_node_config readout_cfg;
  task_graph_node_config logical_cfg;
  readout_cfg.id = readout;
  readout_cfg.kind = "logical_readout";
  readout_cfg.dem = dem;
  logical_cfg.id = logical;
  logical_cfg.kind = "xor";
  logical_cfg.node_params.insert("num_inputs", std::size_t{2});
  out.push_back(std::move(readout_cfg));
  out.push_back(std::move(logical_cfg));
  edges.push_back({outer.source.first, outer.source.second, readout, "input"});
  edges.push_back({result, "output", logical, "in_0"});
  edges.push_back({readout, "output", logical, "in_1"});
  edges.push_back({logical, "output", "output", logical_output_name});
} // end - append_logical_output()

} // namespace cudaq::qec
