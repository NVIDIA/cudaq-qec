/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// from_topology(): the one place a task graph is built from configuration.
// from_spec() and the flat constructor express themselves as one-node
// topologies, so node construction, DEM expansion, and wire compilation each
// exist once.

#include "decoding_task_commitment.h"
#include "decoding_task_data_artifacts.h"
#include "decoding_task_decode_window_node.h"
#include "decoding_task_graph_impl.h"
#include "decoding_task_graph_utils.h"
#include "decoding_task_node_kind_registry.h"
#include "measurement_frame_lengths.h"
#include "sparse_dem_from_chunks.h"
#include "cudaq/qec/cancellation.h"
#include "cudaq/qec/candidate_sink.h"
#include "cudaq/qec/decoder_config_schema.h"
#include "cudaq/qec/dem_chunks_memory.h"
#include "cudaq/qec/extended_dem.h"
#include "cudaq/qec/logger.h"
#include "cudaq/qec/window_export.h"

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>

namespace cudaq::qec {

namespace {

// Record contexts an asynchronous graph keeps, its records in flight. Each
// takes up to a chunk of queued rounds, a layer period for a windowed graph,
// so 16 cover several hundred rounds.
constexpr std::size_t async_record_contexts = 16;

// Queue slots of an asynchronous graph without windows when left 0: enough to
// batch rounds while keeping a fallen-behind FINAL's backlog to tens of
// microseconds.
constexpr std::size_t default_async_queue_capacity = 32;

// The queue a windowed graph gets for an async_queue_capacity of 0 (see
// task_graph_options), never fewer than default_async_queue_capacity.
std::size_t windowed_queue_capacity(
    const std::vector<task_graph_node_config> &nodes,
    const std::map<std::string, std::pair<std::string, window_request>>
        &layers) {
  std::size_t capacity = default_async_queue_capacity;
  for (const auto &cfg : nodes)
    if (const auto layer = layers.find(cfg.id); layer != layers.end())
      capacity = std::max(
          capacity, (cfg.max_in_flight + 1) *
                        static_cast<std::size_t>(layer->second.second.period));
  return capacity;
} // end - windowed_queue_capacity()

/// Every type a node's ports name must be registered: a wire into an
/// unregistered one would fail as a bare type mismatch, and an edge_value
/// built for it would throw on the first fire.  An input is checked by asking
/// whether it accepts anything registered at all, since it is a predicate.
void require_registered_port_types(const task_graph_node &node,
                                   const std::string &id) {
  const auto registered = registered_edge_value_types();
  const auto outs = node.outputs();
  for (std::size_t slot = 0; slot < outs.size(); ++slot) {
    const auto type = node.output_type(slot);
    if (type && std::find(registered.begin(), registered.end(), *type) ==
                    registered.end())
      throw std::invalid_argument(
          "assemble: node '" + id +
          "' declares an unregistered edge-value type on output '" +
          outs[slot] + "'");
  }
  const auto ins = node.inputs();
  for (std::size_t slot = 0; slot < ins.size(); ++slot)
    if (std::none_of(registered.begin(), registered.end(),
                     [&](const edge_value_type &type) {
                       return node.accepts_input_type(slot, type);
                     }))
      throw std::invalid_argument("assemble: node '" + id + "' input '" +
                                  ins[slot] +
                                  "' accepts no registered edge-value type");
}

/// Resolve one node's DEM and inner decoder into a build context.
node_build_context prepare_node(task_graph_node_config &cfg,
                                const task_graph_node_kind_spec &kind) {
  const std::string where = "from_topology: node '" + cfg.id + "'";
  node_build_context ctx;
  const decoder_output_request decoder_output =
      kind.inner_decoder_output(cfg.node_params);
  const bool decoder_takes_observables =
      kind.inner_decoder_takes_observables(cfg.node_params);
  const bool native_chunks =
      cfg.dem.has_value() && !cfg.decoder_instance && cfg.stim_dem.empty() &&
      !cfg.decoder_type.empty() &&
      !decoder_needs_model_matrices(cfg.decoder_type,
                                    decoder_model_source::dem_chunks);
  // Native observable streaming needs only D and the observable projection.
  // Other kinds keep the graph's H/O, but need no closed decoder model/priors.
  const bool native_streaming_chunks =
      native_chunks && kind.name == "streaming" && decoder_takes_observables;
  ctx.id = cfg.id;
  ctx.node_params = &cfg.node_params;

  const bool has_flat = !cfg.d_sparse.empty();
  // A kind applying O itself, including a guarded window, reads an error
  // pattern. Its stim_dem is therefore the node's whole model rather than the
  // inner decoder's alone, so O and H both come from the text and share the
  // fault columns O*e is taken in.
  const bool dem_from_text =
      !cfg.stim_dem.empty() && !decoder_takes_observables;
  if (dem_from_text && cfg.dem.has_value())
    throw std::invalid_argument(
        where + " of kind '" + kind.name +
        "' takes its whole model from stim_dem, so it cannot also set dem; "
        "give it the text and a d_sparse to read measurements with");
  if (kind.requires_dem && !cfg.dem.has_value() && !has_flat)
    throw std::invalid_argument(where + " of kind '" + kind.name +
                                "' needs a DEM: set dem or d_sparse/o_sparse");
  // A placed window is the node's whole model: the node builds its decoder
  // from the window's checks and priors.
  if (cfg.placed_window) {
    if (kind.name != "decode_window")
      throw std::invalid_argument(where + " of kind '" + kind.name +
                                  "' takes no placed window; only a "
                                  "decode_window node does");
    if (cfg.dem.has_value() || has_flat || !cfg.stim_dem.empty() ||
        cfg.decoder_instance)
      throw std::invalid_argument(
          where + " has a placed window, which is its whole model; it takes "
                  "no dem, flat matrices, stim_dem or built decoder");
    if (cfg.decoder_type.empty())
      throw std::invalid_argument(where + " of kind '" + kind.name +
                                  "' needs an inner decoder name");
    ctx.placed =
        std::make_shared<const experimental::placed_window>(*cfg.placed_window);
    ctx.decoder_type = cfg.decoder_type;
    ctx.decoder_params = cfg.params;
    return ctx;
  }
  // A kind reading its template whole never has the shot expanded into
  // matrices.
  if (kind.takes_windows || kind.takes_template)
    return ctx;
  if (!kind.requires_dem) {
    if (cfg.dem.has_value() || has_flat)
      throw std::invalid_argument(where + " of kind '" + kind.name +
                                  "' takes no DEM");
    return ctx;
  }

  sparse_binary_matrix d_mat, o_mat;
  std::vector<std::size_t> flat_frames;
  // Keep chunk closure sparse. The dense DEM is only used by the separate
  // raw-text path; constructing it for chunks scales as detectors x faults.
  std::shared_ptr<const detector_error_model> closed_dem;
  std::optional<decoder_init> closed_model;
  std::optional<dem_chunks_spec> prepared_chunks;
  if (cfg.dem.has_value()) {
    // window_size sizes the DEM as well as the buffer: it is the round count
    // the phases expand to, and the stream may then run for any number of
    // rounds beyond it.
    dem_chunks_spec working = *cfg.dem;
    if (cfg.node_params.contains("window_size"))
      working.num_rounds = cfg.node_params.get<std::size_t>("window_size");
    else if (!working.num_rounds.has_value() && working.has_repeating_phase())
      working.num_rounds = working.minimum_rounds();

    const auto sequence = working.phase_sequence();
    if (kind.name == "sliding_window" &&
        cfg.node_params.get<bool>("arbitrary_length", false) &&
        cfg.stim_dem.empty() && !cfg.decoder_instance) {
      ctx.memory_spec = std::make_shared<const dem_chunks_spec>(working);
      ctx.decoder_type = cfg.decoder_type;
      ctx.decoder_params = cfg.params;
    }
    const auto rounds = sequence.size();
    if (rounds == 0)
      throw std::invalid_argument(where + ": DEM has no rounds");
    if (rounds > std::numeric_limits<uint32_t>::max())
      throw std::invalid_argument(where + ": too many DEM rounds");
    ctx.dem_rounds = static_cast<uint32_t>(rounds);
    if (!native_streaming_chunks) {
      // Offsets need only phase metadata, not another expanded fault model.
      ctx.fault_offsets.reserve(rounds + 1);
      ctx.fault_offsets.push_back(0);
      for (const auto id : sequence)
        ctx.fault_offsets.push_back(ctx.fault_offsets.back() +
                                    working.get_phase(id).num_faults);
    }
    // The spec form honors per-phase measurement maps; the chunk list alone
    // can only say the memory convention.
    const auto d_rows = dem_chunks_to_d_sparse(working);
    d_mat = make_csr(d_rows, "D");
    // A round's trailing measurements may be read by no detector, so the
    // declared count, not the widest referenced index, is the stream width.
    if (const auto declared = dem_chunks_measurement_count(working);
        declared && *declared > d_mat.num_cols()) {
      if (*declared >
          std::numeric_limits<sparse_binary_matrix::index_type>::max())
        throw std::invalid_argument(where + ": declared measurement count " +
                                    std::to_string(*declared) +
                                    " exceeds the index range");
      d_mat =
          sparse_binary_matrix::from_nested_csr(
              static_cast<sparse_binary_matrix::index_type>(d_rows.size()),
              static_cast<sparse_binary_matrix::index_type>(*declared), d_rows)
              .canonicalize();
    }
    if (native_streaming_chunks) {
      // Preserve o_matrix()'s real projection without expanding every fault
      // model or closing H. The compact map owns the fault-column convention.
      const auto observable_map = dem_chunks_to_o_chunked(working);
      const auto columns = observable_map.num_error_columns();
      if (columns >
          std::numeric_limits<sparse_binary_matrix::index_type>::max())
        throw std::invalid_argument(where +
                                    ": too many observable fault columns");
      std::vector<std::vector<uint32_t>> rows(
          observable_map.columns.front().num_rows());
      observable_map.for_each_flip(
          columns, [](std::size_t) { return true; },
          [&](std::size_t column, uint32_t observable) {
            rows[observable].push_back(static_cast<uint32_t>(column));
          });
      o_mat = make_csr(rows, "O");
    } else if (native_chunks) {
      const auto chunks = dem_chunks_from_spec(working);
      auto projection = details::sparse_dem_from_chunks(
          chunks, working.seam.from_seam, working.seam.to_seam,
          /*with_priors=*/false);
      o_mat = sparse_binary_matrix::from_nested_csr(
                  static_cast<sparse_binary_matrix::index_type>(
                      projection.observable_rows.size()),
                  projection.detector_error_matrix.num_cols(),
                  projection.observable_rows)
                  .canonicalize();
      ctx.h = std::make_shared<const sparse_binary_matrix>(
          projection.detector_error_matrix.to_csr());
    } else {
      closed_model.emplace(
          decoder_init::from_dem_chunks_closed(working, d_mat));
      o_mat = closed_model->has_observable_model()
                  ? closed_model->observable_flips_matrix()
                  : sparse_binary_matrix::from_nested_csr(
                        0, closed_model->num_error_mechanisms(), {});
      ctx.h = std::make_shared<const sparse_binary_matrix>(
          closed_model->detector_error_matrix().to_csr());
    }
    // Rounds may differ in width (a first round with one stabilizer type's
    // detectors, a data readout last). Then there is no equal split, and spr
    // is the typical round's, with the whole stream's width kept alongside.
    // Only phases that supply D_sparse declare their own widths. Without those
    // rows a round measures one bit per detector, the memory convention of
    // dem_chunks_to_d_sparse(), which the seam checks already keep consistent;
    // num_measurements and measurements_per_round then take no part in it.
    bool equal_widths = true;
    if (working.has_D_sparse()) {
      const auto width =
          working.measurements_of(working.get_phase(sequence.front()));
      equal_widths =
          std::all_of(sequence.begin(), sequence.end(), [&](auto id) {
            return working.measurements_of(working.get_phase(id)) == width;
          });
      if (equal_widths && (d_mat.num_cols() % ctx.dem_rounds != 0 ||
                           d_mat.num_cols() / ctx.dem_rounds != width))
        throw std::invalid_argument(where +
                                    ": D width disagrees with phase widths");
    }
    if (equal_widths && d_mat.num_cols() % ctx.dem_rounds == 0) {
      ctx.spr = static_cast<uint32_t>(d_mat.num_cols()) / ctx.dem_rounds;
    } else {
      if (!working.measurements_per_round)
        throw std::invalid_argument(
            where + ": its rounds differ in width, so the dem needs "
                    "measurements_per_round to name the typical round's");
      ctx.spr = static_cast<uint32_t>(*working.measurements_per_round);
      ctx.num_measurements = d_mat.num_cols();
    }
    prepared_chunks.emplace(std::move(working));
  } else {
    if (cfg.node_params.contains("measurement_frame_lengths_file")) {
      flat_frames = detail::read_measurement_frame_lengths(
          cfg.node_params.get<std::string>("measurement_frame_lengths_file"));
      std::size_t width = 0;
      for (const auto frame : flat_frames)
        width += frame;
      using index_type = sparse_binary_matrix::index_type;
      if (width > std::numeric_limits<index_type>::max() ||
          required_width(cfg.d_sparse, "D") > width)
        throw std::invalid_argument(
            where + ": measurement frames cannot describe D columns");
      d_mat = sparse_binary_matrix::from_nested_csr(
                  static_cast<index_type>(cfg.d_sparse.size()),
                  static_cast<index_type>(width), cfg.d_sparse)
                  .canonicalize();
    } else {
      d_mat = make_csr(cfg.d_sparse, "D");
    }
    if (dem_from_text) {
      // The text carries no measurement map, so D stays the node's.
      auto parsed = dem_from_stim_text(cfg.stim_dem);
      o_mat = sparse_binary_matrix(parsed.observables_flips_matrix,
                                   sparse_binary_matrix_layout::csr)
                  .canonicalize();
      closed_dem =
          std::make_shared<const detector_error_model>(std::move(parsed));
    } else {
      o_mat = make_csr(cfg.o_sparse, "O");
    }
    // Flat matrices say nothing about round structure, so one measurement is
    // one "round" unless the node states otherwise. Either way the window
    // covers the whole matrix; see make_window_node().
    ctx.spr = static_cast<uint32_t>(
        cfg.node_params.get<std::size_t>("num_syndromes_per_round", 1));
    if (ctx.spr == 0)
      throw std::invalid_argument(where + ": num_syndromes_per_round is zero");
    if (cfg.node_params.contains("measurement_frame_lengths_file")) {
      if (flat_frames.size() > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument(where + ": too many measurement frames");
      ctx.dem_rounds = static_cast<uint32_t>(flat_frames.size());
    } else {
      if (d_mat.num_cols() % ctx.spr != 0)
        throw std::invalid_argument(
            where + ": num_syndromes_per_round " + std::to_string(ctx.spr) +
            " does not divide the " + std::to_string(d_mat.num_cols()) +
            " measurement columns of D");
      ctx.dem_rounds = static_cast<uint32_t>(d_mat.num_cols()) / ctx.spr;
    }
  }

  ctx.d = std::make_shared<sparse_binary_matrix>(std::move(d_mat));
  ctx.o = std::make_shared<sparse_binary_matrix>(std::move(o_mat));
  ctx.closed_dem = closed_dem;
  // Resolve H once, from whichever form described this node, so a kind that
  // needs it does not have to know which that was. CSR: its rows are the
  // detectors `d` produces.
  if (closed_dem)
    ctx.h = std::make_shared<const sparse_binary_matrix>(
        sparse_binary_matrix(closed_dem->detector_error_matrix,
                             sparse_binary_matrix_layout::csr)
            .canonicalize());
  else if (!ctx.h && !native_streaming_chunks && !cfg.h_sparse.empty())
    ctx.h = std::make_shared<const sparse_binary_matrix>(
        make_csr(cfg.h_sparse, "H"));
  if (ctx.h && ctx.h->num_rows() != ctx.d->num_rows())
    throw std::invalid_argument(
        where + ": H has " + std::to_string(ctx.h->num_rows()) +
        " detector rows but D produces " + std::to_string(ctx.d->num_rows()));

  if (!kind.requires_decoder) {
    if (cfg.decoder_instance || !cfg.decoder_type.empty())
      throw std::invalid_argument(where + " of kind '" + kind.name +
                                  "' takes no decoder");
    return ctx;
  }
  if (cfg.decoder_instance) {
    if (!cfg.stim_dem.empty())
      throw std::invalid_argument(
          where + " supplies both stim_dem and a built decoder; the text is "
                  "only used to build one");
    ctx.dec = std::move(cfg.decoder_instance);
  } else if (!cfg.stim_dem.empty() && !dem_from_text) {
    if (cfg.decoder_type.empty())
      throw std::invalid_argument(where + " of kind '" + kind.name +
                                  "' needs an inner decoder name");
    // The text is the decoder's whole model, including the observable map and
    // the error rates make_pcm_decoder derives from it, so the chunk DEM's
    // defaults are deliberately not merged in: they index a different fault
    // column space and would be silently wrong.
    ctx.dec = get_decoder(cfg.decoder_type,
                          decoder_init::from_stim_dem(cfg.stim_dem, *ctx.d),
                          decoder_output, cfg.params);
    // Only a decoder that projects to observables itself can be driven this
    // way: any other returns an error pattern indexed in the text's mechanism
    // space, which this node's O and H do not share.
    if (ctx.dec->get_result_type() != decode_result_type::observables)
      throw std::invalid_argument(
          where +
          ": stim_dem needs an inner decoder that projects to "
          "observables itself; '" +
          cfg.decoder_type +
          "' returns an error pattern, which is indexed in the text's fault "
          "columns rather than this node's");
    if (ctx.dec->get_num_observables() != ctx.o->num_rows())
      throw std::invalid_argument(
          where + ": stim_dem declares " +
          std::to_string(ctx.dec->get_num_observables()) +
          " observables but this node's O has " +
          std::to_string(ctx.o->num_rows()) + " rows");
    if (ctx.dec->get_syndrome_size() != ctx.d->num_rows())
      throw std::invalid_argument(where + ": stim_dem declares " +
                                  std::to_string(ctx.dec->get_syndrome_size()) +
                                  " detectors but this node's D produces " +
                                  std::to_string(ctx.d->num_rows()));
  } else {
    if (cfg.decoder_type.empty())
      throw std::invalid_argument(where + " of kind '" + kind.name +
                                  "' needs an inner decoder name");
    if (!closed_dem && !closed_model && !native_chunks)
      throw std::invalid_argument(
          where +
          " has flat matrices, which cannot build a decoder (H and the error "
          "rates are not recoverable from D and O); supply a built decoder");
    if (!decoder_takes_observables && cfg.params.contains("O"))
      throw std::invalid_argument(
          where + " of kind '" + kind.name +
          "' handles O at the graph level, so its inner decoder must not be "
          "given one");
    auto inputs = [&] {
      // Native consumers need the authoritative recipe to preserve streaming
      // phase/FINAL semantics, not just its finite-window equivalent matrices.
      // Match the standalone decoder configuration's model-source policy.
      if (native_chunks) {
        auto native =
            decoder_init::from_dem_chunks(std::move(*prepared_chunks), *ctx.d);
        return decoder_takes_observables ? std::move(native)
                                         : native.without_observables();
      }
      if (closed_model)
        return decoder_takes_observables ? std::move(*closed_model)
                                         : closed_model->without_observables();
      return decoder_takes_observables
                 ? decoder_init(*closed_dem, *ctx.d)
                 : decoder_init(*ctx.h, std::nullopt, closed_dem->error_rates,
                                *ctx.d, closed_dem->error_ids);
    }();
    ctx.dec = get_decoder(cfg.decoder_type, std::move(inputs), decoder_output,
                          cfg.params);
  }
  return ctx;
}

} // namespace

// ---------------------------------------------------------------------------
// Pattern lowering
// ---------------------------------------------------------------------------
//
// A pattern is a higher-level description written where a node would be and
// rewritten into plain nodes and edges before the ordinary build.

namespace {

/// A spec for one lowered ensemble. Consumed by `wire_patterns` below.
struct ensemble_wiring {
  struct member {
    std::vector<std::string> nodes; ///< prefixed ids, the push tail excluded
    std::string push;               ///< the push tail's id, or empty
  };
  std::string id, fan, join;
  std::vector<member> members;
  /// "<node id>.<output>" of every member answer (an edge reaching `output`)
  /// and of every member node's `output`: once built, they size the join.
  std::vector<std::pair<std::string, std::string>> answers, node_outputs;
};

/// Lower one ensemble pattern `cfg` (id `E`) into `E.fanout`, the prefixed
/// member nodes (`E.m<i>.<id>`), a `candidate_push` tail per member whose
/// edges reach `output`, and `E.join`; the lowered nodes are appended to `out`
/// in topological order and the edges rewritten/added in `edges`.
ensemble_wiring lower_ensemble(task_graph_node_config cfg,
                               std::vector<task_graph_node_config> &out,
                               std::vector<task_graph_edge> &edges) {
  ensemble_wiring wiring;
  const std::string id = wiring.id = cfg.id;
  const std::string what = "from_topology: ensemble '" + id + "'";
  if (id.empty())
    throw std::invalid_argument("from_topology: every node needs an id");
  if (!cfg.ensemble || cfg.ensemble->members.empty())
    throw std::invalid_argument(what + " has no members");
  auto spec = std::move(*cfg.ensemble);
  if (spec.join_strategy.empty())
    throw std::invalid_argument(what + " names no join_strategy");
  const std::string fan = wiring.fan = id + ".fanout",
                    join = wiring.join = id + ".join";

  // The outer edges: exactly one into `input`, any number out of `output`.
  // The fan-out takes its data type from whatever that one edge carries.
  std::size_t inputs_seen = 0;
  for (auto &e : edges) {
    if (e.to_node == id) {
      if (e.to_input != "input")
        throw std::invalid_argument(what + " has no input '" + e.to_input +
                                    "'");
      e.to_node = fan;
      ++inputs_seen;
    }
    if (e.from_node == id) {
      if (e.from_output != "output")
        throw std::invalid_argument(what + " has no output '" + e.from_output +
                                    "'");
      e.from_node = join;
    }
  }
  if (inputs_seen != 1)
    throw std::invalid_argument(what + " needs exactly one edge into 'input'");

  task_graph_node_config fan_cfg;
  fan_cfg.id = fan;
  fan_cfg.kind = "ensemble_fanout";
  fan_cfg.node_params.insert("strategy", spec.join_strategy);
  fan_cfg.node_params.insert("strategy_params", spec.join_params);
  out.push_back(std::move(fan_cfg));

  for (std::size_t i = 0; i < spec.members.size(); ++i) {
    auto &m = spec.members[i];
    ensemble_wiring::member mw;
    const std::string prefix = id + ".m" + std::to_string(i) + ".";
    const std::string member = what + " member " + std::to_string(i);
    if (m.nodes.empty())
      throw std::invalid_argument(member + " has no nodes");
    for (auto &n : m.nodes) {
      // Member nodes are not lowered: an ensemble does not nest yet, and
      // parallel_window's ingest must be fed by measurements alone, never by
      // a fan-out.
      if (find_node_pattern(n.kind))
        throw std::invalid_argument(
            member + " has " + find_task_graph_node_kind(n.kind)->name + " '" +
            n.id + "', which expands only as a node of the graph");
      if (n.id.empty())
        throw std::invalid_argument(member + " has a node without an id");
      n.id = prefix + n.id;
      mw.nodes.push_back(n.id);
      wiring.node_outputs.emplace_back(n.id, "output");
    }

    auto member_edges = std::move(m.edges);
    if (member_edges.empty())
      throw std::invalid_argument(member + " has no edges; name its data flow "
                                           "from 'input' and, unless its nodes "
                                           "push candidates, to 'output'");

    const std::string push = prefix + "push";
    bool reaches_output = false;
    for (auto &e : member_edges) {
      if (e.from_node == "input") {
        if (e.from_output != "output")
          throw std::invalid_argument(member + ": the ensemble input has only "
                                               "output 'output'");
        e.from_node = fan;
      } else {
        e.from_node = prefix + e.from_node;
      }
      if (e.to_node == "output") {
        if (reaches_output)
          throw std::invalid_argument(member + " reaches 'output' twice");
        reaches_output = true;
        wiring.answers.emplace_back(e.from_node, e.from_output);
        e.to_node = push;
        e.to_input = "input";
      } else {
        e.to_node = prefix + e.to_node;
      }
    }

    for (auto &n : m.nodes)
      out.push_back(std::move(n));
    if (reaches_output) {
      task_graph_node_config push_cfg;
      push_cfg.id = mw.push = push;
      push_cfg.kind = "candidate_push";
      out.push_back(std::move(push_cfg));
    }
    edges.insert(edges.end(), member_edges.begin(), member_edges.end());
    wiring.members.push_back(std::move(mw));
  }

  task_graph_node_config join_cfg;
  join_cfg.id = join;
  join_cfg.kind = "ensemble_join";
  out.push_back(std::move(join_cfg));
  edges.push_back({fan, "selection", join, "selection"});
  return wiring;
}

/// Rewrite every node of a pattern kind in `nodes` into plain nodes, in
/// place, so the result is in topological order whenever the input was.
/// Returns the wiring each pattern asks for once its nodes are built. The
/// caller holds the registry lock, which keeps each lowering registered
/// while it runs.
std::vector<node_pattern::wiring>
lower_patterns(std::vector<task_graph_node_config> &nodes,
               std::vector<task_graph_edge> &edges) {
  std::vector<node_pattern::wiring> wirings;
  std::vector<task_graph_node_config> lowered;
  if (std::none_of(nodes.begin(), nodes.end(), [](const auto &cfg) {
        return find_node_pattern(cfg.kind) != nullptr;
      }))
    return wirings;
  // A lone pattern gets the single-node wiring before it stops being one
  // node.
  if (nodes.size() == 1 && edges.empty())
    edges = {{"measurements", "output", nodes[0].id, "input"},
             {nodes[0].id, "output", "output", "input"}};
  lowered.reserve(nodes.size());
  for (auto &cfg : nodes) {
    const node_pattern *pattern = find_node_pattern(cfg.kind);
    // A pattern's nodes take its id as their prefix, so a reserved one is
    // named before lowering hides it.
    if (pattern &&
        (cfg.id == "measurements" || cfg.id == "dets" || cfg.id == "output"))
      throw std::invalid_argument("from_topology: node id '" + cfg.id +
                                  "' is reserved for a synthetic endpoint");
    if (!pattern)
      lowered.push_back(std::move(cfg));
    else if (auto wire = pattern->lower(std::move(cfg), lowered, edges))
      wirings.push_back(std::move(wire));
  } // end - for(cfg)
  nodes = std::move(lowered);
  return wirings;
} // end - lower_patterns()

/// The static width of a node's `logical_outcome` output, when it has one.
std::optional<std::size_t>
output_width(const std::pair<std::string, std::string> &ref,
             const std::vector<std::string> &ids,
             const std::vector<std::unique_ptr<task_graph_node>> &built) {
  const auto it = std::find(ids.begin(), ids.end(), ref.first);
  if (it == ids.end())
    return std::nullopt;
  const auto &node = *built[static_cast<std::size_t>(it - ids.begin())];
  const auto outs = node.outputs();
  const auto slot = std::find(outs.begin(), outs.end(), ref.second);
  if (slot == outs.end())
    return std::nullopt;
  const auto index = static_cast<std::size_t>(slot - outs.begin());
  if (node.output_type(index) != logical_outcome_type)
    return std::nullopt;
  return node.output_value_size(index);
}

/// The join's width: every member answer of known width, which must agree,
/// else the first member node `output` of known width. Unset when nothing is
/// known, which a streaming join reports in its own terms.
std::optional<std::size_t>
join_width(const ensemble_wiring &w, const std::vector<std::string> &ids,
           const std::vector<std::unique_ptr<task_graph_node>> &built) {
  std::optional<std::size_t> width;
  std::string first;
  for (const auto &ref : w.answers) {
    const auto this_width = output_width(ref, ids, built);
    if (!this_width)
      continue;
    const auto name = ref.first + "." + ref.second;
    if (width && *width != *this_width)
      throw std::invalid_argument(
          "from_topology: ensemble '" + w.id +
          "' members answer with different numbers of observables: '" + first +
          "' has " + std::to_string(*width) + ", '" + name + "' has " +
          std::to_string(*this_width));
    if (!width) {
      width = this_width;
      first = name;
    }
  }
  if (width)
    return width;
  for (const auto &ref : w.node_outputs)
    if (const auto node_width = output_width(ref, ids, built))
      return node_width;
  return std::nullopt;
}

/// The second step: with the nodes built, wire every member input that
/// accepts a candidate sink to the fan-out's sink and every one that accepts
/// a cancellation token to its token, whatever the ports are called; then
/// order the join after every such producer through the producers' implicit
/// `done` outputs, rebuilding the join with that many `done_<i>` inputs and
/// its width. Handle edges go in front of the data edges, so a streaming
/// member holds the run's handles before the window that fires it.
void wire_patterns(const std::vector<ensemble_wiring> &wirings,
                   const std::vector<std::string> &ids,
                   std::vector<std::unique_ptr<task_graph_node>> &built,
                   std::vector<task_graph_edge> &edges) {
  constexpr auto sink_type = edge_value_type::of<candidate_sink>();
  constexpr auto token_type = edge_value_type::of<cancellation_token>();
  const auto index_of = [&](const std::string &id) {
    return static_cast<std::size_t>(std::find(ids.begin(), ids.end(), id) -
                                    ids.begin());
  };
  std::vector<task_graph_edge> handles;
  for (const auto &w : wirings) {
    std::vector<std::string> producers;
    for (std::size_t i = 0; i < w.members.size(); ++i) {
      const auto &m = w.members[i];
      const auto before = producers.size();
      auto wire = [&](const std::string &id) {
        const auto &node = *built[index_of(id)];
        const auto ins = node.inputs();
        for (std::size_t slot = 0; slot < ins.size(); ++slot) {
          if (node.accepts_input_type(slot, sink_type)) {
            handles.push_back({w.fan, "sink", id, ins[slot]});
            producers.push_back(id);
          } else if (node.accepts_input_type(slot, token_type)) {
            handles.push_back({w.fan, "token", id, ins[slot]});
          }
        }
      };
      for (const auto &id : m.nodes)
        wire(id);
      if (producers.size() > before && !m.push.empty())
        throw std::invalid_argument(
            "from_topology: ensemble '" + w.id + "' member " +
            std::to_string(i) + ": node '" + producers.back() +
            "' pushes its own candidates, so the member must not also reach "
            "'output'");
      if (!m.push.empty())
        wire(m.push);
      if (producers.size() == before)
        throw std::invalid_argument(
            "from_topology: ensemble '" + w.id + "' member " +
            std::to_string(i) +
            " produces no candidates: no input accepts a candidate sink, and "
            "no edge reaches 'output'");
    }
    // The join follows every producer; built again now that their number and
    // the members' widths are known.
    task_graph_node_config join_cfg;
    join_cfg.id = w.join;
    if (const auto width = join_width(w, ids, built))
      join_cfg.node_params.insert("num_observables", *width);
    join_cfg.node_params.insert("done_inputs", producers.size());
    for (std::size_t k = 0; k < producers.size(); ++k)
      edges.push_back(
          {producers[k], "done", w.join, "done_" + std::to_string(k)});
    node_build_context ctx;
    ctx.id = w.join;
    ctx.node_params = &join_cfg.node_params;
    built[index_of(w.join)] = (*find_node_factory("ensemble_join"))(ctx);
  }
  edges.insert(edges.begin(), handles.begin(), handles.end());
}

// Its members and join live in the config's `ensemble` field rather than
// its parameters, so the kind registers none.
const bool ensemble_registered = [] {
  task_graph_node_kind_spec spec;
  node_pattern pattern;
  spec.name = "ensemble";
  spec.requires_decoder = spec.requires_dem = false;
  pattern.lower = [](task_graph_node_config cfg,
                     std::vector<task_graph_node_config> &out,
                     std::vector<task_graph_edge> &edges) {
    return [w = lower_ensemble(std::move(cfg), out, edges)](
               const std::vector<std::string> &ids,
               std::vector<std::unique_ptr<task_graph_node>> &built,
               std::vector<task_graph_edge> &edges) {
      wire_patterns({w}, ids, built, edges);
    };
  };
  register_pattern_kind(std::move(spec), {}, std::move(pattern));
  return true;
}();

/// The windows a windowed topology's nodes read: one template per ingest
/// node and every variant of every layer, built once for the graph as
/// validation checks them. Nodes keep shared handles to what they read, so
/// the store need not outlive the build.
struct graph_windows {
  data_artifact_store store;
  /// By ingest or logical_readout node.
  std::map<std::string, std::shared_ptr<const experiment_template>> templates;
  /// By decode_window node: the ingest node it reads, and its layer.
  std::map<std::string, std::pair<std::string, window_request>> layers;
  /// By decode_window node: its receives' guarantees, by receive index.
  std::map<std::string, std::vector<std::optional<std::int64_t>>> guarantees;
};

// Record in @p windows which template and layer each node reads, from
// @p layers, each ingest node's, as validate_window_topology() resolved
// them. It checked every ingest node has a template, and built them and the
// layers' windows into the store. Every other kind that takes its template
// (a logical_readout node) gets it too, if it has dem_chunks.
void record_graph_windows(
    const std::vector<task_graph_node_config> &nodes,
    const std::vector<task_graph_edge> &edges,
    const std::map<std::string, std::vector<window_layer>> &layers,
    graph_windows &windows) {
  for (const auto &cfg : nodes) {
    const auto *kind = find_task_graph_node_kind(cfg.kind);
    if (kind && kind->takes_template && cfg.dem)
      windows.templates[cfg.id] = windows.store.add_template(*cfg.dem);
  }
  for (const auto &[ingest, ingest_layers] : layers) {
    // Ingest numbers its publications from its layers' first window.
    auto base = std::numeric_limits<std::int64_t>::max();
    const auto layer_of = [&](const std::string &node) {
      const auto it = std::find_if(
          ingest_layers.begin(), ingest_layers.end(),
          [&](const window_layer &layer) { return layer.node == node; });
      return it == ingest_layers.end() ? nullptr : &*it;
    };
    for (const auto &layer : ingest_layers) {
      windows.layers[layer.node] = {ingest, layer.request};
      base = std::min(base, window_instances(layer.request, 0).begin);
    }
    // A send between two of its layers, into receive_i; validation has
    // checked the receive names.
    for (const auto &e : edges) {
      const auto *to = layer_of(e.to_node);
      const auto *from = layer_of(e.from_node);
      if (!to || !from || e.to_input.rfind("receive_", 0) != 0)
        continue;
      const auto receive = std::stoul(e.to_input.substr(8));
      auto &guarantees = windows.guarantees[e.to_node];
      if (guarantees.size() <= receive)
        guarantees.resize(receive + 1);
      guarantees[receive] = first_guaranteed_receive(to->request, from->request,
                                                     e.index_offset, base);
    }
  } // end - for(ingest)
} // end - record_graph_windows()

// Give a windowed node what its builder reads: an ingest node its template
// and layers (a logical_readout node its template), a decode_window node the
// store, its ingest node's template, its layer and its inner decoder, which
// it builds per window variant.
void attach_windows(const task_graph_node_config &cfg,
                    const graph_windows &windows, node_build_context &ctx) {
  if (const auto t = windows.templates.find(cfg.id);
      t != windows.templates.end()) {
    ctx.store = &windows.store;
    ctx.context = t->second;
    ctx.windows = cfg.windows;
  } else if (const auto l = windows.layers.find(cfg.id);
             l != windows.layers.end()) {
    ctx.store = &windows.store;
    ctx.context = windows.templates.at(l->second.first);
    ctx.layer = l->second.second;
    if (const auto g = windows.guarantees.find(cfg.id);
        g != windows.guarantees.end())
      ctx.guaranteed_receives = g->second;
    ctx.decoder_type = cfg.decoder_type;
    ctx.decoder_params = cfg.params;
  }
}

} // namespace

std::unique_ptr<decoding_task_graph>
decoding_task_graph::assemble(std::unique_ptr<impl> i,
                              task_graph_options options) {
  for (std::size_t n = 0; n < i->nodes.size(); ++n)
    require_registered_port_types(*i->nodes[n], i->node_ids[n]);
  i->compile_wires();
  // from_topology() has sized a windowed graph's queue; 0 left here means
  // the default.
  const std::size_t queue_capacity = options.async_queue_capacity != 0
                                         ? options.async_queue_capacity
                                         : default_async_queue_capacity;
  if (options.async_streaming) {
    std::size_t pooled_fires = 0;
    bool indexed = false;
    std::size_t fire_slots = 0;
    // Fires that may run at once: every copy of a pooled node, and of an
    // indexed one even when it has one, since records pipeline.
    for (const auto &entry : i->streaming_nodes) {
      if (entry.replicas.size() > 1 || !entry.indexed.empty())
        pooled_fires += entry.replicas.size();
      indexed = indexed || !entry.indexed.empty();
    }
    i->prepare_async_streaming(queue_capacity, i->n_round,
                               options.async_coordinator_cpu,
                               options.async_spin_pause_iters);
    i->async_streaming.enabled = true;
    // Worker settings apply to asynchronous graphs only: the pool's owned
    // threads run fires there, and the coordinator is the calling thread.
    if (options.async_num_workers) {
      if (*options.async_num_workers == 0)
        throw std::invalid_argument(
            "task_graph_options: async_num_workers must be at least 1");
      if (*options.async_num_workers > max_async_num_workers)
        throw std::invalid_argument(
            "task_graph_options: async_num_workers must be at most " +
            std::to_string(max_async_num_workers));
      i->pool_width = *options.async_num_workers;
    } else if (indexed) {
      // Indexed fires leave one worker for other events: one more than the
      // fires.
      i->pool_width =
          std::max(i->pool_width,
                   std::min<std::size_t>(
                       pooled_fires + 1,
                       std::max(1u, std::thread::hardware_concurrency())));
    }
    // The coordinator spins, so a worker on its core is an error; two
    // workers on one core can be deliberate, so that is a warning.
    for (std::size_t a = 0; a < options.async_worker_cpus.size(); ++a) {
      const int cpu = options.async_worker_cpus[a];
      if (cpu == options.async_coordinator_cpu)
        throw std::invalid_argument(
            "task_graph_options: async_worker_cpus includes CPU " +
            std::to_string(cpu) + ", which async_coordinator_cpu uses");
      for (std::size_t b = 0; b < a; ++b)
        if (options.async_worker_cpus[b] == cpu) {
          CUDA_QEC_WARN("task graph: async_worker_cpus lists CPU {} twice",
                        cpu);
          break;
        }
    }
    i->pool_worker_cpus.assign(options.async_worker_cpus.begin(),
                               options.async_worker_cpus.end());
    if (!i->pool_worker_cpus.empty() &&
        i->pool_worker_cpus.size() < i->pool_width) {
      CUDA_QEC_WARN("task graph: {} async_worker_cpus for {} workers; the "
                    "pool is reduced to one worker per CPU",
                    i->pool_worker_cpus.size(), i->pool_width);
      i->pool_width = i->pool_worker_cpus.size();
    }
    // Indexed fires leave one worker for other events.
    fire_slots =
        indexed && i->pool_width > 1 ? i->pool_width - 1 : i->pool_width;
    if (pooled_fires > fire_slots)
      CUDA_QEC_WARN("task graph: {} node copies may fire at once but {} "
                    "async workers{}; "
                    "some copies can never run concurrently",
                    pooled_fires, i->pool_width,
                    indexed ? ", one kept for other events" : "");
  }
  // Built once, after the options it depends on have been validated. The
  // parked coordinator cannot start a session before assembly returns. An
  // asynchronous graph's queue holds enqueues, which are cheap; its record
  // contexts, each with an event store and join-table share, are fewer.
  if (i->nodes.size() > 1 || !i->streaming_nodes.empty())
    i->prepare_event_runtime(
        options.async_streaming
            ? std::min(queue_capacity, async_record_contexts)
            : 1,
        /*dispatcher_thread=*/options.async_streaming);
  return std::unique_ptr<decoding_task_graph>(
      new decoding_task_graph(std::move(i)));
}

// Each ingest node's windows are scheduled apart. A node's copies share one
// core: the bulk variant has a decoder per copy, and every prefix or
// terminal variant one, which a single window of the shot uses; copies are
// built only for an asynchronous graph. Validation built every variant into
// the store, which hashes each.
window_schedule describe_schedule(std::vector<task_graph_node_config> nodes,
                                  std::vector<task_graph_edge> edges,
                                  const task_graph_options &options,
                                  std::size_t num_rounds) {
  auto kind_lock = lock_node_kind_registry();
  data_artifact_store store;
  window_schedule out;
  out.num_rounds = num_rounds;
  lower_patterns(nodes, edges);
  // The layout reads parameters with their defaults filled, as built.
  for (auto &cfg : nodes)
    if (const auto *kind = find_task_graph_node_kind(cfg.kind))
      if (const auto *schema = decoding::config::find_decoder_schema(
              task_graph_node_schema_name(kind->name)))
        decoding::config::materialize_default_args(*schema, cfg.node_params);
  for (const auto &[ingest, layers] :
       validate_window_topology(nodes, edges, store)) {
    const auto is_layer = [&](const std::string &node) {
      return std::any_of(
          layers.begin(), layers.end(),
          [&](const window_layer &layer) { return layer.node == node; });
    };
    const auto ingest_cfg =
        std::find_if(nodes.begin(), nodes.end(),
                     [&](const auto &cfg) { return cfg.id == ingest; });
    std::vector<task_graph_edge> sends;
    for (const auto &e : edges)
      if (is_layer(e.from_node) && is_layer(e.to_node))
        sends.push_back(e);
    const auto context = store.add_template(*ingest_cfg->dem);
    const auto layer_of = [&](const std::string &node) -> const auto & {
      return std::find_if(
                 layers.begin(), layers.end(),
                 [&](const window_layer &layer) { return layer.node == node; })
          ->request;
    };
    auto schedule = schedule_windows(context, layers, sends, num_rounds);
    out.templates[ingest] = store.template_sha256(*context);
    out.unfinalized_rows[ingest] = unfinalized_rows(*context, layers, schedule);
    for (auto &window : schedule.windows) {
      const auto node =
          std::find_if(nodes.begin(), nodes.end(),
                       [&](const auto &cfg) { return cfg.id == window.node; });
      const bool counted = std::any_of(out.decoders.begin(), out.decoders.end(),
                                       [&](const variant_decoders &d) {
                                         return d.node == window.node &&
                                                d.variant == window.variant;
                                       });
      if (!counted)
        out.decoders.push_back(
            {window.node, window.variant,
             options.async_streaming && window.variant.bulk()
                 ? node->max_in_flight
                 : std::size_t{1},
             store.window_sha256(*context, layer_of(window.node),
                                 window.variant)});
      out.windows.push_back(std::move(window));
    }
  } // end - for(ingest, layers)
  std::sort(out.decoders.begin(), out.decoders.end(),
            [](const auto &a, const auto &b) {
              return std::tie(a.node, a.variant) < std::tie(b.node, b.variant);
            });
  return out;
} // end - describe_schedule()

namespace experimental {

namespace {

// A map's rows as the inputs each output is the parity of.
void parities(const affine_map &map, std::size_t num_outputs,
              std::vector<std::vector<std::uint32_t>> &rows,
              std::vector<std::uint8_t> &constants) {
  const auto columns = map.matrix.to_nested_csc();
  rows.assign(num_outputs, {});
  for (std::size_t c = 0; c < columns.size(); ++c)
    for (const auto r : columns[c])
      if (r < num_outputs)
        rows[r].push_back(static_cast<std::uint32_t>(c));
  constants.assign(map.offset.begin(), map.offset.begin() + num_outputs);
}

} // namespace

// The schedule is describe_schedule()'s; each of its windows is built as a
// decode_window node builds it. One more window, which commits every round
// and merges no columns, gives the shot the others are numbered in.
window_export export_windows(std::vector<task_graph_node_config> nodes,
                             std::vector<task_graph_edge> edges,
                             std::size_t num_rounds) {
  auto kind_lock = lock_node_kind_registry();
  data_artifact_store store;
  window_export out;
  out.num_rounds = num_rounds;
  lower_patterns(nodes, edges);
  for (auto &cfg : nodes)
    if (const auto *kind = find_task_graph_node_kind(cfg.kind))
      if (const auto *schema = decoding::config::find_decoder_schema(
              task_graph_node_schema_name(kind->name)))
        decoding::config::materialize_default_args(*schema, cfg.node_params);
  const auto topology = validate_window_topology(nodes, edges, store);
  if (topology.size() != 1)
    throw std::invalid_argument(
        "export_windows: the topology needs exactly one ingest node with "
        "windows, not " +
        std::to_string(topology.size()));
  const auto &[ingest, layers] = *topology.begin();
  const auto ingest_cfg =
      std::find_if(nodes.begin(), nodes.end(),
                   [&](const auto &cfg) { return cfg.id == ingest; });
  const auto context = store.add_template(*ingest_cfg->dem);
  const auto &t = *context;
  const auto is_layer = [&](const std::string &node) {
    return std::any_of(
        layers.begin(), layers.end(),
        [&](const window_layer &layer) { return layer.node == node; });
  };
  std::vector<task_graph_edge> sends;
  for (const auto &e : edges)
    if (is_layer(e.from_node) && is_layer(e.to_node))
      sends.push_back(e);

  // The shot.
  window_request whole;
  whole.period = static_cast<std::int64_t>(num_rounds);
  whole.commit = round_range{0, static_cast<std::int64_t>(num_rounds)};
  whole.input.disposition = port_disposition::closed;
  whole.output.disposition = port_disposition::closed;
  const auto shot =
      window_from_dem_chunks(context, whole, 0, num_rounds, /*with_m2o=*/true);
  out.num_detectors = t.row_offset(num_rounds, num_rounds);
  out.num_faults = t.column_offset(num_rounds, num_rounds);
  out.num_measurements = shot.num_measurements;
  out.num_observables = t.num_observables();
  if (shot.num_own_rows != out.num_detectors ||
      shot.num_fault_columns != out.num_faults)
    throw std::runtime_error("export_windows: the window over the whole "
                             "shot does not hold every row and fault");
  parities(shot.m2d, out.num_detectors, out.detector_measurements,
           out.detector_constants);
  parities(*shot.m2o, out.num_observables, out.observable_measurements,
           out.observable_constants);
  out.fault_detectors = shot.model.h.to_nested_csc();
  out.fault_observables = shot.model.o.to_nested_csc();
  out.fault_priors = shot.model.priors;

  for (const auto &s :
       schedule_windows(context, layers, sends, num_rounds).windows) {
    const auto &request =
        std::find_if(layers.begin(), layers.end(), [&](const auto &layer) {
          return layer.node == s.node;
        })->request;
    const auto w = window_from_dem_chunks(context, request, s.k, num_rounds);
    exported_window x;
    x.node = s.node;
    x.k = s.k;
    x.first_round = w.rounds.begin;
    x.end_round = w.rounds.end;
    x.first_commit_round = w.commit.begin;
    x.end_commit_round = w.commit.end;
    x.checks = w.model.h.to_nested_csc();
    x.observables = w.model.o.to_nested_csc();
    x.priors = w.model.priors;
    const auto first_row = t.row_offset(w.rounds.begin, num_rounds);
    for (std::size_t i = 0; i < w.num_own_rows; ++i)
      x.detectors.push_back(first_row + i);
    if (!w.output.imports.empty())
      for (auto i = t.row_offset(w.output.imports.begin, num_rounds);
           i < t.row_offset(w.output.imports.end, num_rounds); ++i)
        x.detectors.push_back(i);
    const auto first_column = t.column_offset(w.rounds.begin, num_rounds);
    for (const auto &group : w.fault_column_sources) {
      auto &faults = x.faults.emplace_back();
      for (const auto j : group)
        faults.push_back(first_column + j);
    }
    x.num_fault_columns = w.num_fault_columns;
    x.num_virtual_outcome_columns = w.num_virtual_outcome_columns;
    x.num_crossing_columns = w.num_crossing_columns;
    x.num_logical_error_columns = w.num_logical_error_columns;
    x.first_commit_column = w.commit_columns.begin;
    x.end_commit_column = w.commit_columns.end;
    if (w.rounds.begin > 0) {
      x.first_crossing_fault = t.column_offset(w.rounds.begin - 1, num_rounds);
      x.end_crossing_fault = first_column;
    }
    for (const auto &d : s.inputs)
      x.inputs.push_back({d.from_node, d.k, d.to_input, d.exists});
    out.windows.push_back(std::move(x));
  } // end - for(s)
  return out;
} // end - export_windows()

} // namespace experimental

std::unique_ptr<decoding_task_graph>
decoding_task_graph::from_topology(std::vector<task_graph_node_config> nodes,
                                   std::vector<task_graph_edge> edges,
                                   task_graph_options options) {
  // Keep every plugin-owned callback and node vtable below mapped through
  // factory dispatch and wire compilation. Unregister waits for this guard.
  auto kind_lock = lock_node_kind_registry();
  if (nodes.empty())
    throw std::invalid_argument("from_topology: at least one node is required");
  const auto patterns = lower_patterns(nodes, edges);

  // Inferred below, once the node exists: the sink edge has to name the node's
  // first output, and only a built node knows what that is called.  A kind
  // whose slot 0 is not the conventional "output" -- a `predecoder`'s `pre_L`
  // -- would otherwise have no single-node form at all.
  const bool infer_edges = edges.empty();
  if (infer_edges && nodes.size() != 1)
    throw std::invalid_argument(
        "from_topology: edges are required for a graph with " +
        std::to_string(nodes.size()) +
        " nodes; they are inferred only for a single node");
  // Every node's id, kind and parameters are checked before the windowed
  // layout, which reads them, and that is checked whole before any node is
  // built, so a mistake in it is reported as itself.
  std::unordered_set<std::string> seen_ids;
  for (auto &cfg : nodes) {
    if (cfg.id.empty())
      throw std::invalid_argument("from_topology: every node needs an id");
    if (cfg.id == "measurements" || cfg.id == "dets" || cfg.id == "output")
      throw std::invalid_argument("from_topology: node id '" + cfg.id +
                                  "' is reserved for a synthetic endpoint");
    if (!seen_ids.insert(cfg.id).second)
      throw std::invalid_argument("from_topology: duplicate node id '" +
                                  cfg.id + "'");
    const auto *kind = find_task_graph_node_kind(cfg.kind);
    if (!kind)
      throw std::invalid_argument("from_topology: node '" + cfg.id +
                                  "' has unregistered kind '" + cfg.kind + "'");
    if (!find_node_factory(cfg.kind))
      throw std::invalid_argument("from_topology: node kind '" + kind->name +
                                  "' is registered but has no builder");

    const auto *schema = decoding::config::find_decoder_schema(
        task_graph_node_schema_name(kind->name));
    if (!schema)
      throw std::logic_error("from_topology: node kind '" + kind->name +
                             "' is registered without a parameter schema");
    decoding::config::materialize_default_args(*schema, cfg.node_params);
    decoding::config::validate_custom_args(*schema, cfg.node_params,
                                           "from_topology: node '" + cfg.id +
                                               "' parameters");
    if (cfg.max_in_flight == 0)
      throw std::invalid_argument("from_topology: node '" + cfg.id +
                                  "' has max_in_flight 0");
    if (cfg.max_in_flight > 1 && cfg.decoder_instance)
      throw std::invalid_argument(
          "from_topology: node '" + cfg.id +
          "' runs as a fire pool, so each copy needs its own inner decoder; "
          "give decoder_type instead of a built decoder");
  } // end - for(cfg)
  graph_windows windows;
  if (!infer_edges)
    record_graph_windows(nodes, edges,
                         validate_window_topology(nodes, edges, windows.store),
                         windows);

  auto i = std::make_unique<impl>();
  for (auto &cfg : nodes) {
    const auto *kind = find_task_graph_node_kind(cfg.kind);
    const auto *factory = find_node_factory(cfg.kind);
    auto ctx = prepare_node(cfg, *kind);
    // Copies are built only for an asynchronous graph; what they share, the
    // first fills.
    std::shared_ptr<void> shared;
    attach_windows(cfg, windows, ctx);
    ctx.copies = options.async_streaming ? cfg.max_in_flight : 1;
    ctx.shared = &shared;
    // The first node carrying a DEM owns the graph's D; a single-node graph
    // also exposes its O.  o_matrix() is not meaningful once outcomes are
    // combined, so a multi-node graph leaves it unset, as combine() does.
    if (ctx.d && !i->d) {
      i->d = ctx.d;
      if (nodes.size() == 1)
        i->o = ctx.o;
    }
    auto node = (*factory)(ctx);
    if (!node)
      throw std::logic_error("from_topology: node kind '" + kind->name +
                             "' built nothing for node '" + cfg.id + "'");
    if (cfg.max_in_flight > 1 && !node->supports_fire_pool())
      throw std::invalid_argument("from_topology: node '" + cfg.id +
                                  "' of kind '" + kind->name +
                                  "' keeps state across deliveries and "
                                  "cannot run as a fire pool");
    std::vector<std::unique_ptr<task_graph_node>> replicas;
    if (cfg.max_in_flight > 1 && !options.async_streaming)
      CUDA_QEC_WARN("from_topology: node '{}' sets max_in_flight {} but the "
                    "graph is synchronous; one copy is built",
                    cfg.id, cfg.max_in_flight);
    for (std::size_t r = 1; options.async_streaming && r < cfg.max_in_flight;
         ++r) {
      auto replica_ctx = prepare_node(cfg, *kind);
      // Each copy decodes the same windows, so it reads the same store.
      attach_windows(cfg, windows, replica_ctx);
      replica_ctx.copy = r;
      replica_ctx.copies = ctx.copies;
      replica_ctx.shared = &shared;
      replicas.push_back((*factory)(replica_ctx));
    }
    i->one_shot_streams = i->one_shot_streams || !node->has_one_shot_path();
    i->node_ids.push_back(cfg.id);
    i->nodes.push_back(std::move(node));
    i->node_replicas.push_back(std::move(replicas));
  }
  for (const auto &wire : patterns)
    wire(i->node_ids, i->nodes, edges);

  if (infer_edges) {
    const auto outs = i->nodes[0]->outputs();
    if (outs.empty())
      throw std::invalid_argument("from_topology: node '" + i->node_ids[0] +
                                  "' declares no outputs, so a single-node "
                                  "graph has nothing to publish");
    edges = {{"measurements", "output", i->node_ids[0], "input"},
             {i->node_ids[0], outs.front(), "output", "input"}};
  }

  // `dets` was the original public spelling for the raw measurement source.
  // Accept it at the API boundary while storing only the unambiguous name.
  for (auto &edge : edges)
    if (edge.from_node == "dets")
      edge.from_node = "measurements";

  i->edges = std::move(edges);
  if (options.async_streaming && options.async_queue_capacity == 0 &&
      !windows.layers.empty())
    options.async_queue_capacity =
        windowed_queue_capacity(nodes, windows.layers);
  return assemble(std::move(i), options);
}

} // namespace cudaq::qec
