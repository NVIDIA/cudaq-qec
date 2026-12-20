/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 - 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "realtime_decoding.h"
#include "decode_target.h"
#include "stim_dem_forms.h"
#include "../decoding_task/decoding_task_data_artifacts.h"
#include "../decoding_task/decoding_task_experiment_template.h"
#include "../decoding_task/decoding_task_graph_utils.h"
#include "../decoding_task/decoding_task_node_kind_registry.h"
#include "cudaq/qec/decoder.h"
#include "cudaq/qec/decoder_config_schema.h"
#include "cudaq/qec/decoding_task_graph.h"
#include "cudaq/qec/dem_chunks_memory.h"
#include "cudaq/qec/detector_error_model.h"
#include "cudaq/qec/logger.h"
#include "cudaq/qec/pcm_utils.h"
#include "cudaq/qec/realtime/decoding_config.h"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fmt/core.h>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>

// Optional syndrome capture callback for --save_syndrome feature
namespace {
using SyndromeCaptureCallback = void (*)(const uint8_t *, size_t);
SyndromeCaptureCallback g_syndrome_capture_callback = nullptr;
} // namespace

std::vector<std::unique_ptr<cudaq::qec::decoder>> g_decoders;
// Parallel to g_decoders. Populated for task_graph: configs; those slots leave
// g_decoders[id] null. Dispatch checks g_task_graphs[id] first.
std::vector<std::unique_ptr<cudaq::qec::decoding_task_graph>> g_task_graphs;

namespace {

// id -> shape, as the configuration declared it.
std::vector<std::pair<std::uint64_t, cudaq::qec::round_type>>
    g_syndrome_mapping;

/// The shape of the row `id` names.  Derived, never sent: ids are what the
/// wire and the kernel API carry.
cudaq::qec::round_type shape_for_mapping_id(std::uint64_t id) {
  std::optional<cudaq::qec::round_type> shape;

  if (g_syndrome_mapping.empty()) {
    // Nothing installed: id 0 is the only id there is and it means BULK.
    if (id == 0)
      shape = cudaq::qec::round_type::BULK;
  } else {
    for (const auto &[row_id, row_shape] : g_syndrome_mapping)
      if (row_id == id && !shape)
        shape = row_shape;
  }

  if (!shape)
    throw std::runtime_error("enqueue_syndromes: syndrome_mapping_id " +
                             std::to_string(id) +
                             " names no row the configuration declares");
  return *shape;
}

} // namespace

// Helper to pack syndrome bits into bytes (8 bits per byte, MSB first for
// readability)
static std::vector<uint8_t> pack_syndrome_bits(const uint8_t *syndromes,
                                               size_t length) {
  size_t num_bytes = (length + 7) / 8; // Round up
  std::vector<uint8_t> packed(num_bytes, 0);

  for (size_t i = 0; i < length; i++) {
    if (syndromes[i]) {
      size_t byte_idx = i / 8;
      size_t bit_idx = 7 - (i % 8); // MSB first
      packed[byte_idx] |= (1 << bit_idx);
    }
  }

  return packed;
}

namespace cudaq::qec::decoding::host {

cudaqx::heterogeneous_map prepare_decoder_params(
    const cudaq::qec::decoding::config::decoder_config &decoder_config) {
  auto params = decoder_config.decoder_custom_args_to_heterogeneous_map();
  // Placement is common factory policy and is consumed by decoder::get().
  if (decoder_config.cuda_device_id.has_value())
    params.insert("cuda_device_id", decoder_config.cuda_device_id.value());
  return params;
}

namespace {

/// Parse the flat -1-terminated sparse encoding into per-row column lists.
std::vector<std::vector<std::uint32_t>>
parse_flat_sparse_rows(const std::vector<std::int64_t> &flat,
                       const char *name) {
  std::vector<std::vector<std::uint32_t>> rows;
  std::vector<std::uint32_t> row;
  // -1 terminates a row; every other value must be a column index that, with
  // its exclusive upper bound, fits the sparse matrix index type. Narrowing an
  // out-of-range value would silently alias it onto a real column.
  constexpr std::int64_t max_column_index =
      static_cast<std::int64_t>(
          std::numeric_limits<
              cudaq::qec::sparse_binary_matrix::index_type>::max()) -
      1;
  for (std::int64_t entry : flat) {
    if (entry == -1) {
      rows.push_back(std::move(row));
      row.clear();
      continue;
    }
    if (entry < -1 || entry > max_column_index)
      throw std::runtime_error(
          fmt::format("Value in {} vector is out of range: {} (expected -1 as "
                      "a row terminator, or a column index in [0, {}])",
                      name, entry, max_column_index));
    row.push_back(static_cast<std::uint32_t>(entry));
  }
  if (!row.empty())
    rows.push_back(std::move(row));

  return rows;
}

/// Build D in GF(2)-canonical form, one row per detector. A repeated index in a
/// row cancels under the realtime detector XOR, so canonicalizing here puts
/// that rule in the model rather than leaving each consumer to interpret
/// duplicates its own way.
/// \p declared_width, when given, is the count the model declares rather than
/// one inferred from the rows: a round's trailing measurements may be read by
/// no detector, leaving the decoder expecting a short stream.
cudaq::qec::sparse_binary_matrix canonical_measurement_to_detectors(
    const std::vector<std::vector<std::uint32_t>> &detector_rows,
    std::optional<std::uint64_t> declared_width = std::nullopt) {
  // Width is taken before cancellation, so a trailing measurement referenced
  // only by a cancelling pair still counts toward the per-decode width.
  std::uint32_t num_measurements = 0;
  for (const auto &r : detector_rows)
    for (auto column : r)
      num_measurements = std::max(num_measurements, column + 1);

  if (declared_width) {
    if (*declared_width > std::numeric_limits<std::uint32_t>::max())
      throw std::runtime_error(
          fmt::format("declared measurement count {} exceeds uint32_t max",
                      *declared_width));
    // A declaration narrower than the rows is not a width, it is a
    // contradiction: some detector reads a measurement the stream never
    // carries.
    if (*declared_width < num_measurements)
      throw std::runtime_error(fmt::format(
          "the model declares {} measurements per shot but a detector reads "
          "measurement index {}",
          *declared_width, num_measurements - 1));
    num_measurements = static_cast<std::uint32_t>(*declared_width);
  }

  return cudaq::qec::sparse_binary_matrix::from_nested_csr(
             static_cast<std::uint32_t>(detector_rows.size()), num_measurements,
             detector_rows)
      .canonicalize();
} // end - canonical_measurement_to_detectors()

/// As above, from the flat -1-terminated encoding.
cudaq::qec::sparse_binary_matrix
canonical_measurement_to_detectors(const std::vector<std::int64_t> &d_sparse) {
  std::vector<std::vector<std::uint32_t>> detector_rows;
  std::vector<std::uint32_t> row;
  // -1 terminates a row; every other value must be a measurement index that,
  // with its exclusive upper bound, fits the sparse matrix index type.
  // Narrowing an out-of-range value would silently alias it onto a real
  // measurement.
  constexpr std::int64_t max_measurement_index =
      static_cast<std::int64_t>(
          std::numeric_limits<
              cudaq::qec::sparse_binary_matrix::index_type>::max()) -
      1;
  for (std::int64_t entry : d_sparse) {
    if (entry == -1) {
      detector_rows.push_back(std::move(row));
      row.clear();
      continue;
    }
    if (entry < -1 || entry > max_measurement_index)
      throw std::runtime_error(fmt::format(
          "Value in D_sparse vector is out of range: {} (expected -1 as a row "
          "terminator, or a measurement index in [0, {}])",
          entry, max_measurement_index));
    row.push_back(static_cast<std::uint32_t>(entry));
  }
  if (!row.empty())
    detector_rows.push_back(std::move(row));
  return canonical_measurement_to_detectors(detector_rows);
}

void validate_sparse_indices(const std::vector<std::int64_t> &sparse,
                             std::uint64_t num_columns, const char *name) {
  for (auto value : sparse)
    if (value < -1 ||
        (value >= 0 && static_cast<std::uint64_t>(value) >= num_columns))
      throw std::runtime_error(
          fmt::format("Value in {} vector is out of range: {}", name, value));
}

void validate_detector_rows(const std::vector<std::int64_t> &d_sparse,
                            std::int64_t id) {
  if (!d_sparse.empty() && d_sparse.front() == -1)
    throw std::runtime_error(
        fmt::format("D_sparse row is empty for decoder {}", id));
  for (std::size_t i = 0; i + 1 < d_sparse.size(); ++i)
    if (d_sparse.at(i) == -1 && d_sparse.at(i + 1) == -1)
      throw std::runtime_error(
          fmt::format("D_sparse row is empty for decoder {}", id));
}

/// A supplied syndrome_size or block_size is only an assertion about the model
/// named by `source`, which defines both.
void check_declared_dimensions(
    const cudaq::qec::decoding::config::decoder_config &config,
    const cudaq::qec::decoder_init &inputs, const std::string &source,
    const char *block_size_note = "") {
  if (config.syndrome_size != 0 &&
      config.syndrome_size != inputs.num_detectors())
    throw std::runtime_error(fmt::format(
        "syndrome_size ({}) does not match the detector count of {} ({})",
        config.syndrome_size, source, inputs.num_detectors()));
  if (config.block_size != 0 &&
      config.block_size != inputs.num_error_mechanisms())
    throw std::runtime_error(fmt::format(
        "block_size ({}) does not match the error-mechanism count of {} ({}){}",
        config.block_size, source, inputs.num_error_mechanisms(),
        block_size_note));
}

cudaq::qec::decoder_init resolve_dem_chunks_init(
    const cudaq::qec::decoding::config::decoder_config &config) {
  const auto &spec = *config.dem_chunks;
  std::vector<std::vector<std::uint32_t>> d_rows;
  try {
    d_rows = cudaq::qec::dem_chunks_to_d_sparse(spec);
  } catch (const std::exception &error) {
    throw std::runtime_error("Cannot expand dem_chunks for decoder " +
                             std::to_string(config.id) + ": " + error.what());
  }
  for (const auto &row : d_rows)
    if (row.empty())
      throw std::runtime_error(
          fmt::format("D_sparse row is empty for decoder {}", config.id));

  const bool needs_matrices = cudaq::qec::decoder_needs_model_matrices(
      config.type, cudaq::qec::decoder_model_source::dem_chunks);
  std::optional<cudaq::qec::decoder_init> inputs;
  try {
    auto D = canonical_measurement_to_detectors(
        d_rows, cudaq::qec::dem_chunks_measurement_count(spec));
    inputs =
        needs_matrices
            ? cudaq::qec::decoder_init::from_dem_chunks_closed(spec,
                                                               std::move(D))
            : cudaq::qec::decoder_init::from_dem_chunks(spec, std::move(D));
  } catch (const std::invalid_argument &error) {
    throw std::runtime_error("Cannot close dem_chunks for decoder " +
                             std::to_string(config.id) + ": " + error.what());
  }
  if (!inputs->has_observable_model())
    throw std::runtime_error(
        "dem_chunks for decoder " + std::to_string(config.id) +
        " flip no observables: the decoding server constructs every decoder "
        "for observable output, which needs an observable mapping");
  check_declared_dimensions(config, *inputs, "dem_chunks");
  return std::move(*inputs);
}

} // namespace

cudaq::qec::decoder_init resolve_decoder_init(
    const cudaq::qec::decoding::config::decoder_config &config_in,
    const std::filesystem::path &base_dir) {
  const char *dem_key = config::stim_dem_key(config_in.stim_dem_path);
  if (!config_in.stim_dem_path.empty() && !config_in.stim_dem.empty())
    throw config::both_stim_forms("decoder " + std::to_string(config_in.id));
  if ((!config_in.stim_dem_path.empty() || !config_in.stim_dem.empty()) &&
      config_in.dem_chunks.has_value())
    throw std::runtime_error(std::string("dem_chunks and ") + dem_key +
                             " must not both be set for decoder " +
                             std::to_string(config_in.id) +
                             "; each describes the whole DEM on its own");

  // A chunk-form configuration names its model one round at a time, and stays
  // the authoritative source: a decoder that reads chunks gets them alone, and
  // any other gets them with their closed model.
  if (config_in.dem_chunks.has_value() && config_in.H_sparse.empty())
    return resolve_dem_chunks_init(config_in);

  // A chunk form that already carries its expansion is the flat form.
  auto expanded_config = config_in;
  cudaq::qec::decoding::config::expand_dem_chunks(expanded_config);
  const auto &decoder_config = expanded_config;
  const auto error_rate_vec = decoder_config.effective_error_rate_vec();

  if (decoder_config.D_sparse.empty())
    throw std::runtime_error(
        "D_sparse must be provided in decoder configuration");
  validate_detector_rows(decoder_config.D_sparse, decoder_config.id);
  auto D = canonical_measurement_to_detectors(decoder_config.D_sparse);

  const bool dem_source =
      !decoder_config.stim_dem_path.empty() || !decoder_config.stim_dem.empty();
  if (dem_source) {
    // The matrix keys are a competing representation of the same model, not
    // assertions about it, so supplying both leaves no single authority.
    if (!decoder_config.H_sparse.empty() || !decoder_config.O_sparse.empty() ||
        !error_rate_vec.empty())
      throw std::runtime_error(
          std::string(dem_key) +
          " is mutually exclusive with H_sparse, O_sparse and "
          "error_rate_vec; supply exactly one model source");

    // Absolute, not merely normalized: base_dir may itself be relative (a
    // server started with `configs/decoders.yml`), and a stored relative path
    // stops resolving once the working directory changes.
    std::filesystem::path dem_path(decoder_config.stim_dem_path);
    if (dem_path.is_relative())
      dem_path =
          std::filesystem::absolute(base_dir / dem_path).lexically_normal();
    std::string dem_text = decoder_config.stim_dem.empty()
                               ? read_stim_dem(dem_path)
                               : decoder_config.stim_dem;

    // The model is identified by path, so editing a DEM in place leaves the
    // configuration byte-identical and a reload keeps serving the old model.
    // Change the path to change the model.

    auto inputs = cudaq::qec::decoder_init::from_stim_dem(std::move(dem_text),
                                                          std::move(D));

    // Name the model as the decoder gives it: its file, else the entry it
    // names, whose file with_pinned_stim_dems() may have read into text,
    // else its own text.
    std::string source = "stim_dem";
    if (!decoder_config.stim_dem_path.empty())
      source = decoder_config.stim_dem_path;
    else if (!decoder_config.stim_dem_artifact.empty())
      source = "data_artifacts." + decoder_config.stim_dem_artifact;
    check_declared_dimensions(
        decoder_config, inputs, source,
        ". The derived value is the column count of the flattened matrix "
        "projection of the DEM, which need not equal a count reported using a "
        "different decomposition.");
    return inputs;
  }

  // Matrix source. These dimensions are needed to interpret the flat sparse
  // encodings, so they stay required on this branch.
  if (decoder_config.syndrome_size == 0 || decoder_config.block_size == 0)
    throw std::runtime_error(
        "block_size and syndrome_size are required for a matrix decoder model");
  const auto num_H_rows = std::count(decoder_config.H_sparse.begin(),
                                     decoder_config.H_sparse.end(), -1);
  if (static_cast<std::uint64_t>(num_H_rows) != decoder_config.syndrome_size)
    throw std::runtime_error(fmt::format(
        "Number of rows in H_sparse vector is not equal to syndrome_size: {} "
        "!= {}",
        num_H_rows, decoder_config.syndrome_size));
  validate_sparse_indices(decoder_config.H_sparse, decoder_config.block_size,
                          "H_sparse");
  // The realtime path exists to return observable corrections, so a model that
  // supplies no observable mapping cannot serve it. Without this the decoder
  // constructs and silently decodes to a zero-length observable frame.
  if (decoder_config.O_sparse.empty())
    throw std::runtime_error(
        "O_sparse is required: the decoding server constructs every decoder "
        "for observable output, which needs an observable mapping");
  validate_sparse_indices(decoder_config.O_sparse, decoder_config.block_size,
                          "O_sparse");
  if (!error_rate_vec.empty() &&
      error_rate_vec.size() != decoder_config.block_size)
    throw std::runtime_error(
        fmt::format("error_rate_vec size is not equal to block_size: {} != {}",
                    error_rate_vec.size(), decoder_config.block_size));
  if (static_cast<std::uint64_t>(D.num_rows()) != decoder_config.syndrome_size)
    throw std::runtime_error(
        fmt::format("Number of rows in D_sparse vector is not equal to "
                    "syndrome_size: {} != {}",
                    D.num_rows(), decoder_config.syndrome_size));

  auto pcm = cudaq::qec::pcm_from_sparse_vec(decoder_config.H_sparse,
                                             decoder_config.syndrome_size,
                                             decoder_config.block_size);
  const auto num_observables = std::count(decoder_config.O_sparse.begin(),
                                          decoder_config.O_sparse.end(), -1);
  auto observable_matrix = cudaq::qec::pcm_from_sparse_vec(
      decoder_config.O_sparse, num_observables, decoder_config.block_size);
  return cudaq::qec::decoder_init(std::move(pcm), std::move(observable_matrix),
                                  error_rate_vec, std::move(D));
}

std::unique_ptr<cudaq::qec::decoder> create_realtime_decoder(
    const cudaq::qec::decoding::config::decoder_config &decoder_config,
    cudaq::qec::decoder_init inputs,
    cudaq::qec::decoder_output_request output) {
  if (decoder_config.id < 0 || static_cast<std::uint64_t>(decoder_config.id) >
                                   std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("Decoder ID is outside the uint32_t range: " +
                                std::to_string(decoder_config.id));

  auto t0 = std::chrono::high_resolution_clock::now();
  CUDA_QEC_INFO("Creating decoder {} of type {}", decoder_config.id,
                decoder_config.type);

  auto decoder =
      cudaq::qec::get_decoder(decoder_config.type, std::move(inputs), output,
                              prepare_decoder_params(decoder_config));
  decoder->set_decoder_id(decoder_config.id);

  // Force plugin initialization before the caller publishes the decoder for
  // realtime work. This preserves configure_decoders()'s existing behavior.
  auto t1 = std::chrono::high_resolution_clock::now();
  // Size the dry run from the constructed decoder, not the configuration: a
  // DEM-sourced config leaves syndrome_size unset and derives it from the
  // model.
  std::vector<cudaq::qec::float_t> syndrome(decoder->get_syndrome_size(), 0.0);
  decoder->decode(syndrome);
  auto t2 = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> creation_duration = t1 - t0;
  std::chrono::duration<double> initialization_duration = t2 - t1;
  CUDA_QEC_INFO(
      "Done initializing decoder {} in {:.6f} seconds (creation: {:.6f}s, "
      "initial decoding dry run: {:.6f}s)",
      decoder_config.id,
      creation_duration.count() + initialization_duration.count(),
      creation_duration.count(), initialization_duration.count());

  return decoder;
}

namespace {

// The template a task-graph node's DEM is built from: none for a node with
// matrices of its own, else its own dem_chunks, else its decoder's while the
// decoder has no flat matrices. expand_dem_chunks() leaves H_sparse beside
// dem_chunks, and the flat matrices then outrank it, so such a node has no
// template. A decoder described by flat matrices alone gives a node with
// layers the one phase holding the whole shot, the model from_topology()
// gives such a node; its priors are one for each of block_size's faults, as
// resolve_decoder_init() requires of a plain flat decoder. Shared by
// translate_task_graph_node() and fill_data_artifact_store(), so a node's
// windows are built on the template it runs on.
std::optional<cudaq::qec::dem_chunks_spec>
node_template(const config::decoder_config &cfg,
              const config::decoder_config::task_graph_spec::node_spec &ns,
              const std::string &where) {
  // A node with layers may state a flat model's rounds, and only that.
  const bool rounds = !ns.windows.empty() &&
                      cudaq::qec::states_flat_rounds(ns.node_params.map());
  std::vector<double> rates;
  if (!ns.D_sparse.empty())
    return std::nullopt;
  if ((ns.dem_chunks || (cfg.dem_chunks && cfg.H_sparse.empty())) && rounds)
    throw std::runtime_error(
        where + " states the rounds of flat matrices, but has a dem_chunks "
                "template, which gives its rounds itself");
  if (ns.dem_chunks)
    return ns.dem_chunks;
  if (cfg.dem_chunks)
    return cfg.H_sparse.empty() ? cfg.dem_chunks : std::nullopt;
  if (cfg.H_sparse.empty() || ns.windows.empty())
    return std::nullopt;
  // The template counts its faults by the priors, so fewer would pass as a
  // smaller model. None at all is the template's own refusal.
  rates = cfg.effective_error_rate_vec();
  if (!rates.empty() && rates.size() != cfg.block_size)
    throw std::runtime_error(fmt::format(
        "{}: error_rate_vec size is not equal to block_size: {} != {}", where,
        rates.size(), cfg.block_size));
  return cudaq::qec::spec_from_flat(
      parse_flat_sparse_rows(cfg.D_sparse, "D_sparse"),
      parse_flat_sparse_rows(cfg.O_sparse, "O_sparse"),
      parse_flat_sparse_rows(cfg.H_sparse, "H_sparse"), rates,
      ns.node_params.map(), where);
} // end - node_template()

// @p params without the keys that state a flat model's rounds: the
// template built from them carries the rounds, and the graph builder
// refuses a template beside them.
cudaqx::heterogeneous_map
without_flat_rounds(const cudaqx::heterogeneous_map &params) {
  cudaqx::heterogeneous_map out;
  for (const auto &[key, value] : params)
    if (key != "num_syndromes_per_round" && key != "num_rounds" &&
        key != "num_final_measurements")
      out.insert(key, value);
  return out;
}

} // namespace

/// Translate one `task_graph.nodes` entry into build inputs for the graph.
///
/// The DEM falls back from the node's own `dem_chunks` to the entry-level DEM,
/// which may itself be chunk or flat form. The flat form builds its inner
/// decoder from the entry-level configuration, H and error rates included.
cudaq::qec::task_graph_node_config translate_task_graph_node(
    const cudaq::qec::decoding::config::decoder_config &cfg,
    const cudaq::qec::decoding::config::decoder_config::task_graph_spec::
        node_spec &ns,
    const std::filesystem::path &base_dir) {
  const std::string where =
      "decoder " + std::to_string(cfg.id) + ": task_graph node '" + ns.id + "'";
  if (!ns.partition_label.empty() || !ns.partition_columns.empty())
    throw std::runtime_error(
        where +
        " sets partition, which is not implemented yet: DEM column ownership "
        "is parsed and validated but not yet honored when building the graph");

  cudaq::qec::task_graph_node_config node;
  node.id = ns.id;
  node.kind = ns.resolved_kind();
  if (ns.ensemble.has_value()) {
    // A pattern: translate its member nodes (each with the usual DEM fallback
    // and decoder handling) and hand the pattern itself to the builder, which
    // lowers it. The pattern node carries no DEM or decoder of its own.
    cudaq::qec::task_graph_ensemble_spec spec;
    for (const auto &m : ns.ensemble->members) {
      cudaq::qec::task_graph_ensemble_spec::member member;
      for (const auto &member_node : m.nodes)
        member.nodes.push_back(
            translate_task_graph_node(cfg, member_node, base_dir));
      member.edges = m.edges;
      spec.members.push_back(std::move(member));
    }
    spec.join_strategy = ns.ensemble->join_strategy;
    spec.join_params = ns.ensemble->join_params.map();
    node.ensemble = std::move(spec);
    return node;
  }
  node.node_params = ns.node_params.map();
  node.max_in_flight = ns.max_in_flight;
  node.windows = ns.windows;

  const auto *kind = cudaq::qec::find_task_graph_node_kind(node.kind);
  if (!kind)
    throw std::runtime_error(where + " has unregistered kind '" + node.kind +
                             "'");

  const bool flat = !cfg.H_sparse.empty();
  // A node's own matrices outrank every entry-level form. validate_task_graph()
  // rejects pairing them with dem_chunks, or splitting the D/O pair.
  const bool node_flat = !ns.D_sparse.empty();
  if (kind->requires_dem) {
    if (node_flat) {
      node.d_sparse = parse_flat_sparse_rows(ns.D_sparse, "D_sparse");
      node.o_sparse = parse_flat_sparse_rows(ns.O_sparse, "O_sparse");
      if (!ns.H_sparse.empty())
        node.h_sparse = parse_flat_sparse_rows(ns.H_sparse, "H_sparse");
    } else if (auto tmpl = node_template(cfg, ns, where)) {
      node.dem = std::move(*tmpl);
      if (!ns.windows.empty())
        node.node_params = without_flat_rounds(node.node_params);
    } else if (flat) {
      if (cfg.D_sparse.empty() || cfg.O_sparse.empty())
        throw std::runtime_error(
            where + " runs on the flat DEM, which requires D_sparse and "
                    "O_sparse");
      node.d_sparse = parse_flat_sparse_rows(cfg.D_sparse, "D_sparse");
      node.o_sparse = parse_flat_sparse_rows(cfg.O_sparse, "O_sparse");
      // The flat form already requires H to build its inner decoder; hand it
      // to the node too, for a kind that maps errors back into detector space.
      node.h_sparse = parse_flat_sparse_rows(cfg.H_sparse, "H_sparse");
    } else {
      throw std::runtime_error(where +
                               " has no DEM: give the node dem_chunks, or the "
                               "decoder dem_chunks or flat matrices");
    }
  }

  if (kind->requires_decoder) {
    const cudaq::qec::decoder_output_request decoder_output =
        kind->inner_decoder_output(node.node_params);
    const bool decoder_takes_observables =
        kind->inner_decoder_takes_observables(node.node_params);
    const auto decoder_type = ns.resolved_decoder_type();
    if (decoder_type.empty())
      throw std::runtime_error(where + " of kind '" + kind->name +
                               "' needs an inner decoder name");
    // Stim DEM text stands in for this node's H when the decoder's model needs
    // annotations the matrices cannot carry, so it is from_topology() that
    // builds the decoder either way -- the flat form's usual shortcut of
    // pre-building one from the entry-level H would ignore the text. A kind
    // that reads no DEM builds its decoders from what it receives, a window
    // model per window, so it too takes only the decoder's name and
    // parameters: a decoder built here from the whole shot would go unused,
    // and a failure building it would hide the graph's own errors. A
    // pattern kind is lowered before the build, possibly into several nodes,
    // which one built decoder could not serve, so it too takes the name.
    if (!kind->requires_dem || cudaq::qec::find_node_pattern(kind->name) ||
        node.dem.has_value() || !ns.stim_dem.empty() ||
        !ns.stim_dem_path.empty()) {
      node.decoder_type = decoder_type;
      // Both spellings reach the builder as text, so from_topology() and
      // everything below it never learn which one the document used.
      // validate_task_graph() has already rejected setting both.
      node.stim_dem =
          ns.stim_dem_path.empty()
              ? ns.stim_dem
              : read_stim_dem_file(
                    std::filesystem::path(ns.stim_dem_path).is_absolute()
                        ? std::filesystem::path(ns.stim_dem_path)
                        : std::filesystem::absolute(base_dir / ns.stim_dem_path)
                              .lexically_normal(),
                    where + " stim_dem_path");
      node.params = ns.decoder_custom_args.map();
      if (const auto *schema =
              cudaq::qec::decoding::config::find_decoder_schema(decoder_type)) {
        drop_non_schema_keys(*schema, node.params);
        materialize_default_args(*schema, node.params);
      }
      if (cfg.cuda_device_id.has_value())
        node.params.insert("cuda_device_id", *cfg.cuda_device_id);
    } else {
      // Flat form: build the decoder from H and the error rates, the way a
      // plain flat decoder config does.
      auto inner_cfg = cfg;
      inner_cfg.type = decoder_type;
      inner_cfg.task_graph.reset();
      inner_cfg.decoder_custom_args = ns.decoder_custom_args;
      // The entry-level H would pair a decoder with a D of another width, and a
      // built decoder reaches the builder too opaque to catch it.
      if (node_flat) {
        if (ns.H_sparse.empty())
          throw std::runtime_error(
              where +
              " has its own D_sparse and O_sparse but no H_sparse to build its "
              "inner decoder from, and neither carries one; set the node's "
              "H_sparse, or give it a stim_dem to build from instead");
        inner_cfg.H_sparse = ns.H_sparse;
        inner_cfg.D_sparse = ns.D_sparse;
        inner_cfg.O_sparse = ns.O_sparse;
        inner_cfg.block_size = ns.block_size;
        inner_cfg.syndrome_size = ns.syndrome_size;
      }
      // Each flat-matrix node gets its own decoder instance. They re-derive the
      // model from the same configuration rather than sharing one prebuilt
      // initialization, which costs a reparse per node and nothing else.
      auto inputs = resolve_decoder_init(inner_cfg, base_dir);
      if (!decoder_takes_observables)
        inputs = inputs.without_observables();
      node.decoder_instance =
          create_realtime_decoder(inner_cfg, std::move(inputs), decoder_output);
    }
  }
  return node;
}

/// Warn when the configuration's asynchronous graphs compete for CPUs: two
/// pin the same core, or together they need more threads than the machine
/// has. Either can be deliberate, so neither is an error.
void warn_async_graph_contention(
    const std::vector<cudaq::qec::decoding::config::decoder_config> &configs) {
  struct async_graph {
    std::int64_t id;
    std::set<int> cpus;
    std::size_t threads;
  };
  std::vector<async_graph> graphs;
  for (const auto &cfg : configs) {
    if (!cfg.task_graph || !cfg.task_graph->options.async_streaming)
      continue;
    const auto &options = cfg.task_graph->options;
    async_graph g{cfg.id, {}, g_task_graphs[cfg.id]->async_thread_count()};
    if (options.async_coordinator_cpu >= 0)
      g.cpus.insert(options.async_coordinator_cpu);
    g.cpus.insert(options.async_worker_cpus.begin(),
                  options.async_worker_cpus.end());
    graphs.push_back(std::move(g));
  }
  for (std::size_t a = 0; a < graphs.size(); ++a)
    for (std::size_t b = a + 1; b < graphs.size(); ++b)
      for (const int cpu : graphs[a].cpus)
        if (graphs[b].cpus.count(cpu))
          CUDA_QEC_WARN("decoders {} and {} both pin CPU {}", graphs[a].id,
                        graphs[b].id, cpu);
  std::size_t total = 0;
  std::string per_graph;
  for (const auto &g : graphs) {
    total += g.threads;
    per_graph += fmt::format("{}decoder {}: {}", per_graph.empty() ? "" : ", ",
                             g.id, g.threads);
  }
  const std::size_t hardware_threads = std::thread::hardware_concurrency();
  if (total > hardware_threads)
    CUDA_QEC_WARN("the asynchronous task graphs need {} threads on a machine "
                  "with {} ({})",
                  total, hardware_threads, per_graph);
}

/// Build the graph a `task_graph:` configuration describes.
///
/// Both forms end up in the same place: a list of node configs and edges handed
/// to from_topology(). The single-node `{type, inner_type}` form goes through
/// from_spec(), which is that same translation for a chunk-form DEM.
std::unique_ptr<cudaq::qec::decoding_task_graph>
build_task_graph(const cudaq::qec::decoding::config::decoder_config &cfg,
                 const std::filesystem::path &base_dir) {
  using node_spec =
      cudaq::qec::decoding::config::decoder_config::task_graph_spec::node_spec;
  const auto &tg = *cfg.task_graph;
  const std::string who = "decoder " + std::to_string(cfg.id);
  const bool flat = !cfg.H_sparse.empty();

  if (tg.nodes.empty()) {
    // An alias is an accepted spelling in this form too, so resolve through the
    // registry rather than comparing spellings. An unrecognized name stays as
    // written: unlike a node's `type`, this key never names a decoder plugin,
    // so there is no window-over-a-plugin reading to fall back to.
    const auto *kind = cudaq::qec::find_task_graph_node_kind(tg.type);
    const std::string name = kind ? kind->name : tg.type;
    if (name != "sliding_window" && name != "single_window")
      throw std::runtime_error(who + ": unsupported task_graph type '" +
                               tg.type +
                               "' (supported: sliding_window, single_window)");
    node_spec ns;
    ns.id = "node0";
    ns.type = name;
    ns.inner_type = tg.inner_type;
    ns.decoder_custom_args = cfg.decoder_custom_args;
    if (flat) {
      // Pre-expanded matrices are a fixed-round experiment however the type
      // spelled it, which is what the flat form has always built.
      ns.type = "single_window";
      std::vector<cudaq::qec::task_graph_node_config> nodes;
      nodes.push_back(translate_task_graph_node(cfg, ns, base_dir));
      return cudaq::qec::decoding_task_graph::from_topology(std::move(nodes),
                                                            {}, tg.options);
    }
    if (!cfg.dem_chunks.has_value())
      throw std::runtime_error(
          who + ": task_graph requires either dem_chunks or H_sparse");
    // from_spec slides only when the round count is unresolved: no num_rounds
    // and a repeating phase.  single_window states the opposite, so name it for
    // a streaming spec and it would silently get a sliding window instead.
    if (name == "single_window" && !cfg.dem_chunks->num_rounds.has_value() &&
        cfg.dem_chunks->has_repeating_phase())
      throw std::runtime_error(
          who + ": task_graph type 'single_window' needs a fixed round count; "
                "set dem_chunks.num_rounds, or use 'sliding_window' to decode "
                "a stream of rounds");
    auto inner_params = cfg.decoder_custom_args_to_heterogeneous_map();
    if (cfg.cuda_device_id.has_value())
      inner_params.insert("cuda_device_id", cfg.cuda_device_id.value());
    return cudaq::qec::decoding_task_graph::from_spec(
        *cfg.dem_chunks, tg.inner_type, inner_params, tg.options);
  }

  std::vector<cudaq::qec::task_graph_node_config> nodes;
  nodes.reserve(tg.nodes.size());
  for (const auto &ns : tg.nodes)
    nodes.push_back(translate_task_graph_node(cfg, ns, base_dir));

  // The configuration holds the builder's own edge type, so the wires need no
  // translation; only the nodes do.
  return cudaq::qec::decoding_task_graph::from_topology(std::move(nodes),
                                                        tg.edges, tg.options);
}

int configure_decoders(
    cudaq::qec::decoding::config::multi_decoder_config &config,
    const std::filesystem::path &base_dir) {
  CUDA_QEC_INFO("Initializing decoders...");

  // Nothing on this path consumes the table yet -- only the decoding server
  // does -- but a malformed section should fail where it is supplied rather
  // than silently later, on a different transport.
  try {
    config.validate_syndrome_mapping();
  } catch (const std::exception &e) {
    CUDA_QEC_WARN("Invalid syndrome_mapping: {}", e.what());
    return 1;
  }

  const auto &decoder_configs = config.decoders;

  // First validate that the there are no duplicate decoder IDs.
  std::set<int64_t> decoder_ids;
  auto min_decoder_id = std::numeric_limits<int64_t>::max();
  auto max_decoder_id = std::numeric_limits<int64_t>::min();
  for (auto &decoder_config : decoder_configs) {
    if (decoder_ids.count(decoder_config.id) > 0) {
      CUDA_QEC_WARN("Duplicate decoder ID found: {}", decoder_config.id);
      return 1;
    }
    decoder_ids.insert(decoder_config.id);
    min_decoder_id = std::min(min_decoder_id, decoder_config.id);
    max_decoder_id = std::max(max_decoder_id, decoder_config.id);
  }

  // Then check that the maximum decoder ID is less than the number of decoders.
  if (max_decoder_id >= decoder_configs.size()) {
    CUDA_QEC_WARN(
        "Maximum decoder ID is greater than the number of decoders: {} >= {}",
        max_decoder_id, decoder_configs.size());
    return 2;
  }
  if (min_decoder_id < 0) {
    CUDA_QEC_WARN("Minimum decoder ID is less than 0: {}", min_decoder_id);
    return 3;
  }

  // Resolve every model before touching any process state. Resolution reads
  // and parses model files and performs all model validation, so a bad
  // configuration fails here, with the previously active decoders intact.
  // Resolution errors propagate as exceptions rather than becoming a status
  // code, preserving the behavior callers already see for invalid models.
  const auto absolute_base =
      std::filesystem::absolute(base_dir).lexically_normal();

  // Decoders and nodes naming a pinned Stim DEM are built from its text, read
  // once and checked here, before anything is built.
  const auto pinned = with_pinned_stim_dems(config, absolute_base);

  std::vector<std::optional<cudaq::qec::decoder_init>> resolved(
      config.decoders.size());
  for (std::size_t i = 0; i < config.decoders.size(); ++i)
    if (!config.decoders[i].task_graph.has_value())
      resolved[i].emplace(
          resolve_decoder_init(pinned.decoders[i], absolute_base));
  // Construction allocates, so replacements are built in place rather than
  // alongside the old set: a constructor failure can still leave the decoder
  // set empty. Overlapping both sets would double peak decoder memory, which
  // is not an acceptable cost here.
  try {
    g_decoders.clear();
    g_decoders.resize(max_decoder_id + 1);
    g_task_graphs.clear();
    g_task_graphs.resize(max_decoder_id + 1);
    for (std::size_t i = 0; i < decoder_configs.size(); ++i) {
      const auto &cfg = pinned.decoders[i];
      if (cfg.task_graph.has_value()) {
        auto graph = build_task_graph(cfg, absolute_base);
        if (!graph->supports_streaming())
          throw std::runtime_error(
              "decoder " + std::to_string(cfg.id) +
              ": task_graph cannot run on the realtime streaming path: " +
              graph->streaming_incompatibility_reason());
        g_task_graphs[cfg.id] = std::move(graph);
      } else {
        g_decoders[cfg.id] =
            create_realtime_decoder(cfg, std::move(*resolved[i]));
      }
    }
  } catch (const std::exception &e) {
    CUDA_QEC_WARN("Error initializing decoders: {}", e.what());
    return 4;
  }
  warn_async_graph_contention(decoder_configs);
  warn_windowed_serving(config);

  // Seeded with the pass-through BULK row: a document declaring only a `final`
  // row must keep the id every producer sends.
  g_syndrome_mapping.clear();
  g_syndrome_mapping.emplace_back(0, cudaq::qec::round_type::BULK);
  for (const auto &row : config.syndrome_mapping) {
    const auto shape = row.type == "final" ? cudaq::qec::round_type::FINAL
                                           : cudaq::qec::round_type::BULK;
    if (row.id == 0)
      g_syndrome_mapping.front().second = shape; // an explicit id 0 wins
    else
      g_syndrome_mapping.emplace_back(row.id, shape);
  }

  // The configuration is now in effect, so the caller's copy is rewritten
  // only now: rewriting as we go would leave it partly rewritten when a later
  // entry fails, and a retry against a different base directory would
  // silently keep the first one. Names are resolved as parsing resolves
  // them, so a configuration built in code is written back by name. Model
  // paths become absolute so the copy that gets cached, published and re-read
  // by the session registry resolves without knowing the base directory used
  // here.
  resolve_stim_dem_names(config);
  for (auto &decoder_config : config.decoders)
    if (!decoder_config.stim_dem_path.empty()) {
      std::filesystem::path model(decoder_config.stim_dem_path);
      decoder_config.stim_dem_path =
          (model.is_relative()
               ? std::filesystem::absolute(absolute_base / model)
               : model)
              .lexically_normal()
              .string();
    }

  // Entries' model paths obey the same rule, which keeps a decoder or node
  // that names one equal to its copy, so the name is still written back.
  for (auto &entry : config.data_artifacts)
    if (!entry.stim_dem_path.empty()) {
      std::filesystem::path model(entry.stim_dem_path);
      entry.stim_dem_path =
          (model.is_relative()
               ? std::filesystem::absolute(absolute_base / model)
               : model)
              .lexically_normal()
              .string();
    }

  // Node-local model paths obey the same rule. The cached/published
  // configuration is later rebuilt without the originating file's base_dir.
  for (auto &decoder_config : config.decoders) {
    if (!decoder_config.task_graph.has_value())
      continue;
    for (auto &node : decoder_config.task_graph->nodes) {
      if (node.stim_dem_path.empty())
        continue;
      std::filesystem::path model(node.stim_dem_path);
      node.stim_dem_path =
          (model.is_relative()
               ? std::filesystem::absolute(absolute_base / model)
               : model)
              .lexically_normal()
              .string();
    }
  }
  return 0;
}

void finalize_decoders() {
  CUDA_QEC_INFO("Finalizing the realtime decoding library.");
  g_syndrome_mapping.clear();
  g_decoders.clear();
  g_task_graphs.clear();
}

void register_task_graph(
    std::size_t id, std::unique_ptr<cudaq::qec::decoding_task_graph> graph) {
  if (!graph)
    throw std::invalid_argument("register_task_graph: graph must not be null");
  if (!graph->supports_streaming())
    throw std::invalid_argument(
        "register_task_graph: graph cannot run on the realtime streaming "
        "path: " +
        graph->streaming_incompatibility_reason());
  const std::size_t needed = id + 1;
  if (g_decoders.size() < needed)
    g_decoders.resize(needed);
  if (g_task_graphs.size() < needed)
    g_task_graphs.resize(needed);
  g_decoders[id] = nullptr;
  g_task_graphs[id] = std::move(graph);
}

__attribute__((visibility("default"))) void
_set_syndrome_capture_callback(void (*callback)(const uint8_t *, size_t)) {
  g_syndrome_capture_callback = callback;
}

__attribute__((visibility("default"))) void (*_get_syndrome_capture_callback())(
    const uint8_t *, size_t) {
  return g_syndrome_capture_callback;
}

namespace {

using cudaq::qec::detail_dispatch::decode_target;

/// Resolve an id to its decode endpoint, preferring a registered task graph.
/// Throws when neither table holds the id.
decode_target resolve_target(std::size_t decoder_id) {
  if (decoder_id < g_task_graphs.size() && g_task_graphs[decoder_id])
    return decode_target(g_task_graphs[decoder_id].get());
  if (decoder_id < g_decoders.size() && g_decoders[decoder_id])
    return decode_target(g_decoders[decoder_id].get());
  throw std::invalid_argument(fmt::format("Decoder {} not found", decoder_id));
}

} // namespace

void enqueue_syndromes(std::size_t decoder_id, uint8_t *syndromes,
                       std::uint64_t syndrome_length, std::uint64_t tag) {
  // Id 0 is the seeded pass-through row: an untagged enqueue is an ordinary
  // round without naming one.
  enqueue_syndromes(decoder_id, syndromes, syndrome_length, tag,
                    /*syndrome_mapping_id=*/0);
}

void enqueue_syndromes(std::size_t decoder_id, uint8_t *syndromes,
                       std::uint64_t syndrome_length, std::uint64_t tag,
                       std::uint64_t syndrome_mapping_id) {
  const auto target = resolve_target(decoder_id);
  target.validate_syndromes(syndromes, syndrome_length);

  const auto capture_syndromes = [&] {
    // --save_syndrome feature: record what is actually submitted for decode.
    if (g_syndrome_capture_callback) {
      auto packed_syndrome = pack_syndrome_bits(syndromes, syndrome_length);
      g_syndrome_capture_callback(packed_syndrome.data(),
                                  packed_syndrome.size());
    }
  };

  // This caller thread runs the decode, but configure_decoders() constructed
  // every decoder sequentially on one thread, leaving the LAST decoder's device
  // current. Point the thread at this decoder's pinned device before decoding
  // (set-if-different; throws on failure) -- and before the capture callback,
  // so a pin failure cannot record a round that was never decoded.
  target.pin_device();
  capture_syndromes();

  const std::vector<uint8_t> syndrome_u8(syndromes,
                                         syndromes + syndrome_length);
  const auto t0 = std::chrono::high_resolution_clock::now();
  const bool did_decode =
      target.enqueue_syndrome(syndrome_u8.data(), syndrome_u8.size(),
                              shape_for_mapping_id(syndrome_mapping_id));
  const auto t1 = std::chrono::high_resolution_clock::now();
  const std::chrono::duration<double> duration = t1 - t0;

  // Consider demoting this to a lower log level.
  // Also consider logging the syndrome (at a lower log level).
  CUDA_QEC_INFO("[decoder={}][tag={}] enqueue_syndrome took {:.3f} us, "
                "syndrome_length={}, did_decode={}",
                decoder_id, tag, duration.count() * 1e6, syndrome_length,
                did_decode ? 'Y' : 'N');
}

void get_corrections(std::size_t decoder_id, uint8_t *corrections,
                     std::uint64_t correction_length, bool reset) {
  CUDA_QEC_INFO("Entered get_corrections function decoder_id={}, "
                "correction_length={}, reset={}",
                decoder_id, correction_length, reset);

  const auto target = resolve_target(decoder_id);
  target.validate_corrections(corrections, correction_length);
  // As the server's NOT_READY: a reset read waits for the shot's end, which
  // a failed shot never reaches. Only a graph with a logical output waits.
  if (reset && !target.may_consume()) {
    const auto &live = target.streaming_result();
    if (live.status == task_graph_streaming_status::failed)
      throw std::runtime_error(
          fmt::format("get_corrections: decoder {}'s shot failed: {}; "
                      "reset_decoder() starts the next shot",
                      decoder_id, live.error));
    throw std::runtime_error(fmt::format(
        "get_corrections: decoder {}'s shot has not ended; a reset read is "
        "ready only after its FINAL round",
        decoder_id));
  }

  // clear_corrections may touch device memory in some plugins.
  target.pin_device();
  const auto *ret = target.obs_corrections();
  for (std::size_t i = 0; i < correction_length; ++i)
    corrections[i] = ret[i];
  if (reset)
    target.clear_corrections();
}

// Like get_corrections(), but reads the graph's logical output.
void get_logical_measurements(std::size_t decoder_id, std::uint64_t first,
                              uint8_t *logical, std::uint64_t logical_length,
                              bool reset) {
  CUDA_QEC_INFO("Entered get_logical_measurements function decoder_id={}, "
                "first={}, logical_length={}, reset={}",
                decoder_id, first, logical_length, reset);

  const auto target = resolve_target(decoder_id);
  const auto count = target.num_logical_measurements();
  const uint8_t *ret = nullptr;
  if (count == 0)
    throw std::invalid_argument(fmt::format(
        "get_logical_measurements: decoder {} has no logical measurements; "
        "only a task graph with a logical output has them",
        decoder_id));
  if (!logical)
    throw std::invalid_argument("logical measurements buffer is null");
  if (logical_length == 0 || first >= count || logical_length > count - first)
    throw std::invalid_argument(
        fmt::format("logical measurements [{}, {}) run past the decoder's {}",
                    first, first + logical_length, count));

  // clear_corrections may touch device memory in some plugins.
  target.pin_device();
  const auto &live = target.streaming_result();
  if (live.status == task_graph_streaming_status::failed)
    throw std::runtime_error(
        fmt::format("get_logical_measurements: decoder {}'s shot failed: {}; "
                    "reset_decoder() starts the next shot",
                    decoder_id, live.error));
  ret = live.logical_measurements(first, logical_length);
  if (!ret)
    throw std::runtime_error(fmt::format(
        "get_logical_measurements: decoder {}'s logical measurements [{}, {}) "
        "are not released yet: one is once its readout has arrived and every "
        "correction that can flip it is committed, every one by FINAL",
        decoder_id, first, first + logical_length));
  if (reset && !target.may_consume(&live))
    throw std::runtime_error(fmt::format(
        "get_logical_measurements: decoder {}'s shot has not ended; a reset "
        "read is ready only after its FINAL round",
        decoder_id));
  for (std::size_t i = 0; i < logical_length; ++i)
    logical[i] = ret[i];
  if (reset)
    target.clear_corrections();
} // end - get_logical_measurements()

void reset_decoder(std::size_t decoder_id) {
  CUDA_QEC_INFO("Entered reset_decoder for decoder_id={}", decoder_id);

  const auto target = resolve_target(decoder_id);
  target.pin_device();
  target.reset();
}

namespace {

using node_spec = config::decoder_config::task_graph_spec::node_spec;

// Whether @p node's kind is a pattern whose hook declares windows, which are
// built on the node's template as a layered node's are.
bool declares_windows(const node_spec &node) {
  const auto kind_lock = cudaq::qec::lock_node_kind_registry();
  const auto *pattern = cudaq::qec::find_node_pattern(node.resolved_kind());
  return pattern && pattern->windows;
}

// Runs step, giving an error the place it came from. A construction error
// becomes a configuration error; the store's own logic errors keep their
// kind, as configuration errors do.
template <typename Step>
void at(const std::string &where, Step &&step) {
  try {
    step();
  } catch (const std::invalid_argument &e) {
    throw std::runtime_error(where + ": " + e.what());
  } catch (const std::logic_error &e) {
    throw std::logic_error(where + ": " + e.what());
  } catch (const std::runtime_error &e) {
    throw std::runtime_error(where + ": " + e.what());
  }
}

} // namespace

// Windowed decoders are found from their nodes' kinds, as built.
void warn_windowed_serving(
    const cudaq::qec::decoding::config::multi_decoder_config &config) {
  const bool final_row = std::any_of(
      config.syndrome_mapping.begin(), config.syndrome_mapping.end(),
      [](const auto &row) { return row.type == "final"; });
  for (const auto &cfg : config.decoders) {
    if (!cfg.task_graph ||
        std::none_of(cfg.task_graph->nodes.begin(), cfg.task_graph->nodes.end(),
                     [](const node_spec &node) {
                       return node.resolved_kind() == "decode_window" ||
                              declares_windows(node);
                     }))
      continue;
    if (!cfg.task_graph->options.async_streaming)
      CUDA_QEC_WARN("decoder {} runs a windowed task graph synchronously, so "
                    "its window decodes do not overlap later rounds; set "
                    "async_streaming",
                    cfg.id);
    if (!final_row)
      CUDA_QEC_WARN("decoder {} runs a windowed task graph, but "
                    "syndrome_mapping has no final row to end its shots",
                    cfg.id);
    if (cfg.dispatch == config::DecoderDispatch::device_graph)
      CUDA_QEC_WARN("decoder {} runs a windowed task graph, which is served "
                    "with dispatch: host only",
                    cfg.id);
  } // end - for(cfg)
} // end - warn_windowed_serving()

cudaq::qec::data_artifact_store
fill_data_artifact_store(const config::multi_decoder_config &config,
                         const std::filesystem::path &base_dir) {
  return fill_data_artifact_store(config, base_dir,
                                  read_pinned_stim_dems(config, base_dir));
}

// Templates first, so window entries, ingest layers and patterns find their
// context; then Stim DEMs, a pinned one from its checked read; then every
// window variant. Only the templates windows are built on are added:
// experiment_template is stricter than a plain decoder's dem_chunks, so
// building every template would reject models that decoders without windows
// accept.
cudaq::qec::data_artifact_store
fill_data_artifact_store(const config::multi_decoder_config &config,
                         const std::filesystem::path &base_dir,
                         const pinned_stim_dems &pinned) {
  cudaq::qec::data_artifact_store store;
  const auto entry_name = [](const config::data_artifact &entry) {
    return "data_artifacts." + entry.name;
  };
  const auto decoder_name = [](const config::decoder_config &decoder) {
    return "decoder " + std::to_string(decoder.id);
  };
  // A context that names no template is rejected with the window entries
  // below.
  for (const auto &entry : config.data_artifacts) {
    if (!entry.window)
      continue;
    const auto context =
        std::find_if(config.data_artifacts.begin(), config.data_artifacts.end(),
                     [&](const config::data_artifact &e) {
                       return e.name == entry.context;
                     });
    if (context != config.data_artifacts.end() && context->dem_chunks)
      at(entry_name(*context),
         [&] { store.add_template(*context->dem_chunks); });
  }
  // The template a node with layers, or a pattern, runs on, its own or its
  // decoder's; one with neither is rejected with the layers below.
  for (const auto &decoder : config.decoders) {
    if (!decoder.task_graph)
      continue;
    for_each_node(decoder.task_graph->nodes, [&](const node_spec &node) {
      const auto spec = node_template(
          decoder, node, decoder_name(decoder) + ", node '" + node.id + "'");
      // node_template() gives a node its own dem_chunks ahead of its
      // decoder's, unless it has matrices of its own.
      const bool own = node.dem_chunks && node.D_sparse.empty();
      if ((node.windows.empty() && !declares_windows(node)) || !spec)
        return;
      at(own ? decoder_name(decoder) + ", node '" + node.id + "'"
             : decoder_name(decoder),
         [&] { store.add_template(*spec); });
    });
  }

  // Each read carries its hash, so the store does not hash the text again.
  for (const auto &entry : config.data_artifacts) {
    if (!entry.sha256.empty()) {
      const auto &read = pinned_read(pinned, entry);
      store.add_stim_dem(read.text, read.sha256);
    } else if (const auto read = read_stim_dem_entry(entry, base_dir);
               !read.text.empty()) {
      store.add_stim_dem(read.text, read.sha256);
    }
  }

  for (const auto &entry : config.data_artifacts) {
    if (!entry.window)
      continue;
    const auto context =
        std::find_if(config.data_artifacts.begin(), config.data_artifacts.end(),
                     [&](const config::data_artifact &e) {
                       return e.name == entry.context;
                     });
    // Parsing checks the context, but a configuration built in code has not
    // been parsed.
    if (entry.context.empty())
      throw std::runtime_error(entry_name(entry) +
                               ": a window entry needs a context naming a "
                               "dem_chunks entry");
    if (context == config.data_artifacts.end() || !context->dem_chunks)
      throw std::runtime_error(entry_name(entry) + ": context '" +
                               entry.context + "' is not a dem_chunks entry");
    at(entry_name(entry), [&] {
      store.add_windows(store.find_template(*context->dem_chunks),
                        *entry.window);
    });
  }
  for (const auto &decoder : config.decoders) {
    if (!decoder.task_graph)
      continue;
    for_each_node(decoder.task_graph->nodes, [&](const node_spec &node) {
      const auto where = decoder_name(decoder) + ", node '" + node.id + "'";
      const auto spec = node_template(decoder, node, where);
      // Expanded chunks keep dem_chunks beside the flat matrices they make,
      // so name why it does not apply.
      const bool expanded = node.D_sparse.empty() && decoder.dem_chunks &&
                            !decoder.H_sparse.empty();
      const auto no_template = [&] {
        return std::runtime_error(
            where + " has windows but no dem_chunks template" +
            (expanded ? ": its decoder's dem_chunks is expanded into "
                        "H_sparse, and a node beside flat matrices runs on "
                        "them; give the node dem_chunks of its own"
                      : ""));
      };
      cudaq::qec::node_pattern::window_layers generated;
      std::shared_ptr<const cudaq::qec::experiment_template> tmpl;
      bool declared = false;
      // A pattern's layers are its windows <id>.<layer>. The registry lock
      // keeps its hook registered while the hook runs, and only then: the
      // requests it returns are plain data, and building their windows,
      // the costly part, needs no lock.
      {
        const auto kind_lock = cudaq::qec::lock_node_kind_registry();
        const auto *pattern =
            cudaq::qec::find_node_pattern(node.resolved_kind());
        declared = pattern && pattern->windows;
        if (declared) {
          if (!spec)
            throw no_template();
          tmpl = store.find_template(*spec);
          at(where, [&] {
            generated = pattern->windows(node.node_params.map(), *tmpl);
          });
        }
      }
      if (declared) {
        for (const auto &[layer, request] : generated)
          at(where + ", window '" + node.id + "." + layer + "'",
             [&] { store.add_windows(tmpl, request); });
        return;
      }
      if (node.windows.empty())
        return;
      if (!spec)
        throw no_template();
      for (const auto &layer : node.windows) {
        const auto layer_where = where + ", layer '" + layer.layer + "'";
        const auto tmpl = store.find_template(*spec);
        // A layer builds its own request. While that equals the window entry
        // it names, as parsing leaves it, the entry describes the layer and
        // must be on the node's template; an edited layer is written inline
        // by to_yaml_str(), so its name no longer applies. The window-entry
        // pass has already checked the entry's context.
        if (!layer.artifact.empty()) {
          const auto entry = std::find_if(config.data_artifacts.begin(),
                                          config.data_artifacts.end(),
                                          [&](const config::data_artifact &e) {
                                            return e.name == layer.artifact;
                                          });
          if (entry == config.data_artifacts.end() || !entry->window)
            throw std::runtime_error(layer_where + ": '" + layer.artifact +
                                     "' is not a window entry");
          const auto context = std::find_if(
              config.data_artifacts.begin(), config.data_artifacts.end(),
              [&](const config::data_artifact &e) {
                return e.name == entry->context;
              });
          if (*entry->window == layer.request &&
              store.find_template(*context->dem_chunks) != tmpl)
            throw std::runtime_error(layer_where + ": window entry '" +
                                     layer.artifact + "' is built on '" +
                                     entry->context +
                                     "', a different template from the node's");
        }
        at(layer_where, [&] { store.add_windows(tmpl, layer.request); });
      } // end - for(layer)
    });
  } // end - for(decoder)
  return store;
} // end - fill_data_artifact_store()

} // namespace cudaq::qec::decoding::host
