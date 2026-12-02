/*
 * SPDX-FileCopyrightText: Copyright (c) 2022 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "pymatching/sparse_blossom/driver/mwpm_decoding.h"
#include "pymatching/sparse_blossom/driver/user_graph.h"
#include "cudaq/qec/decoder.h"
#include "cudaq/qec/decoder_config_schema.h"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Enable this to debug decode times.
#define PERFORM_TIMING 0

namespace cudaq::qec {

namespace {
/// @brief Claims exclusive use of a decoder for the duration of a decode.
///
/// The matching state and scratch buffers belong to the decoder, not the call,
/// so overlapping decodes corrupt each other. Rejecting the second is the best
/// available outcome. Costs one uncontended atomic exchange per decode.
class decode_exclusive_guard {
public:
  explicit decode_exclusive_guard(std::atomic<bool> &active) : active_(active) {
    if (active_.exchange(true))
      throw std::runtime_error(
          "pymatching: a decode is already running on this decoder. Its "
          "matching state and scratch buffers are per decoder, so decodes "
          "cannot overlap; serialize the calls or give each concurrent caller "
          "its own decoder.");
  }

  // A throwing constructor means no destructor, so a rejected call cannot
  // release the owner's claim.
  ~decode_exclusive_guard() { active_.store(false); }

  decode_exclusive_guard(const decode_exclusive_guard &) = delete;
  decode_exclusive_guard &operator=(const decode_exclusive_guard &) = delete;

private:
  std::atomic<bool> &active_;
};

/// @brief Restores the edge weights a correlated decode lowered, including on
/// a throw. A null Mwpm, for an uncorrelated decode, makes it a no-op.
class reweight_undo_guard {
public:
  explicit reweight_undo_guard(pm::Mwpm *mwpm) : mwpm_(mwpm) {}

  ~reweight_undo_guard() {
    if (mwpm_ == nullptr)
      return;
    mwpm_->flooder.graph.undo_reweights();
    mwpm_->search_flooder.graph.undo_reweights();
  }

  reweight_undo_guard(const reweight_undo_guard &) = delete;
  reweight_undo_guard &operator=(const reweight_undo_guard &) = delete;

private:
  pm::Mwpm *mwpm_;
};

/// Canonical detector pair of a matching edge: `first <= second`, and `first`
/// is -1 for a boundary edge.
using edge_key = std::pair<int64_t, int64_t>;

// Widest column enable_correlations will split: the search tracks placed
// detectors in one 64-bit mask, as Stim's does.
constexpr std::size_t max_hyperedge_detectors = 64;

/// @brief Lists the observables each column of O flips, in ascending order.
std::vector<std::vector<std::size_t>>
observables_by_column(const cudaq::qec::sparse_binary_matrix &O,
                      std::size_t num_columns) {
  std::vector<std::vector<std::size_t>> result(num_columns);
  const auto O_sparse = O.to_nested_csr();

  for (std::size_t observable = 0; observable < O_sparse.size(); ++observable)
    for (auto error : O_sparse[observable])
      result[error].push_back(observable);
  return result;
}

/// @brief What a column of H is, as a windowed decoder describes its slice of
/// the model. Every column of an unsliced model is whole.
enum class column_role : std::uint8_t {
  whole,       ///< A fault mechanism with all of its detectors.
  truncated,   ///< A fault mechanism that a window boundary has cut.
  not_a_fault, ///< A virtual column, such as a window's unknown input.
};

/// @brief A matching edge that some graphlike column of H provides.
struct known_edge {
  /// False when only virtual columns provide the edge: no split can use it.
  bool usable = false;
  /// The column standing for the edge in a split: its first whole fault
  /// column, else its first truncated one.
  std::size_t column = 0;
  /// Probability that an odd number of its graphlike fault columns fire.
  double probability = 0.0;
  /// Whether `column` is whole, so that its observables are the edge's own.
  bool whole = false;
};

/// @brief What a hyperedge split is searched against.
struct hyperedge_split_context {
  /// Detectors of the column being split, ascending.
  const std::vector<std::uint32_t> &detectors;
  /// Edges a part may be, keyed by their detectors.
  const std::map<edge_key, known_edge> &known_edges;
  /// Observables flipped by each column of H, ascending.
  const std::vector<std::vector<std::size_t>> &column_observables;
  /// False for a truncated column: its observables are the whole mechanism's,
  /// which its remaining detectors cannot reproduce.
  bool check_observables = true;
  /// Whether one part may be a remnant edge: one or two detectors that no
  /// column of H has an edge on. Tried only when no other split exists.
  bool allow_remnant = false;
};

// Reads decoder parameter `key` as a list of column indices; absent is empty.
// C++ callers store std::vector<std::size_t>; Python and YAML give doubles.
std::vector<std::size_t>
column_list_param(const cudaqx::heterogeneous_map &params,
                  const std::string &key, std::size_t num_columns) {
  std::vector<std::size_t> columns;
  std::vector<double> values;
  bool is_list = true;

  if (!params.contains(key))
    return columns;
  // heterogeneous_map::get() throws on a type it does not hold.
  try {
    columns = params.get<std::vector<std::size_t>>(key);
  } catch (const std::exception &) {
    try {
      values = params.get<std::vector<double>>(key);
    } catch (const std::exception &) {
      try {
        const auto ints = params.get<std::vector<int>>(key);
        values.assign(ints.begin(), ints.end());
      } catch (const std::exception &) {
        is_list = false;
      }
    }
  }
  if (!is_list)
    throw std::invalid_argument("pymatching: " + key +
                                " must be a list of column indices");
  for (const auto value : values) {
    if (value < 0.0 || value != std::floor(value))
      throw std::invalid_argument("pymatching: " + key +
                                  " must hold column indices, not " +
                                  std::to_string(value));
    columns.push_back(static_cast<std::size_t>(value));
  }
  for (const auto column : columns)
    if (column >= num_columns)
      throw std::invalid_argument("pymatching: " + key + " names column " +
                                  std::to_string(column) + ", but H has " +
                                  std::to_string(num_columns) + " columns");
  return columns;
} // end - column_list_param()

/// @brief A split of a hyperedge column, complete or under construction.
struct hyperedge_split {
  bool found = false;
  /// Sum of log(probability) over the known-edge parts.
  double log_probability = 0.0;
  /// Column of H standing for each known-edge part, in search order.
  std::vector<std::size_t> parts;
  /// The remnant-edge part, if any.
  bool has_remnant = false;
  edge_key remnant{-1, -1};
  /// What the other parts leave of the column's observables.
  std::vector<std::size_t> remnant_observables;
};

// Depth-first search for the most likely split of a hyperedge column.
//
// A split covers the column's detectors with known edges whose observables
// cancel `remaining_observables`, plus at most one remnant edge, which takes
// the observables left over (see hyperedge_split_context). The split whose
// known edges are most probable wins; on a circuit-level model those are the
// edges that single faults produce.
//
// Splits are visited in the order of Stim's global decomposition pass: the
// lowest unplaced detector is paired with each later one in ascending order,
// then tried alone as a boundary edge. Ties keep the first visited. `placed`
// has bit i set once detectors[i] is in a part.
void find_hyperedge_split(const hyperedge_split_context &context,
                          std::size_t start, std::uint64_t placed,
                          const std::vector<std::size_t> &remaining_observables,
                          hyperedge_split &current, hyperedge_split &best) {
  const std::size_t num_detectors = context.detectors.size();
  const double log_probability = current.log_probability;

  // A further known edge only lowers the likelihood, so prune a branch that
  // is no better than the best split; equality keeps the first of a tie.
  if (best.found && log_probability <= best.log_probability)
    return;
  while (start < num_detectors && ((placed >> start) & 1))
    ++start;
  if (start == num_detectors) {
    if (current.has_remnant || !context.check_observables ||
        remaining_observables.empty()) {
      best = current;
      best.found = true;
      if (current.has_remnant && context.check_observables)
        best.remnant_observables = remaining_observables;
    }
    return;
  }
  placed |= std::uint64_t{1} << start;

  // partner == num_detectors stands for the boundary.
  for (std::size_t partner = start + 1; partner <= num_detectors; ++partner) {
    const bool boundary = partner == num_detectors;
    const auto next_placed =
        boundary ? placed : placed | (std::uint64_t{1} << partner);
    edge_key edge{-1, context.detectors[start]};
    std::vector<std::size_t> next_observables;

    if (!boundary && ((placed >> partner) & 1))
      continue;
    if (!boundary)
      edge = {context.detectors[start], context.detectors[partner]};
    const auto known = context.known_edges.find(edge);
    if (known == context.known_edges.end()) {
      // No column has an edge here, so it can be the one remnant edge.
      if (!context.allow_remnant || current.has_remnant)
        continue;
      current.has_remnant = true;
      current.remnant = edge;
      find_hyperedge_split(context, start + 1, next_placed,
                           remaining_observables, current, best);
      current.has_remnant = false;
      continue;
    }
    // An edge only truncated columns provide has unknown observables.
    if (!known->second.usable ||
        (context.check_observables && !known->second.whole))
      continue;

    if (context.check_observables) {
      const auto &flipped = context.column_observables[known->second.column];
      std::set_symmetric_difference(
          remaining_observables.begin(), remaining_observables.end(),
          flipped.begin(), flipped.end(), std::back_inserter(next_observables));
    }
    current.parts.push_back(known->second.column);
    current.log_probability =
        log_probability + std::log(known->second.probability);
    find_hyperedge_split(context, start + 1, next_placed, next_observables,
                         current, best);
    current.log_probability = log_probability;
    current.parts.pop_back();
  } // end - for(partner)
} // end - find_hyperedge_split()
} // namespace

/// @brief This is a wrapper around the PyMatching library that implements the
/// MWPM decoder.
///
/// With `enable_correlations`, a column of H with more than two detectors is
/// one correlated mechanism: it is split into edges at construction, and each
/// decode matches, lowers the weights the matched edges imply, matches again
/// and restores them.
class pymatching : public decoder {
private:
  pm::UserGraph user_graph;
  pm::Mwpm *mwpm = nullptr;

  // Input parameters
  std::vector<double> error_rate_vec;
  // Error-output instances default to DISALLOW. Observable-output instances
  // default to INDEPENDENT to match upstream PyMatching's
  // from_detector_error_model behavior.
  pm::MERGE_STRATEGY merge_strategy_enum = pm::MERGE_STRATEGY::DISALLOW;
  bool merge_strategy_explicit = false;
  // Set by the enable_correlations parameter.
  bool enable_correlations_ = false;

  // Construction-time maps preserve the selected column for each merge policy.
  std::map<std::pair<int64_t, int64_t>, size_t> edge2col_idx;
  std::map<std::pair<int64_t, int64_t>, double> edge2weight;
  static constexpr auto invalid_error_column =
      std::numeric_limits<std::size_t>::max();
  // Immutable, compressed adjacency lookup for error reconstruction. Boundary
  // edges have a direct index; ordinary neighbors are sorted within each row.
  std::vector<std::size_t> error_column_offsets, error_columns,
      boundary_error_columns;
  std::vector<std::uint32_t> error_column_neighbors;
  // A remnant edge has no column: the lookup gives it block_size + r, and an
  // error frame flips remnant_report_columns[offsets[r], offsets[r + 1]).
  std::vector<std::size_t> remnant_report_offsets{0};
  std::vector<std::size_t> remnant_report_columns;

  bool decode_to_observables = false;
  // Scratch buffers reused across decode() calls so a steady-state decode
  // allocates nothing. decode() already mutates the shared Mwpm state, so it
  // was never safe to call concurrently on one instance; reusing these adds no
  // new constraint. Each is reset explicitly at its use site: PyMatching XORs
  // into the observable array and appends to the edge list, so neither may
  // carry over the previous call's contents.
  std::vector<uint64_t> detection_events;
  std::vector<uint8_t> obs_scratch;
  std::vector<int64_t> edges_scratch;

  // Set for the duration of decode(). See decode_exclusive_guard.
  std::atomic<bool> decode_active{false};

  // Helper function to make a canonical edge from two nodes.
  std::pair<int64_t, int64_t> make_canonical_edge(int64_t node1,
                                                  int64_t node2) {
    return std::make_pair(std::min(node1, node2), std::max(node1, node2));
  }

  void record_error_column(const std::pair<int64_t, int64_t> &edge,
                           std::size_t column, double weight) {
    auto [column_it, inserted] = edge2col_idx.try_emplace(edge, column);
    if (inserted) {
      edge2weight.emplace(edge, weight);
      return;
    }

    const bool replace = merge_strategy_enum == pm::MERGE_STRATEGY::REPLACE;
    const bool smaller =
        merge_strategy_enum == pm::MERGE_STRATEGY::SMALLEST_WEIGHT &&
        weight < edge2weight.at(edge);
    if (replace || smaller) {
      column_it->second = column;
      edge2weight.at(edge) = weight;
    }
  }

  void prepare_error_column_lookup(std::size_t detectors) {
    error_column_offsets.assign(detectors + 1, 0);
    boundary_error_columns.assign(detectors, invalid_error_column);
    for (const auto &[edge, column] : edge2col_idx) {
      if (edge.first == -1)
        boundary_error_columns.at(edge.second) = column;
      else
        ++error_column_offsets.at(edge.first + 1);
    }
    for (std::size_t i = 1; i < error_column_offsets.size(); ++i)
      error_column_offsets[i] += error_column_offsets[i - 1];
    error_column_neighbors.reserve(error_column_offsets.back());
    error_columns.reserve(error_column_offsets.back());
    // std::map iterates canonical pairs in detector/neighbor order, so no
    // additional sort or change to the chosen error column is required.
    for (const auto &[edge, column] : edge2col_idx)
      if (edge.first != -1) {
        error_column_neighbors.push_back(edge.second);
        error_columns.push_back(column);
      }
    edge2col_idx.clear();
    edge2weight.clear();
  }

  std::size_t error_column(const std::pair<int64_t, int64_t> &edge) const {
    if (edge.first == -1) {
      const auto column = boundary_error_columns.at(edge.second);
      if (column != invalid_error_column)
        return column;
    } else {
      const auto begin =
          error_column_neighbors.begin() + error_column_offsets.at(edge.first);
      const auto end = error_column_neighbors.begin() +
                       error_column_offsets.at(edge.first + 1);
      const auto found = std::lower_bound(begin, end, edge.second);
      if (found != end && *found == edge.second)
        return error_columns[found - error_column_neighbors.begin()];
    }
    throw std::out_of_range("pymatching: matched edge has no error column");
  }

  // Indexes the edges that graphlike columns of H provide (see known_edge).
  // An edge's observables are those of its first whole column, as an
  // independent merge keeps them, and its probability combines its fault
  // columns as independent events.
  std::map<edge_key, known_edge>
  index_graphlike_columns(const std::vector<std::vector<std::uint32_t>> &H_e2d,
                          const std::vector<column_role> &column_roles) {
    std::map<edge_key, known_edge> known_edges;

    for (std::size_t col = 0; col < H_e2d.size(); ++col) {
      const auto &col_rows = H_e2d[col];
      const double rate = error_rate_vec[col];
      const bool whole = column_roles[col] == column_role::whole;
      if (col_rows.empty() || col_rows.size() > 2)
        continue;
      // -1 is the boundary; int64_t keeps the conditional from converting it
      // to the unsigned detector index type.
      const int64_t other_end =
          col_rows.size() == 2 ? static_cast<int64_t>(col_rows[1]) : -1;
      auto &known = known_edges[make_canonical_edge(col_rows[0], other_end)];
      if (column_roles[col] == column_role::not_a_fault)
        continue;
      if (!known.usable) {
        known = {true, col, rate, whole};
        continue;
      }
      known.probability =
          rate * (1.0 - known.probability) + known.probability * (1.0 - rate);
      if (whole && !known.whole) {
        known.column = col;
        known.whole = true;
      }
    } // end - for(col)
    return known_edges;
  } // end - index_graphlike_columns()

  // Splits hyperedge column `col` into known edges, or failing that into
  // known edges and one remnant edge. Throws if neither exists or the column
  // is too wide for the search.
  hyperedge_split split_hyperedge_column(
      std::size_t col, const std::vector<std::uint32_t> &col_rows,
      const std::map<edge_key, known_edge> &known_edges,
      const std::vector<std::vector<std::size_t>> &column_observables,
      bool truncated) {
    hyperedge_split best;
    hyperedge_split current;
    const std::vector<std::size_t> no_observables;
    const auto &observables =
        truncated ? no_observables : column_observables[col];
    hyperedge_split_context context{col_rows, known_edges, column_observables,
                                    !truncated};

    if (col_rows.size() > max_hyperedge_detectors)
      throw std::invalid_argument(
          "pymatching: column " + std::to_string(col) + " of H has " +
          std::to_string(col_rows.size()) +
          " detectors; enable_correlations supports at most " +
          std::to_string(max_hyperedge_detectors));
    find_hyperedge_split(context, 0, 0, observables, current, best);
    if (!best.found) {
      context.allow_remnant = true;
      find_hyperedge_split(context, 0, 0, observables, current, best);
    }
    if (!best.found)
      throw std::invalid_argument(
          "pymatching: column " + std::to_string(col) + " of H has " +
          std::to_string(col_rows.size()) +
          " detectors and cannot be split into existing edges. With "
          "enable_correlations, every part of the split must be a fault "
          "column of H with one or two detectors" +
          (truncated ? std::string(" (truncated column)")
                     : std::string(" that is not truncated, and the parts' "
                                   "observables must combine to the "
                                   "column's")) +
          "; only one part may instead be one or two detectors that no "
          "column of H has an edge on");
    return best;
  } // end - split_hyperedge_column()

  // Tells PyMatching that the edges of `parts`, and `remnant` if given, fire
  // together with probability `probability`. A graphlike column is its own
  // only part.
  void record_mechanism(double probability,
                        const std::vector<std::size_t> &parts,
                        const edge_key *remnant,
                        const std::vector<std::vector<std::uint32_t>> &H_e2d,
                        std::map<std::pair<size_t, size_t>,
                                 std::map<std::pair<size_t, size_t>, double>>
                            &joint_probabilities) {
    pm::DecomposedDemError mechanism;

    mechanism.probability = probability;
    // PyMatching marks the boundary end of an edge with SIZE_MAX.
    for (const auto part : parts) {
      const auto &part_rows = H_e2d[part];
      pm::UserEdge component{};
      component.node1 = part_rows[0];
      component.node2 = part_rows.size() == 2 ? part_rows[1] : SIZE_MAX;
      mechanism.components.push_back(component);
    }
    if (remnant != nullptr) {
      pm::UserEdge component{};
      component.node1 = remnant->second;
      component.node2 = remnant->first == -1 ? SIZE_MAX : remnant->first;
      mechanism.components.push_back(component);
    }
    pm::add_decomposed_error_to_joint_probabilities(mechanism,
                                                    joint_probabilities);
  } // end - record_mechanism()

  // Adds the remnant edge of wide column `col` to the graph. For an error
  // frame it is reported as `col` and the columns of its other parts, which
  // together fire exactly its detectors; a shared remnant edge is reported
  // through the first column that left it.
  void add_remnant_edge(std::size_t col, const hyperedge_split &split,
                        double weight) {
    const std::vector<std::size_t> no_observables;
    const auto &observables =
        decode_to_observables ? split.remnant_observables : no_observables;

    if (split.remnant.first == -1)
      user_graph.add_or_merge_boundary_edge(split.remnant.second, observables,
                                            weight, 0.0, merge_strategy_enum);
    else
      user_graph.add_or_merge_edge(split.remnant.first, split.remnant.second,
                                   observables, weight, 0.0,
                                   merge_strategy_enum);
    if (decode_to_observables || edge2col_idx.count(split.remnant) != 0)
      return;
    record_error_column(split.remnant,
                        block_size + remnant_report_offsets.size() - 1, weight);
    remnant_report_columns.push_back(col);
    remnant_report_columns.insert(remnant_report_columns.end(),
                                  split.parts.begin(), split.parts.end());
    remnant_report_offsets.push_back(remnant_report_columns.size());
  } // end - add_remnant_edge()

  // Reserves PyMatching's buffers for lowered weights so a correlated decode
  // allocates nothing: each matched edge applies its list once, and each
  // entry lowers at most the two directions of one edge.
  void reserve_reweight_buffers() {
    std::size_t num_implied_weights = 0;

    for (const auto &edge : user_graph.edges)
      num_implied_weights += edge.implied_weights_for_other_edges.size();
    mwpm->flooder.graph.previous_weights.reserve(2 * num_implied_weights);
    mwpm->search_flooder.graph.previous_weights.reserve(2 *
                                                        num_implied_weights);
  }

#if PERFORM_TIMING
  // 0: reduce syndrome to detection events, 1: matching, 2: total.
  static constexpr size_t NUM_TIMING_STEPS = 3;
  std::array<double, NUM_TIMING_STEPS> decode_times;
#endif

public:
  pymatching(cudaq::qec::decoder_init inputs, decoder_output_request request,
             const cudaqx::heterogeneous_map &params)
      : decoder(std::move(inputs), request) {
    if (request.has_auxiliary_outputs())
      throw std::invalid_argument(
          "pymatching does not produce auxiliary outputs");
    const auto &H = get_inputs().detector_error_matrix();
    error_rate_vec = get_inputs().error_rates();
    decode_to_observables = request.primary == decode_result_type::observables;

    if (!error_rate_vec.empty()) {
      if (error_rate_vec.size() != block_size) {
        throw std::runtime_error("error_rate_vec must be of size block_size");
      }
      // Validate that the values in the error_rate_vec are between 0 and 0.5.
      // Values > 0.5 would have negative LLR, which is not supported by
      // PyMatching.
      for (auto error_rate : error_rate_vec) {
        if (error_rate <= 0.0 || error_rate > 0.5) {
          throw std::runtime_error(
              "error_rate_vec value is out of range (0, 0.5]");
        }
      }
    }

    if (params.contains("merge_strategy")) {
      std::string merge_strategy = params.get<std::string>("merge_strategy");
      if (merge_strategy == "disallow") {
        merge_strategy_enum = pm::MERGE_STRATEGY::DISALLOW;
      } else if (merge_strategy == "independent") {
        merge_strategy_enum = pm::MERGE_STRATEGY::INDEPENDENT;
      } else if (merge_strategy == "smallest_weight") {
        merge_strategy_enum = pm::MERGE_STRATEGY::SMALLEST_WEIGHT;
      } else if (merge_strategy == "keep_original") {
        merge_strategy_enum = pm::MERGE_STRATEGY::KEEP_ORIGINAL;
      } else if (merge_strategy == "replace") {
        merge_strategy_enum = pm::MERGE_STRATEGY::REPLACE;
      } else {
        throw std::runtime_error(
            "merge_strategy must be one of: disallow, independent, "
            "smallest_weight, keep_original, replace");
      }
      merge_strategy_explicit = true;
    }

    // Filled in correlated mode only; see column_role.
    std::vector<column_role> column_roles;
    if (params.contains("enable_correlations"))
      enable_correlations_ = params.get<bool>("enable_correlations");
    if (enable_correlations_) {
      // Correlations are joint edge probabilities: they need the rates, and
      // marginals that combine parallel columns as independent events.
      if (error_rate_vec.empty())
        throw std::invalid_argument(
            "pymatching: enable_correlations requires error_rate_vec");
      if (merge_strategy_explicit &&
          merge_strategy_enum != pm::MERGE_STRATEGY::INDEPENDENT)
        throw std::invalid_argument(
            "pymatching: enable_correlations requires merge_strategy "
            "\"independent\"");
      // A split is trusted only when it reproduces the column's observables;
      // chosen by detectors alone it can be logically wrong. A zero-row O, as
      // a windowed decoder may pass, names none either.
      if (get_inputs().num_observables() == 0)
        throw std::invalid_argument(
            "pymatching: enable_correlations requires an observable model "
            "(O) with at least one observable, also for error output; a "
            "hyperedge split is checked against the observables");
      // A window's description of its slice of the model.
      const auto truncated =
          column_list_param(params, "truncated_columns", block_size);
      const auto not_faults =
          column_list_param(params, "virtual_columns", block_size);
      // Truncated and virtual columns have no observables of their own, so
      // the graph could not carry any for an observable result.
      if (decode_to_observables && !(truncated.empty() && not_faults.empty()))
        throw std::invalid_argument(
            "pymatching: truncated_columns and virtual_columns require error "
            "output");
      column_roles.assign(block_size, column_role::whole);
      for (const auto col : truncated)
        column_roles[col] = column_role::truncated;
      for (const auto col : not_faults) {
        if (column_roles[col] == column_role::truncated)
          throw std::invalid_argument(
              "pymatching: column " + std::to_string(col) +
              " is in both truncated_columns and virtual_columns");
        column_roles[col] = column_role::not_a_fault;
      }
      merge_strategy_enum = pm::MERGE_STRATEGY::INDEPENDENT;
    }

    std::vector<std::vector<size_t>> errs2observables(block_size);
    if (decode_to_observables) {
      const auto &O = get_inputs().observable_flips_matrix();
      if (O.num_cols() != block_size)
        throw std::runtime_error(
            "Observable matrix column count must equal block_size");
      errs2observables = observables_by_column(O, block_size);
      if (!merge_strategy_explicit)
        merge_strategy_enum = pm::MERGE_STRATEGY::INDEPENDENT;
    }

    user_graph =
        decode_to_observables
            ? pm::UserGraph(H.num_rows(), get_inputs().num_observables())
            : pm::UserGraph(H.num_rows());

    H.validate_sorted_unique_indices("pymatching");

    // PyMatching dispatches on per-column nnz in {1, 2}. We deliberately do
    // NOT canonicalize H as a whole here: that would couple this wrapper to the
    // column-level semantics of a shared utility and risk silently reordering
    // or dropping the caller's columns. Instead we iterate the caller's columns
    // in their original order. This guarantees by construction that result
    // index `col` always maps back to the caller's column `col`.
    std::vector<std::vector<std::uint32_t>> H_e2d = H.to_nested_csc();

    // Correlated mode only. A split is checked against the observables
    // whatever the output basis, so they are read even for an error frame.
    std::map<edge_key, known_edge> known_edges;
    std::vector<std::vector<std::size_t>> column_observables;
    std::map<std::pair<size_t, size_t>,
             std::map<std::pair<size_t, size_t>, double>>
        joint_probabilities;
    hyperedge_split split;
    if (enable_correlations_) {
      known_edges = index_graphlike_columns(H_e2d, column_roles);
      column_observables =
          decode_to_observables
              ? errs2observables
              : observables_by_column(get_inputs().observable_flips_matrix(),
                                      block_size);
    }

    for (std::size_t col = 0; col < block_size; col++) {
      double weight = 1.0;
      if (col < error_rate_vec.size()) {
        weight = -std::log(error_rate_vec[col] / (1.0 - error_rate_vec[col]));
      }
      const auto &col_rows = H_e2d[col];
      if (col_rows.size() == 2) {
        if (!decode_to_observables)
          record_error_column(make_canonical_edge(col_rows[0], col_rows[1]),
                              col, weight);
        user_graph.add_or_merge_edge(col_rows[0], col_rows[1],
                                     errs2observables.at(col), weight, 0.0,
                                     merge_strategy_enum);
      } else if (col_rows.size() == 1) {
        if (!decode_to_observables)
          record_error_column(make_canonical_edge(col_rows[0], -1), col,
                              weight);
        user_graph.add_or_merge_boundary_edge(col_rows[0],
                                              errs2observables.at(col), weight,
                                              0.0, merge_strategy_enum);
      } else if (enable_correlations_ && col_rows.size() > 2) {
        // The column's probability goes onto every edge it splits into, as
        // PyMatching does for a decomposed detector error model.
        if (column_roles[col] == column_role::not_a_fault)
          throw std::invalid_argument(
              "pymatching: virtual_columns names column " +
              std::to_string(col) + ", which has " +
              std::to_string(col_rows.size()) +
              " detectors; a virtual column has one or two");
        split = split_hyperedge_column(
            col, col_rows, known_edges, column_observables,
            column_roles[col] == column_role::truncated);
        for (const auto part : split.parts) {
          const auto &part_rows = H_e2d[part];
          if (part_rows.size() == 2)
            user_graph.add_or_merge_edge(part_rows[0], part_rows[1],
                                         errs2observables.at(part), weight, 0.0,
                                         merge_strategy_enum);
          else
            user_graph.add_or_merge_boundary_edge(
                part_rows[0], errs2observables.at(part), weight, 0.0,
                merge_strategy_enum);
        }
        if (split.has_remnant)
          add_remnant_edge(col, split, weight);
      } else {
        throw std::runtime_error("Invalid column in H: " + std::to_string(col) +
                                 " has " + std::to_string(col_rows.size()) +
                                 " ones. Must have 1 or 2 ones.");
      }
      if (enable_correlations_) {
        if (col_rows.size() <= 2) {
          split = {};
          split.parts.assign(1, col);
        }
        record_mechanism(error_rate_vec[col], split.parts,
                         split.has_remnant ? &split.remnant : nullptr, H_e2d,
                         joint_probabilities);
      }
    } // end - for(col)
    if (enable_correlations_)
      user_graph.populate_implied_edge_weights(joint_probabilities);
    // The first pass of a correlated decode matches to edges, which needs the
    // search graph even for observable output.
    this->mwpm = decode_to_observables && !enable_correlations_
                     ? &user_graph.get_mwpm()
                     : &user_graph.get_mwpm_with_search_graph();
    if (enable_correlations_)
      reserve_reweight_buffers();
    if (!decode_to_observables)
      prepare_error_column_lookup(H.num_rows());
    detection_events.reserve(syndrome_size);
    edges_scratch.reserve(block_size * 2);
    obs_scratch.resize(get_inputs().num_observables());
#if PERFORM_TIMING
    std::fill(decode_times.begin(), decode_times.end(), 0.0);
#endif
  }

  /// @brief Decode the syndrome using the MWPM decoder.
  /// @param syndrome The syndrome to decode.
  /// @return The decoder result.
  /// @throws std::invalid_argument if the syndrome length is not the number of
  /// detectors, std::runtime_error if no matching solution is found or a
  /// decode is already running on this decoder, or std::out_of_range if an
  /// edge is not found in the prepared error-column lookup.
  decoder_result decode(const std::vector<float_t> &syndrome) override {
    check_syndrome_size(syndrome.size());
    const decode_exclusive_guard guard(decode_active);
    // After the claim, so the weights are restored before it is released.
    const reweight_undo_guard undo_reweights(enable_correlations_ ? mwpm
                                                                  : nullptr);
    const auto result_size =
        decode_to_observables ? get_inputs().num_observables() : block_size;
    decoder_result result{false, std::vector<float_t>(result_size, float_t{0})};
    auto *output = result.result.data();
#if PERFORM_TIMING
    auto t0 = std::chrono::high_resolution_clock::now();
#endif

    detection_events.clear();
    detection_events.reserve(syndrome.size());
    for (size_t i = 0; i < syndrome.size(); i++)
      if (cudaq::qec::convert_soft_to_hard(syndrome[i]))
        detection_events.push_back(i);
#if PERFORM_TIMING
    auto t1 = std::chrono::high_resolution_clock::now();
#endif
    if (enable_correlations_) {
      // First pass: matched edges lower the weight of the edges they share a
      // mechanism with, and the decode below is the second pass. Sequenced
      // here because PyMatching's correlated entry points allocate per call.
      edges_scratch.clear();
      pm::decode_detection_events_to_edges(*mwpm, detection_events,
                                           edges_scratch);
      mwpm->flooder.graph.reweight_for_edges(edges_scratch);
      mwpm->search_flooder.graph.reweight_for_edges(edges_scratch);
    }
    if (decode_to_observables) {
      if (mwpm->flooder.graph.num_observables < 64) {
        auto res = pm::decode_detection_events_for_up_to_64_observables(
            *mwpm, detection_events, /*edge_correlations=*/false);
        for (size_t i = 0; i < mwpm->flooder.graph.num_observables; i++) {
          output[i] =
              static_cast<float_t>(res.obs_mask & (1ULL << i) ? 1.0 : 0.0);
        }
      } else {
        pm::total_weight_int weight = 0;
        // PyMatching XORs its prediction in, so start from a cleared frame.
        obs_scratch.assign(mwpm->flooder.graph.num_observables, 0);
        pm::decode_detection_events(*mwpm, detection_events, obs_scratch.data(),
                                    weight, /*edge_correlations=*/false);
        for (size_t i = 0; i < mwpm->flooder.graph.num_observables; i++) {
          output[i] = static_cast<float_t>(obs_scratch[i]);
        }
      }
    } else {
      // PyMatching appends to the edge list without clearing it first.
      edges_scratch.clear();
      pm::decode_detection_events_to_edges(*mwpm, detection_events,
                                           edges_scratch);
      // Loop over the edge pairs to reconstruct errors.
      const auto &edges = edges_scratch;
      assert(edges.size() % 2 == 0);
      // A remnant edge names several columns, and a column named twice
      // cancels, so flip rather than set.
      const auto flip = [output](std::size_t col) {
        output[col] = output[col] == float_t{0} ? float_t{1} : float_t{0};
      };
      for (size_t i = 0; i < edges.size(); i += 2) {
        auto edge = make_canonical_edge(edges.at(i), edges.at(i + 1));
        auto col_idx = error_column(edge);
        if (col_idx < block_size) {
          flip(col_idx);
          continue;
        }
        for (auto at = remnant_report_offsets[col_idx - block_size];
             at < remnant_report_offsets[col_idx - block_size + 1]; ++at)
          flip(remnant_report_columns[at]);
      }
    }
#if PERFORM_TIMING
    auto t2 = std::chrono::high_resolution_clock::now();
    decode_times[0] +=
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() /
        1e6;
    decode_times[1] +=
        std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count() /
        1e6;
    decode_times[2] +=
        std::chrono::duration_cast<std::chrono::microseconds>(t2 - t0).count() /
        1e6;
#endif
    result.converged = true;
    return result;
  }

  virtual ~pymatching() {
#if PERFORM_TIMING
    for (int i = 0; i < NUM_TIMING_STEPS; i++) {
      std::cout << "Decode time[" << i << "]: " << decode_times[i] << " seconds"
                << std::endl;
    }
#endif
  }

  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      pymatching, static std::unique_ptr<decoder> create(
                      cudaq::qec::decoder_init inputs,
                      std::optional<decoder_output_request> output,
                      const cudaqx::heterogeneous_map &params) {
        const auto request =
            output.value_or(decoder_output_request{decode_result_type::errors});
        return std::make_unique<pymatching>(std::move(inputs), request, params);
      })
};

CUDAQ_EXT_PT_REGISTER_TYPE(pymatching)

// Parameter schema for the realtime decoding YAML (`decoder_custom_args` for
// `type: pymatching`, and the trt_decoder `global_decoder_params` section when
// `global_decoder: pymatching`). Registered here so the schema ships with the
// decoder itself.
namespace {
struct pymatching_schema_registrar {
  pymatching_schema_registrar() {
    using k = cudaq::qec::decoding::config::param_kind;
    cudaq::qec::decoding::config::register_decoder_schema(
        {"pymatching",
         {
             {"merge_strategy", k::string},
             {"enable_correlations", k::boolean},
             // Column indices; the schema has no integer list.
             {"truncated_columns", k::f64_vec},
             {"virtual_columns", k::f64_vec},
         }});
  }
};
pymatching_schema_registrar register_pymatching_schema;
} // namespace

} // namespace cudaq::qec
