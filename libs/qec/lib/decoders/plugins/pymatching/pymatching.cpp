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
#include <span>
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

/// @brief Restores the edge weights lowered between the two passes of a
/// correlated decode.
///
/// Constructed with nullptr for an uncorrelated decode, where it does nothing.
/// Weights are restored in the destructor so that a throw from either pass
/// cannot leave the decoder reweighted for its next call.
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

// Widest column of H that enable_correlations will split. The split search
// tracks the detectors it has already placed in one 64-bit mask; Stim's
// decomposition search is bounded the same way.
constexpr std::size_t max_hyperedge_detectors = 64;

// Most branches the split search may visit for one column. A column on 12
// detectors with every pair and boundary edge needs 315,516 and one on 14
// needs 5,383,622, so this admits the first and refuses the second after
// a few milliseconds of search.
constexpr std::size_t max_split_search_steps = 1'000'000;

// Two splits whose summed log probabilities differ by less than this
// fraction of the sum are equally likely. Summing up to 64 logs in a
// different order moves the sum by about 1e-14 of itself; splits that differ
// by so little in the model are not worth telling apart.
constexpr double split_tie_tolerance = 1e-12;

/// @brief The detectors of one column of a CSC matrix, ascending.
using index_span = std::span<const std::uint32_t>;

/// @brief Column `col` of `csc`, which must be in CSC layout.
index_span column_of(const cudaq::qec::sparse_binary_matrix &csc,
                     std::size_t col) {
  const auto &ptr = csc.ptr();
  const auto *indices = csc.indices().data();
  return {indices + ptr[col], indices + ptr[col + 1]};
}

/// @brief The observables each column of O flips, ascending, in one array:
/// a model has too many columns to give each a vector of its own.
struct column_observable_lists {
  /// Column c owns observables[offsets[c], offsets[c + 1]).
  std::vector<std::size_t> offsets;
  std::vector<std::size_t> observables;

  std::span<const std::size_t> of(std::size_t col) const {
    return {observables.data() + offsets[col],
            observables.data() + offsets[col + 1]};
  }
};

/// @brief Lists the observables each column of O flips. Without O, no column
/// flips any.
column_observable_lists
observables_by_column(const cudaq::qec::sparse_binary_matrix *O,
                      std::size_t num_columns) {
  column_observable_lists lists;

  lists.offsets.assign(num_columns + 1, 0);
  if (O == nullptr)
    return lists;
  // Row order makes each column's list ascending.
  const auto O_csr = O->to_csr();
  const auto &ptr = O_csr.ptr();
  const auto &columns = O_csr.indices();
  std::vector<std::size_t> next;
  for (const auto col : columns)
    ++lists.offsets[col + 1];
  for (std::size_t col = 0; col < num_columns; ++col)
    lists.offsets[col + 1] += lists.offsets[col];
  lists.observables.resize(columns.size());
  next.assign(lists.offsets.begin(), lists.offsets.end() - 1);
  for (std::size_t observable = 0; observable + 1 < ptr.size(); ++observable)
    for (auto i = ptr[observable]; i < ptr[observable + 1]; ++i)
      lists.observables[next[columns[i]]++] = observable;
  return lists;
} // end - observables_by_column()

/// @brief A matching edge that some graphlike column of H provides.
struct known_edge {
  /// First column of H on the edge. It supplies the edge's observables.
  std::size_t column = 0;
  /// Probability that an odd number of the graphlike columns on the edge fire.
  /// Zero until the edge's first column is indexed: a rate is positive.
  double probability = 0.0;
};

/// @brief The edges that graphlike columns of H provide, by their detectors.
///
/// Flat arrays, as a model has too many edges for a tree of them: pair edges
/// are stored by lower detector with their partners sorted, and every
/// detector has a slot for its boundary edge. An edge's id is its slot.
class known_edge_index {
public:
  /// What find() returns for an edge no column provides.
  static constexpr auto no_edge = std::numeric_limits<std::size_t>::max();

  known_edge_index() = default;

  /// Collects the edges of the one- and two-detector columns of `H_csc`.
  explicit known_edge_index(const cudaq::qec::sparse_binary_matrix &H_csc) {
    const std::size_t num_detectors = H_csc.num_rows();
    std::vector<std::uint64_t> pairs;

    boundary_present_.assign(num_detectors, 0);
    for (std::size_t col = 0; col < H_csc.num_cols(); ++col) {
      const auto rows = column_of(H_csc, col);
      if (rows.size() == 1)
        boundary_present_[rows[0]] = 1;
      else if (rows.size() == 2)
        pairs.push_back((std::uint64_t{rows[0]} << 32) | rows[1]);
    }
    std::sort(pairs.begin(), pairs.end());
    pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
    offsets_.assign(num_detectors + 1, 0);
    partners_.reserve(pairs.size());
    for (const auto pair : pairs) {
      ++offsets_[(pair >> 32) + 1];
      partners_.push_back(static_cast<std::uint32_t>(pair));
    }
    for (std::size_t i = 0; i < num_detectors; ++i)
      offsets_[i + 1] += offsets_[i];
    edges_.resize(pairs.size() + num_detectors);
  } // end - known_edge_index()

  /// The id of `edge`, or no_edge if no column provides it.
  std::size_t find(const edge_key &edge) const {
    if (edge.first == -1)
      return boundary_present_[edge.second] ? boundary_id(edge.second)
                                            : no_edge;
    const auto begin = partners_.begin() + offsets_[edge.first];
    const auto end = partners_.begin() + offsets_[edge.first + 1];
    const auto found = std::lower_bound(begin, end, edge.second);
    if (found == end || *found != edge.second)
      return no_edge;
    return found - partners_.begin();
  }

  /// The slot of `detector`'s boundary edge, whether or not a column has it.
  std::size_t boundary_id(std::size_t detector) const {
    return partners_.size() + detector;
  }

  std::size_t num_ids() const { return edges_.size(); }
  known_edge &operator[](std::size_t id) { return edges_[id]; }
  const known_edge &operator[](std::size_t id) const { return edges_[id]; }

private:
  /// Pair edges of lower detector d are partners_[offsets_[d], offsets_[d+1]).
  std::vector<std::size_t> offsets_;
  std::vector<std::uint32_t> partners_;
  /// Whether some column is the boundary edge of each detector.
  std::vector<char> boundary_present_;
  /// By id: the pair edges, then one boundary slot per detector.
  std::vector<known_edge> edges_;
};

/// @brief What a hyperedge split is searched against.
struct hyperedge_split_context {
  /// Detectors of the column being split, ascending.
  index_span detectors;
  /// Edges a part may be.
  const known_edge_index &known_edges;
  /// Observables flipped by each column of H.
  const column_observable_lists &column_observables;
};

/// @brief The best split find_hyperedge_split() has seen.
struct hyperedge_split {
  bool found = false;
  /// Sum of log(probability) over the edges of the parts.
  double log_probability = 0.0;
  /// Column of H standing for each part, in search order.
  std::vector<std::size_t> parts;
};

/// @brief Buffers the split search reuses from one column to the next, so
/// that it allocates nothing once they have grown.
struct hyperedge_split_scratch {
  hyperedge_split best;
  /// Branches visited for the current column.
  std::size_t steps = 0;
  /// The parts placed so far.
  std::vector<std::size_t> parts;
  /// The observables still to cancel after each number of parts.
  std::vector<std::vector<std::size_t>> observables{max_hyperedge_detectors +
                                                    1};
};

// Depth-first search for the most likely split of a hyperedge column into
// known edges.
//
// A split is valid when its parts cover the column's detectors exactly and
// their observables cancel `remaining_observables`. Among valid splits the
// one whose edges are most probable wins, scored by the product of the edges'
// standalone probabilities (`log_probability` is the sum so far). On a
// circuit-level model this picks the edges that single faults also produce,
// which is what Stim's per-channel decomposition does with knowledge a matrix
// lacks.
//
// Splits are visited in the order of Stim's global decomposition pass
// (brute_force_decomp_helper): the lowest detector not yet placed is paired
// with each later unplaced detector in ascending order, then tried alone as a
// boundary edge. Equally likely splits, to within split_tie_tolerance, keep
// the first one visited. `placed` has bit i set once detectors[i] is in a
// part. The cost is exponential only in how many known edges join the
// column's own detectors, and the search gives up once scratch.steps passes
// max_split_search_steps. The best split is left in scratch.best.
void find_hyperedge_split(const hyperedge_split_context &context,
                          std::size_t start, std::uint64_t placed,
                          std::span<const std::size_t> remaining_observables,
                          double log_probability,
                          hyperedge_split_scratch &scratch) {
  const std::size_t num_detectors = context.detectors.size();
  auto &parts = scratch.parts;
  auto &best = scratch.best;
  auto &next_observables = scratch.observables[parts.size()];

  if (++scratch.steps > max_split_search_steps)
    return;
  // Every further part lowers the likelihood, so a branch that is already no
  // better than the best split cannot beat it. Stopping on a tie is what
  // keeps the first of two equally likely splits.
  if (best.found && log_probability <= best.log_probability +
                                           split_tie_tolerance *
                                               std::abs(best.log_probability))
    return;
  while (start < num_detectors && ((placed >> start) & 1))
    ++start;
  if (start == num_detectors) {
    if (remaining_observables.empty()) {
      best.found = true;
      best.log_probability = log_probability;
      best.parts = parts;
    }
    return;
  }
  placed |= std::uint64_t{1} << start;

  // partner == num_detectors stands for the boundary.
  for (std::size_t partner = start + 1; partner <= num_detectors; ++partner) {
    const bool boundary = partner == num_detectors;
    edge_key edge{-1, context.detectors[start]};

    if (!boundary && ((placed >> partner) & 1))
      continue;
    if (!boundary)
      edge = {context.detectors[start], context.detectors[partner]};
    const auto id = context.known_edges.find(edge);
    if (id == known_edge_index::no_edge)
      continue;
    const auto &known = context.known_edges[id];

    const auto flipped = context.column_observables.of(known.column);
    next_observables.clear();
    std::set_symmetric_difference(
        remaining_observables.begin(), remaining_observables.end(),
        flipped.begin(), flipped.end(), std::back_inserter(next_observables));
    parts.push_back(known.column);
    find_hyperedge_split(
        context, start + 1,
        boundary ? placed : placed | (std::uint64_t{1} << partner),
        next_observables, log_probability + std::log(known.probability),
        scratch);
    parts.pop_back();
  } // end - for(partner)
} // end - find_hyperedge_split()

// Probability that exactly one of two independent events occurs, written as
// PyMatching combines parallel mechanisms.
double combine_independent(double p1, double p2) {
  return p1 * (1 - p2) + p2 * (1 - p1);
}

// The boundary end of an edge in mechanism_edge::nodes. It sorts after every
// detector, as PyMatching's SIZE_MAX does.
constexpr std::uint64_t boundary_node = 0xFFFFFFFF;

/// @brief One edge of a mechanism: its id, and its detectors packed so that
/// they sort as PyMatching orders edges: the lower detector in the high half,
/// the upper one or boundary_node in the low half.
struct mechanism_edge {
  std::size_t id = 0;
  std::uint64_t nodes = 0;
};

/// @brief How likely the edges of the matching graph are to fire, alone and
/// with each other.
///
/// This is what PyMatching's add_decomposed_error_to_joint_probabilities
/// collects, in flat arrays indexed by edge id: its map of maps holds a tree
/// node per pair of edges, which dominated the time to build a decoder.
struct edge_correlations {
  /// One mechanism's contribution to a pair of its edges.
  struct pair_entry {
    std::uint32_t causal = 0;
    std::uint64_t affected = 0;
    double probability = 0.0;
  };

  /// Probability that each edge fires, by id.
  std::vector<double> marginals;
  /// Every ordered pair of edges that share a mechanism, in column order.
  std::vector<pair_entry> pairs;

  /// Records that `edges` fire together with probability `probability`.
  void add_mechanism(double probability,
                     std::span<const mechanism_edge> edges) {
    for (std::size_t a = 0; a < edges.size(); ++a)
      for (std::size_t b = a + 1; b < edges.size(); ++b) {
        pairs.push_back({static_cast<std::uint32_t>(edges[a].id),
                         edges[b].nodes, probability});
        pairs.push_back({static_cast<std::uint32_t>(edges[b].id),
                         edges[a].nodes, probability});
      }
    for (const auto &edge : edges) {
      if (edge.id >= marginals.size())
        marginals.resize(edge.id + 1, 0.0);
      marginals[edge.id] = combine_independent(marginals[edge.id], probability);
    }
  } // end - add_mechanism()
};
} // namespace

/// @brief This is a wrapper around the PyMatching library that implements the
/// MWPM decoder.
///
/// With the `enable_correlations` parameter, a column of H with more than two
/// detectors is one correlated mechanism. It is split into the most likely set
/// of existing edges at construction, and each decode runs PyMatching's
/// two-pass correlated
/// matching: match, lower the weight of the edges that the matched ones imply,
/// match again, restore.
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

  // Collects the edges that graphlike columns of H provide. A hyperedge split
  // may only use these. Each takes its observables from the first column on
  // it, which are also the ones an independent merge keeps in the graph, and
  // its probability from all the columns on it combined as independent events.
  known_edge_index index_graphlike_columns(const sparse_binary_matrix &H_csc) {
    known_edge_index known_edges(H_csc);

    for (std::size_t col = 0; col < H_csc.num_cols(); ++col) {
      const auto col_rows = column_of(H_csc, col);
      const double rate = error_rate_vec[col];
      if (col_rows.empty() || col_rows.size() > 2)
        continue;
      auto &known = known_edges[known_edges.find(edge_of(col_rows))];
      if (known.probability == 0.0)
        known = {col, rate};
      else
        known.probability = combine_independent(rate, known.probability);
    }
    return known_edges;
  } // end - index_graphlike_columns()

  // Splits hyperedge column `col` into known edges and leaves the column of H
  // standing for each part in scratch.best.parts. Throws when the column is
  // too wide for the search, the search runs out of steps, or no split
  // reproduces both its detectors and its observables.
  void split_hyperedge_column(std::size_t col, index_span col_rows,
                              const known_edge_index &known_edges,
                              const column_observable_lists &column_observables,
                              hyperedge_split_scratch &scratch) {
    const hyperedge_split_context context{col_rows, known_edges,
                                          column_observables};

    if (col_rows.size() > max_hyperedge_detectors)
      throw std::invalid_argument(
          "pymatching: column " + std::to_string(col) + " of H has " +
          std::to_string(col_rows.size()) +
          " detectors; enable_correlations supports at most " +
          std::to_string(max_hyperedge_detectors));
    scratch.best.found = false;
    scratch.best.parts.clear();
    scratch.parts.clear();
    scratch.steps = 0;
    find_hyperedge_split(context, 0, 0, column_observables.of(col), 0.0,
                         scratch);
    // A split found before the search gave up is not known to be the best.
    if (scratch.steps > max_split_search_steps)
      throw std::invalid_argument(
          "pymatching: the split search for column " + std::to_string(col) +
          " of H, which has " + std::to_string(col_rows.size()) +
          " detectors, exceeded " + std::to_string(max_split_search_steps) +
          " steps. With enable_correlations, too many one- and two-detector "
          "columns of H join the column's own detectors");
    if (!scratch.best.found)
      throw std::invalid_argument(
          "pymatching: column " + std::to_string(col) + " of H has " +
          std::to_string(col_rows.size()) +
          " detectors and cannot be split into existing edges. With "
          "enable_correlations, every part of the split must be a column of "
          "H with one or two detectors, and the parts' observables must "
          "combine to the column's");
  } // end - split_hyperedge_column()

  // The edge of a graphlike column, from its one or two detectors.
  edge_key edge_of(index_span col_rows) {
    // -1 is the boundary. Named as int64_t so the conditional does not
    // convert it to the unsigned detector index type.
    const int64_t other_end =
        col_rows.size() == 2 ? static_cast<int64_t>(col_rows[1]) : -1;
    return make_canonical_edge(col_rows[0], other_end);
  }

  // The id of `edge` for edge_correlations, and its detectors as PyMatching
  // orders them. Every edge of the graph is a known edge.
  static mechanism_edge mechanism_edge_of(const edge_key &edge,
                                          const known_edge_index &known_edges) {
    mechanism_edge out;

    out.id = known_edges.find(edge);
    if (edge.first == -1)
      out.nodes =
          (static_cast<std::uint64_t>(edge.second) << 32) | boundary_node;
    else
      out.nodes = (static_cast<std::uint64_t>(edge.first) << 32) |
                  static_cast<std::uint64_t>(edge.second);
    return out;
  }

  // Gives each edge of the graph the weights it implies for the edges it
  // shares a mechanism with, exactly as PyMatching's
  // populate_implied_edge_weights does from its map: the pairs of one causal
  // edge are folded in column order and listed in PyMatching's edge order.
  void populate_implied_edge_weights(edge_correlations &correlations,
                                     const known_edge_index &known_edges) {
    using pair_entry = edge_correlations::pair_entry;
    auto &pairs = correlations.pairs;
    const auto &marginals = correlations.marginals;
    std::vector<std::size_t> offsets(marginals.size() + 1, 0);
    std::vector<pair_entry> by_causal(pairs.size());

    // A stable counting sort by causal edge keeps the column order.
    for (const auto &pair : pairs)
      ++offsets[pair.causal + 1];
    for (std::size_t id = 0; id < marginals.size(); ++id)
      offsets[id + 1] += offsets[id];
    {
      auto next = offsets;
      for (const auto &pair : pairs)
        by_causal[next[pair.causal]++] = pair;
    }
    for (auto &edge : user_graph.edges) {
      const auto low = std::min(edge.node1, edge.node2);
      const auto high = std::max(edge.node1, edge.node2);
      const edge_key key{high == SIZE_MAX ? -1 : static_cast<int64_t>(low),
                         high == SIZE_MAX ? static_cast<int64_t>(low)
                                          : static_cast<int64_t>(high)};
      const auto id = mechanism_edge_of(key, known_edges).id;
      // As PyMatching skips an edge that no mechanism fires.
      if (id >= marginals.size() || marginals[id] == 0)
        continue;
      const auto begin = by_causal.begin() + offsets[id];
      const auto end = by_causal.begin() + offsets[id + 1];
      const double marginal = marginals[id];
      std::stable_sort(begin, end,
                       [](const pair_entry &a, const pair_entry &b) {
                         return a.affected < b.affected;
                       });
      for (auto run = begin; run != end;) {
        double joint = 0.0;
        const auto affected = run->affected;
        const std::size_t node2 = affected & boundary_node;
        for (; run != end && run->affected == affected; ++run)
          joint = combine_independent(joint, run->probability);
        // PyMatching caps an implied probability at 0.5: a larger one would
        // be a negative weight.
        edge.implied_weights_for_other_edges.push_back(
            {static_cast<std::size_t>(affected >> 32),
             node2 == boundary_node ? SIZE_MAX : node2,
             pm::to_weight_for_correlations(std::min(0.5, joint / marginal))});
      } // end - for(run)
    } // end - for(edge)
  } // end - populate_implied_edge_weights()

  // Sizes the buffers PyMatching saves lowered weights in, so that a correlated
  // decode allocates nothing. Each matched edge applies its own list once and
  // each entry lowers at most the two directions of one edge.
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

    if (params.contains("enable_correlations"))
      enable_correlations_ = params.get<bool>("enable_correlations");
    if (enable_correlations_) {
      // Correlations are joint probabilities of edges, so they need the rates,
      // and an edge's marginal is only right if parallel columns combine as
      // independent events.
      if (error_rate_vec.empty())
        throw std::invalid_argument(
            "pymatching: enable_correlations requires error_rate_vec");
      if (merge_strategy_explicit &&
          merge_strategy_enum != pm::MERGE_STRATEGY::INDEPENDENT)
        throw std::invalid_argument(
            "pymatching: enable_correlations requires merge_strategy "
            "\"independent\"");
      // A split is trusted only once it reproduces the column's observables.
      // Without any, the most probable split by detectors alone can be
      // logically wrong and decode worse than uncorrelated matching. A
      // zero-row O, as a windowed decoder passes, names none either.
      if (get_inputs().num_observables() == 0)
        throw std::invalid_argument(
            "pymatching: enable_correlations requires an observable model "
            "(O) with at least one observable, also for error output; a "
            "hyperedge split is checked against the observables");
      merge_strategy_enum = pm::MERGE_STRATEGY::INDEPENDENT;
    }

    // The observables the graph's edges carry: none for an error frame.
    column_observable_lists graph_observables;
    if (decode_to_observables) {
      const auto &O = get_inputs().observable_flips_matrix();
      if (O.num_cols() != block_size)
        throw std::runtime_error(
            "Observable matrix column count must equal block_size");
      graph_observables = observables_by_column(&O, block_size);
      if (!merge_strategy_explicit)
        merge_strategy_enum = pm::MERGE_STRATEGY::INDEPENDENT;
    } else {
      graph_observables = observables_by_column(nullptr, block_size);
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
    const auto H_csc = H.to_csc();

    // Correlated mode only. A split is checked against each column's
    // observables whatever the output basis, so they are read here even when
    // the graph itself carries none.
    known_edge_index known_edges;
    column_observable_lists checked_observables;
    edge_correlations correlations;
    hyperedge_split_scratch split_scratch;
    std::vector<mechanism_edge> mechanism;
    if (enable_correlations_) {
      known_edges = index_graphlike_columns(H_csc);
      if (!decode_to_observables)
        checked_observables = observables_by_column(
            &get_inputs().observable_flips_matrix(), block_size);
      correlations.marginals.assign(known_edges.num_ids(), 0.0);
    }
    const auto &column_observables =
        decode_to_observables ? graph_observables : checked_observables;
    // add_or_merge_edge takes a vector; this one is reused for every edge.
    std::vector<std::size_t> edge_observables;
    const auto &parts = split_scratch.best.parts;

    for (std::size_t col = 0; col < block_size; col++) {
      double weight = 1.0;
      if (col < error_rate_vec.size()) {
        weight = -std::log(error_rate_vec[col] / (1.0 - error_rate_vec[col]));
      }
      const auto col_rows = column_of(H_csc, col);
      const auto observables = graph_observables.of(col);
      edge_observables.assign(observables.begin(), observables.end());
      if (col_rows.size() == 2) {
        if (!decode_to_observables)
          record_error_column(edge_of(col_rows), col, weight);
        user_graph.add_or_merge_edge(col_rows[0], col_rows[1], edge_observables,
                                     weight, 0.0, merge_strategy_enum);
      } else if (col_rows.size() == 1) {
        if (!decode_to_observables)
          record_error_column(edge_of(col_rows), col, weight);
        user_graph.add_or_merge_boundary_edge(col_rows[0], edge_observables,
                                              weight, 0.0, merge_strategy_enum);
      } else if (enable_correlations_ && col_rows.size() > 2) {
        // The column's probability goes onto every edge it splits into, as
        // PyMatching does for a decomposed detector error model.
        split_hyperedge_column(col, col_rows, known_edges, column_observables,
                               split_scratch);
        for (const auto part : parts) {
          const auto part_rows = column_of(H_csc, part);
          const auto part_observables = graph_observables.of(part);
          edge_observables.assign(part_observables.begin(),
                                  part_observables.end());
          if (part_rows.size() == 2)
            user_graph.add_or_merge_edge(part_rows[0], part_rows[1],
                                         edge_observables, weight, 0.0,
                                         merge_strategy_enum);
          else
            user_graph.add_or_merge_boundary_edge(part_rows[0],
                                                  edge_observables, weight, 0.0,
                                                  merge_strategy_enum);
        }
      } else {
        throw std::runtime_error("Invalid column in H: " + std::to_string(col) +
                                 " has " + std::to_string(col_rows.size()) +
                                 " ones. Must have 1 or 2 ones.");
      }
      if (enable_correlations_) {
        // The edges that fire together: a graphlike column's own, or a wide
        // column's parts.
        mechanism.clear();
        if (col_rows.size() <= 2)
          mechanism.push_back(
              mechanism_edge_of(edge_of(col_rows), known_edges));
        else
          for (const auto part : parts)
            mechanism.push_back(mechanism_edge_of(
                edge_of(column_of(H_csc, part)), known_edges));
        correlations.add_mechanism(error_rate_vec[col], mechanism);
      }
    } // end - for(col)
    if (enable_correlations_)
      populate_implied_edge_weights(correlations, known_edges);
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
    // Declared after the claim so the weights are restored before it is
    // released.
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
      // First pass. Each matched edge then lowers the weight of the edges it
      // shares a mechanism with, and the decode below is the second pass on
      // the reweighted graph. PyMatching's own correlated entry points do the
      // same but allocate their edge list on every call.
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
      for (size_t i = 0; i < edges.size(); i += 2) {
        auto edge = make_canonical_edge(edges.at(i), edges.at(i + 1));
        auto col_idx = error_column(edge);
        output[col_idx] = 1.0;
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
         }});
  }
};
pymatching_schema_registrar register_pymatching_schema;
} // namespace

} // namespace cudaq::qec
