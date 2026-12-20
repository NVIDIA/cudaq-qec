/* -*- C++ -*-
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// One chunk of a detector error model (extended_dem) with named seam
// boundaries, plus the operations that compose chunks into a flat
// detector_error_model.
//
// Build:
//   extended_dem_from_css_matrices()        — one-round chunk from CSS matrices
//   dem_chunk_from_spec(spec, seam_names)   — from a DemChunkSpec
//   dem_chunks_from_spec(spec)              — expand a full DemChunksSpec
//
// Compose:
//   dem_stitch(a, b, from, to)     — contract two adjacent chunks
//   dem_stitch_all(chunks, ...)    — left-fold stitch over a list
//   dem_stitch_merged(chunks, ...) — stitch then merge duplicate columns
//   dem_close(dem, to_seam)        — collapse a single chunk to a flat DEM
//   dem_close_all(chunks, ...)     — O(T) close without quadratic stitching
//
// Merge:
//   dem_merge_duplicate_columns    — collapse identical fault columns
//   are_dem_columns_unique         — check for duplicates
//   assert_dem_columns_unique      — throw if duplicates found
//
// Streaming helpers:
//   dem_chunk_rounds               — how many measurement rounds a chunk spans
//   dem_chunks_to_rounds           — total rounds across a list
//   dem_chunks_to_detector_round   — per-detector round index
//   dem_chunks_to_compact_chain    — stand-in chain for a repeating spec
//   dem_chunks_to_o_sparse         — observable-flip map, flattened
//   dem_chunks_to_o_chunked        — observable-flip map, chunking preserved
//   dem_chunks_to_pcm              — parity-check matrix
//
// The matching D_sparse map is memory-circuit-specific, so it lives in
// dem_chunks_memory.h (dem_chunks_to_d_sparse) rather than here.
//
// Each chunk holds a single H matrix (all detector rows) plus a list of named
// seam descriptors that identify which row bands participate in stitching.
// Interior rows are the complement — rows of H not covered by any seam.
//
// Standard seam names for memory experiments (defined in seam_name::):
//   prev_round  — incoming syndrome boundary
//   next_round  — outgoing syndrome boundary
//
// Seam and phase names are auto-derived from the name string via a compile-time
// FNV1a hash so the user never assigns an ID manually. A name registry
// (seam_id::register_name / seam_id::name) is available for diagnostics.

#pragma once

#include "cudaq/qec/code_matrices.h"
#include "cudaq/qec/detector_error_model.h"
#include "cudaq/qec/sparse_binary_matrix.h"
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cudaq::qec {

// ---------------------------------------------------------------------------
// seam_id / phase_id — compile-time hash type
// ---------------------------------------------------------------------------

/// @brief Compile-time FNV1a-32 hash of a name string.
constexpr uint32_t fnv1a_32(const char *s, uint32_t h = 2166136261u) noexcept {
  return *s ? fnv1a_32(s + 1, (h ^ static_cast<uint8_t>(*s)) * 16777619u) : h;
}

/// @brief Lightweight identifier for a named seam or phase.
///
/// The value is the FNV1a-32 hash of the name string, computed at compile
/// time. Two seam_ids are equal iff they were constructed from the same name.
/// The same string always produces the same ID, so no registry is required
/// for identity comparison. A name registry is available via register_name()
/// and name() for human-readable diagnostics and error messages.
struct seam_id {
  uint32_t value = 0;

  constexpr seam_id() noexcept = default;
  constexpr explicit seam_id(const char *name) noexcept
      : value(fnv1a_32(name)) {}

  constexpr bool operator==(seam_id o) const noexcept {
    return value == o.value;
  }
  constexpr bool operator!=(seam_id o) const noexcept {
    return value != o.value;
  }
  constexpr bool operator<(seam_id o) const noexcept { return value < o.value; }

  /// Register a display name for diagnostics. Same name is a no-op; a
  /// different name for the same id throws (FNV1a-32 collision).
  static void register_name(seam_id id, std::string_view name);

  /// Return the registered name, or "seam:<hex>" if not registered.
  std::string name() const;

  /// Inverse of name(): "seam:<hex>" is the id it spells, left unregistered so
  /// the placeholder does not claim the id; any other name is hashed and
  /// registered.
  /// @throws std::invalid_argument on a collision, as register_name().
  static seam_id from_name(std::string_view name);
};

/// @brief Same type as seam_id; separate alias for readability at call sites
/// that refer to phase identities rather than seam identities.
using phase_id = seam_id;

// ---------------------------------------------------------------------------
// Standard names
// ---------------------------------------------------------------------------

namespace seam_name {
/// Incoming syndrome boundary.
constexpr seam_id prev_round{"prev_round"};
/// Outgoing syndrome boundary.
constexpr seam_id next_round{"next_round"};
///@cond INTERNAL
static_assert(prev_round != next_round,
              "seam_id hash collision between prev_round and next_round");
///@endcond
} // namespace seam_name

namespace phase_name {
/// First round; string value "init". C++ identifier prefixed to avoid clash
/// with context-sensitive keywords.
constexpr phase_id dem_init{"init"};
/// Repeated middle round; string value "bulk".
constexpr phase_id dem_bulk{"bulk"};
/// Last round; string value "final".
constexpr phase_id dem_final{"final"};
///@cond INTERNAL
static_assert(dem_init != dem_bulk && dem_bulk != dem_final,
              "phase_id hash collision in standard phase names");
///@endcond
} // namespace phase_name

// ---------------------------------------------------------------------------
// extended_dem
// ---------------------------------------------------------------------------

/// @brief One DEM chunk with named seam boundaries.
///
/// H holds all detector rows (seam bands + interior rows). Each named seam is
/// a contiguous row band within H, identified by a seam_id and
/// [row_begin, row_end). Interior rows are H rows not covered by any seam.
/// O holds the observable-flip rows (decoder output).
///
/// For a one-round CSS chunk built by extended_dem_from_css_matrices():
///   H rows [0, d):   prev_round seam
///   H rows [d, 2d):  next_round seam
///   H rows [2d, ..): interior (empty for a single round)
struct extended_dem {
  sparse_binary_matrix H; ///< All detector rows: seam bands + interior
  sparse_binary_matrix O; ///< [k x n_faults] observable-flip rows
  // Future (non-memory): sparse_binary_matrix L; // logical-frame rows
  // Future (heralded):   sparse_binary_matrix V; // virtual detector rows
  std::vector<double> error_rates; ///< one per fault column

  /// Named seam descriptor: which rows in H form this seam.
  struct seam {
    seam_id id;
    uint32_t row_begin = 0;
    uint32_t row_end = 0;
    uint32_t num_rows() const { return row_end - row_begin; }
  };
  std::vector<seam> seams; ///< named seam row bands

  /// One tag per seam row, stored flat in seams[] order.
  ///
  /// A tag is meant to name the physical check behind a seam row, and
  /// dem_stitch() compares tags across a contracted boundary. Be aware that
  /// both in-tree producers -- extended_dem_from_css_matrices() and
  /// dem_chunk_from_spec() -- number tags positionally as 0..width-1 within
  /// each seam. For chunks built either way the two sides therefore hold
  /// identical sequences whenever their widths agree, so the tag comparison
  /// reduces to the width comparison made just before it and rules out
  /// nothing extra. Notably, two chunks from unrelated codes that happen to
  /// share a seam width will stitch without complaint.
  ///
  /// The comparison only does independent work if a caller overwrites this
  /// field with identifiers of its own; neither the spec form nor its YAML
  /// schema carries tags, so that has to be done on the built chunk.
  std::vector<uint64_t> tags;

  // Accessors

  /// Number of fault columns (H.num_cols()).
  uint32_t num_faults() const;

  /// Total detector rows in H (seam rows + interior rows).
  uint32_t num_rows() const;

  /// Observable rows (O.num_rows()).
  uint32_t num_observables() const;

  /// Rows of H not covered by any seam band.
  uint32_t num_interior_rows() const;

  /// True if a seam with the given id exists.
  bool has_seam(seam_id id) const;

  /// Return the seam descriptor with the given id.
  /// @throws std::out_of_range if no such seam exists.
  const seam &get_seam(seam_id id) const;
  seam &get_seam(seam_id id);

  /// Append a new named seam. Throws if id is already present.
  seam &add_seam(seam_id id, uint32_t row_begin, uint32_t row_end);

  /// @brief Throw std::invalid_argument unless this chunk is internally
  /// consistent.
  ///
  /// Checks:
  ///   - H.num_cols() == error_rates.size()
  ///   - O.num_cols() == error_rates.size() (or O is empty)
  ///   - Each seam's row_begin <= row_end and row_end <= H.num_rows()
  ///   - No two non-empty seam row bands overlap
  ///   - tags.size() == sum of seam row counts
  ///
  /// O is exempt from the column check only when it is default-constructed
  /// (0 x 0), which is the "no observables" convention.
  ///
  /// @param context Prefix for the error message.
  void validate(const char *context) const;
};

// ---------------------------------------------------------------------------
// Build a one-round extended_dem from CSS matrices
// ---------------------------------------------------------------------------

/// @brief Build one middle-round extended_dem from CSS matrices and noise.
///
/// The chunk describes one round of checks between two other rounds. It holds
/// no state prep and no data readout, and it does not depend on a memory
/// basis. With n = n_qubits, nz = hz.num_rows(), nx = hx.num_rows(), and
/// d = nz + nx, the returned chunk has:
///
///   H: 2d rows, no interior rows. Within each band, the Z checks come first.
///     rows [0, d):   prev_round seam (this round's detectors)
///     rows [d, 2d):  next_round seam (the next round's detectors)
///   O: lz.num_rows() + lx.num_rows() rows, the lz rows first.
///   Columns, one per fault with a nonzero rate, in this order:
///     X on each qubit:  hz column in prev_round; lz column in O
///     Z on each qubit:  hx column in prev_round; lx column in O
///     Y on each qubit:  both of the above
///     flip of check k:  row k in prev_round and row k in next_round
///   error_rates: one entry per column. A check uses pm_per_check[k] (the
///     first d entries; the n readout entries are unused), else pm.
///   tags: 0..d-1 for each seam.
///
/// A fault keeps its column even if the column is all zero. If no rate is
/// nonzero, or the code is empty, the chunk is default-constructed (no
/// seams).
///
/// dem_close_all() on T copies gives T*d detectors and both observable
/// bases. This differs from dem_from_css_matrices(), which also models the
/// state prep and the data readout of one memory basis.
///
/// @param code  CSS code matrices.
/// @param noise Depolarizing noise rates.
/// @return      One middle-round extended_dem.
/// @throws std::invalid_argument on dimension or rate-vector size mismatch,
///         or if a rate is not a probability in [0, 1].
extended_dem extended_dem_from_css_matrices(const css_code_matrices &code,
                                            const css_noise_params &noise);

// ---------------------------------------------------------------------------
// Declarative chunk specs (the form carried in decoder configuration YAML)
// ---------------------------------------------------------------------------

/// @brief Per-seam sparse spec: rows for one named seam boundary.
///
/// H_sparse and O_sparse use the -1-terminated row encoding:
/// [0, 1, 5, -1, 1, 2, 6, -1] describes two rows.
struct dem_seam_spec {
  std::vector<std::int64_t> H_sparse; ///< -1-terminated syndrome rows
  std::vector<std::int64_t> O_sparse; ///< -1-terminated logical-frame rows
  bool operator==(const dem_seam_spec &) const = default;
};

struct seam_spec_entry {
  seam_id id;
  dem_seam_spec spec;
  bool operator==(const seam_spec_entry &) const = default;
};

/// @brief One DEM phase/chunk as flat index lists.
///
/// Two mutually exclusive forms:
///
///   Shorthand: H_sparse at chunk level. The expander assigns this single H
///   to every seam named in the connection (all seams share the same H rows).
///   Valid for CSS memory experiments where prev_round.H == next_round.H.
///
///   Full per-seam: seam_specs populated directly with per-seam H_sparse and
///   O_sparse. Required when seams carry different H rows (non-memory gadgets).
///
/// O_sparse at chunk level maps to extended_dem::O (the decoder observable).
struct dem_chunk_spec {
  uint64_t num_faults = 0;

  /// Shorthand: shared H for all seams. Mutually exclusive with seam_specs.
  std::vector<std::int64_t> H_sparse;

  /// Full per-seam form. Mutually exclusive with H_sparse.
  std::vector<seam_spec_entry> seam_specs;

  /// Chunk-level observable rows → extended_dem::O.
  std::vector<std::int64_t> O_sparse;

  std::vector<double> error_rates;

  /// Optional measurement-to-detector rows in the -1-terminated encoding, one
  /// per detector this chunk contributes when closed: its to_seam rows, then
  /// its interior rows. Indices count the previous round's measurements first
  /// and then this round's own: index j is the previous round's measurement j
  /// when j is below that round's measurement count, and otherwise this
  /// round's measurement j minus that count. Either every phase of a
  /// dem_chunks_spec carries rows or none does; with none, D follows the
  /// memory-experiment convention of dem_chunks_to_d_sparse().
  ///
  /// The window is those two rounds and no further back, which bounds what a
  /// measurement-free phase can sit between. Such a phase -- a transversal
  /// Clifford, a state preparation -- may form its own detectors from the
  /// round before it, but it then leaves that round unreachable to the phase
  /// after it, whose window starts at its own first measurement. A chain
  /// that must difference across such a gadget cannot say so here.
  std::vector<std::int64_t> D_sparse;

  /// Measurements this phase's round adds to the stream, when it differs from
  /// dem_chunks_spec::measurements_per_round (a final data readout, say).
  /// Like that field, it applies when the phases carry D_sparse rows; without
  /// them a round adds one measurement per detector.
  std::optional<uint64_t> num_measurements;

  /// Optional readout map, -1-terminated: one row per observable, listing
  /// the measurements of this phase's own round whose parity this round adds
  /// to the observable's raw value (the XOR over every round that reads it);
  /// an empty row adds nothing. A repeating phase may not carry it. The round
  /// has its measurement count when the phases carry D_sparse rows, else one
  /// measurement per detector.
  std::vector<std::int64_t> m2o_sparse;

  /// True when nothing has been set.
  bool is_empty() const;
  bool operator==(const dem_chunk_spec &) const = default;

  /// @brief Expand H_sparse shorthand into seam_specs using the provided IDs.
  ///
  /// No-op when seam_specs is already populated. The shorthand H_sparse is
  /// assigned to every seam in ids with an empty O_sparse.
  ///
  /// @param ids Seam IDs to create entries for (e.g. {next_round, prev_round})
  void expand(const std::vector<seam_id> &ids);

  /// @brief Check internal consistency.
  ///
  /// Validates num_faults, error_rates, mutual exclusion of H_sparse /
  /// seam_specs, and all H_sparse / O_sparse index lists.
  ///
  /// @param context Prefix for error messages.
  /// @throws std::invalid_argument on the first violation.
  void validate(const std::string &context) const;
};

/// @brief Build an extended_dem from a dem_chunk_spec.
///
/// Calls spec.expand(seam_names) to resolve the shorthand form if needed,
/// then materializes H (all seam bands stacked, interior empty) and O.
/// Tags are numbered positionally within each seam, 0..width-1, which leaves
/// dem_stitch()'s tag check equivalent to its width check; see
/// extended_dem::tags.
///
/// @param spec       Chunk to materialize.
/// @param seam_names Seam IDs for expand(); ignored when seam_specs is set.
/// @param context    Prefix for error messages.
/// @return           The chunk as an extended_dem.
/// @throws std::invalid_argument if the spec is inconsistent.
extended_dem dem_chunk_from_spec(const dem_chunk_spec &spec,
                                 const std::vector<seam_id> &seam_names = {},
                                 const std::string &context = "dem_chunk");

// ---------------------------------------------------------------------------
// Phase / connection specs for multi-phase decompositions
// ---------------------------------------------------------------------------

/// @brief Which seam of one phase contracts against which seam of the next.
struct seam_connection {
  seam_id from_seam; ///< seam contracting forward out of a phase
  seam_id to_seam;   ///< seam contracting backward into the next phase
  bool operator==(const seam_connection &) const = default;
};

/// @brief Directed edge in the phase graph: a shot may move from from_phase
/// to to_phase between consecutive rounds.
///
/// A self-connection (from_phase == to_phase) marks a repeating phase.
struct phase_connection {
  phase_id from_phase;
  phase_id to_phase;
  bool is_self() const { return from_phase == to_phase; }
  bool operator==(const phase_connection &) const = default;
};

struct phase_spec_entry {
  phase_id id;
  dem_chunk_spec spec;
  bool operator==(const phase_spec_entry &) const = default;
};

/// @brief Multi-phase DEM decomposition with arbitrary named phases.
///
/// Standard memory experiment (linear chain A → B×N → C):
///   connections = [{init,bulk}, {bulk,bulk}, {bulk,final}]
///   seam        = {next_round, prev_round}
///   num_rounds  = T   (omit for streaming — num_rounds unknown at config time)
///
/// dem_chunks_from_spec() calls phase_sequence() to materialise the full
/// ordered chunk list. num_rounds is only needed for that call:
/// phase_sequence() throws when a self-loop is present and num_rounds is
/// absent. For a linear chain (no self-loop) phase_sequence() derives the
/// length from the connections.
///
/// One phase with no connections is a model of one round: the phase is the
/// whole shot, and num_rounds is unset or 1. To repeat a phase, connect it to
/// itself.
///
/// The connections may instead form a phase graph, with branches and cycles,
/// whose rules validate() states. A shot's length does not place a graph's
/// phases, so phase_sequence() and repeating_phase() refuse one; see
/// is_linear_chain().
struct dem_chunks_spec {
  std::vector<phase_spec_entry> phases;
  std::vector<phase_connection> connections;
  seam_connection seam;
  std::optional<uint64_t> num_rounds;

  /// Measurements each round adds to the stream, for phases carrying D_sparse
  /// rows; a phase's num_measurements overrides it.
  std::optional<uint64_t> measurements_per_round;

  /// Whether the phases supply D, where the emptiness of their D_sparse rows
  /// cannot say so on its own. Carries no rows itself: it only settles how
  /// has_D_sparse() reads the ones the phases carry.
  ///
  /// Unset infers it: any phase carrying rows means the spec supplies D,
  /// which is what every spec written before this field did and what a
  /// memory experiment needs. Set it only where emptiness is ambiguous --
  /// true declares that the phases supply D even where one of them
  /// contributes no detector rows at all, false keeps the
  /// dem_chunks_to_d_sparse() memory convention even though rows are
  /// present. See has_D_sparse().
  std::optional<bool> phases_supply_D_sparse;

  /// Optional observable names, one per O_sparse row.
  std::vector<std::string> observable_names;

  /// The measurement count of @p phase's round: its num_measurements, else
  /// measurements_per_round. @throws std::invalid_argument if neither is set.
  uint64_t measurements_of(const dem_chunk_spec &phase) const;

  /// @brief The number of O_sparse rows every phase a connection names
  /// carries; 0 when no connection names a phase.
  /// @throws std::invalid_argument if two of those phases disagree.
  uint64_t num_observables() const;

  /// The detector rows @p phase's round contributes when closed: its to_seam
  /// band and interior rows. Builds the phase's chunk on each call.
  /// @param phase The DEM chunk phase whose detector rows are counted.
  /// @param context Prefix for error messages, as for dem_chunk_from_spec().
  /// @throws std::invalid_argument if the phase is inconsistent.
  uint64_t detectors_of(const dem_chunk_spec &phase,
                        const std::string &context = "dem_chunk") const;

  /// @brief Whether the phases supply D, rather than leaving
  /// dem_chunks_to_d_sparse() to apply the memory convention.
  ///
  /// phases_supply_D_sparse when set, else inferred from any phase carrying
  /// rows. Replaces the `!D_sparse.empty()` test, which cannot tell an absent
  /// mapping from a present one whose phase contributes no rows.
  bool has_D_sparse() const;

  /// True when no phases or connections have been set.
  bool is_empty() const;
  bool operator==(const dem_chunks_spec &) const = default;

  /// True when any connection is a self-loop.
  bool has_repeating_phase() const;

  /// True when any phase carries m2o_sparse, so the spec reads observables.
  bool has_readout() const;

  /// @brief True when the connections form a linear chain, the form
  /// phase_sequence() and repeating_phase() need: each connection is listed
  /// once, the non-self connections form one simple path and at most one
  /// phase repeats. True without connections. Reads the connections only;
  /// validate() checks the rest.
  bool is_linear_chain() const;

  /// Shortest shot the connections admit: the rounds on the shortest path
  /// from the start phase to a terminal phase, visiting a repeating phase
  /// once; 1 without non-self connections. This is the round count a
  /// streaming spec expands to when nothing else pins it, and the smallest
  /// window a caller may ask that spec for.
  /// @throws std::invalid_argument if no start phase reaches a terminal one,
  ///         which validate() rules out.
  uint64_t minimum_rounds() const;

  /// Return the phase_id of the self-connected (repeating) phase.
  /// @throws std::invalid_argument for a phase graph (see is_linear_chain()),
  ///         a connection listed twice, or if there is no self-loop.
  phase_id repeating_phase() const;

  /// @brief Rounds of phase_sequence() before, of, and after the repeating
  /// phase.
  struct repeating_span {
    uint64_t prefix = 0; ///< rounds before the first repeating round
    uint64_t length = 0; ///< repeating rounds
    uint64_t suffix = 0; ///< rounds after the last repeating round
  };

  /// @brief Where the repeating phase sits in phase_sequence(), found from the
  /// shortest chain, so nothing proportional to num_rounds is built.
  /// @throws std::invalid_argument as phase_sequence() and repeating_phase().
  repeating_span repeating_rounds() const;

  /// @brief The phases of a shot's rounds before, of, and after the repeating
  /// phase.
  struct phase_layout {
    std::vector<phase_id> prefix; ///< phases of the rounds before it, in order
    phase_id repeating;           ///< the repeating phase
    std::vector<phase_id> suffix; ///< phases of the rounds after it, in order
  };

  /// @brief The phase layout of a shot of any length, from the shortest
  /// chain; num_rounds is not consulted. Copies the spec on each call.
  /// @throws std::invalid_argument as phase_sequence() and repeating_phase().
  phase_layout layout() const;

  /// @brief Expand connections + num_rounds into an ordered phase_id list.
  ///
  /// With a self-loop (repeating phase) and num_rounds = T:
  ///   result = [A, B, B, ...(T-2 times)..., B, C]
  /// Without a self-loop, the sequence length is derived from the connections
  /// and num_rounds is not consulted.
  ///
  /// @throws std::invalid_argument for a phase graph (see
  ///         is_linear_chain()), a connection listed twice, or if a self-loop
  ///         is present and num_rounds is absent.
  std::vector<phase_id> phase_sequence() const;

  /// Return the spec for the phase with the given id.
  /// @throws std::invalid_argument if no such phase exists.
  const dem_chunk_spec &get_phase(phase_id id) const;

  /// @brief Validate phase specs, connection graph, and seam widths.
  ///
  /// The connections, each listed once, form a chain or a phase graph over
  /// the phases they name, read directly rather than expanded into rounds:
  /// exactly one start phase, which no connection from another phase enters
  /// (a self-loop may, so a chain may start on its repeating phase); at
  /// least one terminal phase, which leads to no other phase (it may repeat);
  /// and every phase reachable from the start and able to reach a terminal.
  /// The seam bands each connection joins agree in width where both have
  /// rows, a self-loop's included even when num_rounds leaves it unused.
  ///
  /// Also checks that every connection names a phase with a spec, the phases
  /// agree on the observable count, observable_names has one unique name per
  /// observable, and no phase a shot can visit twice (on a self-loop or a
  /// cycle) carries m2o_sparse, which has one row per observable inside its
  /// round: its measurement count with D_sparse, else its detectors.
  /// @throws std::invalid_argument on the first violation.
  void validate() const;
};

/// @brief Expand a dem_chunks_spec into a sequence of extended_dem chunks.
///
/// Calls phase_sequence() to determine the ordered phase list, then calls
/// dem_chunk_from_spec() for each phase with the seam names from spec.seam.
///
/// @param spec Validated phase/connection spec.
/// @return     Sequence of chunks ready to stitch or close.
/// @throws std::invalid_argument if the spec is inconsistent.
std::vector<extended_dem> dem_chunks_from_spec(const dem_chunks_spec &spec);

// ---------------------------------------------------------------------------
// Stitch operations
// ---------------------------------------------------------------------------

/// @brief Stitch two adjacent DEM chunks: contract a.seams[from] with
/// b.seams[to].
///
/// The contracted seam rows become new interior rows in the result. Row
/// ordering in the result H:
///   a.seams[to_seam] rows          (only A fault columns)
///   a interior rows                (only A fault columns)
///   contracted seam rows           (both A and B fault columns)
///   b interior rows                (only B fault columns)
///   b.seams[from_seam] rows        (only B fault columns)
///
/// Only from_seam and to_seam may carry rows. A chunk holding any other
/// non-empty named seam is rejected, because such a seam has no counterpart
/// on either side and no defined position in the result.
///
/// @param a         Left DEM chunk.
/// @param b         Right DEM chunk.
/// @param from_seam Seam in A contracting forward.
/// @param to_seam   Seam in B contracting backward.
/// @return          Stitched extended_dem.
/// @throws std::invalid_argument on seam width, tag, or observable mismatch,
///         or if either chunk carries an additional non-empty seam.
extended_dem dem_stitch(const extended_dem &a, const extended_dem &b,
                        seam_id from_seam, seam_id to_seam);

/// @brief Stitch a span of adjacent DEM chunks left-to-right.
///
/// Applies the same from_seam/to_seam connection to every adjacent pair.
/// Defaults to the standard memory seam names so existing call sites need
/// no changes.
extended_dem dem_stitch_all(const std::vector<extended_dem> &chunks,
                            seam_id from_seam = seam_name::next_round,
                            seam_id to_seam = seam_name::prev_round);

// ---------------------------------------------------------------------------
// Duplicate fault columns
// ---------------------------------------------------------------------------

/// @brief Prior-combining strategy for dem_merge_duplicate_columns().
enum class prior_combine_mode { or_combine, sum_combine };

/// @brief Merge fault columns with identical row support into single columns.
///
/// Row support is compared across all blocks: H rows in row order, then O
/// rows. Columns are compared over GF(2). The merged prior is computed under
/// the chosen rule.
///
/// @param dem   Input extended_dem (not modified).
/// @param mode  How to combine priors of merged columns.
/// @return      New extended_dem with unique-support columns.
extended_dem dem_merge_duplicate_columns(
    const extended_dem &dem,
    prior_combine_mode mode = prior_combine_mode::or_combine);

/// @brief Return true iff every fault column has a unique row-support set.
bool are_dem_columns_unique(const extended_dem &dem);

/// @brief Throw std::invalid_argument if any two columns share row support.
void assert_dem_columns_unique(const extended_dem &dem);

/// @brief Stitch DEM chunks left-to-right then merge duplicate columns.
extended_dem
dem_stitch_merged(const std::vector<extended_dem> &chunks,
                  seam_id from_seam = seam_name::next_round,
                  seam_id to_seam = seam_name::prev_round,
                  prior_combine_mode mode = prior_combine_mode::or_combine);

// ---------------------------------------------------------------------------
// Close operations
// ---------------------------------------------------------------------------

/// @brief Collapse an extended_dem into a flat detector_error_model.
///
/// Emits rows of H in order:
///   - seams[to_seam] rows first (detector[0] = syndrome[0] vs. zero state)
///   - interior rows next
///   - O as observables_flips_matrix
///
/// seams[from_seam] rows are dropped: the final round has no next round to
/// compare against. A chunk carrying a non-empty seam that is neither
/// to_seam nor from_seam is rejected instead, since dropping it would
/// silently discard detector rows. Both seam names default to the
/// memory-experiment common case.
///
/// @param dem       Chunk to close.
/// @param to_seam   Seam whose rows appear first in the output detectors.
/// @param from_seam Seam whose rows are intentionally dropped.
/// @return          detector_error_model ready for any decoder.
/// @throws std::invalid_argument if dem carries an additional non-empty seam.
detector_error_model dem_close(const extended_dem &dem,
                               seam_id to_seam = seam_name::prev_round,
                               seam_id from_seam = seam_name::next_round);

/// @brief Build a flat detector_error_model from T DEM chunks in O(T) time.
///
/// Equivalent to dem_close(dem_stitch_all(chunks, from, to), to) but avoids
/// the O(T²) left-fold accumulation. Detector rows are always emitted in the
/// same order as a stitched result.
///
/// As with dem_stitch, a chunk carrying a non-empty seam other than from_seam
/// or to_seam is rejected rather than having those rows silently dropped.
detector_error_model dem_close_all(const std::vector<extended_dem> &chunks,
                                   seam_id from_seam = seam_name::next_round,
                                   seam_id to_seam = seam_name::prev_round);

// ---------------------------------------------------------------------------
// Streaming decoder integration utilities
// ---------------------------------------------------------------------------

/// @brief How many rounds one DEM chunk spans.
uint32_t dem_chunk_rounds(const extended_dem &chunk,
                          seam_id from_seam = seam_name::next_round,
                          seam_id to_seam = seam_name::prev_round);

/// @brief Total rounds a sequence of DEM chunks describes.
std::size_t dem_chunks_to_rounds(const std::vector<extended_dem> &chunks,
                                 seam_id from_seam = seam_name::next_round,
                                 seam_id to_seam = seam_name::prev_round);

/// @brief Extract the detector→round mapping from a sequence of DEM chunks.
std::vector<std::int32_t>
dem_chunks_to_detector_round(const std::vector<extended_dem> &chunks,
                             seam_id from_seam = seam_name::next_round,
                             seam_id to_seam = seam_name::prev_round);

/// @brief Extract the O_sparse observable-flip map from T DEM chunks.
///
/// Keyed on fault columns; seam names are not needed.
std::vector<std::vector<uint32_t>>
dem_chunks_to_o_sparse(const std::vector<extended_dem> &chunks);

/// @brief Cumulative fault-column offsets of T chunks, with a trailing total.
///
/// Chunk i owns columns [offsets[i], offsets[i + 1]) of the closed model, so
/// the result has T + 1 entries and offsets.back() is the total fault count.
/// Per-chunk counts differ (a rep-5 memory experiment is 9/9/5 for
/// init/bulk/final), so a caller cannot assume a uniform stride. Seam names
/// are not needed: closing a chain concatenates fault columns in chunk order
/// and shares no column between chunks.
std::vector<std::size_t>
dem_chunks_to_fault_offsets(const std::vector<extended_dem> &chunks);

/// @brief Build a canonicalized CSC parity-check matrix from chunks.
sparse_binary_matrix
dem_chunks_to_pcm(const std::vector<extended_dem> &chunks,
                  seam_id from_seam = seam_name::next_round,
                  seam_id to_seam = seam_name::prev_round);

/// Rounds the compact chain gives the repeating phase. Two rather than one so
/// the chain forms that phase's own boundary, which one visit never makes.
inline constexpr std::uint64_t compact_chain_repeating_visits = 2;

/// @brief A short chain standing in for a long one.
///
/// A repeating spec expands to num_rounds chunks but holds only a handful of
/// distinct ones, so this carries every distinct chunk and boundary the full
/// chain has while staying bounded by the phase count. What a caller needs
/// from the full chain is then read off this one or extrapolated, one term
/// per elided round. It is the expanded form of what repeating_rounds()
/// states declaratively, and unlike that one it is defined for a spec with no
/// repeating phase.
struct compact_chain {
  /// Chunks in round order, the repeating one present repeated_copies() times
  /// starting at `repeating`.
  std::vector<extended_dem> chunks;
  /// First repeating copy (repeating_rounds().prefix), or chunks.size() when
  /// nothing repeats.
  std::size_t repeating = 0;
  /// Rounds the repeating chunk stands for (repeating_rounds().length).
  std::uint64_t repeat_rounds = 1;

  /// Copies this chain carries. Derived, so it cannot disagree with
  /// `repeat_rounds`.
  std::size_t repeated_copies() const {
    return static_cast<std::size_t>(repeat_rounds <
                                            compact_chain_repeating_visits
                                        ? repeat_rounds
                                        : compact_chain_repeating_visits);
  }

  /// Rounds the full chain has that this one does not.
  std::uint64_t elided_rounds() const {
    return repeat_rounds - repeated_copies();
  }
};

/// @brief Expand @p spec into a compact chain.
/// @throws std::invalid_argument as phase_sequence(), and if the spec has a
///   repeating phase but no num_rounds.
compact_chain dem_chunks_to_compact_chain(const dem_chunks_spec &spec);

/// @brief Observable-flip map of a chunk chain, kept in chunk form.
///
/// The compact counterpart of dem_chunks_to_o_sparse(): that one is flat and
/// observable-major, so proportional to the expanded chain, while this holds
/// one entry per distinct chunk and costs the same however many rounds the
/// middle repeats for. A decoder built from a chunked DEM without its closed
/// model projects an error frame through this instead.
///
/// The chain's error columns are the entries concatenated in round order,
/// the entry at `repeating` walked `repeat_count` times in place of once.
struct chunked_observable_map {
  /// Each chunk's O in CSC: column `local` names the observables that chunk's
  /// local fault column flips. One column per fault even where the chunk
  /// flips nothing, so a walk advances by num_cols() alone.
  std::vector<sparse_binary_matrix> columns;
  /// Index of the repeating entry, or columns.size() when none repeats.
  std::size_t repeating = 0;
  /// Rounds the repeating entry stands for. 1 when nothing repeats.
  std::uint64_t repeat_count = 1;

  /// @brief Walk the chain's error columns in round order.
  ///
  /// Visits each entry once, the one at `repeating` `repeat_count` times,
  /// advancing the column past every entry whether or not it flips anything.
  /// For each column \p is_set reports set, calls `on_flip(column,
  /// observable)` per observable it flips, giving the net parity the O matrix
  /// gives, column-major. A hand-rolled walk gets the repetition or the
  /// advance wrong in a way that still looks right on a chain that does not
  /// repeat, so the layout contract stays here with the type.
  ///
  /// Allocation-free; both callbacks are templated rather than erased through
  /// std::function, since this runs per shot.
  ///
  /// @param num_columns Error columns the caller holds; the walk stops
  ///   consulting \p is_set past them.
  /// @param is_set Called as `is_set(column)`; true when that error column is
  ///   set in the frame being projected.
  /// @param on_flip Called as `on_flip(column, observable)` once per
  ///   observable a set column flips.
  template <typename IsSetFn, typename OnFlipFn>
  void for_each_flip(std::size_t num_columns, IsSetFn &&is_set,
                     OnFlipFn &&on_flip) const {
    std::size_t column = 0;
    for (std::size_t entry = 0; entry < columns.size(); ++entry) {
      const auto &chunk = columns[entry];
      const auto &ptr = chunk.ptr();
      const auto &rows = chunk.indices();
      const std::uint64_t visits =
          entry == repeating ? repeat_count : std::uint64_t{1};
      for (std::uint64_t visit = 0; visit < visits; ++visit) {
        for (std::size_t local = 0; local < chunk.num_cols();
             ++local, ++column) {
          if (column >= num_columns || !is_set(column))
            continue;
          for (auto p = ptr[local]; p < ptr[local + 1]; ++p)
            on_flip(column, rows[p]);
        }
      } // end - for(visit)
    } // end - for(entry)
  } // end - for_each_flip()

  /// @brief Total error columns the chain describes.
  std::size_t num_error_columns() const {
    std::size_t total = 0;
    for (std::size_t entry = 0; entry < columns.size(); ++entry)
      total += columns[entry].num_cols() *
               static_cast<std::size_t>(entry == repeating ? repeat_count : 1);
    return total;
  }
};

/// @brief Build the chunk-form observable map of a chain.
///
/// Same map and fault-column convention as dem_chunks_to_o_sparse(), which
/// flattens the chunking away; this keeps it.
///
/// @param chain Chunks in round order; the repeating chunk's copies are
///   identical, so they collapse to one entry.
/// @param repeating First repeating copy, or chain.size() when none repeats.
/// @param repeated_copies Copies of the repeating chunk present in `chain`.
/// @param repeat_rounds Rounds the collapsed entry records.
/// @throws std::invalid_argument on an empty chain or an observable count
///   mismatch between chunks.
chunked_observable_map
dem_chunks_to_o_chunked(const std::vector<extended_dem> &chain,
                        std::size_t repeating, std::size_t repeated_copies,
                        std::uint64_t repeat_rounds);

/// @brief As above, from a spec, through its compact chain. Nothing it builds
/// or returns is proportional to the spec's round count.
/// @throws std::invalid_argument as dem_chunks_to_compact_chain().
chunked_observable_map dem_chunks_to_o_chunked(const dem_chunks_spec &spec);

} // namespace cudaq::qec
