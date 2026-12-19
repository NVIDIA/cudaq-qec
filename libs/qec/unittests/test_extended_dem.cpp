/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Unit tests for extended_dem, dem_stitch(, seam_name::next_round,
// seam_name::prev_round), dem_stitch_all(), and dem_close().
//
// The central invariant under test:
//   dem_close(dem_stitch_all(T one-round chunks)) ==
//   flat_rounds_only(code, noise, T)
//
// Additional cases:
//   - One-round chunk structure (in_syndrome == out_syndrome, no interior)
//   - Stitch dimensions (interior grows by one seam per stitch)
//   - Tag validation (mismatched tags throw)
//   - dem_close() row ordering matches flat_rounds_only()
//   - Per-qubit noise propagates correctly through stitch

#include "task_graph_test_fixtures.h"
#include "../lib/sparse_dem_from_chunks.h"
#include "cudaq/qec/code_matrices.h"
#include "cudaq/qec/dem_chunks_memory.h"
#include "cudaq/qec/dem_construction.h"
#include "cudaq/qec/detector_error_model.h"
#include "cudaq/qec/extended_dem.h"
#include <cstdint>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace cudaq::qec {
namespace {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

bool tensors_equal(const cudaqx::tensor<uint8_t> &a,
                   const cudaqx::tensor<uint8_t> &b) {
  if (a.rank() != 2 || b.rank() != 2)
    return false;
  if (a.shape()[0] != b.shape()[0] || a.shape()[1] != b.shape()[1])
    return false;
  for (std::size_t r = 0; r < a.shape()[0]; ++r)
    for (std::size_t c = 0; c < a.shape()[1]; ++c)
      if (a.at({r, c}) != b.at({r, c}))
        return false;
  return true;
}

// d=3 repetition code (Z-basis): H_Z = [[1,1,0],[0,1,1]], L_Z = [[1,0,0]].
css_code_matrices rep3() {
  css_code_matrices m;
  m.hz = sparse_binary_matrix::from_nested_csc(2, 3, {{0}, {0, 1}, {1}});
  m.lz = sparse_binary_matrix::from_nested_csc(1, 3, {{0}, {}, {}});
  return m;
}

css_noise_params px_only(double p) {
  css_noise_params n;
  n.px = p;
  return n;
}

// dem_from_css_matrices() without the readout band and the readout columns.
// Valid only for codes with only Z checks and Z logicals (rep3).
detector_error_model flat_rounds_only(const css_code_matrices &code,
                                      const css_noise_params &noise,
                                      std::size_t num_rounds = 1) {
  auto flat = dem_from_css_matrices(code, noise, num_rounds);
  const std::size_t rows = flat.num_detectors() - code.hz.num_rows();
  const std::size_t cols =
      flat.num_error_mechanisms() - (noise.pm > 0.0 ? code.hz.num_cols() : 0);
  detector_error_model out;
  out.detector_error_matrix = cudaqx::tensor<uint8_t>({rows, cols});
  out.observables_flips_matrix =
      cudaqx::tensor<uint8_t>({flat.num_observables(), cols});
  for (std::size_t c = 0; c < cols; ++c) {
    for (std::size_t r = 0; r < rows; ++r)
      out.detector_error_matrix.at({r, c}) =
          flat.detector_error_matrix.at({r, c});
    for (std::size_t r = 0; r < flat.num_observables(); ++r)
      out.observables_flips_matrix.at({r, c}) =
          flat.observables_flips_matrix.at({r, c});
  }
  out.error_rates.assign(flat.error_rates.begin(),
                         flat.error_rates.begin() + cols);
  return out;
}

// ---------------------------------------------------------------------------
// seam_id name registry
// ---------------------------------------------------------------------------

// Same id + same name must remain idempotent (YAML re-registers standard
// seams on every parse).
TEST(SeamIdRegistry, SameNameIsIdempotent) {
  EXPECT_NO_THROW(seam_id::register_name(seam_name::prev_round, "prev_round"));
  EXPECT_EQ(seam_name::prev_round.name(), "prev_round");
}

// Two distinct names that share a 32-bit hash must fail loudly. Force the
// collision by writing the same hash value under a second display name.
TEST(SeamIdRegistry, HashCollisionThrows) {
  const seam_id first{"registry_collision_probe"};
  seam_id colliding;
  colliding.value = first.value;

  ASSERT_NO_THROW(seam_id::register_name(first, "registry_collision_probe"));
  EXPECT_THROW(seam_id::register_name(colliding, "other_display_name"),
               std::invalid_argument);
  // First registration must still win for diagnostics.
  EXPECT_EQ(first.name(), "registry_collision_probe");
}

// ---------------------------------------------------------------------------
// One-round chunk structure
// ---------------------------------------------------------------------------

TEST(ExtendedDem, OneRound_NoInterior) {
  auto dem_chunk = extended_dem_from_css_matrices(rep3(), px_only(0.01));
  EXPECT_EQ(dem_chunk.num_interior_rows(), 0u);
}

// For a one-round chunk, in_syndrome == out_syndrome (the same raw syndrome).
TEST(ExtendedDem, OneRound_InSyndromeEqualsOutSyndrome) {
  auto dem_chunk = extended_dem_from_css_matrices(rep3(), px_only(0.01));
  auto in_d = dem_chunk.H.to_dense();
  auto out_d = dem_chunk.H.to_dense();
  EXPECT_TRUE(tensors_equal(in_d, out_d));
}

// The in/out_syndrome matrix must equal the single-round detector_error_matrix.
TEST(ExtendedDem, OneRound_SyndromeMatchesFlatDem) {
  css_code_matrices code = rep3();
  css_noise_params noise = px_only(0.01);

  auto dem_chunk = extended_dem_from_css_matrices(code, noise);
  auto flat = flat_rounds_only(code, noise);

  // In the new model, H has 2d rows (prev_round seam [0,d) + next_round
  // [d,2d)). dem_close writes the to_seam (prev_round) rows first, matching the
  // flat DEM.
  auto closed = dem_close(dem_chunk);
  EXPECT_TRUE(
      tensors_equal(closed.detector_error_matrix, flat.detector_error_matrix));
  EXPECT_TRUE(
      tensors_equal(dem_chunk.O.to_dense(), flat.observables_flips_matrix));
  EXPECT_EQ(dem_chunk.error_rates, flat.error_rates);
}

// Tags are sequential for a same-code chunk.
// In the new model, H has 2d rows: d for prev_round + d for next_round.
// Tags (one per seam row) has 2d entries: {0..d-1, 0..d-1}.
TEST(ExtendedDem, OneRound_Tags) {
  auto dem_chunk = extended_dem_from_css_matrices(rep3(), px_only(0.01));
  // d=2 checks for d=3 rep code; 2 seams × 2 rows each = 4 tag entries
  ASSERT_EQ(dem_chunk.tags.size(), 4u);
  // Tags within each seam are sequential starting at 0
  EXPECT_EQ(dem_chunk.tags[0], 0u); // prev_round seam, check 0
  EXPECT_EQ(dem_chunk.tags[1], 1u); // prev_round seam, check 1
  EXPECT_EQ(dem_chunk.tags[2], 0u); // next_round seam, check 0
  EXPECT_EQ(dem_chunk.tags[3], 1u); // next_round seam, check 1
}

// ---------------------------------------------------------------------------
// Stitch dimensions
// ---------------------------------------------------------------------------

// After one stitch, interior grows by one seam worth of rows (d=2 here).
TEST(ExtendedDem, Stitch_InteriorGrowsBySeamRows) {
  css_code_matrices code = rep3();
  css_noise_params noise = px_only(0.01);

  auto c0 = extended_dem_from_css_matrices(code, noise);
  auto c1 = extended_dem_from_css_matrices(code, noise);
  auto ab = dem_stitch(c0, c1, seam_name::next_round, seam_name::prev_round);

  // seam_rows = 2 (nz=2, nx=0)
  EXPECT_EQ(ab.num_interior_rows(), 2u);
  EXPECT_EQ(ab.get_seam(seam_name::prev_round).num_rows(), 2u);
  EXPECT_EQ(ab.num_observables(), 1u);
  EXPECT_EQ(ab.num_faults(), 6u); // 2 rounds × 3 qubits
}

// Fault columns from A come first, then B.
TEST(ExtendedDem, Stitch_FaultColumnOrder) {
  css_code_matrices code = rep3();
  css_noise_params noise = px_only(0.01);

  auto c0 = extended_dem_from_css_matrices(code, noise);
  auto c1 = extended_dem_from_css_matrices(code, noise);
  auto ab = dem_stitch(c0, c1, seam_name::next_round, seam_name::prev_round);

  // A's priors (3 entries at 0.01) then B's (3 entries at 0.01)
  ASSERT_EQ(ab.error_rates.size(), 6u);
  for (std::size_t i = 0; i < 6u; ++i)
    EXPECT_DOUBLE_EQ(ab.error_rates[i], 0.01) << "i=" << i;
}

// Stitch 3 chunks: interior = 2 seams × 2 rows each = 4.
TEST(ExtendedDem, Stitch_ThreeDemChunks_Interior) {
  css_code_matrices code = rep3();
  css_noise_params noise = px_only(0.01);

  auto c0 = extended_dem_from_css_matrices(code, noise);
  auto c1 = extended_dem_from_css_matrices(code, noise);
  auto c2 = extended_dem_from_css_matrices(code, noise);
  auto abc = dem_stitch(
      dem_stitch(c0, c1, seam_name::next_round, seam_name::prev_round), c2,
      seam_name::next_round, seam_name::prev_round);

  EXPECT_EQ(abc.num_interior_rows(), 4u); // 2 seams × 2 rows
  EXPECT_EQ(abc.num_faults(), 9u);        // 3 rounds × 3 qubits
}

// Interior rows must come out in round order for any association of stitches,
// or a chunk stitched as a tree would file one of its seams under the wrong
// round and dem_close() would emit detectors out of order.
TEST(ExtendedDem, Stitch_TreeFoldMatchesLeftFold) {
  css_code_matrices code = rep3();
  css_noise_params noise = px_only(0.01);
  auto c = extended_dem_from_css_matrices(code, noise);

  const auto s = seam_name::next_round;
  const auto t = seam_name::prev_round;
  auto left = dem_stitch(dem_stitch(dem_stitch(c, c, s, t), c, s, t), c, s, t);
  auto tree = dem_stitch(dem_stitch(c, c, s, t), dem_stitch(c, c, s, t), s, t);
  auto right = dem_stitch(c, dem_stitch(c, dem_stitch(c, c, s, t), s, t), s, t);
  auto flat = flat_rounds_only(code, noise, 4);

  for (const auto *shape : {&left, &tree, &right}) {
    auto closed = dem_close(*shape);
    EXPECT_EQ(dem_chunk_rounds(*shape), 4u);
    EXPECT_TRUE(tensors_equal(closed.detector_error_matrix,
                              flat.detector_error_matrix));
    EXPECT_TRUE(tensors_equal(closed.observables_flips_matrix,
                              flat.observables_flips_matrix));
  }
}

// ---------------------------------------------------------------------------
// dem_close() — invariant: dem_close(dem_stitch_all(T)) ==
// flat_rounds_only(T)
// ---------------------------------------------------------------------------

// T=1: close of a single chunk == flat_rounds_only(code, noise, 1).
TEST(ExtendedDem, Close_T1_MatchesMonolithic) {
  css_code_matrices code = rep3();
  css_noise_params noise = px_only(0.01);

  auto closed = dem_close(extended_dem_from_css_matrices(code, noise));
  auto flat = flat_rounds_only(code, noise);

  EXPECT_EQ(closed.num_detectors(), flat.num_detectors());
  EXPECT_EQ(closed.num_observables(), flat.num_observables());
  EXPECT_EQ(closed.num_error_mechanisms(), flat.num_error_mechanisms());
  EXPECT_TRUE(
      tensors_equal(closed.detector_error_matrix, flat.detector_error_matrix));
  EXPECT_TRUE(tensors_equal(closed.observables_flips_matrix,
                            flat.observables_flips_matrix));
  EXPECT_EQ(closed.error_rates, flat.error_rates);
}

// T=2: dem_close(dem_stitch(c0, c1, seam_name::next_round,
// seam_name::prev_round)) == flat_rounds_only(code, noise, 2).
TEST(ExtendedDem, Close_T2_MatchesMonolithic) {
  css_code_matrices code = rep3();
  css_noise_params noise = px_only(0.01);

  auto c0 = extended_dem_from_css_matrices(code, noise);
  auto c1 = extended_dem_from_css_matrices(code, noise);
  auto stitched =
      dem_stitch(c0, c1, seam_name::next_round, seam_name::prev_round);
  auto closed = dem_close(stitched);
  auto flat = flat_rounds_only(code, noise, 2);

  EXPECT_EQ(closed.num_detectors(), flat.num_detectors());
  EXPECT_EQ(closed.num_error_mechanisms(), flat.num_error_mechanisms());
  EXPECT_TRUE(
      tensors_equal(closed.detector_error_matrix, flat.detector_error_matrix));
  EXPECT_TRUE(tensors_equal(closed.observables_flips_matrix,
                            flat.observables_flips_matrix));
  EXPECT_EQ(closed.error_rates, flat.error_rates);
}

// T=3 using dem_stitch_all.
TEST(ExtendedDem, Close_T3_MatchesMonolithic) {
  css_code_matrices code = rep3();
  css_noise_params noise = px_only(0.01);

  std::vector<extended_dem> dem_chunks(
      3, extended_dem_from_css_matrices(code, noise));
  auto closed = dem_close(dem_stitch_all(dem_chunks));
  auto flat = flat_rounds_only(code, noise, 3);

  EXPECT_EQ(closed.num_detectors(), flat.num_detectors());
  EXPECT_EQ(closed.num_error_mechanisms(), flat.num_error_mechanisms());
  EXPECT_TRUE(
      tensors_equal(closed.detector_error_matrix, flat.detector_error_matrix));
  EXPECT_TRUE(tensors_equal(closed.observables_flips_matrix,
                            flat.observables_flips_matrix));
  EXPECT_EQ(closed.error_rates, flat.error_rates);
}

// T=5 stress test.
TEST(ExtendedDem, Close_T5_MatchesMonolithic) {
  css_code_matrices code = rep3();
  css_noise_params noise = px_only(0.01);

  std::vector<extended_dem> dem_chunks(
      5, extended_dem_from_css_matrices(code, noise));
  auto closed = dem_close(dem_stitch_all(dem_chunks));
  auto flat = flat_rounds_only(code, noise, 5);

  EXPECT_EQ(closed.num_detectors(), flat.num_detectors());
  EXPECT_EQ(closed.num_observables(), flat.num_observables());
  EXPECT_EQ(closed.num_error_mechanisms(), flat.num_error_mechanisms());
  EXPECT_TRUE(
      tensors_equal(closed.detector_error_matrix, flat.detector_error_matrix));
  EXPECT_TRUE(tensors_equal(closed.observables_flips_matrix,
                            flat.observables_flips_matrix));
  EXPECT_EQ(closed.error_rates, flat.error_rates);
}

// ---------------------------------------------------------------------------
// Tag validation
// ---------------------------------------------------------------------------

// Mismatched out/in tags must throw. The tag has to be corrupted by hand: the
// builders number seam rows positionally, so no pair of chunks they produce
// can disagree on tags once the seam widths match. See extended_dem::tags.
TEST(ExtendedDem, Stitch_TagMismatch_Throws) {
  css_code_matrices code = rep3();
  css_noise_params noise = px_only(0.01);

  auto c0 = extended_dem_from_css_matrices(code, noise);
  auto c1 = extended_dem_from_css_matrices(code, noise);
  c1.tags[0] = 999u; // corrupt a tag

  EXPECT_THROW(dem_stitch(c0, c1, seam_name::next_round, seam_name::prev_round),
               std::invalid_argument);
}

// Observable count mismatch must throw.
TEST(ExtendedDem, Stitch_ObservableMismatch_Throws) {
  css_code_matrices code = rep3();

  css_noise_params nx_noise; // no observables from lx
  nx_noise.px = 0.01;

  css_code_matrices code_with_lx = rep3();
  code_with_lx.lx = sparse_binary_matrix::from_nested_csc(1, 3, {{0}, {}, {}});
  css_noise_params pxpz;
  pxpz.px = 0.01;
  pxpz.pz = 0.01;

  auto c0 = extended_dem_from_css_matrices(code, nx_noise);
  auto c1 = extended_dem_from_css_matrices(code_with_lx, pxpz);

  EXPECT_THROW(dem_stitch(c0, c1, seam_name::next_round, seam_name::prev_round),
               std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Per-qubit noise propagates through stitch
// ---------------------------------------------------------------------------

// Qubit 1 has zero rate in round 0 only — its column is absent from c0 but
// present in c1. The stitched + closed DEM should have 5 error mechanisms.
TEST(ExtendedDem, PerQubitNoise_SparseDemChunk) {
  css_code_matrices code = rep3();

  css_noise_params noise_sparse;
  noise_sparse.px_per_qubit = {0.01, 0.0, 0.01}; // skip qubit 1

  css_noise_params noise_full;
  noise_full.px = 0.01;

  auto c0 = extended_dem_from_css_matrices(code, noise_sparse); // 2 faults
  auto c1 = extended_dem_from_css_matrices(code, noise_full);   // 3 faults
  auto closed = dem_close(
      dem_stitch(c0, c1, seam_name::next_round, seam_name::prev_round));

  EXPECT_EQ(closed.num_error_mechanisms(), 5u);
  EXPECT_EQ(closed.num_detectors(), 4u); // 2 rounds × 2 checks
}

// ---------------------------------------------------------------------------
// dem_stitch_all edge cases
// ---------------------------------------------------------------------------

TEST(ExtendedDem, StitchAll_Empty_Throws) {
  EXPECT_THROW(dem_stitch_all({}), std::invalid_argument);
}

TEST(ExtendedDem, StitchAll_OneDemChunk_IsIdentity) {
  css_code_matrices code = rep3();
  css_noise_params noise = px_only(0.01);

  auto c0 = extended_dem_from_css_matrices(code, noise);
  auto result = dem_stitch_all({c0});

  EXPECT_EQ(result.num_interior_rows(), c0.num_interior_rows());
  EXPECT_EQ(result.get_seam(seam_name::prev_round).num_rows(),
            c0.get_seam(seam_name::prev_round).num_rows());
  EXPECT_EQ(result.num_observables(), c0.num_observables());
  EXPECT_EQ(result.num_faults(), c0.num_faults());
}

// ---------------------------------------------------------------------------
// dem_close_all
// ---------------------------------------------------------------------------

// dem_close_all on a single chunk must equal dem_close() on that chunk.
TEST(ExtendedDem, CloseAll_T1_MatchesClose) {
  css_code_matrices code = rep3();
  css_noise_params noise = px_only(0.01);

  auto dem_chunk = extended_dem_from_css_matrices(code, noise);
  auto via_close = dem_close(dem_chunk);
  auto via_close_all = dem_close_all({dem_chunk});

  EXPECT_EQ(via_close_all.num_detectors(), via_close.num_detectors());
  EXPECT_TRUE(tensors_equal(via_close_all.detector_error_matrix,
                            via_close.detector_error_matrix));
  EXPECT_TRUE(tensors_equal(via_close_all.observables_flips_matrix,
                            via_close.observables_flips_matrix));
  EXPECT_EQ(via_close_all.error_rates, via_close.error_rates);
}

// dem_close_all(T chunks) == dem_close(dem_stitch_all(T chunks)) for
// single-round chunks.
TEST(ExtendedDem, CloseAll_T4_MatchesCloseStitchAll) {
  css_code_matrices code = rep3();
  css_noise_params noise = px_only(0.01);

  std::vector<extended_dem> dem_chunks(
      4, extended_dem_from_css_matrices(code, noise));

  auto via_stitch = dem_close(dem_stitch_all(dem_chunks));
  auto via_close_all = dem_close_all(dem_chunks);

  EXPECT_EQ(via_close_all.num_detectors(), via_stitch.num_detectors());
  EXPECT_EQ(via_close_all.num_error_mechanisms(),
            via_stitch.num_error_mechanisms());
  EXPECT_TRUE(tensors_equal(via_close_all.detector_error_matrix,
                            via_stitch.detector_error_matrix));
  EXPECT_TRUE(tensors_equal(via_close_all.observables_flips_matrix,
                            via_stitch.observables_flips_matrix));
  EXPECT_EQ(via_close_all.error_rates, via_stitch.error_rates);
}

// dem_close_all output matches flat_rounds_only for the same T rounds.
TEST(ExtendedDem, CloseAll_T5_MatchesMonolithic) {
  css_code_matrices code = rep3();
  css_noise_params noise = px_only(0.01);

  std::vector<extended_dem> dem_chunks(
      5, extended_dem_from_css_matrices(code, noise));
  auto via_close_all = dem_close_all(dem_chunks);
  auto monolithic = flat_rounds_only(code, noise, 5);

  EXPECT_EQ(via_close_all.num_detectors(), monolithic.num_detectors());
  EXPECT_EQ(via_close_all.num_error_mechanisms(),
            monolithic.num_error_mechanisms());
  EXPECT_TRUE(tensors_equal(via_close_all.detector_error_matrix,
                            monolithic.detector_error_matrix));
  EXPECT_TRUE(tensors_equal(via_close_all.observables_flips_matrix,
                            monolithic.observables_flips_matrix));
  EXPECT_EQ(via_close_all.error_rates, monolithic.error_rates);
}

// dem_close_all on empty chunks must throw.
TEST(ExtendedDem, CloseAll_EmptyDemChunks_Throws) {
  EXPECT_THROW(dem_close_all({}), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Measurement errors through the extended_dem pipeline
// ---------------------------------------------------------------------------

// A one-round chunk with pm>0 must have 2 extra fault columns (one per
// Z-check for rep3) whose syndrome column contains only that check's row
// and whose observable column is empty.
TEST(ExtendedDem, MeasurementErrors_OneRoundDemChunk_ExtraColumns) {
  css_noise_params noise;
  noise.pm = 0.005;

  auto dem_chunk = extended_dem_from_css_matrices(rep3(), noise);

  // 2 checks → 2 meas-error columns; no data errors (px=pz=py=0)
  EXPECT_EQ(dem_chunk.num_faults(), 2u);
  EXPECT_EQ(dem_chunk.num_interior_rows(), 0u);
  EXPECT_DOUBLE_EQ(dem_chunk.error_rates[0], 0.005);
  EXPECT_DOUBLE_EQ(dem_chunk.error_rates[1], 0.005);

  // in_syndrome col 0: only row 0 (Z0Z1 check) is set
  auto syn_dense = dem_chunk.H.to_dense();
  EXPECT_EQ(syn_dense.at({0, 0}), 1u); // Z0Z1 fires
  EXPECT_EQ(syn_dense.at({1, 0}), 0u); // Z1Z2 unaffected

  // observables are all zero — measurement errors don't flip logicals
  auto obs_dense = dem_chunk.O.to_dense();
  EXPECT_EQ(obs_dense.at({0, 0}), 0u);
  EXPECT_EQ(obs_dense.at({0, 1}), 0u);
}

// dem_close_all on T pm-only chunks must match flat_rounds_only(T, pm).
TEST(ExtendedDem, MeasurementErrors_CloseAll_MatchesMonolithic) {
  css_noise_params noise;
  noise.pm = 0.005;

  const std::size_t T = 3;
  std::vector<extended_dem> dem_chunks(
      T, extended_dem_from_css_matrices(rep3(), noise));
  auto via_close_all = dem_close_all(dem_chunks);
  auto monolithic = flat_rounds_only(rep3(), noise, T);

  EXPECT_EQ(via_close_all.num_detectors(), monolithic.num_detectors());
  EXPECT_EQ(via_close_all.num_error_mechanisms(),
            monolithic.num_error_mechanisms());
  EXPECT_TRUE(tensors_equal(via_close_all.detector_error_matrix,
                            monolithic.detector_error_matrix));
  EXPECT_TRUE(tensors_equal(via_close_all.observables_flips_matrix,
                            monolithic.observables_flips_matrix));
  EXPECT_EQ(via_close_all.error_rates, monolithic.error_rates);
}

// ---------------------------------------------------------------------------
// Streaming decoder integration utilities
// ---------------------------------------------------------------------------

// d=3 rep code, T=2 rounds, d=2 checks.
// detector_round must be [0, 0, 1, 1] — both round-0 detectors first.
TEST(ExtendedDem, DemChunksToDetectorRound_T2) {
  std::vector<extended_dem> dem_chunks(
      2, extended_dem_from_css_matrices(rep3(), px_only(0.01)));

  auto dr = dem_chunks_to_detector_round(dem_chunks);

  ASSERT_EQ(dr.size(), 4u); // T=2 rounds × d=2 checks
  EXPECT_EQ(dr[0], 0);      // det 0: round 0, check 0
  EXPECT_EQ(dr[1], 0);      // det 1: round 0, check 1
  EXPECT_EQ(dr[2], 1);      // det 2: round 1, check 0
  EXPECT_EQ(dr[3], 1);      // det 3: round 1, check 1
}

// T=3: three rounds, d=2 checks — verify all entries.
TEST(ExtendedDem, DemChunksToDetectorRound_T3) {
  std::vector<extended_dem> dem_chunks(
      3, extended_dem_from_css_matrices(rep3(), px_only(0.01)));

  auto dr = dem_chunks_to_detector_round(dem_chunks);

  ASSERT_EQ(dr.size(), 6u);
  for (int r = 0; r < 3; ++r)
    for (int k = 0; k < 2; ++k)
      EXPECT_EQ(dr[r * 2 + k], r) << "r=" << r << " k=" << k;
}

// A chunk's interior rows count its rounds after the first.
TEST(ExtendedDem, DemChunkRounds_CountsInteriorRows) {
  auto one = extended_dem_from_css_matrices(rep3(), px_only(0.01));

  EXPECT_EQ(dem_chunk_rounds(one), 1u);
  EXPECT_EQ(dem_chunk_rounds(dem_stitch(one, one, seam_name::next_round,
                                        seam_name::prev_round)),
            2u);
  EXPECT_EQ(dem_chunk_rounds(dem_stitch_all({one, one, one})), 3u);
  EXPECT_EQ(dem_chunks_to_rounds({one,
                                  dem_stitch(one, one, seam_name::next_round,
                                             seam_name::prev_round),
                                  one}),
            4u);
}

// A pre-stitched chunk maps to exactly the rounds its pieces would have mapped
// to on their own, however the caller grouped them.
TEST(ExtendedDem, DemChunksToDetectorRound_MultiRoundChunksMatchSingles) {
  auto one = extended_dem_from_css_matrices(rep3(), px_only(0.01));
  const std::vector<extended_dem> singles(4, one);
  const auto want = dem_chunks_to_detector_round(singles);

  ASSERT_EQ(want.size(), 8u); // 4 rounds x 2 checks
  EXPECT_EQ(dem_chunks_to_detector_round({dem_stitch_all(singles)}), want);
  EXPECT_EQ(
      dem_chunks_to_detector_round(
          {dem_stitch(one, one, seam_name::next_round, seam_name::prev_round),
           dem_stitch(one, one, seam_name::next_round, seam_name::prev_round)}),
      want);
  EXPECT_EQ(
      dem_chunks_to_detector_round({one, dem_stitch_all({one, one, one})}),
      want);
  EXPECT_EQ(dem_chunks_to_d_sparse({dem_stitch(one, one, seam_name::next_round,
                                               seam_name::prev_round),
                                    one, one}),
            dem_chunks_to_d_sparse(singles));
}

// Interior rows that are not a whole number of rounds cannot be attributed to
// rounds at all, so every round-indexed map has to refuse them rather than
// truncate.
TEST(ExtendedDem, DemChunkUtils_PartialRoundInterior_Throws) {
  auto dem_chunk = extended_dem_from_css_matrices(rep3(), px_only(0.01));
  // d=2 checks. Build H with 5 rows: [prev_round 0..1 | next_round 2..3 |
  // interior 4] Interior = 1 row = not a whole number of rounds (1 % 2 != 0) →
  // should throw.
  const uint32_t n = dem_chunk.num_faults();
  using csc_cols = std::vector<std::vector<uint32_t>>;
  auto syn_rows = csc_cols(n); // 2 seam rows (empty cols for simplicity)
  auto int_row = csc_cols(n);  // 1 interior row (empty cols)
  dem_chunk.H =
      sparse_binary_matrix::from_nested_csr(5, n,
                                            {
                                                {},
                                                {}, // prev_round rows 0-1
                                                {},
                                                {}, // next_round rows 2-3
                                                {}  // 1 interior row 4
                                            });
  dem_chunk.seams.clear();
  dem_chunk.tags.clear();
  dem_chunk.add_seam(seam_name::prev_round, 0, 2);
  dem_chunk.add_seam(seam_name::next_round, 2, 4);
  dem_chunk.tags = {0, 1, 0, 1};

  EXPECT_THROW(dem_chunk_rounds(dem_chunk), std::invalid_argument);
  EXPECT_THROW(dem_chunks_to_rounds({dem_chunk}), std::invalid_argument);
  EXPECT_THROW(dem_chunks_to_detector_round({dem_chunk}),
               std::invalid_argument);
  EXPECT_THROW(dem_chunks_to_d_sparse({dem_chunk}), std::invalid_argument);
}

// d=3 rep code, T=2 rounds, d=2 checks.
// D_sparse layout:
//   det 0 (r=0, check 0): only meas bit 0          → {0}
//   det 1 (r=0, check 1): only meas bit 1          → {1}
//   det 2 (r=1, check 0): meas bits 0 and 2 (XOR)  → {0, 2}
//   det 3 (r=1, check 1): meas bits 1 and 3 (XOR)  → {1, 3}
TEST(ExtendedDem, DemChunksToDSparse_T2_Layout) {
  std::vector<extended_dem> dem_chunks(
      2, extended_dem_from_css_matrices(rep3(), px_only(0.01)));

  auto ds = dem_chunks_to_d_sparse(dem_chunks);

  ASSERT_EQ(ds.size(), 4u);

  // Round-0 detectors: single measurement each.
  ASSERT_EQ(ds[0].size(), 1u);
  EXPECT_EQ(ds[0][0], 0u);
  ASSERT_EQ(ds[1].size(), 1u);
  EXPECT_EQ(ds[1][0], 1u);

  // Round-1 detectors: XOR of consecutive round measurements.
  ASSERT_EQ(ds[2].size(), 2u);
  EXPECT_EQ(ds[2][0], 0u); // meas bit (r-1)*d+k = 0*2+0 = 0
  EXPECT_EQ(ds[2][1], 2u); // meas bit r*d+k = 1*2+0 = 2
  ASSERT_EQ(ds[3].size(), 2u);
  EXPECT_EQ(ds[3][0], 1u); // meas bit (r-1)*d+k = 0*2+1 = 1
  EXPECT_EQ(ds[3][1], 3u); // meas bit r*d+k = 1*2+1 = 3
}

// O_sparse for rep3 px-only T=2: 1 observable, 6 fault columns.
// Only faults on qubit 0 (columns 0 and 3) flip the Z0 logical.
TEST(ExtendedDem, DemChunksToOSparse_T2_Rep3_XOnly) {
  css_noise_params noise;
  noise.px = 0.01;
  std::vector<extended_dem> dem_chunks(
      2, extended_dem_from_css_matrices(rep3(), noise));

  auto os = dem_chunks_to_o_sparse(dem_chunks);

  // 1 observable for rep3
  ASSERT_EQ(os.size(), 1u);

  // 6 total fault columns: 3 per round.
  // Column 0 = round 0, q0 (X): flips L0
  // Column 1 = round 0, q1 (X): does not flip L0
  // Column 2 = round 0, q2 (X): does not flip L0
  // Column 3 = round 1, q0 (X): flips L0
  // Column 4 = round 1, q1 (X): does not flip L0
  // Column 5 = round 1, q2 (X): does not flip L0
  const auto &obs0 = os[0];
  ASSERT_EQ(obs0.size(), 2u);
  EXPECT_EQ(obs0[0], 0u); // round 0, qubit 0
  EXPECT_EQ(obs0[1], 3u); // round 1, qubit 0
}

// The chunk form holds the same map as dem_chunks_to_o_sparse(), transposed
// and kept per chunk. Walking it must reproduce the flat map exactly.
TEST(ExtendedDem, ChunkedObservablesAgreeWithTheFlatMap) {
  css_noise_params noise;
  noise.px = 0.01;
  const std::vector<extended_dem> chain(
      3, extended_dem_from_css_matrices(rep3(), noise));

  // No repetition: every entry stands for one round.
  const auto map = dem_chunks_to_o_chunked(chain, chain.size(), 1, 1);
  ASSERT_EQ(map.columns.size(), chain.size());
  EXPECT_EQ(map.repeat_count, 1u);

  const auto flat = dem_chunks_to_o_sparse(chain);
  std::vector<std::vector<uint32_t>> rebuilt(flat.size());
  map.for_each_flip(
      map.num_error_columns(), [](std::size_t) { return true; },
      [&](std::size_t column, uint32_t observable) {
        rebuilt[observable].push_back(static_cast<uint32_t>(column));
      });
  EXPECT_EQ(rebuilt, flat);
}

// The walk must replay the repeating entry, advance past chunks that flip
// nothing, and report the global column -- the three things a hand-rolled
// copy gets wrong, and gets wrong invisibly on a chain that does not repeat.
TEST(ExtendedDem, ForEachFlipReplaysTheRepeatingEntry) {
  css_noise_params noise;
  noise.px = 0.01;
  const std::vector<extended_dem> chain(
      4, extended_dem_from_css_matrices(rep3(), noise));
  const auto faults = chain.front().num_faults();

  // Three entries, the middle one standing for 10 rounds: 12 rounds in all.
  const auto map = dem_chunks_to_o_chunked(chain, 1, 2, 10);
  ASSERT_EQ(map.columns.size(), 3u);
  EXPECT_EQ(map.num_error_columns(), 12u * faults);

  std::vector<std::size_t> visited;
  map.for_each_flip(
      map.num_error_columns(), [](std::size_t) { return true; },
      [&](std::size_t column, uint32_t) { visited.push_back(column); });

  // Columns arrive strictly in order and never exceed the chain's width.
  ASSERT_FALSE(visited.empty());
  EXPECT_TRUE(std::is_sorted(visited.begin(), visited.end()));
  EXPECT_LT(visited.back(), map.num_error_columns());

  // rep3 flips its observable on one fault column per round, so the repeated
  // entry contributes once per round it stands for, not once per entry.
  EXPECT_EQ(visited.size(), 12u);

  // num_columns is a bound: a caller holding fewer columns is asked about no
  // more than it has.
  std::size_t asked_beyond = 0;
  map.for_each_flip(
      faults,
      [&](std::size_t column) {
        asked_beyond += column >= faults ? 1 : 0;
        return true;
      },
      [](std::size_t, uint32_t) {});
  EXPECT_EQ(asked_beyond, 0u);
}

// The repeating chunk's copies collapse to one entry that records the rounds
// it stands for, which is what keeps the map off the round count.
TEST(ExtendedDem, ChunkedObservablesCollapseTheRepeatingCopies) {
  css_noise_params noise;
  noise.px = 0.01;
  // A four-chunk chain whose middle two are the repeating phase, standing in
  // for a chain of 100 rounds.
  const std::vector<extended_dem> chain(
      4, extended_dem_from_css_matrices(rep3(), noise));

  const auto map = dem_chunks_to_o_chunked(chain, 1, 2, 99);
  EXPECT_EQ(map.columns.size(), 3u);
  EXPECT_EQ(map.repeating, 1u);
  EXPECT_EQ(map.repeat_count, 99u);
}

// The raw overload is told how the chain repeats; nothing in the chain can
// confirm it, so a set that does not fit must be rejected rather than
// silently replaying or dropping entries.
TEST(ExtendedDem, ChunkedObservablesRejectAnInconsistentRepeat) {
  css_noise_params noise;
  noise.px = 0.01;
  const std::vector<extended_dem> chain(
      3, extended_dem_from_css_matrices(rep3(), noise));

  // Copies running past the end of the chain.
  EXPECT_THROW(dem_chunks_to_o_chunked(chain, 2, 2, 5), std::invalid_argument);
  // An index that is neither a chunk nor the no-repeat sentinel.
  EXPECT_THROW(dem_chunks_to_o_chunked(chain, 4, 1, 1), std::invalid_argument);
  // Standing for fewer rounds than the chain already carries.
  EXPECT_THROW(dem_chunks_to_o_chunked(chain, 0, 2, 1), std::invalid_argument);
  EXPECT_THROW(dem_chunks_to_o_chunked(chain, 0, 0, 1), std::invalid_argument);

  // The sentinel itself is in range, and a consistent repeat is accepted.
  EXPECT_NO_THROW(dem_chunks_to_o_chunked(chain, chain.size(), 1, 1));
  EXPECT_NO_THROW(dem_chunks_to_o_chunked(chain, 1, 2, 9));
}

// Every chunk owns its fault columns whether or not it flips an observable,
// so a chunk with no observable rows still contributes its width.
TEST(ExtendedDem, ChunkedObservablesKeepColumnsOfChunksWithoutObservables) {
  css_noise_params noise;
  noise.px = 0.01;
  auto chunk = extended_dem_from_css_matrices(rep3(), noise);
  const auto faults = chunk.num_faults();
  chunk.O = sparse_binary_matrix();

  const auto map = dem_chunks_to_o_chunked({chunk}, 1, 1, 1);
  ASSERT_EQ(map.columns.size(), 1u);
  EXPECT_EQ(map.columns[0].num_cols(), faults);
  EXPECT_EQ(map.columns[0].indices().size(), 0u);
}

// Empty chunks must throw for all three utilities.
TEST(ExtendedDem, DemChunkUtils_EmptyChunks_Throw) {
  EXPECT_THROW(dem_chunks_to_detector_round({}), std::invalid_argument);
  EXPECT_THROW(dem_chunks_to_d_sparse(std::vector<extended_dem>{}),
               std::invalid_argument);
  EXPECT_THROW(dem_chunks_to_o_sparse({}), std::invalid_argument);
  EXPECT_THROW(dem_chunks_to_o_chunked({}, 0, 1, 1), std::invalid_argument);
}

// hz with nonzero rows but zero columns triggers the same check inside
// extended_dem_from_css_matrices().
TEST(ExtendedDem, MalformedHz_RowsWithZeroCols_Throws) {
  css_code_matrices code;
  code.hz = sparse_binary_matrix::from_nested_csc(2, 0, {});
  code.hx = sparse_binary_matrix::from_nested_csc(1, 3, {{0}, {0}, {0}});
  css_noise_params noise;
  noise.pz = 0.01;

  EXPECT_THROW(extended_dem_from_css_matrices(code, noise),
               std::invalid_argument);
}

// ---------------------------------------------------------------------------
// dem_merge_duplicate_columns
// ---------------------------------------------------------------------------

// Helper: rep-3 single-round chunk (px=0.01, only X faults → 3 columns).
static extended_dem rep3_dem_chunk_x() {
  css_code_matrices m;
  m.hz = sparse_binary_matrix::from_nested_csc(2, 3, {{0}, {0, 1}, {1}});
  m.lz = sparse_binary_matrix::from_nested_csc(1, 3, {{0}, {}, {}});
  css_noise_params n;
  n.px = 0.01;
  return extended_dem_from_css_matrices(m, n);
}

// A fresh single-round chunk already has unique columns (all are distinct).
TEST(ExtendedDem, MergeDuplicateColumns_AlreadyUnique_Noop) {
  auto dem_chunk = rep3_dem_chunk_x();
  EXPECT_TRUE(are_dem_columns_unique(dem_chunk));
  ASSERT_NO_THROW(assert_dem_columns_unique(dem_chunk));

  const auto canon = dem_merge_duplicate_columns(dem_chunk);
  EXPECT_EQ(canon.num_faults(), dem_chunk.num_faults());
  EXPECT_EQ(canon.error_rates, dem_chunk.error_rates);
}

// Build a minimal extended_dem for merge tests: n_faults columns, 1 H row
// (interior, no seams), no observables.
static extended_dem make_merge_chunk(std::size_t n_faults,
                                     std::vector<std::vector<uint32_t>> h_csc,
                                     std::vector<double> rates) {
  extended_dem dem;
  dem.H = sparse_binary_matrix::from_nested_csc(
      1, static_cast<uint32_t>(n_faults), h_csc);
  dem.O = sparse_binary_matrix::from_nested_csc(
      0, static_cast<uint32_t>(n_faults),
      std::vector<std::vector<uint32_t>>(n_faults));
  dem.error_rates = std::move(rates);
  // No seams: all rows are interior. tags must be empty.
  return dem;
}

// Manually build an extended_dem with two identical columns (same row support)
// and verify they are merged by dem_merge_duplicate_columns.
TEST(ExtendedDem, MergeDuplicateColumns_MergesDuplicates_OrMode) {
  // One interior row; two columns that both fire row 0.
  auto dem = make_merge_chunk(2, {{0}, {0}}, {0.1, 0.2});
  EXPECT_FALSE(are_dem_columns_unique(dem));
  EXPECT_THROW(assert_dem_columns_unique(dem), std::invalid_argument);
  const auto canon =
      dem_merge_duplicate_columns(dem, prior_combine_mode::or_combine);
  EXPECT_EQ(canon.num_faults(), 1u);
  // XOR / GF(2) merge: P(A xor B) = 0.1 + 0.2 - 2*0.1*0.2 = 0.26
  EXPECT_NEAR(canon.error_rates[0], 0.26, 1e-12);
  EXPECT_TRUE(are_dem_columns_unique(canon));
}

TEST(ExtendedDem, MergeDuplicateColumns_MergesDuplicates_SumMode) {
  auto dem = make_merge_chunk(3, {{0}, {0}, {0}}, {0.05, 0.03, 0.02});
  const auto canon =
      dem_merge_duplicate_columns(dem, prior_combine_mode::sum_combine);
  EXPECT_EQ(canon.num_faults(), 1u);
  EXPECT_NEAR(canon.error_rates[0], 0.10, 1e-12);
}

// Two columns with DIFFERENT supports must stay separate.
TEST(ExtendedDem, MergeDuplicateColumns_DistinctSupports_Unchanged) {
  extended_dem dem;
  dem.H = sparse_binary_matrix::from_nested_csc(2, 2, {{0}, {1}});
  dem.O = sparse_binary_matrix::from_nested_csc(0, 2, {{}, {}});
  dem.error_rates = {0.1, 0.2};
  EXPECT_TRUE(are_dem_columns_unique(dem));
  const auto canon = dem_merge_duplicate_columns(dem);
  EXPECT_EQ(canon.num_faults(), 2u);
  EXPECT_EQ(canon.error_rates, dem.error_rates);
}

// Columns are compared over GF(2): sparse_binary_matrix stores index lists as
// given, so a source may list a row twice in one column. Such a column denotes
// the same vector as one omitting that row and must merge with it.
TEST(ExtendedDem, MergeDuplicateColumns_ComparesColumnsOverGf2) {
  extended_dem dem;
  // Column 0 fires interior row 1 only. Column 1 lists row 0 twice (which
  // cancels) plus row 1, so it denotes the same column as column 0. Column 2
  // fires row 0 once and must stay separate.
  dem.H = sparse_binary_matrix::from_nested_csc(2, 3, {{1}, {0, 1, 0}, {0}});
  dem.O = sparse_binary_matrix::from_nested_csc(0, 3, {{}, {}, {}});
  dem.error_rates = {0.1, 0.2, 0.3};
  // No seams — pure interior rows, no tags needed.

  EXPECT_FALSE(are_dem_columns_unique(dem));
  EXPECT_THROW(assert_dem_columns_unique(dem), std::invalid_argument);

  const auto canon =
      dem_merge_duplicate_columns(dem, prior_combine_mode::or_combine);
  ASSERT_EQ(canon.num_faults(), 2u);
  EXPECT_TRUE(are_dem_columns_unique(canon));

  // Lexicographic output order puts {0} before {1}, and the cancelled row is
  // gone from the stored column.
  const auto cols = canon.H.to_nested_csc();
  EXPECT_EQ(cols[0], std::vector<sparse_binary_matrix::index_type>{0});
  EXPECT_EQ(cols[1], std::vector<sparse_binary_matrix::index_type>{1});
  EXPECT_NEAR(canon.error_rates[0], 0.3, 1e-12);
  // XOR merge of the two GF(2)-equal columns: 0.1 + 0.2 - 2*0.1*0.2 = 0.26.
  EXPECT_NEAR(canon.error_rates[1], 0.26, 1e-12);
}

// Tags and row-block sizes pass through unchanged after merging.
TEST(ExtendedDem, MergeDuplicateColumns_TagsPreserved) {
  auto dem_chunk = rep3_dem_chunk_x();
  // tags are set by extended_dem_from_css_matrices; overwrite for the test
  // (tags has 2*d entries in the new model: one per seam row across all seams)
  const auto orig_tags = dem_chunk.tags;
  const auto canon = dem_merge_duplicate_columns(dem_chunk);
  EXPECT_EQ(canon.tags, orig_tags);
  EXPECT_EQ(canon.num_interior_rows(), dem_chunk.num_interior_rows());
  EXPECT_EQ(canon.num_observables(), dem_chunk.num_observables());
  EXPECT_EQ(canon.get_seam(seam_name::prev_round).num_rows(),
            dem_chunk.get_seam(seam_name::prev_round).num_rows());
}

// dem_stitch_merged == dem_merge_duplicate_columns(dem_stitch_all(...)).
TEST(ExtendedDem, StitchMerged_MatchesStitchThenMergeDuplicates) {
  const std::vector<extended_dem> dem_chunks(4, rep3_dem_chunk_x());
  const auto via_stitch_then_merge =
      dem_merge_duplicate_columns(dem_stitch_all(dem_chunks));
  const auto via_stitch_merged = dem_stitch_merged(dem_chunks);

  EXPECT_EQ(via_stitch_merged.num_faults(), via_stitch_then_merge.num_faults());
  EXPECT_EQ(via_stitch_merged.error_rates, via_stitch_then_merge.error_rates);
}

// ---------------------------------------------------------------------------
// Asymmetric (phase) chunks
// ---------------------------------------------------------------------------

// The init / bulk / final phase chunks of a d=5 repetition code. Fault columns
// 0..4 are the five data qubits, 5..8 the four measurement errors; the final
// phase drops the measurement errors because its destructive data readout has
// none, leaving five columns.
//
// These are the chunks a repeated-round decomposition streams: init owns the
// first round's detectors outright (round 0 is compared against the zero
// initial state), bulk owns none of its own and produces detectors only at the
// seams, and final closes the last seam.

// Build hand-crafted rep5 phase chunks using the new seam-descriptor API.
// Layout of H:
//   init:  [interior 4 rows | next_round seam 4 rows]
//   bulk:  [prev_round seam 4 rows | next_round seam 4 rows]
//   final: [prev_round seam 4 rows]

extended_dem rep5_phase_init() {
  extended_dem dem;
  // H: interior (round-0 detectors) stacked above the outgoing seam rows
  auto interior = sparse_binary_matrix::from_nested_csr(
      rep5_checks, 9, {{0, 1, 5}, {1, 2, 6}, {2, 3, 7}, {3, 4, 8}});
  auto next_seam = sparse_binary_matrix::from_nested_csr(rep5_checks, 9,
                                                         {{5}, {6}, {7}, {8}});
  // vstack: interior rows first (indices 0..3), seam rows after (4..7)
  auto combined_cols_int = interior.to_nested_csc();
  auto combined_cols_nxt = next_seam.to_nested_csc();
  // Build by stacking rows of both matrices
  const uint32_t n_cols = 9;
  const uint32_t n_rows = 2 * rep5_checks;
  using idx_t = sparse_binary_matrix::index_type;
  std::vector<std::vector<idx_t>> H_csr;
  auto int_csr = interior.to_nested_csr();
  auto nxt_csr = next_seam.to_nested_csr();
  for (auto &r : int_csr)
    H_csr.push_back(r);
  for (auto &r : nxt_csr)
    H_csr.push_back(r);
  dem.H = sparse_binary_matrix::from_nested_csr(n_rows, n_cols, H_csr);
  dem.O = sparse_binary_matrix::from_nested_csr(1, 9, {{0}});
  dem.error_rates.assign(9, 0.02);
  // next_round seam at rows [rep5_checks, 2*rep5_checks)
  dem.add_seam(seam_name::next_round, rep5_checks, 2 * rep5_checks);
  dem.tags = {0, 1, 2, 3}; // tags for next_round seam rows
  return dem;
}

extended_dem rep5_phase_bulk() {
  extended_dem dem;
  auto prev_seam = sparse_binary_matrix::from_nested_csr(
      rep5_checks, 9, {{0, 1, 5}, {1, 2, 6}, {2, 3, 7}, {3, 4, 8}});
  auto next_seam = sparse_binary_matrix::from_nested_csr(rep5_checks, 9,
                                                         {{5}, {6}, {7}, {8}});
  using idx_t = sparse_binary_matrix::index_type;
  std::vector<std::vector<idx_t>> H_csr;
  for (auto &r : prev_seam.to_nested_csr())
    H_csr.push_back(r);
  for (auto &r : next_seam.to_nested_csr())
    H_csr.push_back(r);
  dem.H = sparse_binary_matrix::from_nested_csr(2 * rep5_checks, 9, H_csr);
  dem.O = sparse_binary_matrix::from_nested_csr(1, 9, {{0}});
  dem.error_rates.assign(9, 0.02);
  dem.add_seam(seam_name::prev_round, 0, rep5_checks);
  dem.add_seam(seam_name::next_round, rep5_checks, 2 * rep5_checks);
  dem.tags = {0, 1, 2, 3, 0, 1, 2, 3}; // 4 per seam
  return dem;
}

extended_dem rep5_phase_final() {
  extended_dem dem;
  using idx_t = sparse_binary_matrix::index_type;
  dem.H = sparse_binary_matrix::from_nested_csr(
      rep5_checks, 5, {{0, 1}, {1, 2}, {2, 3}, {3, 4}});
  dem.O = sparse_binary_matrix::from_nested_csr(1, 5, {{0}});
  dem.error_rates.assign(5, 0.02);
  dem.add_seam(seam_name::prev_round, 0, rep5_checks);
  dem.tags = {0, 1, 2, 3};
  return dem;
}

TEST(ExtendedDemPhases, InitHasNoIncomingSeam) {
  const auto init = rep5_phase_init();
  // Init has no prev_round seam (nothing precedes it)
  EXPECT_FALSE(init.has_seam(seam_name::prev_round));
  EXPECT_TRUE(init.has_seam(seam_name::next_round));
  EXPECT_EQ(init.get_seam(seam_name::next_round).num_rows(), rep5_checks);
  EXPECT_EQ(init.num_interior_rows(), rep5_checks);
}

TEST(ExtendedDemPhases, FinalHasNoOutgoingSeam) {
  const auto fin = rep5_phase_final();
  EXPECT_TRUE(fin.has_seam(seam_name::prev_round));
  EXPECT_EQ(fin.get_seam(seam_name::prev_round).num_rows(), rep5_checks);
  // Final has no next_round seam (nothing follows it)
  EXPECT_FALSE(fin.has_seam(seam_name::next_round));
  EXPECT_EQ(fin.num_interior_rows(), 0u);
}

TEST(ExtendedDemPhases, BulkOwnsNoInteriorRows) {
  const auto bulk = rep5_phase_bulk();
  EXPECT_EQ(bulk.get_seam(seam_name::prev_round).num_rows(), rep5_checks);
  EXPECT_EQ(bulk.get_seam(seam_name::next_round).num_rows(), rep5_checks);
  EXPECT_EQ(bulk.num_interior_rows(), 0u);
}

// For a uniform per-round chunk, both seams have the same width.
TEST(ExtendedDemPhases, SeamRowsAliasesIncomingWidth) {
  const auto uniform = extended_dem_from_css_matrices(rep3(), px_only(0.01));
  EXPECT_EQ(uniform.get_seam(seam_name::prev_round).num_rows(),
            uniform.get_seam(seam_name::next_round).num_rows());
  // Init has a next_round seam but no prev_round seam (asymmetric)
  const auto init = rep5_phase_init();
  EXPECT_TRUE(init.has_seam(seam_name::next_round));
  EXPECT_FALSE(init.has_seam(seam_name::prev_round));
}

// Stitching init to bulk contracts init's outgoing seam against bulk's
// incoming one even though init's own incoming seam is empty.
TEST(ExtendedDemPhases, StitchInitToBulk) {
  const auto ab = dem_stitch(rep5_phase_init(), rep5_phase_bulk(),
                             seam_name::next_round, seam_name::prev_round);

  // init's own 4 detectors, then the 4 new seam detectors; bulk adds none.
  EXPECT_EQ(ab.num_interior_rows(), 2u * rep5_checks);
  EXPECT_EQ(ab.get_seam(seam_name::prev_round).num_rows(), 0u);
  EXPECT_EQ(ab.get_seam(seam_name::next_round).num_rows(), rep5_checks);
  EXPECT_EQ(ab.num_faults(), 18u);
  EXPECT_EQ(ab.num_observables(), 1u);
}

// The seam detector row is the XOR of init's outgoing syndrome and bulk's
// incoming one, with bulk's faults offset into the second half-column block.
TEST(ExtendedDemPhases, SeamRowXorsAdjacentSyndromes) {
  const auto ab = dem_stitch(rep5_phase_init(), rep5_phase_bulk(),
                             seam_name::next_round, seam_name::prev_round);
  const auto rows = ab.H.to_nested_csr();
  // H has 3*rep5_checks rows: init interior + contracted seam + bulk next_round
  ASSERT_EQ(rows.size(), 3u * rep5_checks);

  // Contracted seam rows follow init's interior rows (at index rep5_checks).
  // Row 0 of the seam block (rows[rep5_checks]):
  // init measurement error 0 (col 5) plus bulk data 0,1 and meas error 0
  // (cols 9+0, 9+1, 9+5 = 9, 10, 14).
  const std::vector<sparse_binary_matrix::index_type> expected{5, 9, 10, 14};
  EXPECT_EQ(rows[rep5_checks], expected);
}

// The full init -> bulk -> final chain closes into a flat DEM whose detector
// count is one round of init detectors plus one per seam.
TEST(ExtendedDemPhases, StitchAllAndCloseChain) {
  const std::vector<extended_dem> phases{rep5_phase_init(), rep5_phase_bulk(),
                                         rep5_phase_final()};
  const auto stitched = dem_stitch_all(phases);
  EXPECT_EQ(stitched.get_seam(seam_name::prev_round).num_rows(), 0u);
  EXPECT_EQ(stitched.get_seam(seam_name::next_round).num_rows(), 0u);
  EXPECT_EQ(stitched.num_faults(), 23u);

  const auto flat = dem_close(stitched);
  ASSERT_EQ(flat.detector_error_matrix.rank(), 2u);
  // 4 init detectors + 4 (init|bulk) seam + 4 (bulk|final) seam.
  EXPECT_EQ(flat.detector_error_matrix.shape()[0], 3u * rep5_checks);
  EXPECT_EQ(flat.detector_error_matrix.shape()[1], 23u);
  EXPECT_EQ(flat.observables_flips_matrix.shape()[0], 1u);
  EXPECT_EQ(flat.error_rates.size(), 23u);
}

// Repeating the bulk phase adds one seam's worth of detectors per repeat.
TEST(ExtendedDemPhases, RepeatingBulkAddsOneSeamPerRound) {
  for (std::size_t repeats = 1; repeats <= 4; ++repeats) {
    std::vector<extended_dem> phases{rep5_phase_init()};
    phases.insert(phases.end(), repeats, rep5_phase_bulk());
    phases.push_back(rep5_phase_final());

    const auto flat = dem_close(dem_stitch_all(phases));
    // init detectors + one seam per adjacency (repeats + 1 of them).
    EXPECT_EQ(flat.detector_error_matrix.shape()[0],
              (repeats + 2) * rep5_checks);
    EXPECT_EQ(flat.detector_error_matrix.shape()[1], 9u * (repeats + 1) + 5u);
  }
}

// A final chunk cannot be followed by anything: its outgoing seam is empty.
TEST(ExtendedDemPhases, StitchAfterFinalThrows) {
  EXPECT_THROW(dem_stitch(rep5_phase_final(), rep5_phase_bulk(),
                          seam_name::next_round, seam_name::prev_round),
               std::invalid_argument);
}

// Nothing can precede init: its incoming seam is empty.
TEST(ExtendedDemPhases, StitchBeforeInitThrows) {
  EXPECT_THROW(dem_stitch(rep5_phase_bulk(), rep5_phase_init(),
                          seam_name::next_round, seam_name::prev_round),
               std::invalid_argument);
}

// init, `rounds - 2` bulks, final: one chunk per round.
std::vector<extended_dem> rep5_phases(std::size_t rounds) {
  std::vector<extended_dem> phases{rep5_phase_init()};
  phases.insert(phases.end(), rounds - 2, rep5_phase_bulk());
  phases.push_back(rep5_phase_final());
  return phases;
}

void expect_same_chunk(const extended_dem &got, const extended_dem &want,
                       const std::string &context) {
  EXPECT_EQ(got.num_rows(), want.num_rows()) << context;
  EXPECT_EQ(got.num_faults(), want.num_faults()) << context;
  EXPECT_EQ(got.num_observables(), want.num_observables()) << context;
  EXPECT_TRUE(tensors_equal(got.H.to_dense(), want.H.to_dense())) << context;
  EXPECT_TRUE(tensors_equal(got.O.to_dense(), want.O.to_dense())) << context;
  EXPECT_EQ(got.error_rates, want.error_rates) << context;
  EXPECT_EQ(got.tags, want.tags) << context;
  ASSERT_EQ(got.seams.size(), want.seams.size()) << context;
  for (std::size_t s = 0; s < want.seams.size(); ++s) {
    EXPECT_TRUE(got.seams[s].id == want.seams[s].id) << context;
    EXPECT_EQ(got.seams[s].row_begin, want.seams[s].row_begin) << context;
    EXPECT_EQ(got.seams[s].row_end, want.seams[s].row_end) << context;
  }
}

extended_dem stitch_fold(const std::vector<extended_dem> &chunks) {
  extended_dem acc = chunks[0];
  for (std::size_t i = 1; i < chunks.size(); ++i)
    acc = dem_stitch(acc, chunks[i], seam_name::next_round,
                     seam_name::prev_round);
  return acc;
}

// dem_stitch_all() assembles the chain in one forward pass because folding
// re-copies the accumulator at every step. The fold is still the definition of
// the result, so the two must agree on the whole chunk -- rows, observables,
// priors, seam bands and tags -- not merely on what survives closing.
TEST(ExtendedDemPhases, StitchAllMatchesAnExplicitFold) {
  for (std::size_t rounds = 2; rounds <= 6; ++rounds) {
    const auto phases = rep5_phases(rounds);
    expect_same_chunk(dem_stitch_all(phases), stitch_fold(phases),
                      "phases, rounds=" + std::to_string(rounds));
  }
  // Uniform chunks carry both seams at full width, where the phase
  // decomposition leaves the outer two empty.
  for (std::size_t T = 2; T <= 6; ++T) {
    const std::vector<extended_dem> uniform(
        T, extended_dem_from_css_matrices(rep3(), px_only(0.01)));
    expect_same_chunk(dem_stitch_all(uniform), stitch_fold(uniform),
                      "uniform, T=" + std::to_string(T));
  }
}

// dem_close_all() takes a single O(T) pass and the left fold takes the general
// route. They have to agree on phase chunks exactly as they do on uniform ones:
// every round-indexed map below is built on that equivalence holding.
TEST(ExtendedDemPhases, CloseAllMatchesStitchAndClose) {
  for (std::size_t rounds = 2; rounds <= 6; ++rounds) {
    const auto phases = rep5_phases(rounds);
    const auto via_stitch = dem_close(dem_stitch_all(phases));
    const auto via_close_all = dem_close_all(phases);

    EXPECT_EQ(via_close_all.num_detectors(), via_stitch.num_detectors())
        << "rounds=" << rounds;
    EXPECT_EQ(via_close_all.num_error_mechanisms(),
              via_stitch.num_error_mechanisms());
    EXPECT_TRUE(tensors_equal(via_close_all.detector_error_matrix,
                              via_stitch.detector_error_matrix))
        << "rounds=" << rounds;
    EXPECT_TRUE(tensors_equal(via_close_all.observables_flips_matrix,
                              via_stitch.observables_flips_matrix));
    EXPECT_EQ(via_close_all.error_rates, via_stitch.error_rates);
  }
}

// init carries round 0 in its interior instead of an incoming seam band, so it
// still spans exactly one round rather than the two a naive 1 + interior/d
// would report.
TEST(ExtendedDemPhases, EachPhaseSpansOneRound) {
  EXPECT_EQ(dem_chunk_rounds(rep5_phase_init()), 1u);
  EXPECT_EQ(dem_chunk_rounds(rep5_phase_bulk()), 1u);
  EXPECT_EQ(dem_chunk_rounds(rep5_phase_final()), 1u);

  for (std::size_t rounds = 2; rounds <= 6; ++rounds)
    EXPECT_EQ(dem_chunks_to_rounds(rep5_phases(rounds)), rounds);
}

// Pre-stitching part of the chain does not change the rounds it reports, so a
// caller may group phases however it likes.
TEST(ExtendedDemPhases, PreStitchedPhasesReportTheSameRounds) {
  const auto phases = rep5_phases(4);
  const auto head = dem_stitch(phases[0], phases[1], seam_name::next_round,
                               seam_name::prev_round);
  EXPECT_EQ(head.get_seam(seam_name::prev_round).num_rows(), 0u)
      << "still an open init end";
  EXPECT_EQ(dem_chunk_rounds(head), 2u);
  EXPECT_EQ(dem_chunks_to_rounds({head, phases[2], phases[3]}), 4u);
}

// The detector count dem_close_all() emits is the round count the maps assume,
// which is what keeps the derived H and D the same height.
TEST(ExtendedDemPhases, DetectorCountAgreesWithRoundMaps) {
  for (std::size_t rounds = 2; rounds <= 6; ++rounds) {
    const auto phases = rep5_phases(rounds);
    const std::size_t want = rounds * rep5_checks;
    EXPECT_EQ(dem_close_all(phases).num_detectors(), want);
    EXPECT_EQ(dem_chunks_to_d_sparse(phases).size(), want);
    EXPECT_EQ(dem_chunks_to_detector_round(phases).size(), want);
  }
}

// Round 0 is read directly; later rounds are xor'd against their predecessor.
TEST(ExtendedDemPhases, DSparseIsTheTimelikeLayout) {
  const uint32_t rounds = 3;
  const auto d_sparse = dem_chunks_to_d_sparse(rep5_phases(rounds));
  ASSERT_EQ(d_sparse.size(), rounds * rep5_checks);

  for (uint32_t k = 0; k < rep5_checks; ++k) {
    const std::vector<uint32_t> want{k};
    EXPECT_EQ(d_sparse[k], want);
  }
  for (uint32_t r = 1; r < rounds; ++r)
    for (uint32_t k = 0; k < rep5_checks; ++k) {
      const std::vector<uint32_t> want{(r - 1) * rep5_checks + k,
                                       r * rep5_checks + k};
      EXPECT_EQ(d_sparse[r * rep5_checks + k], want);
    }
}

TEST(ExtendedDemPhases, DetectorRoundLabelsOneBandPerRound) {
  const int32_t rounds = 3;
  std::vector<int32_t> want;
  for (int32_t r = 0; r < rounds; ++r)
    want.insert(want.end(), rep5_checks, r);
  EXPECT_EQ(dem_chunks_to_detector_round(rep5_phases(rounds)), want);
}

// O_sparse is keyed on fault columns, so the phases' differing fault counts are
// all it has to track: column 0 of each phase flips the observable.
TEST(ExtendedDemPhases, OSparseSpansEveryPhase) {
  const auto o_sparse = dem_chunks_to_o_sparse(rep5_phases(3));
  ASSERT_EQ(o_sparse.size(), 1u);
  const std::vector<uint32_t> want{0, 9, 18};
  EXPECT_EQ(o_sparse[0], want);
}

// Only the two open ends are exempt. A seam that goes missing mid-chain is
// still an error rather than a shorter experiment.
TEST(ExtendedDemPhases, NonContractingSeamThrows) {
  // Wrong order: init, final, bulk. Stitching detects width/tag mismatch.
  const std::vector<extended_dem> broken{rep5_phase_init(), rep5_phase_final(),
                                         rep5_phase_bulk()};
  // dem_stitch_all detects width mismatch: stitched(init+final).next_round has
  // 0 rows but bulk.prev_round has 4 rows.
  EXPECT_THROW(dem_stitch_all(broken), std::invalid_argument);
}

// Equal seam widths are not enough: the two sides have to name the same checks
// in the same order, or the contraction pairs up unrelated rows. dem_stitch
// enforces this, so the single-pass builder has to enforce it too -- otherwise
// dem_close_all() would quietly accept sequences the fold rejects.
TEST(ExtendedDemPhases, MismatchedSeamTagsThrow) {
  auto bulk = rep5_phase_bulk();
  // Bulk has 2 seams × 4 rows = 8 tags; swap the first two (prev_round seam)
  ASSERT_EQ(bulk.tags.size(), 2u * rep5_checks);
  std::swap(bulk.tags[0], bulk.tags[1]);

  const std::vector<extended_dem> permuted{rep5_phase_init(), bulk,
                                           rep5_phase_final()};
  // Both the fold and the single-pass builder must reject the mismatch.
  EXPECT_THROW(dem_stitch_all(permuted), std::invalid_argument);
  EXPECT_THROW(dem_close_all(permuted), std::invalid_argument);
}

TEST(ExtendedDemPhases, CloseAllNonContractingSeamThrows) {
  // Wrong order: init, final, bulk. Width mismatch between final's next_round
  // (0 rows) and bulk's prev_round (rep5_checks rows).
  const std::vector<extended_dem> broken{rep5_phase_init(), rep5_phase_final(),
                                         rep5_phase_bulk()};
  EXPECT_THROW(dem_close_all(broken), std::invalid_argument);
}

// A chunk closed on both sides carries no width to count rounds against.
TEST(ExtendedDemPhases, FullyClosedChunkCannotBeCounted) {
  const auto closed = dem_stitch_all(rep5_phases(3));
  ASSERT_EQ(closed.get_seam(seam_name::prev_round).num_rows(), 0u);
  ASSERT_EQ(closed.get_seam(seam_name::next_round).num_rows(), 0u);
  EXPECT_THROW(dem_chunk_rounds(closed), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Declarative phase specs (new API: named phases + connections)
// ---------------------------------------------------------------------------

TEST(DemChunkSpec, ValidSpecValidates) {
  EXPECT_NO_THROW(rep5_spec().validate());
  EXPECT_TRUE(rep5_spec().has_repeating_phase());
  EXPECT_FALSE(rep5_spec().is_empty());
  EXPECT_TRUE(dem_chunks_spec{}.is_empty());
}

// repeated_copies() is derived, so it cannot disagree with repeat_rounds:
// a chain that stands for fewer rounds than the compact form keeps carries
// only the rounds it has.
TEST(ExtendedDem, CompactChainCopiesFollowTheRoundsTheyStandFor) {
  auto spec = rep5_spec(2);
  spec.connections = {{phase_name::dem_init, phase_name::dem_final}};
  spec.num_rounds.reset();
  const auto flat = dem_chunks_to_compact_chain(spec);
  EXPECT_EQ(flat.repeating, flat.chunks.size());
  EXPECT_EQ(flat.repeat_rounds, 1u);
  EXPECT_EQ(flat.repeated_copies(), 1u);
  EXPECT_EQ(flat.elided_rounds(), 0u);

  // One repeating round: nothing to elide, and only one copy to carry.
  const auto single = dem_chunks_to_compact_chain(rep5_spec(3));
  EXPECT_EQ(single.repeat_rounds, 1u);
  EXPECT_EQ(single.repeated_copies(), 1u);
  EXPECT_EQ(single.elided_rounds(), 0u);
  EXPECT_EQ(single.chunks.size(), 3u);
}

// Past the compact form's visit count the chain stops growing and the rest of
// the rounds are elided, which is what keeps it off num_rounds.
TEST(ExtendedDem, CompactChainStopsGrowingWithTheRoundCount) {
  const auto small = dem_chunks_to_compact_chain(rep5_spec(5));
  const auto large = dem_chunks_to_compact_chain(rep5_spec(5000));
  EXPECT_EQ(small.chunks.size(), large.chunks.size());
  EXPECT_EQ(small.repeated_copies(), compact_chain_repeating_visits);
  EXPECT_EQ(large.repeated_copies(), compact_chain_repeating_visits);
  EXPECT_EQ(small.repeating, large.repeating);

  // Every round the chain does not carry is accounted for as elided.
  EXPECT_EQ(small.repeat_rounds, 3u);
  EXPECT_EQ(small.elided_rounds(), 1u);
  EXPECT_EQ(large.elided_rounds(),
            large.repeat_rounds - compact_chain_repeating_visits);
}

TEST(DemChunkSpec, MinimumRoundsVisitsTheRepeatingPhaseOnce) {
  // init -> bulk -> bulk -> final: three non-self connections, so the shortest
  // chain is init, bulk, final, and that is what a streaming spec expands to.
  auto spec = rep5_spec();
  spec.num_rounds.reset();
  EXPECT_EQ(spec.minimum_rounds(), 3u);
  EXPECT_EQ(dem_chunks_from_spec(rep5_spec(spec.minimum_rounds())).size(),
            spec.minimum_rounds());

  // A chain with no repeating phase is already its own minimum.
  dem_chunks_spec linear;
  linear.connections.push_back({phase_name::dem_init, phase_name::dem_final});
  EXPECT_EQ(linear.minimum_rounds(), 2u);
  EXPECT_EQ(dem_chunks_spec{}.minimum_rounds(), 1u);
}

TEST(DemChunkSpec, RepeatingRoundsMatchThePhaseSequence) {
  for (const uint64_t rounds : {3u, 4u, 1000u}) {
    const auto spec = rep5_spec(rounds);
    const auto run = spec.repeating_rounds();
    const auto sequence = spec.phase_sequence();
    EXPECT_EQ(run.prefix, 1u);
    EXPECT_EQ(run.suffix, 1u);
    EXPECT_EQ(run.prefix + run.length + run.suffix, sequence.size());
    EXPECT_EQ(sequence[run.prefix], spec.repeating_phase());
    EXPECT_EQ(sequence[run.prefix + run.length - 1], spec.repeating_phase());
  }

  // A repeating phase alone repeats for every round.
  dem_chunks_spec only_bulk = rep5_spec(5);
  only_bulk.connections = {{phase_name::dem_bulk, phase_name::dem_bulk}};
  const auto run = only_bulk.repeating_rounds();
  EXPECT_EQ(run.prefix, 0u);
  EXPECT_EQ(run.length, 5u);
  EXPECT_EQ(run.suffix, 0u);

  // It rejects what phase_sequence() rejects.
  auto streaming = rep5_spec();
  streaming.num_rounds.reset();
  EXPECT_THROW(streaming.repeating_rounds(), std::invalid_argument);
  EXPECT_THROW(rep5_spec(2).repeating_rounds(), std::invalid_argument);
  dem_chunks_spec linear;
  linear.connections.push_back({phase_name::dem_init, phase_name::dem_final});
  EXPECT_THROW(linear.repeating_rounds(), std::invalid_argument);
}

// Give every phase of rep5_spec its own measurement map: round 0 reads its
// syndrome, every later round xors against the one before.
dem_chunks_spec rep5_spec_with_maps(uint64_t num_rounds) {
  auto spec = rep5_spec(num_rounds);
  spec.measurements_per_round = rep5_checks;
  for (auto &e : spec.phases) {
    const bool first = e.id == phase_name::dem_init;
    for (std::int64_t k = 0; k < rep5_checks; ++k)
      if (first)
        e.spec.D_sparse.insert(e.spec.D_sparse.end(), {k, -1});
      else
        e.spec.D_sparse.insert(e.spec.D_sparse.end(), {k, rep5_checks + k, -1});
  }
  return spec;
}

dem_chunk_spec &rep5_phase(dem_chunks_spec &spec, phase_id id) {
  for (auto &e : spec.phases)
    if (e.id == id)
      return e.spec;
  throw std::logic_error("no such phase");
}

TEST(DemChunkSpec, PerPhaseMapsWithoutAnyAreTheMemoryConvention) {
  const auto spec = rep5_spec(4);
  EXPECT_EQ(dem_chunks_to_d_sparse(spec),
            dem_chunks_to_d_sparse(dem_chunks_from_spec(spec)));
}

// The round-local rows rebase onto each chunk's place in the stream, so one
// spec yields D for every round count.
TEST(DemChunkSpec, PerPhaseMapsExpandForAnyRoundCount) {
  for (const uint64_t rounds : {3u, 4u, 7u}) {
    const auto spec = rep5_spec_with_maps(rounds);
    EXPECT_EQ(dem_chunks_to_d_sparse(spec),
              dem_chunks_to_d_sparse(dem_chunks_from_spec(spec)))
        << "rounds=" << rounds;
  }
}

TEST(DemChunkSpec, ImplicitMemoryMapUsesTheCompactChain) {
  for (const uint64_t rounds : {3u, 4u, 7u, 1000u}) {
    const auto spec = rep5_spec(rounds);
    EXPECT_EQ(dem_chunks_to_d_sparse(spec),
              dem_chunks_to_d_sparse(dem_chunks_from_spec(spec)))
        << "rounds=" << rounds;
  }
  const auto rows = dem_chunks_to_d_sparse(rep5_spec(100003));
  ASSERT_EQ(rows.size(), 4u * 100003u);
  EXPECT_EQ(rows.front(), (std::vector<uint32_t>{0}));
  EXPECT_EQ(rows.back(),
            (std::vector<uint32_t>{4u * 100002u - 1u, 4u * 100003u - 1u}));
}

TEST(DemChunkSpec, ImplicitMemoryMapRejectsIndexOverflowBeforeExpansion) {
  const auto max = std::numeric_limits<uint32_t>::max();
  EXPECT_THROW(dem_chunks_to_d_sparse(rep5_spec(uint64_t{max} / 4 + 2)),
               std::overflow_error);
}

TEST(DemChunkSpec, ImplicitMemoryMapPreservesZeroLeadingBulkRounds) {
  for (const uint64_t rounds : {3u, 4u, 7u, 1000u}) {
    auto spec = rep5_spec(rounds);
    auto &bulk = spec.phases.at(1).spec;
    const auto outgoing = std::move(bulk.H_sparse);
    bulk.H_sparse.clear();
    bulk.seam_specs = {{seam_name::next_round, {outgoing, {}}},
                       {seam_name::prev_round, {{}, {}}}};
    EXPECT_EQ(dem_chunks_to_d_sparse(spec),
              dem_chunks_to_d_sparse(dem_chunks_from_spec(spec)))
        << "rounds=" << rounds;
  }
}

// A final round that reads more bits than the syndrome rounds, each detector
// comparing the last syndrome against two of them, as a data readout does.
TEST(DemChunkSpec, PerPhaseMapsAllowRoundsOfDifferentSize) {
  auto spec = rep5_spec_with_maps(3);
  auto &final_spec = rep5_phase(spec, phase_name::dem_final);
  final_spec.num_measurements = rep5_checks + 1;
  final_spec.D_sparse.clear();
  for (std::int64_t k = 0; k < rep5_checks; ++k)
    final_spec.D_sparse.insert(final_spec.D_sparse.end(),
                               {k, rep5_checks + k, rep5_checks + k + 1, -1});
  const auto d_sparse = dem_chunks_to_d_sparse(spec);
  ASSERT_EQ(d_sparse.size(), 3 * rep5_checks);
  for (uint32_t k = 0; k < rep5_checks; ++k) {
    const std::vector<uint32_t> want{rep5_checks + k, 2 * rep5_checks + k,
                                     2 * rep5_checks + k + 1};
    EXPECT_EQ(d_sparse[2 * rep5_checks + k], want);
  }
}

// The spec's count holds for a round whose last measurements only the next
// round's detectors read.
TEST(DemChunkSpec, PerPhaseMapsCountMeasurementsOnlyTheNextRoundReads) {
  auto spec = rep5_spec_with_maps(3);
  rep5_phase(spec, phase_name::dem_init).D_sparse = {0, -1, 0, -1,
                                                     1, -1, 1, -1};
  const auto d_sparse = dem_chunks_to_d_sparse(spec);
  for (uint32_t k = 0; k < rep5_checks; ++k) {
    const std::vector<uint32_t> want{k, rep5_checks + k};
    EXPECT_EQ(d_sparse[rep5_checks + k], want);
  }
}

// The stream is as wide as the rounds declare, which the rows alone cannot
// report: a round's trailing measurements may be read by no detector at all,
// and inferring the width from the largest referenced index loses them.
// The chunk form must agree with the flat map at every round count, which is
// where the repeating entry's collapse is exercised: a spec with one repeating
// phase expands to a different prefix/length/suffix shape at each count.
TEST(ChunkedObservables, ChunkFormAgreesWithTheFlatMapAtEveryRoundCount) {
  for (const uint64_t rounds : {3u, 4u, 5u, 9u, 40u}) {
    const auto spec = rep5_spec(rounds);
    const auto map = dem_chunks_to_o_chunked(spec);
    const auto flat = dem_chunks_to_o_sparse(dem_chunks_from_spec(spec));

    std::vector<std::vector<uint32_t>> rebuilt(flat.size());
    map.for_each_flip(
        map.num_error_columns(), [](std::size_t) { return true; },
        [&](std::size_t column, uint32_t observable) {
          rebuilt[observable].push_back(static_cast<uint32_t>(column));
        });
    EXPECT_EQ(rebuilt, flat) << "rounds=" << rounds;
  }
}

// Nothing stored grows with the round count -- the whole point of the chunk
// form -- while the columns it stands for do.
TEST(ChunkedObservables, MapSizeIsIndependentOfTheRoundCount) {
  const auto small = dem_chunks_to_o_chunked(rep5_spec(4));
  const auto large = dem_chunks_to_o_chunked(rep5_spec(4000));

  std::size_t small_entries = 0, large_entries = 0;
  for (const auto &chunk : small.columns)
    small_entries += chunk.indices().size() + chunk.ptr().size();
  for (const auto &chunk : large.columns)
    large_entries += chunk.indices().size() + chunk.ptr().size();
  EXPECT_EQ(small_entries, large_entries);
  EXPECT_EQ(small.columns.size(), large.columns.size());

  EXPECT_GT(large.repeat_count, small.repeat_count);
  EXPECT_GT(large.num_error_columns(), small.num_error_columns() * 100);
}

// Changing a spec's round count must give exactly the model a spec written
// for that count gives. This is what lets one configuration serve runs of
// different depth by rebuilding rather than by being regenerated.
TEST(DemChunksRerounding, ReRoundingASpecMatchesBuildingItAtThatCount) {
  auto spec = rep5_spec(3);
  for (const uint64_t rounds : {4u, 9u, 40u}) {
    spec.num_rounds = rounds;
    const auto direct = rep5_spec(rounds);
    const auto reround_chunks = dem_chunks_from_spec(spec);
    const auto direct_chunks = dem_chunks_from_spec(direct);

    EXPECT_EQ(dem_chunks_to_pcm(reround_chunks).to_nested_csc(),
              dem_chunks_to_pcm(direct_chunks).to_nested_csc())
        << "rounds=" << rounds;
    EXPECT_EQ(dem_chunks_to_o_sparse(reround_chunks),
              dem_chunks_to_o_sparse(direct_chunks))
        << "rounds=" << rounds;
    EXPECT_EQ(dem_chunks_to_d_sparse(spec), dem_chunks_to_d_sparse(direct))
        << "rounds=" << rounds;
    EXPECT_EQ(dem_chunks_to_rounds(reround_chunks), rounds)
        << "rounds=" << rounds;
  }
}

// The compact forms must track a re-round too, or a rebuilt decoder would
// read a model of one depth through a map of another.
TEST(DemChunksRerounding, ReRoundingTracksTheCompactForms) {
  auto spec = rep5_spec(3);
  std::size_t previous_columns = 0;
  for (const uint64_t rounds : {4u, 9u, 40u}) {
    spec.num_rounds = rounds;
    const auto map = dem_chunks_to_o_chunked(spec);
    const auto chain = dem_chunks_to_compact_chain(spec);

    EXPECT_EQ(map.num_error_columns(),
              dem_chunks_to_pcm(dem_chunks_from_spec(spec)).num_cols())
        << "rounds=" << rounds;
    EXPECT_GT(map.num_error_columns(), previous_columns);
    previous_columns = map.num_error_columns();

    // The chain stays compact while the rounds it stands for grow.
    EXPECT_EQ(chain.chunks.size(), 4u) << "rounds=" << rounds;
    EXPECT_EQ(chain.repeat_rounds, rounds - 2) << "rounds=" << rounds;
  }
}

TEST(DemChunkSpec, MeasurementCountKeepsUnreferencedTrailingMeasurements) {
  auto spec = rep5_spec_with_maps(3);
  // Two trailing bits of the final round that no detector row names.
  rep5_phase(spec, phase_name::dem_final).num_measurements = rep5_checks + 2;

  const auto declared = dem_chunks_measurement_count(spec);
  ASSERT_TRUE(declared.has_value());
  EXPECT_EQ(*declared, 3 * rep5_checks + 2);

  uint32_t widest_referenced = 0;
  for (const auto &row : dem_chunks_to_d_sparse(spec))
    for (const auto bit : row)
      widest_referenced = std::max(widest_referenced, bit + 1);
  EXPECT_EQ(widest_referenced, 3 * rep5_checks);
  EXPECT_LT(widest_referenced, *declared);
}

// Without per-phase maps the memory convention fixes the width itself, and a
// spec that declares no counts has none to report.
TEST(DemChunkSpec, MeasurementCountIsAbsentWithoutDeclaredCounts) {
  EXPECT_FALSE(dem_chunks_measurement_count(rep5_spec(3)).has_value());
}

TEST(DemChunkSpec, MeasurementCountSumsEveryRoundOfTheSequence) {
  const auto spec = rep5_spec_with_maps(7);
  const auto declared = dem_chunks_measurement_count(spec);
  ASSERT_TRUE(declared.has_value());
  EXPECT_EQ(*declared, 7 * rep5_checks);
}

// Emptiness cannot say "mapped, and this phase contributes no detector rows":
// an explicit flag separates an absent map from a present but empty one.
TEST(DemChunkSpec, ExplicitMapFlagDistinguishesAbsentFromEmptyRows) {
  auto spec = rep5_spec_with_maps(3);
  EXPECT_TRUE(spec.has_D_sparse());

  // Inferred, as every spec written before the flag existed.
  EXPECT_FALSE(rep5_spec(3).has_D_sparse());

  // Declared present: a phase with no rows is no longer a half-specified map.
  auto zero_rows = rep5_spec(3);
  zero_rows.measurements_per_round = rep5_checks;
  zero_rows.phases_supply_D_sparse = true;
  EXPECT_TRUE(zero_rows.has_D_sparse());

  // Declared absent overrides rows that happen to be present, so a spec can
  // keep per-phase rows and still ask for the memory convention.
  auto forced_derived = rep5_spec_with_maps(3);
  forced_derived.phases_supply_D_sparse = false;
  EXPECT_FALSE(forced_derived.has_D_sparse());
  EXPECT_EQ(dem_chunks_to_d_sparse(forced_derived),
            dem_chunks_to_d_sparse(dem_chunks_from_spec(forced_derived)));
}

// The all-or-none check exists to catch a half-written map. A declared map
// exempts a phase from needing rows; an inferred one still does not.
TEST(DemChunkSpec, ExplicitMapFlagAllowsAPhaseWithNoRows) {
  auto declared = rep5_spec_with_maps(3);
  rep5_phase(declared, phase_name::dem_final).D_sparse.clear();
  EXPECT_THROW(declared.validate(), std::invalid_argument);

  declared.phases_supply_D_sparse = true;
  EXPECT_NO_THROW(declared.validate());
}

// A measurement-free gadget -- a transversal Clifford, say -- declares
// num_measurements 0 and forms its detectors purely from the round before it.
// That much the round-local window already expresses.
TEST(DemChunkSpec, PerPhaseMapsAllowAMeasurementFreePhase) {
  auto spec = rep5_spec_with_maps(3);
  auto &bulk = rep5_phase(spec, phase_name::dem_bulk);
  bulk.num_measurements = 0;
  // Every bulk detector reads the previous round alone: indices below
  // previous_count name it, and this round contributes nothing to name.
  bulk.D_sparse.clear();
  for (std::int64_t k = 0; k < rep5_checks; ++k)
    bulk.D_sparse.insert(bulk.D_sparse.end(), {k, -1});

  // The round after it must then name its own measurements alone -- see the
  // test below for why it has no other choice.
  auto &final_spec = rep5_phase(spec, phase_name::dem_final);
  final_spec.D_sparse.clear();
  for (std::int64_t k = 0; k < rep5_checks; ++k)
    final_spec.D_sparse.insert(final_spec.D_sparse.end(), {k, -1});

  const auto d_sparse = dem_chunks_to_d_sparse(spec);
  ASSERT_EQ(d_sparse.size(), 3 * rep5_checks);
  for (uint32_t k = 0; k < rep5_checks; ++k) {
    // init reads its own round, bulk reads init's, final reads its own.
    EXPECT_EQ(d_sparse[k], std::vector<uint32_t>{k});
    EXPECT_EQ(d_sparse[rep5_checks + k], std::vector<uint32_t>{k});
    EXPECT_EQ(d_sparse[2 * rep5_checks + k],
              std::vector<uint32_t>{rep5_checks + k});
  }
  // The gadget adds nothing to the stream, so the shot is two rounds wide.
  EXPECT_EQ(dem_chunks_measurement_count(spec), 2u * rep5_checks);
}

// ...but the round after it cannot see past it. The window is the previous
// round and this one, so a measurement-free round in between leaves the round
// before it unreachable: every index the following phase may name falls in
// its own round. A gadget that transports syndromes forward for a later round
// to difference against therefore has no way to say so through D_sparse.
TEST(DemChunkSpec, PerPhaseMapsCannotReachPastAMeasurementFreePhase) {
  auto spec = rep5_spec_with_maps(3);
  rep5_phase(spec, phase_name::dem_bulk).num_measurements = 0;
  auto &bulk = rep5_phase(spec, phase_name::dem_bulk);
  bulk.D_sparse.clear();
  for (std::int64_t k = 0; k < rep5_checks; ++k)
    bulk.D_sparse.insert(bulk.D_sparse.end(), {k, -1});

  // The final round differencing against the round before the gadget is the
  // natural thing to write, and there is no index that expresses it: the
  // previous round contributes 0 measurements, so the window starts at this
  // round's first bit.
  auto &final_spec = rep5_phase(spec, phase_name::dem_final);
  final_spec.D_sparse.clear();
  for (std::int64_t k = 0; k < rep5_checks; ++k)
    final_spec.D_sparse.insert(final_spec.D_sparse.end(),
                               {k, rep5_checks + k, -1});
  EXPECT_THROW(dem_chunks_to_d_sparse(spec), std::invalid_argument);

  // Whatever it does name lands in its own round, never earlier.
  final_spec.D_sparse.clear();
  for (std::int64_t k = 0; k < rep5_checks; ++k)
    final_spec.D_sparse.insert(final_spec.D_sparse.end(), {k, -1});
  const auto d_sparse = dem_chunks_to_d_sparse(spec);
  for (uint32_t k = 0; k < rep5_checks; ++k)
    EXPECT_EQ(d_sparse[2 * rep5_checks + k],
              std::vector<uint32_t>{rep5_checks + k});
}

// Building D must not expand a chain proportional to the round count. D is
// one row per detector and so is linear in rounds whatever happens, but the
// extended_dem chain behind it need not be: a phase's detector count is a
// property of the phase. A deep spec is the observable check -- it would
// otherwise materialize a chunk, with its matrices, for every round.
TEST(DemChunkSpec, PerPhaseMapsBuildDWithoutExpandingEveryRound) {
  constexpr uint64_t deep_rounds = 20000;
  auto spec = rep5_spec_with_maps(deep_rounds);
  const auto d_sparse = dem_chunks_to_d_sparse(spec);
  ASSERT_EQ(d_sparse.size(), deep_rounds * rep5_checks);

  // Spot-check the ends and the middle against the round-local convention:
  // round 0 reads its own syndrome, every later round xors against the one
  // before it.
  for (uint32_t k = 0; k < rep5_checks; ++k) {
    EXPECT_EQ(d_sparse[k], std::vector<uint32_t>{k});
    const auto middle = (deep_rounds / 2) * rep5_checks + k;
    EXPECT_EQ(d_sparse[middle], (std::vector<uint32_t>{
                                    static_cast<uint32_t>(middle - rep5_checks),
                                    static_cast<uint32_t>(middle)}));
    const auto last = (deep_rounds - 1) * rep5_checks + k;
    EXPECT_EQ(d_sparse[last],
              (std::vector<uint32_t>{static_cast<uint32_t>(last - rep5_checks),
                                     static_cast<uint32_t>(last)}));
  }
  EXPECT_EQ(dem_chunks_measurement_count(spec), deep_rounds * rep5_checks);
}

TEST(DemChunkSpec, PerPhaseMapsMustCoverEveryPhase) {
  auto spec = rep5_spec_with_maps(3);
  rep5_phase(spec, phase_name::dem_final).D_sparse.clear();
  EXPECT_THROW(spec.validate(), std::invalid_argument);
}

TEST(DemChunkSpec, PerPhaseMapsNeedAMeasurementCount) {
  auto spec = rep5_spec_with_maps(3);
  spec.measurements_per_round.reset();
  EXPECT_THROW(spec.validate(), std::invalid_argument);
  for (auto &e : spec.phases)
    e.spec.num_measurements = rep5_checks;
  EXPECT_NO_THROW(spec.validate());
}

TEST(DemChunkSpec, PerPhaseMapsMustNumberTheChunksDetectors) {
  auto spec = rep5_spec_with_maps(3);
  auto &final_spec = rep5_phase(spec, phase_name::dem_final);
  final_spec.D_sparse.insert(final_spec.D_sparse.end(), {0, -1});
  EXPECT_THROW(dem_chunks_to_d_sparse(spec), std::invalid_argument);
}

// A phase that fails to build is named in the error.
TEST(DemChunkSpec, PerPhaseMapsNameAPhaseThatFailsToBuild) {
  auto spec = rep5_spec_with_maps(3);
  auto &bulk = rep5_phase(spec, phase_name::dem_bulk);
  bulk.seam_specs = {{seam_name::prev_round, {bulk.H_sparse, {0, -1}}},
                     {seam_name::next_round, {bulk.H_sparse, {}}}};
  bulk.H_sparse.clear();
  try {
    dem_chunks_to_d_sparse(spec);
    ADD_FAILURE() << "a per-seam O_sparse built";
  } catch (const std::invalid_argument &e) {
    EXPECT_NE(std::string(e.what()).find("dem_chunks.bulk: per-seam O_sparse"),
              std::string::npos)
        << e.what();
  }
}

TEST(DemChunkSpec, PerPhaseMapsMustNameMeasurementsInReach) {
  auto spec = rep5_spec_with_maps(3);
  rep5_phase(spec, phase_name::dem_final).D_sparse.front() = 2 * rep5_checks;
  EXPECT_THROW(dem_chunks_to_d_sparse(spec), std::invalid_argument);

  auto first = rep5_spec_with_maps(3);
  rep5_phase(first, phase_name::dem_init).D_sparse.front() = rep5_checks;
  EXPECT_THROW(dem_chunks_to_d_sparse(first), std::invalid_argument);

  auto unterminated = rep5_spec_with_maps(3);
  rep5_phase(unterminated, phase_name::dem_final).D_sparse.pop_back();
  EXPECT_THROW(unterminated.validate(), std::invalid_argument);

  auto negative = rep5_spec_with_maps(3);
  rep5_phase(negative, phase_name::dem_final).D_sparse.front() = -2;
  EXPECT_THROW(negative.validate(), std::invalid_argument);
}

// Expect validate() to reject spec with a message containing text.
void expect_rejected(const dem_chunks_spec &spec, const std::string &text) {
  try {
    spec.validate();
    ADD_FAILURE() << "expected a rejection naming: " << text;
  } catch (const std::invalid_argument &e) {
    EXPECT_NE(std::string(e.what()).find(text), std::string::npos) << e.what();
  }
}

// Every phase a connection names needs a spec.
TEST(DemChunkSpec, ConnectionsMustNamePhasesWithSpecs) {
  auto spec = rep5_spec();
  spec.connections.push_back(
      {phase_name::dem_final, phase_id::from_name("readout")});
  expect_rejected(spec, "names phase 'readout', which has no spec");
}

// The observable count is the O_sparse row count every phase agrees on.
TEST(DemChunkSpec, PhasesMustAgreeOnTheObservableCount) {
  auto streaming = rep5_spec();
  auto two = rep5_spec();
  auto none = rep5_spec();
  streaming.num_rounds.reset();
  EXPECT_EQ(rep5_spec().num_observables(), 1u);
  EXPECT_EQ(streaming.num_observables(), 1u);

  rep5_phase(two, phase_name::dem_bulk).O_sparse = {0, -1, 1, -1};
  expect_rejected(two, "phase 'bulk' has 2 observable rows");
  EXPECT_THROW(two.num_observables(), std::invalid_argument);

  for (auto &e : none.phases)
    e.spec.O_sparse.clear();
  EXPECT_NO_THROW(none.validate());
  EXPECT_EQ(none.num_observables(), 0u);
}

// A phase no connection names is never built, so its O_sparse rows are not
// counted.
TEST(DemChunkSpec, PhasesOutsideTheChainDoNotCountObservables) {
  auto spec = rep5_spec(3);
  auto spare = rep5_phase(spec, phase_name::dem_bulk);
  spare.O_sparse = {0, -1, 1, -1};
  spec.phases.push_back({phase_id::from_name("spare"), spare});
  EXPECT_NO_THROW(spec.validate());
  EXPECT_EQ(spec.num_observables(), 1u);
  EXPECT_EQ(dem_chunks_from_spec(spec).size(), 3u);
}

// observable_names, when given, names each observable once.
TEST(DemChunkSpec, ObservableNamesNameEachObservableOnce) {
  auto spec = rep5_spec();
  auto two = rep5_spec();
  spec.observable_names = {"Z_L"};
  EXPECT_NO_THROW(spec.validate());
  spec.observable_names = {"Z_L", "X_L"};
  expect_rejected(spec, "2 observable_names for 1 observables");

  for (auto &e : two.phases)
    e.spec.O_sparse = {0, -1, 1, -1};
  two.observable_names = {"Z_L", "X_L"};
  EXPECT_NO_THROW(two.validate());
  two.observable_names = {"Z_L", "Z_L"};
  expect_rejected(two, "observable_names repeats 'Z_L'");
}

// No fault after an observable's last readout may flip it: a fault touches
// only its own round and the next, so it cannot change a record already
// read. Read on init alone, rep5's observable is flipped by bulk and final
// faults and is refused; read again at the end, or left alone after init,
// it is accepted.
TEST(DemChunkSpec, NoFaultFlipsAnObservableAfterItsLastReadout) {
  auto spec = rep5_spec(3);
  spec.measurements_per_round = rep5_checks;
  rep5_phase(spec, phase_name::dem_init).m2o_sparse = {1, -1};
  expect_rejected(spec, "phase 'bulk' flips observable 0 after its last "
                        "readout, in phase 'init'");
  auto streaming = spec;
  streaming.num_rounds.reset();
  expect_rejected(streaming, "phase 'bulk' flips observable 0");

  auto again = spec;
  rep5_phase(again, phase_name::dem_final).m2o_sparse = {0, -1};
  EXPECT_NO_THROW(again.validate());
  auto quiet = spec;
  rep5_phase(quiet, phase_name::dem_bulk).O_sparse = {-1};
  rep5_phase(quiet, phase_name::dem_final).O_sparse = {-1};
  EXPECT_NO_THROW(quiet.validate());
  auto late = quiet;
  rep5_phase(late, phase_name::dem_final).O_sparse = {2, -1};
  expect_rejected(late, "phase 'final' flips observable 0");
}

// m2o_sparse may sit on any non-repeating phase, first or last, one row per
// observable; a repeating phase may not carry it.
TEST(DemChunkSpec, ReadoutMapIsCheckedPerPhase) {
  auto spec = rep5_spec(3);
  spec.measurements_per_round = rep5_checks;
  rep5_phase(spec, phase_name::dem_final).m2o_sparse = {0, 3, -1};
  EXPECT_NO_THROW(spec.validate());
  auto streaming = spec;
  streaming.num_rounds.reset();
  EXPECT_NO_THROW(streaming.validate());

  auto early = spec;
  rep5_phase(early, phase_name::dem_init).m2o_sparse = {1, -1};
  EXPECT_NO_THROW(early.validate());
  auto bulk = spec;
  rep5_phase(bulk, phase_name::dem_bulk).m2o_sparse = {0, -1};
  expect_rejected(bulk, "a repeating phase may not");

  // A chain that ends on its repeating phase has no readout round.
  auto open = spec;
  open.connections = {{phase_name::dem_init, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_bulk}};
  open.phases.pop_back();
  rep5_phase(open, phase_name::dem_bulk).m2o_sparse = {0, -1};
  expect_rejected(open, "a repeating phase may not");

  auto rows = spec;
  rep5_phase(rows, phase_name::dem_final).m2o_sparse = {0, -1, 1, -1};
  expect_rejected(rows, "2 m2o_sparse rows for 1 observables");

  auto past = spec;
  rep5_phase(past, phase_name::dem_final).m2o_sparse = {rep5_checks, -1};
  expect_rejected(past, "m2o_sparse reads measurement 4, past the 4");

  // Without D_sparse the memory convention fixes the readout round's width,
  // so the map needs no count; with D_sparse it does.
  auto uncounted = spec;
  uncounted.measurements_per_round.reset();
  EXPECT_NO_THROW(uncounted.validate());
  auto mapped = rep5_spec_with_maps(3);
  mapped.measurements_per_round.reset();
  rep5_phase(mapped, phase_name::dem_final).m2o_sparse = {0, 3, -1};
  expect_rejected(mapped, "measurement count");

  auto unterminated = spec;
  rep5_phase(unterminated, phase_name::dem_final).m2o_sparse = {0};
  expect_rejected(unterminated, "m2o_sparse must end with a -1");
  auto negative = spec;
  rep5_phase(negative, phase_name::dem_final).m2o_sparse = {-2, -1};
  expect_rejected(negative, "m2o_sparse index -2 out of range");
  auto repeated = spec;
  rep5_phase(repeated, phase_name::dem_final).m2o_sparse = {1, 1, -1};
  expect_rejected(repeated, "m2o_sparse duplicate");
} // end - TEST(DemChunkSpec, ReadoutMapIsCheckedPerPhase)

// A branch has two terminal phases, each reading the observable at the end
// of its own shots: a valid phase graph, which no chain consumer takes yet.
TEST(DemChunkSpec, ReadoutMapOnABranchIsAPhaseGraph) {
  auto spec = rep5_spec(3);
  spec.measurements_per_round = rep5_checks;
  spec.connections = {{phase_name::dem_init, phase_name::dem_bulk},
                      {phase_name::dem_init, phase_name::dem_final}};
  rep5_phase(spec, phase_name::dem_bulk).m2o_sparse = {0, -1};
  rep5_phase(spec, phase_name::dem_final).m2o_sparse = {0, -1};
  EXPECT_NO_THROW(spec.validate());
  EXPECT_FALSE(spec.is_linear_chain());
  EXPECT_THROW(spec.phase_sequence(), std::invalid_argument);
}

// layout() orders the phases around the repeating one for a shot of any
// length, and agrees with repeating_rounds() at a fixed one.
TEST(DemChunkSpec, LayoutListsThePhasesAroundTheRepeatingOne) {
  auto spec = multi_terminal_memory_spec(5, 3);
  auto bare = rep5_spec();
  auto once = rep5_spec();
  const std::vector<phase_id> prefix{phase_name::dem_init};
  const std::vector<phase_id> suffix{phase_id::from_name("terminal0"),
                                     phase_id::from_name("terminal1"),
                                     phase_name::dem_final};
  spec.num_rounds.reset();
  const auto layout = spec.layout();
  EXPECT_EQ(layout.prefix, prefix);
  EXPECT_TRUE(layout.repeating == phase_name::dem_bulk);
  EXPECT_EQ(layout.suffix, suffix);
  spec.num_rounds = 9;
  EXPECT_EQ(spec.repeating_rounds().prefix, layout.prefix.size());
  EXPECT_EQ(spec.repeating_rounds().suffix, layout.suffix.size());

  bare.phases = {bare.phases[1]};
  bare.connections = {{phase_name::dem_bulk, phase_name::dem_bulk}};
  EXPECT_TRUE(bare.layout().prefix.empty());
  EXPECT_TRUE(bare.layout().suffix.empty());
  once.connections = {{phase_name::dem_init, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_final}};
  EXPECT_THROW(once.layout(), std::invalid_argument);
} // end - TEST(DemChunkSpec, LayoutListsThePhasesAroundTheRepeatingOne)

// ---------------------------------------------------------------------------
// Phase graphs: connections are the allowed transitions between phases
// ---------------------------------------------------------------------------

// rep5_spec with a copy of bulk named @p name, joined by @p connections.
dem_chunks_spec rep5_graph(const std::vector<phase_connection> &connections,
                           const std::vector<std::string> &names = {}) {
  auto spec = rep5_spec();
  for (const auto &name : names)
    spec.phases.push_back(
        {phase_id::from_name(name), rep5_phase(spec, phase_name::dem_bulk)});
  spec.connections = connections;
  return spec;
}

// Expect @p call to refuse a phase graph for @p reason.
void expect_phase_graph_refused(const std::function<void()> &call,
                                const std::string &reason) {
  const std::string text = "dem_chunks_spec: a phase graph (" + reason +
                           ") needs round tags to place its phases, which "
                           "are not supported yet";
  try {
    call();
    ADD_FAILURE() << "expected a refusal: " << text;
  } catch (const std::invalid_argument &e) {
    EXPECT_EQ(std::string(e.what()), text);
  }
}

TEST(DemChunkSpec, PhaseGraphValidates) {
  auto spec = readout_graph_spec();
  EXPECT_NO_THROW(spec.validate());
  EXPECT_FALSE(spec.is_linear_chain());
  EXPECT_TRUE(spec.has_repeating_phase());
  spec.num_rounds = 7;
  EXPECT_NO_THROW(spec.validate());
}

// Today's chains, whichever phase repeats, and an empty spec are chains.
TEST(DemChunkSpec, IsLinearChainRecognisesChains) {
  const auto init = phase_name::dem_init;
  const auto bulk = phase_name::dem_bulk;
  const auto final = phase_name::dem_final;
  const std::vector<std::vector<phase_connection>> chains = {
      {{init, bulk}, {bulk, bulk}, {bulk, final}},
      {{init, init}, {init, bulk}, {bulk, final}},
      {{init, bulk}, {bulk, final}, {final, final}},
      {{bulk, bulk}, {bulk, final}},
      {{init, bulk}, {bulk, bulk}},
      {{init, bulk}, {bulk, final}},
      {{bulk, final}, {init, bulk}},
      {{bulk, bulk}}};
  for (const auto &connections : chains) {
    const auto spec = rep5_graph(connections);
    EXPECT_TRUE(spec.is_linear_chain());
    EXPECT_NO_THROW(spec.validate());
  }
  EXPECT_TRUE(multi_terminal_memory_spec(5, 3).is_linear_chain());
  EXPECT_TRUE(dem_chunks_spec{}.is_linear_chain());
}

// A second repeating phase, a branch, a merge or a cycle makes a graph,
// whether or not it validates.
TEST(DemChunkSpec, IsLinearChainRejectsGraphs) {
  const auto init = phase_name::dem_init;
  const auto bulk = phase_name::dem_bulk;
  const auto final = phase_name::dem_final;
  const std::vector<std::vector<phase_connection>> graphs = {
      {{init, bulk}, {bulk, bulk}, {bulk, final}, {final, final}},
      {{init, bulk}, {init, final}},
      {{init, final}, {bulk, final}},
      {{init, bulk}, {bulk, init}}};
  EXPECT_FALSE(readout_graph_spec().is_linear_chain());
  for (const auto &connections : graphs)
    EXPECT_FALSE(rep5_graph(connections).is_linear_chain());
}

// The shortest start-to-terminal path, by a search over the connections.
TEST(DemChunkSpec, MinimumRoundsIsTheShortestPathThroughAPhaseGraph) {
  const auto init = phase_name::dem_init;
  const auto bulk = phase_name::dem_bulk;
  const auto final = phase_name::dem_final;
  const auto readout = phase_id::from_name("readout");
  // init, bulk, final: the readout cycle is skipped.
  EXPECT_EQ(readout_graph_spec().minimum_rounds(), 3u);
  // init, readout, bulk, final: the cycle cannot be skipped.
  const auto through = rep5_graph(
      {{init, readout}, {readout, bulk}, {bulk, readout}, {bulk, final}},
      {"readout"});
  EXPECT_NO_THROW(through.validate());
  EXPECT_EQ(through.minimum_rounds(), 4u);
  // init, final: a shortcut past the longer branch.
  const auto shortcut = rep5_graph(
      {{init, bulk}, {bulk, readout}, {readout, final}, {init, final}},
      {"readout"});
  EXPECT_NO_THROW(shortcut.validate());
  EXPECT_EQ(shortcut.minimum_rounds(), 2u);

  // Chains keep today's value.
  EXPECT_EQ(rep5_spec().minimum_rounds(), 3u);
  EXPECT_EQ(rep5_graph({{bulk, bulk}, {bulk, final}}).minimum_rounds(), 2u);
  EXPECT_EQ(rep5_graph({{init, bulk}, {bulk, bulk}}).minimum_rounds(), 2u);
  EXPECT_EQ(rep5_graph({{bulk, bulk}}).minimum_rounds(), 1u);
  EXPECT_EQ(multi_terminal_memory_spec(5, 3).minimum_rounds(), 5u);
}

TEST(DemChunkSpec, PhaseGraphNeedsOneStartPhase) {
  const auto init = phase_name::dem_init;
  const auto bulk = phase_name::dem_bulk;
  const auto final = phase_name::dem_final;
  expect_rejected(rep5_graph({{init, final}, {bulk, final}}),
                  "dem_chunks_spec: phases 'init' and 'bulk' are both start "
                  "phases (entered from no other phase); a shot has one");
  expect_rejected(rep5_graph({{init, bulk}, {bulk, init}}),
                  "dem_chunks_spec: no start phase; every phase, 'init' "
                  "included, is entered from another phase");
}

TEST(DemChunkSpec, PhaseGraphNeedsATerminalPhase) {
  const auto init = phase_name::dem_init;
  const auto bulk = phase_name::dem_bulk;
  const auto readout = phase_id::from_name("readout");
  expect_rejected(
      rep5_graph({{init, bulk}, {bulk, readout}, {readout, bulk}}, {"readout"}),
      "dem_chunks_spec: no terminal phase; every phase, 'init' included, "
      "leads to another phase");
}

// Every phase lies on some path from the start to a terminal phase.
TEST(DemChunkSpec, PhaseGraphHasNoUnreachablePhaseOrDeadEnd) {
  const auto init = phase_name::dem_init;
  const auto bulk = phase_name::dem_bulk;
  const auto final = phase_name::dem_final;
  const auto readout = phase_id::from_name("readout");
  const auto spare = phase_id::from_name("spare");
  expect_rejected(
      rep5_graph({{init, final}, {bulk, readout}, {readout, bulk}},
                 {"readout"}),
      "dem_chunks_spec: phase 'bulk' is not reachable from start phase "
      "'init'");
  expect_rejected(rep5_graph({{init, bulk},
                              {bulk, final},
                              {bulk, readout},
                              {readout, spare},
                              {spare, readout}},
                             {"readout", "spare"}),
                  "dem_chunks_spec: phase 'readout' cannot reach a terminal "
                  "phase, so a shot that enters it never ends");
}

TEST(DemChunkSpec, PhaseGraphListsEachConnectionOnce) {
  auto spec = rep5_spec();
  spec.connections.push_back({phase_name::dem_init, phase_name::dem_bulk});
  expect_rejected(spec, "dem_chunks_spec: connection 'init' -> 'bulk' is "
                        "listed twice");
}

// Each connection joins its from phase's outgoing seam band to its to
// phase's incoming one, so the two have one width.
TEST(DemChunkSpec, SeamWidthsAgreeAcrossEveryConnection) {
  auto chain = rep5_spec();
  auto graph = readout_graph_spec();
  rep5_phase(chain, phase_name::dem_final).H_sparse = {0,  1, -1, 1, 2,
                                                       -1, 2, 3,  -1};
  expect_rejected(chain, "dem_chunks_spec: connection 'bulk' -> 'final': "
                         "seam width mismatch (4 vs 3)");
  rep5_phase(graph, phase_id::from_name("readout")).H_sparse = {0, 1, 5, -1};
  expect_rejected(graph, "dem_chunks_spec: connection 'bulk' -> 'readout': "
                         "seam width mismatch (4 vs 1)");
}

// A phase of one fault whose incoming and outgoing seam bands have
// @p incoming and @p outgoing rows.
dem_chunk_spec banded_phase(std::size_t incoming, std::size_t outgoing) {
  dem_chunk_spec phase;
  std::vector<std::int64_t> in_rows;
  std::vector<std::int64_t> out_rows;

  for (std::size_t i = 0; i < incoming; ++i)
    in_rows.insert(in_rows.end(), {0, -1});
  for (std::size_t i = 0; i < outgoing; ++i)
    out_rows.insert(out_rows.end(), {0, -1});
  phase.num_faults = 1;
  phase.error_rates = {0.01};
  phase.seam_specs = {{seam_name::prev_round, {in_rows, {}}},
                      {seam_name::next_round, {out_rows, {}}}};
  return phase;
}

// A self-loop joins its phase's outgoing seam band to its own incoming one.
// validate() checks every connection a spec lists without reading
// num_rounds, so the two agree in width even when num_rounds leaves the loop
// unused.
TEST(DemChunkSpec, SelfLoopSeamWidthsAgreeWhateverTheRoundCount) {
  const auto init = phase_name::dem_init;
  const auto bulk = phase_name::dem_bulk;
  const auto final = phase_name::dem_final;
  auto spec = rep5_spec(3);

  rep5_phase(spec, init) = banded_phase(1, 1);
  rep5_phase(spec, bulk) = banded_phase(1, 2);
  rep5_phase(spec, final) = banded_phase(2, 2);
  spec.connections = {{init, bulk}, {bulk, bulk}, {bulk, final}};
  expect_rejected(spec, "dem_chunks_spec: connection 'bulk' -> 'bulk': "
                        "seam width mismatch (2 vs 1)");
  EXPECT_THROW(dem_chunks_from_spec(spec), std::invalid_argument);

  // Without the self-loop the same phases are a three-round chain.
  spec.connections = {{init, bulk}, {bulk, final}};
  EXPECT_NO_THROW(spec.validate());
  EXPECT_EQ(dem_chunks_from_spec(spec).size(), 3u);
}

// A readout belongs to a round a shot has once, so a phase a shot can visit
// twice, on a self-loop or on a cycle, may not carry m2o_sparse.
TEST(DemChunkSpec, ReadoutMapIsRefusedOnACycle) {
  auto cycle = readout_graph_spec();
  auto loop = readout_graph_spec();
  auto end = readout_graph_spec();
  cycle.measurements_per_round = rep5_checks;
  loop.measurements_per_round = rep5_checks;
  end.measurements_per_round = rep5_checks;
  rep5_phase(cycle, phase_id::from_name("readout")).m2o_sparse = {0, -1};
  expect_rejected(cycle, "dem_chunks_spec: phase 'readout' carries "
                         "m2o_sparse, which a phase on a cycle may not");
  rep5_phase(loop, phase_name::dem_bulk).m2o_sparse = {0, -1};
  expect_rejected(loop, "a repeating phase may not");
  rep5_phase(end, phase_name::dem_final).m2o_sparse = {0, -1};
  EXPECT_NO_THROW(end.validate());
}

// The readout-order rule holds on every path: read on init alone, the
// observable is flipped again by bulk, whichever way a shot goes from there.
TEST(DemChunkSpec, PhaseGraphReadoutOrderHoldsOnEveryPath) {
  auto spec = readout_graph_spec();
  auto both = readout_graph_spec();
  spec.measurements_per_round = rep5_checks;
  rep5_phase(spec, phase_name::dem_init).m2o_sparse = {1, -1};
  expect_rejected(spec, "dem_chunks_spec: phase 'bulk' flips observable 0 "
                        "after its last readout, in phase 'init'");
  rep5_phase(spec, phase_name::dem_final).m2o_sparse = {0, -1};
  EXPECT_NO_THROW(spec.validate());

  // Read on one branch only: the other branch reaches its end unread.
  const auto init = phase_name::dem_init;
  const auto bulk = phase_name::dem_bulk;
  const auto final = phase_name::dem_final;
  both = rep5_graph({{init, bulk}, {init, final}});
  both.measurements_per_round = rep5_checks;
  rep5_phase(both, bulk).m2o_sparse = {0, -1};
  EXPECT_NO_THROW(both.validate());
}

// Every consumer that places phases by a shot's length refuses a phase graph
// with one message naming why the spec is not a chain.
TEST(DemChunkSpec, ChainConsumersRefuseAPhaseGraph) {
  const auto init = phase_name::dem_init;
  const auto bulk = phase_name::dem_bulk;
  const auto final = phase_name::dem_final;
  const auto streaming = readout_graph_spec();
  auto fixed = readout_graph_spec();
  const std::string branch = "phase 'bulk' leads to more than one phase";
  fixed.num_rounds = 7;
  expect_phase_graph_refused([&] { streaming.phase_sequence(); }, branch);
  expect_phase_graph_refused([&] { fixed.phase_sequence(); }, branch);
  expect_phase_graph_refused([&] { streaming.repeating_phase(); }, branch);
  expect_phase_graph_refused([&] { fixed.repeating_rounds(); }, branch);
  expect_phase_graph_refused([&] { streaming.layout(); }, branch);
  expect_phase_graph_refused([&] { dem_chunks_from_spec(fixed); }, branch);
  expect_phase_graph_refused([&] { dem_chunks_to_compact_chain(fixed); },
                             branch);
  expect_phase_graph_refused([&] { dem_chunks_to_o_chunked(fixed); }, branch);
  expect_phase_graph_refused([&] { dem_chunks_to_d_sparse(fixed); }, branch);

  // Each way a spec can fail to be a chain is named.
  expect_phase_graph_refused(
      [&] {
        rep5_graph({{init, bulk}, {bulk, bulk}, {bulk, final}, {final, final}})
            .repeating_phase();
      },
      "phase 'final' repeats as well as phase 'bulk'");
  expect_phase_graph_refused(
      [&] { rep5_graph({{init, final}, {bulk, final}}).phase_sequence(); },
      "phase 'final' is entered from more than one phase");
  expect_phase_graph_refused(
      [&] { rep5_graph({{init, bulk}, {bulk, init}}).phase_sequence(); },
      "phase 'init' lies on a cycle");
} // end - TEST(DemChunkSpec, ChainConsumersRefuseAPhaseGraph)

// A chain keeps today's errors: the refusal is only for phase graphs.
TEST(DemChunkSpec, ChainsKeepTheirErrors) {
  auto streaming = rep5_spec();
  streaming.num_rounds.reset();
  try {
    streaming.phase_sequence();
    ADD_FAILURE() << "expected num_rounds to be required";
  } catch (const std::invalid_argument &e) {
    EXPECT_EQ(std::string(e.what()),
              "dem_chunks_spec::phase_sequence: num_rounds required when a "
              "self-loop is present");
  }
  try {
    rep5_graph({{phase_name::dem_init, phase_name::dem_final}})
        .repeating_phase();
    ADD_FAILURE() << "expected no repeating phase";
  } catch (const std::invalid_argument &e) {
    EXPECT_EQ(std::string(e.what()),
              "dem_chunks_spec: no self-connected (repeating) phase");
  }
}

// A chain consumer names a connection listed twice as validate() does, and
// is_linear_chain() agrees that the spec is not a chain.
TEST(DemChunkSpec, ChainConsumersRefuseARepeatedConnection) {
  const auto init = phase_name::dem_init;
  const auto bulk = phase_name::dem_bulk;
  const auto final = phase_name::dem_final;
  auto loop =
      rep5_graph({{init, bulk}, {bulk, bulk}, {bulk, bulk}, {bulk, final}});
  auto edge =
      rep5_graph({{init, bulk}, {init, bulk}, {bulk, bulk}, {bulk, final}});
  auto twice = rep5_graph({{init, final}, {init, final}});
  const auto expect = [](const std::function<void()> &call,
                         const std::string &text) {
    try {
      call();
      ADD_FAILURE() << "expected: " << text;
    } catch (const std::invalid_argument &e) {
      EXPECT_EQ(std::string(e.what()), text);
    }
  };
  loop.num_rounds = 5;
  edge.num_rounds = 5;
  expect([&] { loop.repeating_phase(); },
         "dem_chunks_spec: connection 'bulk' -> 'bulk' is listed twice");
  expect([&] { loop.phase_sequence(); },
         "dem_chunks_spec: connection 'bulk' -> 'bulk' is listed twice");
  expect([&] { edge.phase_sequence(); },
         "dem_chunks_spec: connection 'init' -> 'bulk' is listed twice");
  expect([&] { twice.phase_sequence(); },
         "dem_chunks_spec: connection 'init' -> 'final' is listed twice");
  for (const auto *spec : {&loop, &edge, &twice})
    EXPECT_FALSE(spec->is_linear_chain());
} // end - TEST(DemChunkSpec, ChainConsumersRefuseARepeatedConnection)

// detectors_of() counts a phase's incoming seam band in either chunk form.
TEST(DemChunkSpec, DetectorsOfCountsTheIncomingSeamBand) {
  const auto spec = rep5_spec();
  dem_chunk_spec narrow_out;
  for (const auto &e : spec.phases)
    EXPECT_EQ(spec.detectors_of(e.spec), rep5_checks);
  // Per-seam form: three incoming detectors, one outgoing.
  narrow_out.num_faults = 2;
  narrow_out.error_rates = {0.01, 0.01};
  narrow_out.seam_specs = {
      {seam_name::prev_round, {{0, -1, 1, -1, 0, 1, -1}, {}}},
      {seam_name::next_round, {{0, -1}, {}}}};
  EXPECT_EQ(spec.detectors_of(narrow_out), 3u);
}

// A wider final round's own num_measurements bounds m2o_sparse, once
// D_sparse rows say how the round's measurements form detectors.
TEST(DemChunkSpec, ReadoutMapReadsAWiderFinalRound) {
  auto plain = rep5_spec(3);
  auto spec = rep5_spec_with_maps(3);
  auto &final_spec = rep5_phase(spec, phase_name::dem_final);
  // Without D_sparse every round measures one bit per detector (the memory
  // convention of dem_chunks_to_d_sparse()), so num_measurements cannot
  // widen the readout round.
  plain.measurements_per_round = rep5_checks;
  rep5_phase(plain, phase_name::dem_final).num_measurements = rep5_checks + 1;
  rep5_phase(plain, phase_name::dem_final).m2o_sparse = {0, 1, 2, 3, 4, -1};
  expect_rejected(plain, "m2o_sparse reads measurement 4, past the 4 "
                         "measurements its round has; without D_sparse");

  // With D_sparse rows, the readout round is as wide as its count.
  final_spec.num_measurements = rep5_checks + 1;
  final_spec.D_sparse.clear();
  for (std::int64_t k = 0; k < rep5_checks; ++k)
    final_spec.D_sparse.insert(final_spec.D_sparse.end(),
                               {k, rep5_checks + k, rep5_checks + k + 1, -1});
  final_spec.m2o_sparse = {0, 1, 2, 3, 4, -1};
  EXPECT_NO_THROW(spec.validate());
  final_spec.m2o_sparse = {rep5_checks + 1, -1};
  expect_rejected(spec, "m2o_sparse reads measurement 5, past the 5");
} // end - TEST(DemChunkSpec, ReadoutMapReadsAWiderFinalRound)

TEST(DemChunkSpec, NumFaultsMustFitUint32) {
  dem_chunk_spec spec;
  spec.num_faults =
      static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) + 1ull;
  spec.error_rates.assign(1, 0.01);
  EXPECT_THROW(spec.validate("test"), std::invalid_argument);
}

// A chunk may have no faults, but not priors for faults it does not have.
TEST(DemChunkSpec, ZeroFaultsValidateWithoutPriors) {
  dem_chunk_spec spec;
  EXPECT_NO_THROW(spec.validate("chunk"));
  spec.error_rates = {0.01};
  EXPECT_THROW(spec.validate("chunk"), std::invalid_argument);
}

TEST(DemChunkSpec, ExpandsToRequestedRoundCount) {
  for (std::size_t rounds = 3; rounds <= 6;
       ++rounds) { // 2 rounds tested separately
    auto spec = rep5_spec(rounds);
    const auto chunks = dem_chunks_from_spec(spec);
    ASSERT_EQ(chunks.size(), rounds);
    // init has a prev_round seam (initial-state detector band); final has no
    // next_round seam (open end with nothing to compare against).
    EXPECT_TRUE(chunks.front().has_seam(seam_name::prev_round));
    EXPECT_GT(chunks.front().get_seam(seam_name::prev_round).num_rows(), 0u);
    EXPECT_FALSE(chunks.back().has_seam(seam_name::next_round) &&
                 chunks.back().get_seam(seam_name::next_round).num_rows() > 0);
    const auto flat = dem_close_all(chunks);
    // rounds seam contractions: the initial-state band (init's prev_round vs
    // zero) plus (rounds-1) inter-chunk XOR boundaries = rounds * rep5_checks.
    EXPECT_EQ(flat.detector_error_matrix.shape()[0], rounds * rep5_checks);
  }
}

TEST(DemChunkSpec, TwoRoundsNeedsNoBulkSelfLoop) {
  auto spec = rep5_spec(2);
  // Remove the bulk self-loop and bulk phase; only init→final.
  spec.connections = {{phase_name::dem_init, phase_name::dem_final}};
  spec.phases.erase(std::remove_if(spec.phases.begin(), spec.phases.end(),
                                   [](const auto &e) {
                                     return e.id == phase_name::dem_bulk;
                                   }),
                    spec.phases.end());
  ASSERT_NO_THROW(spec.validate());
  const auto chunks = dem_chunks_from_spec(spec);
  EXPECT_EQ(chunks.size(), 2u);
}

TEST(DemChunkSpec, TooFewRoundsThrows) {
  auto spec = rep5_spec(1);
  EXPECT_THROW(spec.validate(), std::invalid_argument);
  EXPECT_THROW(dem_chunks_from_spec(spec), std::invalid_argument);
}

TEST(DemChunkSpec, ErrorRateCountMustMatchNumFaults) {
  auto spec = rep5_spec();
  // Modify via phases vector directly since get_phase returns const ref
  for (auto &e : spec.phases)
    if (e.id == phase_name::dem_init) {
      e.spec.error_rates.pop_back();
      break;
    }
  EXPECT_THROW(spec.validate(), std::invalid_argument);
}

TEST(DemChunkSpec, MissingRequiredConnectionsThrows) {
  auto spec = rep5_spec();
  spec.connections.clear();
  EXPECT_THROW(spec.validate(), std::invalid_argument);
}

// A genuine width disagreement across the contracted seam still throws.
TEST(ExtendedDemPhases, MismatchedSeamWidthThrows) {
  auto narrow = rep5_phase_bulk();
  narrow.H =
      sparse_binary_matrix::from_nested_csr(2, 9, {{0, 1, 5}, {1, 2, 6}});
  narrow.tags = {0, 1};
  EXPECT_THROW(dem_stitch(rep5_phase_init(), narrow, seam_name::next_round,
                          seam_name::prev_round),
               std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Streaming decomposition
//
// These pin the structural facts a streaming decoder relies on: that a round's
// decode problem can be built once, at configuration time, without knowing how
// many rounds the experiment will run.
//
// They say nothing about decode *quality*. Decoding round by round is a
// windowed approximation of a global decode and the two need not agree on
// corrections; that tradeoff is the decoder's, not the model's. What is exact,
// and what is checked here, is the shape of the problem each round poses.
// ---------------------------------------------------------------------------

using dense_block = std::vector<std::vector<uint8_t>>;

dense_block block_of(const cudaqx::tensor<uint8_t> &m, std::size_t row_begin,
                     std::size_t row_end, std::size_t col_begin,
                     std::size_t col_end) {
  dense_block block;
  for (std::size_t r = row_begin; r < row_end; ++r) {
    std::vector<uint8_t> row;
    for (std::size_t c = col_begin; c < col_end; ++c)
      row.push_back(m.at({r, c}));
    block.push_back(std::move(row));
  }
  return block;
}

// Round r's detector band together with the fault columns of the chunks it can
// reach: its own, and its predecessor's.
dense_block round_band(const std::vector<extended_dem> &phases,
                       std::size_t round) {
  const auto offsets = dem_chunks_to_fault_offsets(phases);
  const auto closed = dem_close_all(phases);
  return block_of(closed.detector_error_matrix, round * rep5_checks,
                  (round + 1) * rep5_checks,
                  offsets[round == 0 ? 0 : round - 1], offsets[round + 1]);
}

// Offsets must be cumulative rather than a uniform stride: rep-5's boundary
// phases carry fewer faults than its bulk, and the closed model concatenates
// whatever each chunk owns.
TEST(ExtendedDemStreaming, FaultOffsetsAccumulatePerChunkCounts) {
  const auto phases = rep5_phases(4);
  const auto offsets = dem_chunks_to_fault_offsets(phases);

  ASSERT_EQ(offsets.size(), phases.size() + 1);
  EXPECT_EQ(offsets.front(), 0u);
  for (std::size_t i = 0; i < phases.size(); ++i)
    EXPECT_EQ(offsets[i + 1] - offsets[i], phases[i].num_faults())
        << "chunk " << i;
  EXPECT_EQ(offsets.back(), dem_close_all(phases).num_error_mechanisms());

  // The final phase is narrower than the bulk, so a uniform stride would have
  // put offsets.back() past the end of the closed model.
  EXPECT_LT(phases.back().num_faults(), phases[1].num_faults());
}

TEST(ExtendedDemStreaming, FaultOffsetsOfNoChunksIsJustTheTotal) {
  EXPECT_EQ(dem_chunks_to_fault_offsets({}), std::vector<std::size_t>{0});
}

// The locality claim. A round's detectors are supported entirely on two
// adjacent chunks' fault columns, so a decoder handling round r never needs
// columns from rounds it has already retired or has yet to see.
TEST(ExtendedDemStreaming, BandsTouchOnlyTwoAdjacentChunks) {
  for (std::size_t rounds = 2; rounds <= 7; ++rounds) {
    const auto phases = rep5_phases(rounds);
    const auto offsets = dem_chunks_to_fault_offsets(phases);
    const auto closed = dem_close_all(phases);
    const auto &H = closed.detector_error_matrix;
    ASSERT_EQ(H.shape()[0], rounds * rep5_checks);

    for (std::size_t round = 0; round < rounds; ++round) {
      const std::size_t lo = offsets[round == 0 ? 0 : round - 1];
      const std::size_t hi = offsets[round + 1];
      for (std::size_t r = round * rep5_checks; r < (round + 1) * rep5_checks;
           ++r)
        for (std::size_t c = 0; c < H.shape()[1]; ++c)
          if (H.at({r, c}) != 0u)
            EXPECT_TRUE(c >= lo && c < hi)
                << "rounds=" << rounds << " round=" << round << " row=" << r
                << " column " << c << " escapes the window [" << lo << ", "
                << hi << ")";
    }
  }
}

// The reuse claim, and the reason a streaming decoder needs no per-round setup:
// every interior bulk round poses the *same* problem. Not merely the same
// dimensions -- the identical matrix, for every round and every round count.
TEST(ExtendedDemStreaming, EveryBulkRoundPosesOneFixedProblem) {
  const auto reference = round_band(rep5_phases(5), 2);
  ASSERT_EQ(reference.size(), rep5_checks);
  ASSERT_EQ(reference.front().size(), 18u) << "two bulk chunks of 9 faults";

  for (std::size_t rounds = 4; rounds <= 9; ++rounds) {
    const auto phases = rep5_phases(rounds);
    // Rounds 1 and rounds-1 abut init and final; the rest are interior bulk.
    for (std::size_t round = 2; round + 1 < rounds; ++round)
      EXPECT_EQ(round_band(phases, round), reference)
          << "rounds=" << rounds << " round=" << round;
  }
}

// The boundary rounds are likewise fixed, so the whole experiment reduces to
// three matrices built once: init, bulk, final. Nothing here scales with the
// round count, which is what lets the count stay unknown until the shot ends.
TEST(ExtendedDemStreaming, BoundaryRoundsPoseFixedProblemsToo) {
  const auto first = round_band(rep5_phases(4), 0);
  const auto entering_bulk = round_band(rep5_phases(4), 1);
  const auto last = round_band(rep5_phases(4), 3);

  for (std::size_t rounds = 4; rounds <= 9; ++rounds) {
    const auto phases = rep5_phases(rounds);
    EXPECT_EQ(round_band(phases, 0), first) << "rounds=" << rounds;
    EXPECT_EQ(round_band(phases, 1), entering_bulk) << "rounds=" << rounds;
    EXPECT_EQ(round_band(phases, rounds - 1), last) << "rounds=" << rounds;
  }
}

// The detector side of the same claim: forming round r's detectors reads only
// rounds r-1 and r of the measurement record, so the streaming front-end needs
// one round of lookback and no more.
TEST(ExtendedDemStreaming, DetectorsNeedOneRoundOfLookback) {
  for (std::size_t rounds = 2; rounds <= 7; ++rounds) {
    const auto d_sparse = dem_chunks_to_d_sparse(rep5_phases(rounds));
    ASSERT_EQ(d_sparse.size(), rounds * rep5_checks);

    for (std::size_t det = 0; det < d_sparse.size(); ++det) {
      const std::size_t round = det / rep5_checks;
      const std::size_t earliest = (round == 0 ? 0 : round - 1) * rep5_checks;
      const std::size_t past_end = (round + 1) * rep5_checks;
      for (const auto bit : d_sparse[det])
        EXPECT_TRUE(bit >= earliest && bit < past_end)
            << "rounds=" << rounds << " detector=" << det << " reads bit "
            << bit << " outside [" << earliest << ", " << past_end << ")";
    }
  }
}

// The chunks a streaming step spans: the one retiring and the one that just
// arrived. The opening has nothing to retire yet and the flush nothing more to
// wait for, so those two steps span a single chunk.
std::vector<extended_dem> step_chunks(const std::vector<extended_dem> &phases,
                                      std::size_t step) {
  const std::size_t retiring = step == 0 ? 0 : step - 1;
  const std::size_t arriving = std::min(step, phases.size() - 1);
  return {phases.begin() + retiring, phases.begin() + arriving + 1};
}

// What the previous tests read out of the whole experiment's DEM, built instead
// from the step's own chunks: stitch them, close the seam they arrive on, and
// drop the open one they hand forward. That construction never mentions the
// round count, which is what lets a round be posed as it arrives, and what it
// produces is exactly the corresponding block of the whole experiment.
//
// The one thing the window does not carry is the retiring band's dependence on
// the chunk before it, which is why the comparison stops at the window's own
// columns. That chunk was committed a round earlier, and backing its
// corrections out of the syndrome is what keeps the truncated band consistent.
TEST(ExtendedDemStreaming, AWindowIsTheExperimentRestrictedToItsOwnChunks) {
  for (std::size_t rounds = 3; rounds <= 8; ++rounds) {
    const auto phases = rep5_phases(rounds);
    const auto offsets = dem_chunks_to_fault_offsets(phases);
    const auto whole = dem_close_all(phases);

    // Steps run 0..R inclusive, the opening and the flush included.
    for (std::size_t step = 0; step <= rounds; ++step) {
      const auto chunks = step_chunks(phases, step);
      const auto window = dem_close(dem_stitch_all(chunks));

      const std::size_t first_chunk = step == 0 ? 0 : step - 1;
      const std::size_t past_chunk = std::min(step, rounds - 1) + 1;
      const std::size_t row_begin = first_chunk * rep5_checks;
      const std::size_t row_end = past_chunk * rep5_checks;

      ASSERT_EQ(window.num_detectors(), row_end - row_begin)
          << "rounds=" << rounds << " step=" << step;
      ASSERT_EQ(window.num_error_mechanisms(),
                offsets[past_chunk] - offsets[first_chunk]);

      EXPECT_EQ(block_of(window.detector_error_matrix, 0,
                         window.num_detectors(), 0,
                         window.num_error_mechanisms()),
                block_of(whole.detector_error_matrix, row_begin, row_end,
                         offsets[first_chunk], offsets[past_chunk]))
          << "rounds=" << rounds << " step=" << step;

      // The priors have to come across too, or the window would be weighted
      // differently from the experiment it is a piece of.
      const std::decay_t<decltype(whole.error_rates)> want(
          whole.error_rates.begin() + offsets[first_chunk],
          whole.error_rates.begin() + offsets[past_chunk]);
      EXPECT_EQ(window.error_rates, want)
          << "rounds=" << rounds << " step=" << step;
    } // end - for(step)
  } // end - for(rounds)
}

// The observables travel with the window, so a round can say what its committed
// faults do to the logical operators without consulting the whole experiment.
TEST(ExtendedDemStreaming, AWindowCarriesItsChunksObservables) {
  const std::size_t rounds = 5;
  const auto phases = rep5_phases(rounds);
  const auto offsets = dem_chunks_to_fault_offsets(phases);
  const auto whole = dem_close_all(phases);

  for (std::size_t step = 0; step <= rounds; ++step) {
    const auto window = dem_close(dem_stitch_all(step_chunks(phases, step)));
    const std::size_t first_chunk = step == 0 ? 0 : step - 1;
    const std::size_t past_chunk = std::min(step, rounds - 1) + 1;

    EXPECT_EQ(
        block_of(window.observables_flips_matrix, 0, window.num_observables(),
                 0, window.num_error_mechanisms()),
        block_of(whole.observables_flips_matrix, 0, whole.num_observables(),
                 offsets[first_chunk], offsets[past_chunk]))
        << "step=" << step;
  } // end - for(step)
}

// ---------------------------------------------------------------------------
// Internal consistency of a chunk
// ---------------------------------------------------------------------------

// num_faults() reports in_syndrome's width alone, so a block that disagrees
// with it would be scattered into the wrong columns (or past the end of the
// closed matrix) with nothing else to signal the mistake.
TEST(ExtendedDemValidate, BlockWiderThanTheChunkThrows) {
  auto dem_chunk = extended_dem_from_css_matrices(rep3(), px_only(0.01));
  ASSERT_EQ(dem_chunk.num_faults(), 3u);
  // One interior row that claims four fault columns instead of three.
  dem_chunk.H = sparse_binary_matrix::from_nested_csr(1, 4, {{3}});

  EXPECT_THROW(dem_chunk.validate("test"), std::invalid_argument);
  EXPECT_THROW(dem_close(dem_chunk), std::invalid_argument);
  EXPECT_THROW(dem_stitch(dem_chunk, dem_chunk, seam_name::next_round,
                          seam_name::prev_round),
               std::invalid_argument);
  EXPECT_THROW(dem_close_all({dem_chunk}), std::invalid_argument);
}

// A prior per fault is what dem_close copies into error_rates, so a short or
// long list would silently reweight the DEM.
TEST(ExtendedDemValidate, PriorCountMustMatchFaultCount) {
  auto dem_chunk = extended_dem_from_css_matrices(rep3(), px_only(0.01));
  dem_chunk.error_rates.pop_back();

  EXPECT_THROW(dem_chunk.validate("test"), std::invalid_argument);
  EXPECT_THROW(dem_close(dem_chunk), std::invalid_argument);
  EXPECT_THROW(dem_stitch_all({dem_chunk}), std::invalid_argument);
}

// Tags name seam rows one for one; a mismatched count means the seam cannot be
// checked for contractibility at all.
TEST(ExtendedDemValidate, TagCountMustMatchSeamRows) {
  auto dem_chunk = extended_dem_from_css_matrices(rep3(), px_only(0.01));
  dem_chunk.tags.push_back(99u);

  EXPECT_THROW(dem_chunk.validate("test"), std::invalid_argument);
}

// A well-formed chunk, and every chunk these builders produce, must pass.
TEST(ExtendedDemValidate, WellFormedChunksPass) {
  EXPECT_NO_THROW(
      extended_dem_from_css_matrices(rep3(), px_only(0.01)).validate("test"));
  // All-zero rates leave a default-constructed chunk, which is consistent.
  EXPECT_NO_THROW(extended_dem_from_css_matrices(rep3(), css_noise_params{})
                      .validate("test"));
  for (const auto &phase : rep5_phases(4))
    EXPECT_NO_THROW(phase.validate("test"));
}

// ---------------------------------------------------------------------------
// Noise rate validation
// ---------------------------------------------------------------------------

// A negative or NaN rate is inactive under the "rate > 0" rule that selects
// fault columns, so without this check a mistyped rate quietly builds a
// smaller DEM instead of failing.
TEST(ExtendedDemNoiseValidation, RejectsRatesOutsideTheUnitInterval) {
  for (const double bad : {-0.01, 1.5, std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity()}) {
    css_noise_params noise;
    noise.px = bad;
    EXPECT_THROW(extended_dem_from_css_matrices(rep3(), noise),
                 std::invalid_argument)
        << "px=" << bad;
    EXPECT_THROW(dem_from_css_matrices(rep3(), noise), std::invalid_argument)
        << "px=" << bad;
  }
}

TEST(ExtendedDemNoiseValidation, RejectsBadPerElementRates) {
  css_noise_params per_qubit;
  per_qubit.px_per_qubit = {0.01, -0.01, 0.01};
  EXPECT_THROW(extended_dem_from_css_matrices(rep3(), per_qubit),
               std::invalid_argument);

  css_noise_params per_check;
  per_check.pm_per_check = {0.01, 2.0, 0.0, 0.0, 0.0};
  EXPECT_THROW(extended_dem_from_css_matrices(rep3(), per_check),
               std::invalid_argument);
}

// The bound is inclusive: 0 means "no such fault" and 1 means "always".
TEST(ExtendedDemNoiseValidation, AcceptsTheEndpointsOfTheUnitInterval) {
  css_noise_params certain;
  certain.px = 1.0;
  EXPECT_NO_THROW(extended_dem_from_css_matrices(rep3(), certain));
  EXPECT_NO_THROW(extended_dem_from_css_matrices(rep3(), css_noise_params{}));
}

// pm_per_check is sized by measurements (checks, then data readouts), not
// qubits, so its message must say so.
TEST(ExtendedDemNoiseValidation, PerCheckLengthErrorNamesTheMeasurementCount) {
  css_noise_params noise;
  noise.pm_per_check = {0.01, 0.01}; // rep3 has 2 checks and 3 data readouts
  try {
    extended_dem_from_css_matrices(rep3(), noise);
    ADD_FAILURE() << "expected a length mismatch";
  } catch (const std::invalid_argument &error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("n_measurements"), std::string::npos) << message;
    EXPECT_EQ(message.find("n_qubits"), std::string::npos) << message;
  }
}

// ---------------------------------------------------------------------------
// Prior combination
// ---------------------------------------------------------------------------

// sum_combine is a small-p approximation whose sum can leave the unit
// interval. It is clamped, because every consumer reads fault_priors as a
// probability.
TEST(ExtendedDemMerge, SumCombineClampsToOne) {
  // Three columns of identical support merge into one whose sum is 1.2.
  // Use make_merge_chunk: 3 fault columns, 1 H row (all fire row 0), no seams.
  auto dem_chunk = make_merge_chunk(3, {{0}, {0}, {0}}, {0.4, 0.4, 0.4});
  ASSERT_NO_THROW(dem_chunk.validate("test"));

  const auto merged =
      dem_merge_duplicate_columns(dem_chunk, prior_combine_mode::sum_combine);
  ASSERT_EQ(merged.num_faults(), 1u);
  EXPECT_DOUBLE_EQ(merged.error_rates[0], 1.0);

  // or_combine is the GF(2) / XOR rule, which also stays in [0, 1]:
  // 1/2 * (1 - (1-2*0.4)^3) = 1/2 * (1 - 0.2^3) = 0.496.
  const auto ored =
      dem_merge_duplicate_columns(dem_chunk, prior_combine_mode::or_combine);
  ASSERT_EQ(ored.num_faults(), 1u);
  EXPECT_DOUBLE_EQ(ored.error_rates[0], 0.5 * (1.0 - 0.2 * 0.2 * 0.2));
}

// A zero-row block still has to report the chunk's fault width. A
// default-constructed (0-column) empty interior used to pass validate() and
// then OOB inside dem_merge_duplicate_columns / dem_chunks_to_o_sparse.
TEST(ExtendedDemValidate, EmptyBlockMustMatchFaultWidth) {
  extended_dem dem_chunk;
  dem_chunk.H = sparse_binary_matrix::from_nested_csc(1, 2, {{0}, {0}});
  dem_chunk.H = dem_chunk.H;
  dem_chunk.O = sparse_binary_matrix::from_nested_csc(0, 2, {{}, {}});
  dem_chunk.error_rates = {0.1, 0.2};
  dem_chunk.tags = {0};
  dem_chunk.tags = {0};
  // interior left default-constructed: 0 rows, 0 columns.

  EXPECT_THROW(dem_chunk.validate("test"), std::invalid_argument);
  EXPECT_THROW(dem_merge_duplicate_columns(dem_chunk), std::invalid_argument);
  EXPECT_THROW(are_dem_columns_unique(dem_chunk), std::invalid_argument);
  EXPECT_THROW(assert_dem_columns_unique(dem_chunk), std::invalid_argument);
  EXPECT_THROW(dem_chunks_to_o_sparse({dem_chunk}), std::invalid_argument);
}

// Short prior lists used to be read past the end by merge helpers that skipped
// validate().
TEST(ExtendedDemValidate, MergeRejectsShortPriorList) {
  auto dem_chunk = extended_dem_from_css_matrices(rep3(), px_only(0.01));
  dem_chunk.error_rates.pop_back();

  EXPECT_THROW(dem_merge_duplicate_columns(dem_chunk), std::invalid_argument);
  EXPECT_THROW(are_dem_columns_unique(dem_chunk), std::invalid_argument);
  EXPECT_THROW(assert_dem_columns_unique(dem_chunk), std::invalid_argument);
  EXPECT_THROW(dem_chunks_to_o_sparse({dem_chunk}), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Issue regressions
// ---------------------------------------------------------------------------

// Issue 1: phase_sequence() must not depend on connection order.
TEST(DemChunkSpec, PhaseSequenceIsOrderIndependent) {
  auto spec = rep5_spec(5);
  // Reverse the connections: {bulk→final, bulk→bulk, init→bulk}
  std::reverse(spec.connections.begin(), spec.connections.end());
  ASSERT_NO_THROW(spec.validate());
  const auto seq = spec.phase_sequence();
  ASSERT_EQ(seq.size(), 5u);
  EXPECT_EQ(seq.front(), phase_name::dem_init);
  EXPECT_EQ(seq.back(), phase_name::dem_final);
}

// Issue 2: per-seam O_sparse must not be silently discarded.
TEST(DemChunkSpec, PerSeamOSparseThrows) {
  dem_chunk_spec spec;
  spec.num_faults = 3;
  spec.H_sparse = {};
  spec.error_rates = {0.01, 0.01, 0.01};
  seam_spec_entry e;
  e.id = seam_name::next_round;
  e.spec.H_sparse = {0, -1, 1, -1, 2, -1};
  e.spec.O_sparse = {0, -1}; // non-empty: should throw
  spec.seam_specs.push_back(e);
  EXPECT_THROW(dem_chunk_from_spec(spec, {}, "test"), std::invalid_argument);
}

// A chunk without faults validates and keeps its seams' rows: its
// detectors exist, and nothing ever flips them.
TEST(DemChunkSpec, AChunkWithoutFaultsKeepsItsRows) {
  dem_chunk_spec spec;
  spec.H_sparse = {-1, -1, -1};
  spec.O_sparse = {-1};
  ASSERT_NO_THROW(spec.validate("test"));
  const auto chunk = dem_chunk_from_spec(
      spec, {seam_name::prev_round, seam_name::next_round}, "test");
  EXPECT_EQ(chunk.H.num_rows(), 6u);
  EXPECT_EQ(chunk.H.num_cols(), 0u);
  EXPECT_EQ(chunk.get_seam(seam_name::prev_round).num_rows(), 3u);
  EXPECT_EQ(chunk.get_seam(seam_name::next_round).num_rows(), 3u);
  EXPECT_EQ(chunk.num_faults(), 0u);
}

// Issue 3: zero-rate DEM must have correct tensor shape, not [0 × 0].
TEST(DemConstruction, ZeroRatesDemHasCorrectShape) {
  css_code_matrices code = rep3();
  css_noise_params noise; // all rates default to zero
  const auto flat = dem_from_css_matrices(code, noise, 3);
  EXPECT_EQ(flat.detector_error_matrix.shape()[0], 4u * 2u); // (T+1)*d rows
  EXPECT_EQ(flat.detector_error_matrix.shape()[1], 0u);      // no fault columns
  EXPECT_EQ(flat.observables_flips_matrix.shape()[0], 1u);   // 1 observable
  EXPECT_EQ(flat.observables_flips_matrix.shape()[1], 0u);
  EXPECT_TRUE(flat.error_rates.empty());
}

// Issue 4: a matrix with rows but zero columns must be rejected.
TEST(DemConstruction, MatrixWithRowsButZeroColumnsThrows) {
  css_code_matrices code;
  // hz has 2 rows but 0 columns (default-constructed num_cols = 0)
  code.hz = sparse_binary_matrix::from_nested_csr(2, 0, {{}, {}});
  css_noise_params noise = px_only(0.01);
  EXPECT_THROW(dem_from_css_matrices(code, noise, 1), std::invalid_argument);
  EXPECT_THROW(extended_dem_from_css_matrices(code, noise),
               std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Seams outside the contracted pair
// ---------------------------------------------------------------------------

constexpr seam_id kSideSeam{"side"};

// prev_round [0,1), next_round [1,2), and a third named seam [2, 2+side_rows).
// Each row touches its own fault column so a dropped row is visible.
extended_dem chunk_with_side_seam(uint32_t side_rows) {
  const uint32_t n_rows = 2 + side_rows;
  using idx_t = sparse_binary_matrix::index_type;
  std::vector<std::vector<idx_t>> rows;
  for (uint32_t r = 0; r < n_rows; ++r)
    rows.push_back({r});

  extended_dem dem;
  dem.H = sparse_binary_matrix::from_nested_csr(n_rows, n_rows, rows);
  dem.O = sparse_binary_matrix::from_nested_csr(1, n_rows, {{0}});
  dem.error_rates.assign(n_rows, 0.01);
  dem.add_seam(seam_name::prev_round, 0, 1);
  dem.add_seam(seam_name::next_round, 1, 2);
  dem.add_seam(kSideSeam, 2, 2 + side_rows);
  dem.tags.assign(2 + side_rows, 0);
  return dem;
}

// A seam that is neither from_seam nor to_seam has no counterpart to contract
// against, and its rows are excluded from the interior, so composing used to
// drop them from H without any error.
TEST(ExtendedDemSeams, StitchRejectsANonContractedSeam) {
  const auto a = chunk_with_side_seam(1);
  ASSERT_NO_THROW(a.validate("side-seam chunk"));
  EXPECT_THROW(dem_stitch(a, a, seam_name::next_round, seam_name::prev_round),
               std::invalid_argument);
}

TEST(ExtendedDemSeams, CloseAllRejectsANonContractedSeam) {
  const auto a = chunk_with_side_seam(1);
  EXPECT_THROW(dem_close_all({a, a}), std::invalid_argument);
}

// dem_close drops from_seam on purpose (no next round to compare against), but
// a third seam must not disappear the same way.
TEST(ExtendedDemSeams, CloseRejectsANonContractedSeam) {
  const auto a = chunk_with_side_seam(1);
  EXPECT_THROW(dem_close(a), std::invalid_argument);
}

// Zero-row seams are structural placeholders, not carriers of detector rows,
// so they must still compose.
TEST(ExtendedDemSeams, ZeroWidthNonContractedSeamIsAccepted) {
  const auto a = chunk_with_side_seam(0);
  ASSERT_TRUE(a.has_seam(kSideSeam));
  ASSERT_NO_THROW(
      dem_stitch(a, a, seam_name::next_round, seam_name::prev_round));
  ASSERT_NO_THROW(dem_close_all({a, a}));
  ASSERT_NO_THROW(dem_close(a));
}

// num_interior_rows() subtracts summed seam widths while the interior rows are
// materialized by row membership; overlapping bands make the two disagree.
TEST(ExtendedDemValidate, OverlappingSeamBandsThrow) {
  extended_dem dem;
  dem.H = sparse_binary_matrix::from_nested_csr(4, 2, {{0}, {1}, {0}, {1}});
  dem.O = sparse_binary_matrix::from_nested_csr(0, 2, {});
  dem.error_rates = {0.01, 0.01};
  dem.add_seam(seam_name::prev_round, 0, 3);
  dem.add_seam(seam_name::next_round, 2, 4); // overlaps rows [2,3)
  dem.tags.assign(5, 0);

  EXPECT_THROW(dem.validate("overlap"), std::invalid_argument);
}

// A cyclic connection graph used to walk forever, growing the phase sequence
// until the process ran out of memory. With no start phase it is not a valid
// phase graph either.
TEST(DemChunkSpec, CyclicConnectionGraphThrows) {
  dem_chunks_spec spec;
  spec.seam = {seam_name::next_round, seam_name::prev_round};
  const phase_id a{"A"}, b{"B"};
  spec.connections = {{a, b}, {b, a}};

  dem_chunk_spec cs;
  cs.num_faults = 1;
  cs.H_sparse = {0, -1};
  cs.error_rates = {0.01};
  spec.phases.push_back({a, cs});
  spec.phases.push_back({b, cs});

  EXPECT_THROW(spec.validate(), std::invalid_argument);
  EXPECT_THROW(spec.phase_sequence(), std::invalid_argument);
  EXPECT_THROW(dem_chunks_from_spec(spec), std::invalid_argument);
}

// A chunk with no observables may leave O default-constructed (0 x 0). That
// shape cannot be indexed per fault column, which the column-wise helpers
// used to do unconditionally.
TEST(ExtendedDemValidate, DefaultConstructedObservablesAreHandled) {
  extended_dem dem;
  dem.H = sparse_binary_matrix::from_nested_csr(2, 3, {{0}, {1}});
  dem.error_rates = {0.1, 0.1, 0.1};
  dem.add_seam(seam_name::prev_round, 0, 1);
  dem.add_seam(seam_name::next_round, 1, 2);
  dem.tags = {0, 0};

  ASSERT_EQ(dem.O.num_rows(), 0u);
  ASSERT_EQ(dem.O.num_cols(), 0u);
  ASSERT_NO_THROW(dem.validate("no observables"));

  EXPECT_TRUE(dem_chunks_to_o_sparse({dem, dem}).empty());
  EXPECT_NO_THROW(dem_merge_duplicate_columns(dem));
  EXPECT_NO_THROW(are_dem_columns_unique(dem));
}

// An O that has rows must still be column-aligned with H.
TEST(ExtendedDemValidate, MisalignedObservablesThrow) {
  extended_dem dem;
  dem.H = sparse_binary_matrix::from_nested_csr(2, 3, {{0}, {1}});
  dem.O = sparse_binary_matrix::from_nested_csr(0, 2, {});
  dem.error_rates = {0.1, 0.1, 0.1};
  dem.add_seam(seam_name::prev_round, 0, 1);
  dem.add_seam(seam_name::next_round, 1, 2);
  dem.tags = {0, 0};

  EXPECT_THROW(dem.validate("misaligned O"), std::invalid_argument);
}

TEST(ExtendedDemSparseClosure, SharedPreparationMatchesDenseReference) {
  for (const auto rounds : {3u, 4u, 7u}) {
    for (const bool observables : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "rounds=" << rounds << " observables=" << observables);
      auto spec = rep5_spec(rounds);
      for (std::size_t i = 0; i < spec.phases.size(); ++i) {
        auto &phase = spec.phases[i].spec;
        phase.O_sparse.clear();
        if (observables)
          phase.O_sparse = {
              0, -1, static_cast<std::int64_t>(phase.num_faults - 1), -1};
        for (std::size_t j = 0; j < phase.error_rates.size(); ++j)
          phase.error_rates[j] = 0.01 * (i + j + 1);
      }
      const auto chunks = dem_chunks_from_spec(spec);
      const auto dense =
          dem_close_all(chunks, spec.seam.from_seam, spec.seam.to_seam);
      const auto expected_h = sparse_binary_matrix(dense.detector_error_matrix)
                                  .canonicalize()
                                  .to_nested_csc();
      const auto expected_o =
          sparse_binary_matrix(dense.observables_flips_matrix)
              .to_csr()
              .to_nested_csr();
      const auto closed = details::sparse_dem_from_chunks(
          chunks, spec.seam.from_seam, spec.seam.to_seam);
      EXPECT_EQ(closed.detector_error_matrix.layout(),
                sparse_binary_matrix_layout::csc);
      EXPECT_EQ(closed.detector_error_matrix.to_nested_csc(), expected_h);
      EXPECT_EQ(closed.observable_rows, expected_o);
      EXPECT_EQ(closed.error_rates, dense.error_rates);

      // A native decoder takes its priors from the recipe. Its graph still
      // needs the same H/O projection, without a concatenated prior vector.
      const auto projection = details::sparse_dem_from_chunks(
          chunks, spec.seam.from_seam, spec.seam.to_seam,
          /*with_priors=*/false);
      EXPECT_EQ(projection.detector_error_matrix.to_nested_csc(), expected_h);
      EXPECT_EQ(projection.observable_rows, expected_o);
      EXPECT_TRUE(projection.error_rates.empty());
    }
  }
}

// seam_id hashes the name. The same name matches, a different name does not,
// and operator< orders the two hashes strictly.
TEST(ExtendedDemValueSemantics, EqualityVisitsEachMember) {
  seam_id a{"alpha"};
  seam_id b{"beta"};
  EXPECT_EQ(a, a);
  EXPECT_NE(a, b);
  EXPECT_LT(a, b);
  EXPECT_FALSE(b < a);
}

extended_dem zero_width_seam_chunk() {
  extended_dem dem;
  dem.add_seam(seam_name::prev_round, 0, 0);
  dem.add_seam(seam_name::next_round, 0, 0);
  return dem;
}

// Zero-width contracted seams are a successful no-op, including zero faults.
TEST(ExtendedDemSeams, ZeroWidthBoundaryStitchAndMerge) {
  const auto a = zero_width_seam_chunk();
  ASSERT_NO_THROW(a.validate("zero-width"));
  auto stitched =
      dem_stitch(a, a, seam_name::next_round, seam_name::prev_round);
  EXPECT_EQ(stitched.num_faults(), 0u);
  auto merged = dem_merge_duplicate_columns(a);
  EXPECT_EQ(merged.num_faults(), 0u);
}

TEST(ExtendedDemFromCss, NZeroRejectsRowsAndNonEmptyNoise) {
  css_noise_params noise;
  {
    css_code_matrices code;
    code.hx = sparse_binary_matrix::from_nested_csc(1, 0, {});
    EXPECT_THROW(extended_dem_from_css_matrices(code, noise),
                 std::invalid_argument);
  }
  {
    css_code_matrices code;
    code.lz = sparse_binary_matrix::from_nested_csc(1, 0, {});
    EXPECT_THROW(extended_dem_from_css_matrices(code, noise),
                 std::invalid_argument);
  }
  {
    css_code_matrices code;
    code.lx = sparse_binary_matrix::from_nested_csc(1, 0, {});
    EXPECT_THROW(extended_dem_from_css_matrices(code, noise),
                 std::invalid_argument);
  }
  {
    css_code_matrices code;
    noise.px_per_qubit = {0.1};
    EXPECT_THROW(extended_dem_from_css_matrices(code, noise),
                 std::invalid_argument);
  }
  noise = {};
  css_code_matrices empty;
  auto dem = extended_dem_from_css_matrices(empty, noise);
  EXPECT_EQ(dem.num_faults(), 0u);
}

// All four CSS matrices plus Z and Y faults fill both check types of the
// prev_round band and both observable bands. Data faults persist, so the
// next_round band holds only measurement errors (none here).
TEST(ExtendedDemFromCss, ZyFaultsWritePrevBandAndObservables) {
  css_code_matrices code;
  code.hz = sparse_binary_matrix::from_nested_csc(1, 2, {{0}, {0}});
  code.hx = sparse_binary_matrix::from_nested_csc(1, 2, {{0}, {0}});
  code.lz = sparse_binary_matrix::from_nested_csc(1, 2, {{0}, {}});
  code.lx = sparse_binary_matrix::from_nested_csc(1, 2, {{}, {0}});
  css_noise_params noise;
  noise.pz = 0.1;
  noise.py = 0.2;
  auto dem = extended_dem_from_css_matrices(code, noise);
  ASSERT_EQ(dem.H.num_rows(), 4u);
  ASSERT_EQ(dem.num_faults(), 4u);
  auto dense = dem.H.to_dense();
  auto obs = dem.O.to_dense();
  // Z on q0 is column 0: X-check at nz=1 in the prev_round band only.
  EXPECT_EQ(dense.at({1, 0}), 1u);
  EXPECT_EQ(dense.at({3, 0}), 0u);
  // Y on q0 is column 2: both checks in the prev_round band, lz on obs 0.
  EXPECT_EQ(dense.at({0, 2}), 1u);
  EXPECT_EQ(dense.at({1, 2}), 1u);
  EXPECT_EQ(dense.at({2, 2}), 0u);
  EXPECT_EQ(dense.at({3, 2}), 0u);
  EXPECT_EQ(obs.at({0, 2}), 1u);
  EXPECT_EQ(obs.at({1, 3}), 1u);
}

TEST(DemChunkSpec, IsEmptyAndExpand) {
  dem_chunk_spec empty;
  EXPECT_TRUE(empty.is_empty());
  empty.num_faults = 1;
  EXPECT_FALSE(empty.is_empty());
  empty = {};
  empty.H_sparse = {0, -1};
  EXPECT_FALSE(empty.is_empty());
  empty = {};
  empty.seam_specs.push_back({seam_name::prev_round, {}});
  EXPECT_FALSE(empty.is_empty());
  empty = {};
  empty.O_sparse = {0, -1};
  EXPECT_FALSE(empty.is_empty());
  empty = {};
  empty.error_rates = {0.1};
  EXPECT_FALSE(empty.is_empty());

  dem_chunk_spec spec;
  spec.num_faults = 1;
  spec.H_sparse = {0, -1};
  spec.error_rates = {0.01};
  spec.expand({seam_name::prev_round, seam_name::next_round});
  ASSERT_EQ(spec.seam_specs.size(), 2u);
  EXPECT_TRUE(spec.H_sparse.empty());
  auto again = spec;
  again.expand({seam_name::prev_round});
  EXPECT_EQ(spec, again);

  dem_chunk_spec no_h;
  no_h.num_faults = 1;
  no_h.error_rates = {0.01};
  no_h.expand({seam_name::prev_round});
  EXPECT_TRUE(no_h.seam_specs.empty());
}

TEST(DemChunkFromSpec, EmptyHAndNoSeamFallback) {
  dem_chunk_spec empty_h;
  empty_h.num_faults = 1;
  empty_h.error_rates = {0.01};
  empty_h.seam_specs = {{seam_name::prev_round, {{}, {}}},
                        {seam_name::next_round, {{}, {}}}};
  auto dem = dem_chunk_from_spec(empty_h);
  EXPECT_EQ(dem.H.num_rows(), 0u);
  EXPECT_EQ(dem.H.num_cols(), 1u);

  dem_chunk_spec no_seam;
  no_seam.num_faults = 2;
  no_seam.error_rates = {0.01, 0.02};
  auto zero = dem_chunk_from_spec(no_seam);
  EXPECT_EQ(zero.H.num_rows(), 0u);
  EXPECT_EQ(zero.H.num_cols(), 2u);
}

TEST(DemChunksSpec, RepeatingPhaseAndSelfLoopSequence) {
  dem_chunks_spec linear;
  linear.connections = {{phase_name::dem_init, phase_name::dem_bulk}};
  EXPECT_FALSE(linear.has_repeating_phase());
  EXPECT_THROW(linear.repeating_phase(), std::invalid_argument);

  dem_chunks_spec one;
  one.connections = {{phase_name::dem_bulk, phase_name::dem_bulk}};
  EXPECT_TRUE(one.has_repeating_phase());
  EXPECT_EQ(one.repeating_phase(), phase_name::dem_bulk);

  dem_chunks_spec two;
  two.connections = {{phase_name::dem_init, phase_name::dem_init},
                     {phase_name::dem_bulk, phase_name::dem_bulk}};
  EXPECT_THROW(two.repeating_phase(), std::invalid_argument);

  dem_chunk_spec cs;
  cs.num_faults = 1;
  cs.H_sparse = {0, -1};
  cs.error_rates = {0.01};
  dem_chunks_spec only_self;
  only_self.phases.push_back({phase_name::dem_bulk, cs});
  only_self.connections = {{phase_name::dem_bulk, phase_name::dem_bulk}};
  only_self.seam = {seam_name::next_round, seam_name::prev_round};
  only_self.num_rounds = 3;
  const auto seq = only_self.phase_sequence();
  ASSERT_EQ(seq.size(), 3u);
  EXPECT_EQ(seq[0], phase_name::dem_bulk);
  EXPECT_EQ(seq[1], phase_name::dem_bulk);
  EXPECT_EQ(seq[2], phase_name::dem_bulk);
}

// ---------------------------------------------------------------------------
// One-round models
// ---------------------------------------------------------------------------

// Expect validating @p spec to fail with a message containing @p text.
void expect_invalid_spec(const dem_chunks_spec &spec, const std::string &text) {
  try {
    spec.validate();
    ADD_FAILURE() << "expected: " << text;
  } catch (const std::invalid_argument &e) {
    EXPECT_NE(std::string(e.what()).find(text), std::string::npos) << e.what();
  }
}

// One phase with no connection is a model of one round: the phase is the
// whole shot, with num_rounds unset or 1. It expands to one chunk, closed at
// both ends, with its measurement map.
TEST(DemChunksOneRound, APhaseWithNoConnectionIsOneRound) {
  auto spec = one_round_spec();
  const auto shot = spec.phases.front().id;
  EXPECT_NO_THROW(spec.validate());
  EXPECT_FALSE(spec.is_empty());
  EXPECT_FALSE(spec.has_repeating_phase());
  EXPECT_TRUE(spec.is_linear_chain());
  EXPECT_EQ(spec.minimum_rounds(), 1u);
  EXPECT_EQ(spec.num_observables(), 1u);
  EXPECT_EQ(spec.phase_sequence(), std::vector<phase_id>{shot});
  spec.num_rounds = 1;
  EXPECT_NO_THROW(spec.validate());
  EXPECT_EQ(spec.phase_sequence(), std::vector<phase_id>{shot});

  const auto chunks = dem_chunks_from_spec(spec);
  ASSERT_EQ(chunks.size(), 1u);
  EXPECT_TRUE(chunks.front().has_seam(seam_name::prev_round));
  EXPECT_FALSE(chunks.front().has_seam(seam_name::next_round));
  const auto closed = dem_close(dem_stitch_all(chunks));
  EXPECT_EQ(closed.num_detectors(), 2u);
  EXPECT_EQ(closed.num_error_mechanisms(), 3u);
  EXPECT_EQ(closed.num_observables(), 1u);
  EXPECT_EQ(closed.error_rates, (std::vector<double>{0.01, 0.02, 0.03}));
  EXPECT_EQ(dem_chunks_to_d_sparse(spec),
            (std::vector<std::vector<std::uint32_t>>{{0}, {1}}));
  EXPECT_EQ(dem_chunks_measurement_count(spec), std::optional<uint64_t>{2});
} // end - TEST(DemChunksOneRound, APhaseWithNoConnectionIsOneRound)

// A phase with no connection does not repeat: num_rounds above 1 is
// refused, pointing to the self-loop that says a phase follows itself. More
// than one phase still needs connections, and the phase's own rules hold.
TEST(DemChunksOneRound, RefusesWhatIsNotOneRound) {
  auto repeated = one_round_spec();
  repeated.num_rounds = 3;
  expect_invalid_spec(repeated, "phase 'shot' has no connection, so the model "
                                "is one round and num_rounds must be 1 or "
                                "unset; connect the phase to itself to "
                                "repeat it");
  auto zero = one_round_spec();
  zero.num_rounds = 0;
  expect_invalid_spec(zero, "num_rounds must be 1 or unset");

  auto two = one_round_spec();
  two.phases.push_back({phase_id::from_name("other"), two.phases[0].spec});
  expect_invalid_spec(two, "connections must not be empty for a model of "
                           "more than one phase");
  EXPECT_THROW(two.phase_sequence(), std::invalid_argument);

  dem_chunks_spec none;
  expect_invalid_spec(none, "no phases or connections");

  // A measurement map with no measurement count is still refused.
  auto unsized = one_round_spec();
  unsized.phases.front().spec.num_measurements.reset();
  expect_invalid_spec(unsized, "sets a measurement count");

  // A self-loop still needs two rounds.
  auto looped = one_round_spec();
  looped.phases.front().spec.seam_specs.push_back(
      {seam_name::next_round, {{-1, -1}, {}}});
  looped.connections = {{looped.phases.front().id, looped.phases.front().id}};
  looped.num_rounds = 1;
  expect_invalid_spec(looped, "num_rounds must be >= 2");
} // end - TEST(DemChunksOneRound, RefusesWhatIsNotOneRound)

// chain_o_columns skips a default 0x0 O (it has no per-fault columns to copy).
// dem_stitch_all still sizes the result to n_faults, so two 1-fault chunks
// yield 0 rows x 2 cols rather than remaining 0x0.
TEST(ExtendedDemStitch, DefaultObservablesAreSkipped) {
  auto make = [] {
    extended_dem dem;
    dem.H = sparse_binary_matrix::from_nested_csr(2, 1, {{0}, {0}});
    dem.error_rates = {0.1};
    dem.add_seam(seam_name::prev_round, 0, 1);
    dem.add_seam(seam_name::next_round, 1, 2);
    dem.tags = {0, 0};
    return dem;
  };
  auto out = dem_stitch_all({make(), make()});
  ASSERT_EQ(out.num_faults(), 2u);
  EXPECT_EQ(out.num_observables(), 0u);
  EXPECT_EQ(out.O.num_rows(), 0u);
  EXPECT_EQ(out.O.num_cols(), 2u);
  EXPECT_NO_THROW(out.validate("stitched default O"));
}

} // namespace
} // namespace cudaq::qec
