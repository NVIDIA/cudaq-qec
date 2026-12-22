/*
 * SPDX-FileCopyrightText: Copyright (c) 2022 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "stim.h"
#include "cudaq/qec/decoder.h"
#include "cudaq/qec/decoder_config_schema.h"
#include "cudaq/qec/decoder_init.h"
#include "cudaq/qec/dem_chunks_memory.h"
#include "cudaq/qec/detector_error_model.h"
#include "cudaq/qec/extended_dem.h"
#include "cudaq/qec/logger.h"
#include "cudaq/qec/pcm_utils.h"
// Private header from libs/qec/lib; see this target's include directories.
#include "decoder_stats.h"
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cuda_runtime_api.h>
#include <future>
#include <gtest/gtest.h>
#include <limits>
#include <optional>
#include <random>
#include <thread>

#include "decoders/sliding_window.h"

namespace {
class decoder_init_probe final : public cudaq::qec::decoder {
public:
  explicit decoder_init_probe(cudaq::qec::decoder_init inputs)
      : decoder(std::move(inputs), cudaq::qec::decode_result_type::errors) {}

  cudaq::qec::decoder_result
  decode(const std::vector<cudaq::qec::float_t> &) override {
    return {true, std::vector<cudaq::qec::float_t>(block_size, 0.0)};
  }

  using cudaq::qec::decoder::get_inputs;
  using cudaq::qec::decoder::get_num_msyn_per_decode;
  using cudaq::qec::decoder::get_num_observables;
  using cudaq::qec::decoder::initialize_streaming_layout;
  using cudaq::qec::decoder::project_errors_to_observables;
};

// An error-frame decoder returning a frame the test chooses, so the base
// has something to project onto observable corrections.
class error_frame_probe final : public cudaq::qec::decoder {
public:
  error_frame_probe(cudaq::qec::decoder_init inputs,
                    std::vector<cudaq::qec::float_t> frame)
      : decoder(std::move(inputs), cudaq::qec::decode_result_type::errors),
        frame_(std::move(frame)) {}

  cudaq::qec::decoder_result
  decode(const std::vector<cudaq::qec::float_t> &) override {
    return {true, frame_, std::nullopt};
  }

  using cudaq::qec::decoder::get_inputs;

private:
  std::vector<cudaq::qec::float_t> frame_;
};

class observable_output_probe final : public cudaq::qec::decoder {
public:
  observable_output_probe(cudaq::qec::decoder_init inputs,
                          cudaq::qec::decoder_output_request request,
                          const cudaqx::heterogeneous_map &)
      : decoder(std::move(inputs), request) {
    if (request.has_auxiliary_outputs())
      throw std::invalid_argument(
          "observable_output_probe does not produce auxiliary outputs");
  }

  cudaq::qec::decoder_result
  decode(const std::vector<cudaq::qec::float_t> &syndrome) override {
    return {true, syndrome, std::nullopt};
  }

  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      observable_output_probe,
      static std::unique_ptr<cudaq::qec::decoder> create(
          cudaq::qec::decoder_init inputs,
          std::optional<cudaq::qec::decoder_output_request> output,
          const cudaqx::heterogeneous_map &params) {
        const auto request = output.value_or(cudaq::qec::decoder_output_request{
            cudaq::qec::decode_result_type::observables});
        return std::make_unique<observable_output_probe>(std::move(inputs),
                                                         request, params);
      })
};

CUDAQ_EXT_PT_REGISTER_TYPE(observable_output_probe)

class ScopedEnv {
public:
  ScopedEnv(const char *name, const char *value) : name(name) {
    if (const char *old = std::getenv(name))
      oldValue = old;
    setenv(name, value, 1);
  }

  ~ScopedEnv() {
    if (oldValue.has_value())
      setenv(name.c_str(), oldValue->c_str(), 1);
    else
      unsetenv(name.c_str());
  }

private:
  std::string name;
  std::optional<std::string> oldValue;
};

// Restore the log level on scope exit so a failed expectation cannot leave the
// rest of the suite logging.
class ScopedLogLevel {
public:
  explicit ScopedLogLevel(cudaq::qec::detail::log_level level)
      : previous(cudaq::qec::detail::get_log_level()) {
    cudaq::qec::detail::set_log_level(level);
  }
  ~ScopedLogLevel() { cudaq::qec::detail::set_log_level(previous); }

private:
  cudaq::qec::detail::log_level previous;
};
} // namespace

TEST(DecoderInputs, PreservesMatrixShapesAndMeasurementMap) {
  using matrix = cudaq::qec::sparse_binary_matrix;
  auto H = matrix::from_nested_csc(2, 3, {{0}, {0, 1}, {1}});
  auto O = matrix::from_nested_csr(3, 3, {{0}, {}, {2}});
  auto D = matrix::from_nested_csr(2, 5, {{0, 1}, {2, 3}});

  cudaq::qec::decoder_init inputs(std::move(H), std::move(O), {0.1, 0.2, 0.3},
                                  std::move(D));

  EXPECT_EQ(inputs.source(), cudaq::qec::decoder_model_source::matrices);
  EXPECT_EQ(inputs.num_detectors(), 2);
  EXPECT_EQ(inputs.num_error_mechanisms(), 3);
  EXPECT_EQ(inputs.num_observables(), 3);
  EXPECT_EQ(inputs.observable_flips_matrix().to_nested_csr(),
            (std::vector<std::vector<std::uint32_t>>{{0}, {}, {2}}));
  ASSERT_NE(inputs.measurement_to_detectors(), nullptr);
  EXPECT_EQ(inputs.measurement_to_detectors()->num_rows(), 2);
  EXPECT_EQ(inputs.measurement_to_detectors()->num_cols(), 5);
  EXPECT_EQ(inputs.error_rates(), (std::vector<double>{0.1, 0.2, 0.3}));

  // A supplied O with an all-zero row is still an observable model: the row
  // count is retained rather than collapsed.
  EXPECT_EQ(inputs.observable_flips_matrix().num_rows(), 3);
  EXPECT_EQ(inputs.observable_flips_matrix().num_cols(), 3);
  EXPECT_TRUE(inputs.observable_flips_matrix().to_nested_csr()[1].empty());

  auto decoder = cudaq::qec::get_decoder("sample_decoder", inputs);
  // Both come from the model handed to the factory; there is no second way to
  // supply either, so they cannot disagree with it.
  EXPECT_EQ(decoder->get_num_observables(), 3);
  EXPECT_EQ(decoder->get_num_msyn_per_decode(), 5);
}

TEST(DecoderInputs, BaseConstructionSizesRealtimeStateFromTheModel) {
  using matrix = cudaq::qec::sparse_binary_matrix;
  auto H = matrix::from_nested_csc(2, 3, {{0}, {0, 1}, {1}});
  auto O = matrix::from_nested_csr(3, 3, {{0}, {}, {2}});
  auto D = matrix::from_nested_csr(2, 5, {{0, 1}, {2, 3}});

  decoder_init_probe decoder(
      cudaq::qec::decoder_init(std::move(H), std::move(O), {}, std::move(D)));

  // Construction derives every realtime size from the model. Nothing arrives
  // later, so a decoder is usable the moment it exists.
  EXPECT_EQ(decoder.get_num_observables(), 3);
  EXPECT_EQ(decoder.get_num_msyn_per_decode(), 5);
  const auto *corrections = decoder.get_obs_corrections();
  ASSERT_NE(corrections, nullptr);
  EXPECT_EQ(corrections[0], 0);
  EXPECT_EQ(corrections[1], 0);
  EXPECT_EQ(corrections[2], 0);

  // A full measurement volume decodes with no further setup: the model gave
  // the base everything the realtime path needs.
  EXPECT_TRUE(decoder.enqueue_syndrome(std::vector<std::uint8_t>(5, 0)));
}

TEST(DecoderInputs, RawStimRemainsAuthoritative) {
  const std::string dem_text = "error(0.1) D0 L0\n"
                               "error(0.2) D1\n";

  auto inputs = cudaq::qec::decoder_init::from_stim_dem(dem_text);

  EXPECT_EQ(inputs.source(), cudaq::qec::decoder_model_source::stim_dem);
  ASSERT_TRUE(inputs.has_stim_dem());
  EXPECT_EQ(inputs.stim_dem(), dem_text);
  EXPECT_EQ(inputs.num_detectors(), 2);
  EXPECT_EQ(inputs.num_error_mechanisms(), 2);
  EXPECT_EQ(inputs.num_observables(), 1);
  EXPECT_EQ(inputs.error_rates(), (std::vector<double>{0.1, 0.2}));
  EXPECT_EQ(inputs.observable_flips_matrix().to_nested_csr(),
            (std::vector<std::vector<std::uint32_t>>{{0}}));
}

TEST(DecoderInputs, RejectsInconsistentDimensions) {
  using matrix = cudaq::qec::sparse_binary_matrix;
  auto H = matrix::from_nested_csc(2, 3, {{0}, {0, 1}, {1}});

  EXPECT_THROW(cudaq::qec::decoder_init(H, matrix::from_nested_csr(1, 2, {{0}}),
                                        {0.1, 0.2, 0.3}),
               std::invalid_argument);
  EXPECT_THROW(cudaq::qec::decoder_init(H, matrix::from_nested_csr(1, 3, {{0}}),
                                        {0.1, 0.2}),
               std::invalid_argument);
  EXPECT_THROW(cudaq::qec::decoder_init(H, matrix::from_nested_csr(1, 3, {{0}}),
                                        {0.1, 0.2, 0.3},
                                        matrix::from_nested_csr(1, 4, {{0}})),
               std::invalid_argument);
  EXPECT_THROW(cudaq::qec::decoder_init(H, matrix::from_nested_csr(1, 3, {{0}}),
                                        {0.1, 0.2, 0.3}, std::nullopt,
                                        std::vector<std::size_t>{0, 1}),
               std::invalid_argument);
}

TEST(DecoderInputs, DerivationsKeepRawSourceAndFreshMatricesDoNot) {
  auto inputs = cudaq::qec::decoder_init::from_stim_dem(
      "error(0.1) D0 L0\n",
      cudaq::qec::sparse_binary_matrix::from_nested_csr(1, 2, {{0, 1}}));

  auto without_d = inputs.decoder_init_without_d();
  EXPECT_TRUE(without_d.has_stim_dem());
  EXPECT_EQ(without_d.stim_dem(), inputs.stim_dem());
  EXPECT_EQ(without_d.measurement_to_detectors(), nullptr);

  // Canonicalization preserves column identity and ordering, so it keeps it.
  auto canonical = inputs.canonicalize_H();
  EXPECT_TRUE(canonical.has_stim_dem());
  EXPECT_EQ(canonical.stim_dem(), inputs.stim_dem());

  // A caller that re-indexes detectors or errors builds fresh inputs, which
  // carry no raw source: the DEM text names the original detectors.
  cudaq::qec::decoder_init reindexed(
      cudaq::qec::sparse_binary_matrix::from_nested_csc(1, 1, {{0}}),
      cudaq::qec::sparse_binary_matrix::from_nested_csr(0, 1, {}), {0.1});
  EXPECT_FALSE(reindexed.has_stim_dem());
  EXPECT_THROW((void)reindexed.stim_dem(), std::logic_error);
}

namespace {

// A d=5 repetition-code memory: init, bulk, final phases of 9, 9 and 5 faults.
cudaq::qec::dem_chunks_spec rep5_chunks_spec(std::uint64_t num_rounds) {
  using namespace cudaq::qec;
  dem_chunks_spec spec;
  spec.seam = {seam_name::next_round, seam_name::prev_round};
  spec.connections = {{phase_name::dem_init, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_bulk},
                      {phase_name::dem_bulk, phase_name::dem_final}};
  spec.num_rounds = num_rounds;
  dem_chunk_spec init;
  init.num_faults = 9;
  init.H_sparse = {0, 1, 5, -1, 1, 2, 6, -1, 2, 3, 7, -1, 3, 4, 8, -1};
  init.O_sparse = {0, -1};
  init.error_rates.assign(9, 0.01);
  dem_chunk_spec bulk = init;
  bulk.error_rates.assign(9, 0.02);
  dem_chunk_spec final_round;
  final_round.num_faults = 5;
  final_round.H_sparse = {0, 1, -1, 1, 2, -1, 2, 3, -1, 3, 4, -1};
  final_round.O_sparse = {0, -1};
  final_round.error_rates.assign(5, 0.03);
  spec.phases = {{phase_name::dem_init, init},
                 {phase_name::dem_bulk, bulk},
                 {phase_name::dem_final, final_round}};
  return spec;
}

// Flatten a chunked observable map into the column -> observables map it
// stands for, through the type's own walk rather than a second copy of it.
std::vector<std::vector<std::uint32_t>>
flatten_chunked_observables(const cudaq::qec::chunked_observable_map &map) {
  std::vector<std::vector<std::uint32_t>> columns(map.num_error_columns());
  map.for_each_flip(
      columns.size(), [](std::size_t) { return true; },
      [&](std::size_t column, std::uint32_t observable) {
        columns[column].push_back(observable);
      });
  return columns;
} // end - flatten_chunked_observables()

} // namespace

TEST(DecoderInputs, DemChunksCarryTheirDimensionsWithoutTheirMatrices) {
  using namespace cudaq::qec;
  const auto spec = rep5_chunks_spec(7);
  const auto closed = dem_close_all(dem_chunks_from_spec(spec));

  const auto inputs = decoder_init::from_dem_chunks(spec);
  EXPECT_EQ(inputs.source(), decoder_model_source::dem_chunks);
  ASSERT_TRUE(inputs.has_dem_chunks());
  EXPECT_EQ(inputs.dem_chunks(), spec);
  EXPECT_FALSE(inputs.has_stim_dem());
  EXPECT_EQ(inputs.num_detectors(), closed.num_detectors());
  EXPECT_EQ(inputs.num_error_mechanisms(), closed.num_error_mechanisms());
  EXPECT_EQ(inputs.num_observables(), closed.num_observables());
  EXPECT_TRUE(inputs.has_observable_model());
  EXPECT_FALSE(inputs.has_matrices());
  EXPECT_THROW((void)inputs.detector_error_matrix(), std::logic_error);
  EXPECT_THROW((void)inputs.observable_flips_matrix(), std::logic_error);
  EXPECT_THROW((void)inputs.error_rates(), std::logic_error);

  const auto without_d = inputs.decoder_init_without_d();
  EXPECT_TRUE(without_d.has_dem_chunks());
  EXPECT_FALSE(without_d.has_matrices());
  EXPECT_TRUE(inputs.canonicalize_H().has_dem_chunks());
}

TEST(DecoderInputs, ClosedDemChunksCarryTheirClosedModel) {
  using namespace cudaq::qec;
  const auto spec = rep5_chunks_spec(7);
  const auto closed = dem_close_all(dem_chunks_from_spec(spec));

  const auto inputs = decoder_init::from_dem_chunks_closed(spec);
  EXPECT_EQ(inputs.source(), decoder_model_source::dem_chunks);
  ASSERT_TRUE(inputs.has_dem_chunks());
  EXPECT_EQ(inputs.dem_chunks(), spec);
  ASSERT_TRUE(inputs.has_matrices());
  EXPECT_EQ(inputs.num_detectors(), closed.num_detectors());
  EXPECT_EQ(inputs.num_error_mechanisms(), closed.num_error_mechanisms());
  EXPECT_EQ(inputs.detector_error_matrix().to_nested_csc(),
            sparse_binary_matrix(closed.detector_error_matrix)
                .canonicalize()
                .to_nested_csc());
  EXPECT_EQ(inputs.observable_flips_matrix().to_nested_csr(),
            sparse_binary_matrix(closed.observables_flips_matrix)
                .to_csr()
                .to_nested_csr());
  EXPECT_EQ(inputs.error_rates(), closed.error_rates);

  const auto without_d = inputs.decoder_init_without_d();
  EXPECT_TRUE(without_d.has_dem_chunks());
  EXPECT_TRUE(without_d.has_matrices());
  EXPECT_TRUE(inputs.canonicalize_H().has_dem_chunks());
}

TEST(DecoderInputs, DemChunksRejectAnUnsizedStreamAndAMismatchedD) {
  using namespace cudaq::qec;
  auto streaming = rep5_chunks_spec(7);
  streaming.num_rounds.reset();
  EXPECT_THROW(decoder_init::from_dem_chunks(streaming), std::invalid_argument);
  EXPECT_THROW(decoder_init::from_dem_chunks_closed(streaming),
               std::invalid_argument);
  const auto wrong_d =
      sparse_binary_matrix::from_nested_csr(3, 3, {{0}, {1}, {2}});
  EXPECT_THROW(decoder_init::from_dem_chunks(rep5_chunks_spec(7), wrong_d),
               std::invalid_argument);
  EXPECT_THROW(
      decoder_init::from_dem_chunks_closed(rep5_chunks_spec(7), wrong_d),
      std::invalid_argument);
}

// Chains the chunks cannot be contracted along are rejected by both forms, not
// only by the one that closes them.
TEST(DecoderInputs, DemChunksRejectAChainThatCannotContract) {
  using namespace cudaq::qec;
  // One check measured every round: a data fault flips it on both sides.
  const seam_spec_entry prev{seam_name::prev_round, {{0, -1}, {}}};
  const seam_spec_entry next{seam_name::next_round, {{0, -1}, {}}};
  const auto spec_with = [&](std::vector<seam_spec_entry> bulk_seams) {
    const auto phase = [](std::vector<seam_spec_entry> seams) {
      dem_chunk_spec chunk;
      chunk.num_faults = 1;
      chunk.seam_specs = std::move(seams);
      chunk.O_sparse = {0, -1};
      chunk.error_rates = {0.1};
      return chunk;
    };
    dem_chunks_spec spec;
    spec.seam = {seam_name::next_round, seam_name::prev_round};
    spec.connections = {{phase_name::dem_init, phase_name::dem_bulk},
                        {phase_name::dem_bulk, phase_name::dem_bulk},
                        {phase_name::dem_bulk, phase_name::dem_final}};
    spec.num_rounds = 6;
    spec.phases = {{phase_name::dem_init, phase({prev, next})},
                   {phase_name::dem_bulk, phase(std::move(bulk_seams))},
                   {phase_name::dem_final, phase({prev})}};
    return spec;
  };
  const seam_id side{"side_round"};
  seam_id::register_name(side, "side_round");

  const auto contractible = spec_with({prev, next});
  EXPECT_EQ(decoder_init::from_dem_chunks(contractible).num_detectors(),
            decoder_init::from_dem_chunks_closed(contractible)
                .detector_error_matrix()
                .num_rows());

  for (const auto &[what, spec] :
       {std::pair{"an extra named seam",
                  spec_with({prev, next, {side, {{0, -1}, {}}}})},
        std::pair{"no outgoing seam", spec_with({prev})}}) {
    EXPECT_THROW(decoder_init::from_dem_chunks(spec), std::invalid_argument)
        << what;
    EXPECT_THROW(decoder_init::from_dem_chunks_closed(spec),
                 std::invalid_argument)
        << what;
  }
}

// Both chunk forms drop their observables and keep their form, D and closed
// model.
TEST(DecoderInputs, DemChunksWithoutObservablesKeepTheirForm) {
  using namespace cudaq::qec;
  const auto num_detectors =
      decoder_init::from_dem_chunks(rep5_chunks_spec(7)).num_detectors();
  const auto D = sparse_binary_matrix::from_nested_csr(
      static_cast<std::uint32_t>(num_detectors), 1,
      std::vector<std::vector<std::uint32_t>>(num_detectors, {0}));
  for (const auto &inputs :
       {decoder_init::from_dem_chunks(rep5_chunks_spec(7), D),
        decoder_init::from_dem_chunks_closed(rep5_chunks_spec(7), D)}) {
    const auto stripped = inputs.without_observables();
    EXPECT_FALSE(stripped.has_observable_model());
    EXPECT_EQ(stripped.num_observables(), 0u);
    EXPECT_EQ(stripped.has_matrices(), inputs.has_matrices());
    EXPECT_EQ(stripped.num_detectors(), inputs.num_detectors());
    EXPECT_EQ(stripped.num_error_mechanisms(), inputs.num_error_mechanisms());
    EXPECT_NE(stripped.measurement_to_detectors(), nullptr);
    for (const auto &phase : stripped.dem_chunks().phases)
      EXPECT_TRUE(phase.spec.O_sparse.empty());
    if (inputs.has_matrices()) {
      EXPECT_EQ(stripped.detector_error_matrix().to_nested_csc(),
                inputs.detector_error_matrix().to_nested_csc());
      EXPECT_EQ(stripped.error_rates(), inputs.error_rates());
    }
  }
}

// test_extended_dem covers the DEM; here, that the handle tracks the new
// count rather than caching the dimensions it was first built with.
TEST(DemChunksRerounding, ReRoundingASpecRebuildsTheHandlesDimensions) {
  using namespace cudaq::qec;
  auto spec = rep5_chunks_spec(3);
  std::size_t previous_mechanisms = 0;
  for (const std::uint64_t rounds : {4u, 9u, 40u}) {
    spec.num_rounds = rounds;
    const auto lean = decoder_init::from_dem_chunks(spec);
    const auto closed = decoder_init::from_dem_chunks_closed(spec);

    EXPECT_EQ(lean.num_detectors(), closed.num_detectors());
    EXPECT_EQ(lean.num_error_mechanisms(), closed.num_error_mechanisms());
    EXPECT_EQ(closed.detector_error_matrix().num_cols(),
              closed.num_error_mechanisms());
    EXPECT_EQ(closed.observable_flips_matrix().num_cols(),
              closed.num_error_mechanisms());
    EXPECT_EQ(closed.error_rates().size(), closed.num_error_mechanisms());
    EXPECT_GT(lean.num_error_mechanisms(), previous_mechanisms);
    previous_mechanisms = lean.num_error_mechanisms();
  }
}

// test_extended_dem covers the map itself; what belongs here is it reaching a
// decoder and matching the closed O column for column.
TEST(ChunkedObservables, ProjectionMatchesTheClosedObservableMatrix) {
  using namespace cudaq::qec;
  for (const std::uint64_t rounds : {3u, 5u, 9u}) {
    const auto spec = rep5_chunks_spec(rounds);
    const auto closed = decoder_init::from_dem_chunks_closed(spec);

    const auto columns =
        flatten_chunked_observables(dem_chunks_to_o_chunked(spec));
    ASSERT_EQ(columns.size(), closed.num_error_mechanisms())
        << "rounds=" << rounds;
    const auto &O = closed.observable_flips_matrix();
    std::vector<std::vector<std::uint32_t>> want(closed.num_error_mechanisms());
    for (std::size_t row = 0; row < O.num_rows(); ++row)
      for (auto p = O.ptr()[row]; p < O.ptr()[row + 1]; ++p)
        want[O.indices()[p]].push_back(static_cast<std::uint32_t>(row));
    EXPECT_EQ(columns, want) << "rounds=" << rounds;
  }
}

// Stripped chunks map nothing, so the columns are empty rather than the map
// being wrong about its width.
TEST(ChunkedObservables, StrippedChunksMapNoObservables) {
  using namespace cudaq::qec;
  const auto stripped =
      decoder_init::from_dem_chunks(rep5_chunks_spec(5)).without_observables();
  ASSERT_FALSE(stripped.has_observable_model());

  const auto map = dem_chunks_to_o_chunked(stripped.dem_chunks());
  std::size_t flips = 0, columns = 0;
  for (const auto &chunk : map.columns) {
    flips += chunk.indices().size();
    columns += chunk.num_cols();
  }
  EXPECT_EQ(flips, 0u);
  EXPECT_GT(columns, 0u);
}

// An error-frame decoder on a matrix-free chunked model projects through its
// chunks, matching the closed O column for column.
TEST(ChunkedObservables, MatrixFreeChunksProjectErrorFrames) {
  using namespace cudaq::qec;
  const auto spec = rep5_chunks_spec(5);
  decoder_init_probe lean(decoder_init::from_dem_chunks(spec));
  decoder_init_probe closed(decoder_init::from_dem_chunks_closed(spec));
  ASSERT_FALSE(lean.get_inputs().has_matrices());

  // One column at a time, so each column's contribution stands alone.
  const auto mechanisms = lean.get_block_size();
  const auto observables = lean.get_num_observables();
  std::vector<cudaq::qec::float_t> errors(mechanisms, 0.0);
  std::vector<cudaq::qec::float_t> from_chunks(observables, 0.0);
  std::vector<cudaq::qec::float_t> from_matrix(observables, 0.0);
  for (std::size_t column = 0; column < mechanisms; ++column) {
    errors[column] = 1.0;
    lean.project_errors_to_observables(errors.data(), from_chunks.data(),
                                       observables);
    closed.project_errors_to_observables(errors.data(), from_matrix.data(),
                                         observables);
    ASSERT_EQ(from_chunks, from_matrix) << "column=" << column;
    errors[column] = 0.0;
  }

  // And a dense frame, so cancelling pairs are covered too.
  std::fill(errors.begin(), errors.end(), 1.0);
  lean.project_errors_to_observables(errors.data(), from_chunks.data(),
                                     observables);
  closed.project_errors_to_observables(errors.data(), from_matrix.data(),
                                       observables);
  EXPECT_EQ(from_chunks, from_matrix);
}

// Streaming projects through its own branch, which only enqueue_syndrome()
// reaches. One column per shot, not one dense frame: a single observable
// gives one parity bit, which a frame mis-attributing an even number of
// columns still matches by luck.
TEST(ChunkedObservables, StreamingShotMatchesTheClosedModelColumnByColumn) {
  using namespace cudaq::qec;
  const auto spec = rep5_chunks_spec(5);
  const auto sized = decoder_init::from_dem_chunks(spec);
  const auto detectors = static_cast<std::uint32_t>(sized.num_detectors());
  const auto mechanisms = sized.num_error_mechanisms();

  // One measurement per detector, so a shot is `detectors` bits wide.
  std::vector<std::vector<std::uint32_t>> identity(detectors);
  for (std::uint32_t row = 0; row < detectors; ++row)
    identity[row].assign(1, row);
  const auto D =
      sparse_binary_matrix::from_nested_csr(detectors, detectors, identity);

  const std::vector<std::uint8_t> msyn(detectors, 0);
  std::size_t shots_flipping = 0;
  for (std::size_t column = 0; column < mechanisms; ++column) {
    // 0.25 is nonzero but under the hard-decision threshold, which this
    // branch still counts as set, unlike project_errors_to_observables().
    std::vector<cudaq::qec::float_t> frame(mechanisms, 0.0);
    frame[column] = column % 2 == 0 ? 1.0 : 0.25;

    error_frame_probe lean(decoder_init::from_dem_chunks(spec, D), frame);
    error_frame_probe closed(decoder_init::from_dem_chunks_closed(spec, D),
                             frame);
    ASSERT_FALSE(lean.get_inputs().has_matrices());
    ASSERT_TRUE(lean.enqueue_syndrome(msyn)) << "column=" << column;
    ASSERT_TRUE(closed.enqueue_syndrome(msyn)) << "column=" << column;

    const auto *lean_obs = lean.get_obs_corrections();
    const auto *closed_obs = closed.get_obs_corrections();
    ASSERT_NE(lean_obs, nullptr);
    ASSERT_NE(closed_obs, nullptr);
    for (std::size_t o = 0; o < lean.get_num_observables(); ++o) {
      EXPECT_EQ(lean_obs[o], closed_obs[o])
          << "column=" << column << " observable=" << o;
      shots_flipping += lean_obs[o] != 0 ? 1 : 0;
    }
  } // end - for(column)

  // Otherwise every comparison above held vacuously.
  EXPECT_GT(shots_flipping, 0u);
}

// Streaming an error-frame decoder needs an observable mapping in either
// form, so a chunked map admits it.
TEST(ChunkedObservables, StreamingErrorFramesIsAdmittedForChunkedObservables) {
  using namespace cudaq::qec;
  decoder_init_probe probe(decoder_init::from_dem_chunks(rep5_chunks_spec(5)));
  const std::vector<std::size_t> layers{probe.get_syndrome_size()};
  EXPECT_NO_THROW(
      probe.initialize_streaming_layout(probe.get_syndrome_size(), layers));
}

// Setting round geometry is also used by batch sliding-window decoders and
// therefore does not require an observable mapping. The realtime path rejects
// the model only when it actually needs to project an error frame.
TEST(DecoderObservableProjection,
     NoObservableModelRejectsStreamingErrorFrames) {
  using namespace cudaq::qec;
  auto spec = rep5_chunks_spec(7);
  const auto sized = decoder_init::from_dem_chunks(spec);
  const auto detectors = sized.num_detectors();
  std::vector<std::vector<std::uint32_t>> identity(detectors);
  for (std::uint32_t row = 0; row < detectors; ++row)
    identity[row].assign(1, row);
  auto D =
      sparse_binary_matrix::from_nested_csr(detectors, detectors, identity);
  decoder_init_probe probe(
      decoder_init::from_dem_chunks(std::move(spec), std::move(D))
          .without_observables());
  ASSERT_FALSE(probe.get_inputs().has_observable_model());
  const std::vector<std::size_t> layers{0, probe.get_syndrome_size()};
  EXPECT_NO_THROW(
      probe.initialize_streaming_layout(probe.get_syndrome_size(), layers));
  EXPECT_THROW(probe.enqueue_syndrome(
                   std::vector<std::uint8_t>(probe.get_syndrome_size(), 0)),
               std::runtime_error);
}

TEST(DecoderObservableProjection, NoObservableModelRejectsDirectProjection) {
  using namespace cudaq::qec;
  decoder_init_probe probe(
      decoder_init::from_dem_chunks(rep5_chunks_spec(7)).without_observables());
  std::vector<cudaq::qec::float_t> errors(probe.get_block_size(), 0.0);
  std::vector<cudaq::qec::float_t> observables(1, 0.0);
  EXPECT_THROW(
      probe.project_errors_to_observables(errors.data(), observables.data(), 1),
      std::runtime_error);
}

// Type-level and answered before any handle exists, so these build none.
TEST(DecoderModelMatrices, UndeclaredNameNeedsEverySourceBuilt) {
  using namespace cudaq::qec;
  EXPECT_TRUE(decoder_needs_model_matrices("test_undeclared_decoder",
                                           decoder_model_source::dem_chunks));
  EXPECT_TRUE(decoder_needs_model_matrices("test_undeclared_decoder",
                                           decoder_model_source::stim_dem));
}

// A native reader whose matrices cost nothing declares nothing, and the
// default is right for it rather than merely safe: chromobius reads
// stim_dem() yet still wants its matrices.
TEST(DecoderModelMatrices, NativeReaderThatDeclaresNothingStillGetsMatrices) {
  using namespace cudaq::qec;
  EXPECT_TRUE(decoder_needs_model_matrices("chromobius",
                                           decoder_model_source::stim_dem));
}

TEST(DecoderModelMatrices, DeclaredSourceSkipsOnlyThatSourcesMatrices) {
  using namespace cudaq::qec;
  register_decoder_native_model_source("test_chunk_native_unit_decoder",
                                       decoder_model_source::dem_chunks);

  EXPECT_FALSE(decoder_needs_model_matrices("test_chunk_native_unit_decoder",
                                            decoder_model_source::dem_chunks));
  // One declaration names one source: it says nothing about the others.
  EXPECT_TRUE(decoder_needs_model_matrices("test_chunk_native_unit_decoder",
                                           decoder_model_source::stim_dem));
  EXPECT_TRUE(decoder_needs_model_matrices("test_other_unit_decoder",
                                           decoder_model_source::dem_chunks));
}

// Registering a decoder twice (a reloaded plugin) must not drop or duplicate
// what the earlier registration declared.
// A declaration may precede its decoder's registration, so an unregistered
// name must stay re-checkable and must answer the same either way.
TEST(DecoderModelMatrices, DeclarationBeforeRegistrationStillResolves) {
  using namespace cudaq::qec;
  // Registered by this file, so the reconciliation runs against a populated
  // decoder registry.
  register_decoder_native_model_source("observable_output_probe",
                                       decoder_model_source::dem_chunks);
  EXPECT_FALSE(decoder_needs_model_matrices("observable_output_probe",
                                            decoder_model_source::dem_chunks));

  // An unregistered name keeps its declaration and keeps answering.
  register_decoder_native_model_source("test_never_registered_decoder",
                                       decoder_model_source::dem_chunks);
  for (int attempt = 0; attempt < 3; ++attempt)
    EXPECT_FALSE(decoder_needs_model_matrices("test_never_registered_decoder",
                                              decoder_model_source::dem_chunks))
        << "attempt=" << attempt;
}

TEST(DecoderModelMatrices, DeclarationsAccumulateAndAreIdempotent) {
  using namespace cudaq::qec;
  register_decoder_native_model_source("test_multi_source_unit_decoder",
                                       decoder_model_source::dem_chunks);
  register_decoder_native_model_source("test_multi_source_unit_decoder",
                                       decoder_model_source::stim_dem);
  register_decoder_native_model_source("test_multi_source_unit_decoder",
                                       decoder_model_source::dem_chunks);

  EXPECT_FALSE(decoder_needs_model_matrices("test_multi_source_unit_decoder",
                                            decoder_model_source::dem_chunks));
  EXPECT_FALSE(decoder_needs_model_matrices("test_multi_source_unit_decoder",
                                            decoder_model_source::stim_dem));
  EXPECT_TRUE(decoder_needs_model_matrices("test_multi_source_unit_decoder",
                                           decoder_model_source::matrices));
}

TEST(DecoderOutputContract, OutputFormIsImmutablePerInstance) {
  auto H = cudaq::qec::sparse_binary_matrix::from_nested_csc(
      2, 2, std::vector<std::vector<std::uint32_t>>{{0}, {1}});
  auto O = cudaq::qec::sparse_binary_matrix::from_nested_csr(
      1, 2, std::vector<std::vector<std::uint32_t>>{{0}});
  auto decoder = cudaq::qec::get_decoder(
      "single_error_lut", cudaq::qec::decoder_init(std::move(H), std::move(O)),
      cudaq::qec::decode_result_type::observables);

  EXPECT_EQ(decoder->get_result_type(),
            cudaq::qec::decode_result_type::observables);
  EXPECT_EQ(decoder->get_auxiliary_result_type(),
            cudaq::qec::decoder_auxiliary_result_type::none);

  const std::vector<cudaq::qec::float_t> syndrome{1.0, 0.0};
  auto observables = decoder->decode(syndrome);
  EXPECT_EQ(observables.result, std::vector<cudaq::qec::float_t>({1.0}));

  auto error_decoder = cudaq::qec::get_decoder(
      "single_error_lut",
      cudaq::qec::decoder_init(
          cudaq::qec::sparse_binary_matrix::from_nested_csc(
              2, 2, std::vector<std::vector<std::uint32_t>>{{0}, {1}}),
          cudaq::qec::sparse_binary_matrix::from_nested_csr(
              1, 2, std::vector<std::vector<std::uint32_t>>{{0}})),
      {cudaq::qec::decode_result_type::errors});
  auto errors = error_decoder->decode(syndrome);
  EXPECT_EQ(errors.result, std::vector<cudaq::qec::float_t>({1.0, 0.0}));
}

TEST(DecoderOutputContract, AuxiliaryFlagsCombineIndependently) {
  using auxiliary = cudaq::qec::decoder_auxiliary_result_type;
  constexpr auto future_output = static_cast<auxiliary>(1u << 1);
  const cudaq::qec::decoder_output_request request{
      cudaq::qec::decode_result_type::observables,
      auxiliary::residual_detectors | future_output};

  EXPECT_TRUE(request.requests(auxiliary::residual_detectors));
  EXPECT_TRUE(request.requests(future_output));
  EXPECT_TRUE(request.requests(auxiliary::residual_detectors | future_output));
  EXPECT_FALSE(request.requests(auxiliary::none));
  EXPECT_TRUE(request.has_auxiliary_outputs());
  EXPECT_EQ(request.auxiliary & auxiliary::residual_detectors,
            auxiliary::residual_detectors);
  EXPECT_EQ(request.auxiliary & ~auxiliary::residual_detectors, future_output);
}

TEST(DecoderOutputContract, DecoderWithoutResidualOutputRejectsAuxiliary) {
  auto H = cudaq::qec::sparse_binary_matrix::from_nested_csc(
      2, 2, std::vector<std::vector<std::uint32_t>>{{0}, {1}});
  auto O = cudaq::qec::sparse_binary_matrix::from_nested_csr(
      1, 2, std::vector<std::vector<std::uint32_t>>{{0}});

  EXPECT_THROW(
      cudaq::qec::get_decoder(
          "single_error_lut",
          cudaq::qec::decoder_init(std::move(H), std::move(O)),
          cudaq::qec::decoder_output_request{
              cudaq::qec::decode_result_type::observables,
              cudaq::qec::decoder_auxiliary_result_type::residual_detectors}),
      std::invalid_argument);
}

TEST(DecoderOutputContract, ModelDataIsRejectedInCustomParameters) {
  auto H = cudaq::qec::sparse_binary_matrix::from_nested_csc(1, 1, {{0}});
  cudaqx::heterogeneous_map params;
  params.insert("O", cudaqx::tensor<std::uint8_t>({1, 1}));
  EXPECT_THROW(cudaq::qec::get_decoder("single_error_lut", H, params),
               std::runtime_error);
}

TEST(DecoderUtils, CovertHardToSoft) {
  std::vector<int> in = {1, 0, 1, 1};
  std::vector<float> out;
  std::vector<float> expected_out = {1.0, 0.0, 1.0, 1.0};

  cudaq::qec::convert_vec_hard_to_soft(in, out);
  ASSERT_EQ(out.size(), expected_out.size());
  for (int i = 0; i < out.size(); i++)
    ASSERT_EQ(out[i], expected_out[i]);

  expected_out = {0.9, 0.1, 0.9, 0.9};
  cudaq::qec::convert_vec_hard_to_soft(in, out, 0.9f, 0.1f);
  ASSERT_EQ(out.size(), expected_out.size());
  for (int i = 0; i < out.size(); i++)
    ASSERT_EQ(out[i], expected_out[i]);

  std::vector<std::vector<int>> in2 = {{1, 0}, {0, 1}};
  std::vector<std::vector<double>> out2;
  std::vector<std::vector<double>> expected_out2 = {{0.9, 0.1}, {0.1, 0.9}};
  cudaq::qec::convert_vec_hard_to_soft(in2, out2, 0.9, 0.1);
  for (int r = 0; r < out2.size(); r++) {
    ASSERT_EQ(out2.size(), expected_out2.size());
    for (int c = 0; c < out2.size(); c++)
      ASSERT_EQ(out2[r][c], expected_out2[r][c]);
  }
}

TEST(DecoderUtils, CovertSoftToHard) {
  std::vector<float> in = {0.6, 0.4, 0.7, 0.8};
  std::vector<bool> out;
  std::vector<bool> expected_out = {true, false, true, true};

  cudaq::qec::convert_vec_soft_to_hard(in, out);
  ASSERT_EQ(out.size(), expected_out.size());
  for (int i = 0; i < out.size(); i++)
    ASSERT_EQ(out[i], expected_out[i]);

  expected_out = {true, true, true, true};
  cudaq::qec::convert_vec_soft_to_hard(in, out, 0.4f);
  ASSERT_EQ(out.size(), expected_out.size());
  for (int i = 0; i < out.size(); i++)
    ASSERT_EQ(out[i], expected_out[i]);

  std::vector<float> boundary_in = {0.499f, 0.5f, 0.501f};
  std::vector<uint8_t> boundary_out;
  std::vector<uint8_t> expected_boundary_out = {0, 1, 1};
  cudaq::qec::convert_vec_soft_to_hard(boundary_in, boundary_out);
  ASSERT_EQ(boundary_out.size(), expected_boundary_out.size());
  for (int i = 0; i < boundary_out.size(); i++)
    ASSERT_EQ(boundary_out[i], expected_boundary_out[i]);

  std::vector<std::vector<double>> in2 = {{0.6, 0.4}, {0.7, 0.8}};
  std::vector<std::vector<int>> out2;
  std::vector<std::vector<int>> expected_out2 = {{1, 0}, {1, 1}};
  cudaq::qec::convert_vec_soft_to_hard(in2, out2);
  for (int r = 0; r < out2.size(); r++) {
    ASSERT_EQ(out2.size(), expected_out2.size());
    for (int c = 0; c < out2.size(); c++)
      ASSERT_EQ(out2[r][c], expected_out2[r][c]);
  }
}

TEST(DecoderUtils, ConvertSoftToHardScalar) {
  // Default threshold (0.5): the canonical >= contract.
  EXPECT_TRUE(cudaq::qec::convert_soft_to_hard(0.6f));
  EXPECT_FALSE(cudaq::qec::convert_soft_to_hard(0.4f));
  EXPECT_TRUE(cudaq::qec::convert_soft_to_hard(0.5f));
  EXPECT_FALSE(cudaq::qec::convert_soft_to_hard(0.499f));
  EXPECT_TRUE(cudaq::qec::convert_soft_to_hard(0.501f));

  // Double-precision input.
  EXPECT_TRUE(cudaq::qec::convert_soft_to_hard(0.5));
  EXPECT_FALSE(cudaq::qec::convert_soft_to_hard(0.499));

  // Custom threshold.
  EXPECT_TRUE(cudaq::qec::convert_soft_to_hard(0.4f, 0.4f));
  EXPECT_FALSE(cudaq::qec::convert_soft_to_hard(0.3f, 0.4f));

  // Usable in a constant-expression context.
  static_assert(cudaq::qec::convert_soft_to_hard(0.5f));
  static_assert(!cudaq::qec::convert_soft_to_hard(0.49f));
}

TEST(DecoderUtils, ConvertVecSoftToTensorHard) {
  // Generate a million random floats between 0 and 1 using mt19937
  std::mt19937_64 gen(13);
  std::uniform_real_distribution<> dis(0.0, 1.0);
  std::vector<double> in(1000000);
  for (int i = 0; i < in.size(); i++)
    in[i] = dis(gen);

  // Test the conversion to a tensor
  cudaqx::tensor<uint8_t> out_tensor;
  auto t0 = std::chrono::high_resolution_clock::now();
  cudaq::qec::convert_vec_soft_to_tensor_hard(in, out_tensor);
  auto t1 = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> diff = t1 - t0;
  std::cout << "Time taken for cudaqx::tensor: " << diff.count() * 1000.0
            << "ms" << std::endl;

  // Use the conversion to a vector as a baseline
  std::vector<uint8_t> out_vec(in.size());
  t0 = std::chrono::high_resolution_clock::now();
  cudaq::qec::convert_vec_soft_to_hard(in, out_vec);
  t1 = std::chrono::high_resolution_clock::now();
  diff = t1 - t0;
  std::cout << "Time taken for std::vector: " << diff.count() * 1000.0 << "ms"
            << std::endl;

  // Check the results are the same
  for (std::size_t i = 0; i < in.size(); i++)
    ASSERT_EQ(out_tensor.at({i}), out_vec[i]);
}

TEST(SampleDecoder, checkAPI) {
  using cudaq::qec::float_t;

  std::size_t block_size = 10;
  std::size_t syndrome_size = 4;
  cudaqx::tensor<uint8_t> H({syndrome_size, block_size});
  auto H_sparse = cudaq::qec::sparse_binary_matrix(H);
  auto d = cudaq::qec::decoder::get("sample_decoder", H_sparse);
  std::vector<float_t> syndromes(syndrome_size);
  auto dec_result = d->decode(syndromes);
  ASSERT_EQ(dec_result.result.size(), block_size);
  for (auto x : dec_result.result)
    ASSERT_EQ(x, 0.0f);

  // Async test
  dec_result = d->decode_async(syndromes).get();
  ASSERT_EQ(dec_result.result.size(), block_size);
  for (auto x : dec_result.result)
    ASSERT_EQ(x, 0.0f);

  // Test the move constructor and move assignment operator

  // Multi test
  auto dec_results = d->decode_batch({syndromes, syndromes});
  ASSERT_EQ(dec_results.size(), 2);
  for (auto &m : dec_results)
    for (auto x : m.result)
      ASSERT_EQ(x, 0.0f);
}

// A decoder that overrides only the single-argument decode_batch (i.e. every
// decoder written before the overload existed) must still work through the
// two-argument one, and must report no batch-level results.
TEST(SampleDecoder, BatchOptResultsDefaultsToEmpty) {
  constexpr std::size_t block_size = 10;
  constexpr std::size_t syndrome_size = 4;
  cudaqx::tensor<uint8_t> H({syndrome_size, block_size});
  auto d = cudaq::qec::decoder::get("sample_decoder", H);
  ASSERT_NE(d, nullptr);

  std::vector<cudaq::qec::float_t> syndromes(syndrome_size, 0.0);
  std::optional<cudaqx::heterogeneous_map> batch_opt_results;
  auto dec_results = d->decode_batch({syndromes, syndromes}, batch_opt_results);

  EXPECT_EQ(dec_results.size(), 2);
  EXPECT_FALSE(batch_opt_results.has_value());
  for (auto &m : dec_results)
    EXPECT_EQ(m.result.size(), block_size);

  // A stale value in the out-param must be cleared, not left for the caller to
  // mistake for decoder output.
  batch_opt_results = cudaqx::heterogeneous_map();
  batch_opt_results->insert("stale", 1);
  d->decode_batch({syndromes}, batch_opt_results);
  EXPECT_FALSE(batch_opt_results.has_value());
}

TEST(SampleDecoder, RealtimeApiAndDefaultGraphHooks) {
  // CUDAQ_QEC_DEBUG_DECODER enables the base decoder's printf logging paths.
  ScopedEnv debugEnv("CUDAQ_QEC_DEBUG_DECODER", "1");

  constexpr std::size_t block_size = 4;
  constexpr std::size_t syndrome_size = 2;
  cudaqx::tensor<uint8_t> H({syndrome_size, block_size});
  // The whole model up front: three observables, and a D mapping three
  // measurement bits onto the two detectors.
  auto decoder = cudaq::qec::decoder::get(
      "sample_decoder", cudaq::qec::decoder_init(
                            cudaq::qec::sparse_binary_matrix(H),
                            cudaq::qec::sparse_binary_matrix::from_nested_csr(
                                3, block_size, {{0}, {}, {2}}),
                            /*error_rates=*/{},
                            cudaq::qec::sparse_binary_matrix::from_nested_csr(
                                syndrome_size, 3, {{0, 1}, {2}})));
  ASSERT_NE(decoder, nullptr);

  // Plain decoders do not support graph dispatch, and their default graph
  // methods should be harmless no-ops.
  EXPECT_FALSE(decoder->supports_graph_dispatch());
  EXPECT_EQ(decoder->capture_decode_graph(), nullptr);
  decoder->release_decode_graph(nullptr);

  decoder->set_decoder_id(7);
  EXPECT_EQ(decoder->get_decoder_id(), 7u);

  // Both sizes come from the construction model; there is no reapplication
  // path, so they cannot be changed under a live decoder.
  EXPECT_EQ(decoder->get_num_msyn_per_decode(), 3u);
  EXPECT_EQ(decoder->get_num_observables(), 3u);

  // Three measurement bits fill the D buffer and trigger a decode.
  std::vector<uint8_t> msyn = {1, 0, 1};
  EXPECT_TRUE(decoder->enqueue_syndrome(msyn));
  auto *corrections = decoder->get_obs_corrections();
  ASSERT_NE(corrections, nullptr);
  EXPECT_EQ(corrections[0], 0u);

  decoder->clear_corrections();
  EXPECT_EQ(decoder->get_obs_corrections()[0], 0u);
  decoder->reset_decoder();

  // Longer input than the configured measurement buffer is rejected.
  EXPECT_FALSE(decoder->enqueue_syndrome(msyn.data(), msyn.size() + 1));
}

// An explicit summary is a phase boundary: later summaries must not repeat the
// warmup samples, and destruction must not emit the last phase a second time.
TEST(DecoderStats, ExplicitSummaryStartsFreshAggregate) {
  ScopedLogLevel scoped(cudaq::qec::detail::log_level::info);
  testing::internal::CaptureStdout();
  {
    cudaq::qec::decoder_stats stats;
    for (int phase = 0; phase < 2; ++phase) {
      stats.note_submit(/*first_of_shot=*/true);
      stats.note_decode_complete();
      stats.emit_summary();
    }
  }
  const auto log = testing::internal::GetCapturedStdout();

  const std::string expected = "stats_summary Decodes:1 ";
  std::size_t summaries = 0;
  for (std::size_t at = 0; (at = log.find(expected, at)) != std::string::npos;
       at += expected.size())
    ++summaries;
  EXPECT_EQ(summaries, 2u);
  EXPECT_EQ(log.find("stats_summary Decodes:2 "), std::string::npos);
}

// The summary's percentiles come from a fixed-size log-spaced histogram, so
// they are estimates while the count, mean, min and max stay exact. Feed a
// known ramp so the estimates can be held to a tolerance.
TEST(DecoderStats, LatencySeriesPercentilesTrackKnownDistribution) {
  cudaq::qec::latency_series series;
  EXPECT_EQ(series.count, 0u);
  // An empty series has nothing to report rather than a stale or garbage value.
  EXPECT_EQ(series.percentile_us(0.5), 0.0);

  // A single sample is reported exactly: the bucket it lands in is wider than
  // the value's own precision, so the estimate is clamped to the range seen.
  series.add(7.25);
  EXPECT_DOUBLE_EQ(series.percentile_us(0.5), 7.25);
  EXPECT_DOUBLE_EQ(series.percentile_us(0.99), 7.25);

  cudaq::qec::latency_series ramp;
  for (int us = 1; us <= 1000; us++)
    ramp.add(static_cast<double>(us));

  EXPECT_EQ(ramp.count, 1000u);
  EXPECT_DOUBLE_EQ(ramp.min_us, 1.0);
  EXPECT_DOUBLE_EQ(ramp.max_us, 1000.0);
  EXPECT_NEAR(ramp.average_us(), 500.5, 1e-9);

  // Bucket quantization is proportional to the value, so hold each estimate to
  // 5% of the exact percentile of the ramp.
  EXPECT_NEAR(ramp.percentile_us(0.50), 500.0, 25.0);
  EXPECT_NEAR(ramp.percentile_us(0.90), 900.0, 45.0);
  EXPECT_NEAR(ramp.percentile_us(0.99), 990.0, 49.5);

  // Percentiles are monotonic in the requested fraction and bounded by the
  // exact extremes, whatever the distribution.
  EXPECT_LE(ramp.min_us, ramp.percentile_us(0.50));
  EXPECT_LE(ramp.percentile_us(0.50), ramp.percentile_us(0.90));
  EXPECT_LE(ramp.percentile_us(0.90), ramp.percentile_us(0.99));
  EXPECT_LE(ramp.percentile_us(0.99), ramp.max_us);
}

// A heavy tail is what the percentiles exist to expose: a handful of slow
// samples must move p99 without dragging p50 along with them.
TEST(DecoderStats, LatencySeriesPercentilesSeparateTailFromBody) {
  // 2% slow, so the slow samples start below the 99th percentile rather than
  // straddling it.
  cudaq::qec::latency_series series;
  for (int i = 0; i < 980; i++)
    series.add(2.0);
  for (int i = 0; i < 20; i++)
    series.add(500.0);

  EXPECT_NEAR(series.percentile_us(0.50), 2.0, 0.1);
  EXPECT_NEAR(series.percentile_us(0.90), 2.0, 0.1);
  EXPECT_NEAR(series.percentile_us(0.99), 500.0, 25.0);
  EXPECT_DOUBLE_EQ(series.max_us, 500.0);
}

TEST(DecoderPlugins, SingleErrorLutExample_DecodesSingletonColumnSyndromes) {
  using cudaq::qec::float_t;

  constexpr std::size_t block_size = 3;
  constexpr std::size_t syndrome_size = 2;
  // | 1 1 0 |
  // | 0 1 1 | - single-bit columns are weight-1 syndrome patterns.
  std::vector<uint8_t> H_vec = {1, 1, 0, // row 0
                                0, 1, 1};
  cudaqx::tensor<uint8_t> H;
  H.copy(H_vec.data(), {syndrome_size, block_size});
  cudaqx::heterogeneous_map params;
  auto d = cudaq::qec::decoder::get("single_error_lut_example", H, params);

  std::vector<float_t> syndrome0 = {1.0f, 0.0f}; // column 0
  auto r0 = d->decode(syndrome0);
  ASSERT_TRUE(r0.converged);
  EXPECT_FLOAT_EQ(r0.result[0], 1.0f);
  EXPECT_FLOAT_EQ(r0.result[1], 0.0f);
  EXPECT_FLOAT_EQ(r0.result[2], 0.0f);

  std::vector<float_t> syndrome2 = {0.0f, 1.0f}; // column 2
  auto r2 = d->decode(syndrome2);
  ASSERT_TRUE(r2.converged);
  EXPECT_FLOAT_EQ(r2.result[0], 0.0f);
  EXPECT_FLOAT_EQ(r2.result[1], 0.0f);
  EXPECT_FLOAT_EQ(r2.result[2], 1.0f);

  std::vector<float_t> zero(syndrome_size, 0.0f);
  auto rz = d->decode(zero);
  ASSERT_TRUE(rz.converged);
}

TEST(SteaneLutDecoder, checkAPI) {
  using cudaq::qec::float_t;

  // Use Hx from the [7,1,3] Steane code from
  // https://en.wikipedia.org/wiki/Steane_code.
  std::size_t block_size = 7;
  std::size_t syndrome_size = 3;
  cudaqx::heterogeneous_map custom_args;

  std::vector<uint8_t> H_vec = {0, 0, 0, 1, 1, 1, 1,  // IIIXXXX
                                0, 1, 1, 0, 0, 1, 1,  // IXXIIXX
                                1, 0, 1, 0, 1, 0, 1}; // XIXIXIX
  cudaqx::tensor<uint8_t> H;
  H.copy(H_vec.data(), {syndrome_size, block_size});
  auto d = cudaq::qec::decoder::get("single_error_lut", H, custom_args);

  // Run decoding on all possible syndromes.
  const std::size_t num_syndromes_to_check = 1 << syndrome_size;
  bool convergeTrueFound = false;
  bool convergeFalseFound = false;
  assert(syndrome_size <= 64); // Assert due to "1 << bit" below.
  for (std::size_t syn_idx = 0; syn_idx < num_syndromes_to_check; syn_idx++) {
    // Construct a syndrome.
    std::vector<float_t> syndrome(syndrome_size, 0.0);
    for (int bit = 0; bit < syndrome_size; bit++)
      if (syn_idx & (1 << bit))
        syndrome[bit] = 1.0;

    // Perform decoding.
    auto dec_result = d->decode(syndrome);

    // Check results.
    ASSERT_EQ(dec_result.result.size(), block_size);
    const auto printResults = true;
    if (printResults) {
      std::string syndrome_str(syndrome_size, '0');
      for (std::size_t j = 0; j < syndrome_size; j++)
        if (syndrome[j] >= 0.5)
          syndrome_str[j] = '1';
      std::cout << "Syndrome " << syndrome_str
                << " returned: {converged: " << dec_result.converged
                << ", result: {";
      for (std::size_t j = 0; j < block_size; j++) {
        std::cout << dec_result.result[j];
        if (j < block_size - 1)
          std::cout << ",";
        else
          std::cout << "}}\n";
      }
    }
    convergeTrueFound |= dec_result.converged;
    convergeFalseFound |= !dec_result.converged;
  }
  ASSERT_TRUE(convergeTrueFound);
  ASSERT_FALSE(convergeFalseFound);

  std::vector<float_t> boundary_syndrome = {0.5, 0.0, 0.5};
  auto boundary_result = d->decode(boundary_syndrome);
  ASSERT_TRUE(boundary_result.converged);
  ASSERT_EQ(boundary_result.result.size(), block_size);
  EXPECT_EQ(boundary_result.result[4], 1.0);

  // Test opt_results functionality
  // Test case 1: Invalid result type
  cudaqx::heterogeneous_map invalid_args;
  cudaqx::heterogeneous_map invalid_opt_results;
  invalid_opt_results.insert("invalid_type", true);
  invalid_args.insert("opt_results", invalid_opt_results);

  EXPECT_THROW(
      {
        auto d2 = cudaq::qec::decoder::get("single_error_lut", H, invalid_args);
        std::vector<float_t> syndrome(syndrome_size, 0.0);
        d2->decode(syndrome);
      },
      std::runtime_error);

  // Test case 2: Valid result types
  cudaqx::heterogeneous_map valid_args;
  cudaqx::heterogeneous_map valid_opt_results;
  valid_opt_results.insert("error_probability", true);
  valid_opt_results.insert("syndrome_weight", true);
  valid_opt_results.insert("decoding_time", false);
  valid_args.insert("opt_results", valid_opt_results);
  valid_args.insert("lut_error_depth", 2);

  auto d3 = cudaq::qec::decoder::get("multi_error_lut", H, valid_args);
  std::vector<float_t> syndrome(syndrome_size, 0.0);
  // Set syndrome to 101
  syndrome[0] = 1.0;
  syndrome[2] = 1.0;
  auto result = d3->decode(syndrome);

  // Verify opt_results
  ASSERT_TRUE(result.opt_results.has_value());
  ASSERT_TRUE(result.opt_results->contains("error_probability"));
  ASSERT_TRUE(result.opt_results->contains("syndrome_weight"));
  ASSERT_FALSE(
      result.opt_results->contains("decoding_time")); // Was set to false

  // Test case 3: Multiple invalid result types
  cudaqx::heterogeneous_map multi_invalid_args;
  cudaqx::heterogeneous_map multi_invalid_opt_results;

  // Add multiple invalid types to trigger the comma separation logic
  multi_invalid_opt_results.insert("invalid_type1", true);
  multi_invalid_opt_results.insert("invalid_type2", false);
  multi_invalid_opt_results.insert("invalid_type3", 10);
  multi_invalid_args.insert("opt_results", multi_invalid_opt_results);

  // The error message should contain all three invalid types separated by
  // commas
  std::string expected_error =
      "Requested result types not available in LUT decoder: ";
  // Note: The exact order may vary depending on map iteration, but should
  // contain all types

  try {
    auto d4 =
        cudaq::qec::decoder::get("single_error_lut", H, multi_invalid_args);
    FAIL() << "Expected std::runtime_error to be thrown";
  } catch (const std::runtime_error &e) {
    std::string error_msg = e.what();

    // Verify the error message contains the expected prefix
    EXPECT_TRUE(error_msg.find(expected_error) != std::string::npos)
        << "Error message should contain expected prefix. Got: " << error_msg;

    // Verify all three invalid types are mentioned in the error
    EXPECT_TRUE(error_msg.find("invalid_type1") != std::string::npos)
        << "Error message should contain 'invalid_type1'. Got: " << error_msg;
    EXPECT_TRUE(error_msg.find("invalid_type2") != std::string::npos)
        << "Error message should contain 'invalid_type2'. Got: " << error_msg;
    EXPECT_TRUE(error_msg.find("invalid_type3") != std::string::npos)
        << "Error message should contain 'invalid_type3'. Got: " << error_msg;

    // Verify that commas are used to separate the types (testing lines 57-59)
    // Count comma occurrences - should be 2 for 3 items
    std::size_t comma_count = 0;
    std::size_t pos = 0;
    while ((pos = error_msg.find(", ", pos)) != std::string::npos) {
      comma_count++;
      pos += 2;
    }
    EXPECT_EQ(comma_count, 2)
        << "Expected 2 commas for 3 invalid types. Got: " << comma_count
        << " in message: " << error_msg;
  }

  // Test case 4: Test decoding_time=true in lut.cpp
  cudaqx::heterogeneous_map decoding_time_args;
  cudaqx::heterogeneous_map decoding_time_opt_results;
  decoding_time_opt_results.insert("decoding_time", true);
  decoding_time_args.insert("opt_results", decoding_time_opt_results);

  auto d4 = cudaq::qec::decoder::get("single_error_lut", H, decoding_time_args);
  std::vector<float_t> syndrome_dt(syndrome_size, 0.0);
  // Set syndrome to 101
  syndrome_dt[0] = 1.0;
  syndrome_dt[2] = 1.0;
  auto result_dt = d4->decode(syndrome_dt);

  // Verify opt_results contains decoding_time
  ASSERT_TRUE(result_dt.opt_results.has_value());
  ASSERT_TRUE(result_dt.opt_results->contains("decoding_time"));
  // Verify the decoding_time value is the expected 0.0
  ASSERT_GT(result_dt.opt_results->get<double>("decoding_time"), 0.0);
}

void check_pcm_equality(const cudaqx::tensor<uint8_t> &a,
                        const cudaqx::tensor<uint8_t> &b,
                        bool use_assert = true) {
  if (a.rank() != 2 || b.rank() != 2) {
    throw std::runtime_error("PCM must be a 2D tensor");
  }
  ASSERT_EQ(a.shape(), b.shape());
  auto num_rows = a.shape()[0];
  auto num_cols = a.shape()[1];
  for (std::size_t r = 0; r < num_rows; ++r) {
    for (std::size_t c = 0; c < num_cols; ++c) {
      if (a.at({r, c}) != b.at({r, c})) {
        if (use_assert)
          ASSERT_EQ(a.at({r, c}), b.at({r, c}))
              << "a.at({" << r << ", " << c << "}) = " << a.at({r, c})
              << ", b.at({" << r << ", " << c << "}) = " << b.at({r, c})
              << "\n";
        else
          EXPECT_EQ(a.at({r, c}), b.at({r, c}))
              << "a.at({" << r << ", " << c << "}) = " << a.at({r, c})
              << ", b.at({" << r << ", " << c << "}) = " << b.at({r, c})
              << "\n";
      }
    }
  }
}

/// This is a parameterized helper function that tests the sliding window
/// decoder by comparing the results of the global decoder and the windowed
/// decoder. The global decoder uses a single decoder for the entire block,
/// while the windowed decoder uses a sliding window of decoders.
/// @param run_batched Whether to run the decoder in batched mode.
/// @param n_rounds The number of rounds in the block.
/// @param n_errs_per_round The number of error mechanisms per round.
/// @param n_syndromes_per_round The number of syndromes per round.
/// @param window_size The size of the sliding window (in rounds).
/// @param step_size The step size for the sliding window (in rounds).
void SlidingWindowDecoderTest(bool run_batched, std::size_t n_rounds,
                              std::size_t n_errs_per_round,
                              std::size_t n_syndromes_per_round,
                              std::size_t window_size, std::size_t step_size) {
  std::size_t n_cols = n_rounds * n_errs_per_round;
  std::size_t n_rows = n_rounds * n_syndromes_per_round;
  std::size_t weight = 3;

  cudaqx::tensor<uint8_t> pcm = cudaq::qec::generate_random_pcm(
      n_rounds, n_errs_per_round, n_syndromes_per_round, weight,
      std::mt19937_64(13));
  ASSERT_EQ(pcm.shape()[0], n_rows);
  ASSERT_EQ(pcm.shape()[1], n_cols);
  std::vector<double> weights(n_cols, 0.01);
  auto [simplified_pcm, simplified_weights] =
      cudaq::qec::simplify_pcm(pcm, weights, n_syndromes_per_round);
  ASSERT_TRUE(cudaq::qec::pcm_is_sorted(simplified_pcm, n_syndromes_per_round));

  const std::size_t commit_size = window_size - step_size;
  const std::size_t n_windows = (n_rounds - window_size) / step_size + 1;
  const std::size_t num_syndromes_per_window =
      window_size * n_syndromes_per_round;

  const std::string inner_decoder_name = "single_error_lut";
  cudaqx::heterogeneous_map sliding_window_params;
  sliding_window_params.insert("window_size", window_size);
  sliding_window_params.insert("step_size", step_size);
  sliding_window_params.insert("num_syndromes_per_round",
                               n_syndromes_per_round);
  sliding_window_params.insert("inner_decoder_name", inner_decoder_name);

  cudaqx::heterogeneous_map inner_decoder_params;
  sliding_window_params.insert("inner_decoder_params", inner_decoder_params);

  auto sliding_H = cudaq::qec::sparse_binary_matrix(simplified_pcm);
  auto sliding_O = cudaq::qec::sparse_binary_matrix::from_csr(
      0, sliding_H.num_cols(), {0}, {});
  auto sliding_window_decoder = cudaq::qec::decoder::get(
      "sliding_window",
      cudaq::qec::decoder_init(std::move(sliding_H), std::move(sliding_O),
                               simplified_weights),
      sliding_window_params);

  // Create some random syndromes.
  const int num_syndromes = 1000;
  std::vector<std::vector<cudaq::qec::float_t>> syndromes(num_syndromes);

  // Set a fixed number of error mechanisms to be non-zero. Since we are using
  // "single_error_lut", let's only set 1 error mechanism for now.
  const int num_error_mechanisms_to_set = 1;
  std::uniform_int_distribution<uint32_t> dist(0, n_cols - 1);
  std::mt19937_64 rng(13);
  for (std::size_t i = 0; i < num_syndromes; ++i) {
    syndromes[i] = std::vector<cudaq::qec::float_t>(n_rows, 0.0);
    for (int e = 0; e < num_error_mechanisms_to_set; ++e) {
      auto col = dist(rng);
      // printf("For syndrome %zu, setting error mechanism %d at column %u\n",
      // i, e, col);
      for (std::size_t r = 0; r < n_rows; ++r)
        syndromes[i][r] = pcm.at({r, col});
      // syndromes[i].dump_bits();
    }
  }

  // First decode the syndromes using a global decoder.
  std::vector<std::vector<uint8_t>> global_decoded_results(num_syndromes);
  auto t0 = std::chrono::high_resolution_clock::now();
  {
    printf("Generating global_decoder with PCM dims %zu x %zu\n",
           pcm.shape()[0], pcm.shape()[1]);
    auto global_decoder = cudaq::qec::decoder::get(
        inner_decoder_name, simplified_pcm, inner_decoder_params);
    printf("Done\n");
    if (run_batched) {
      auto dec_results = global_decoder->decode_batch(syndromes);
      for (std::size_t i = 0; i < num_syndromes; ++i) {
        ASSERT_TRUE(dec_results[i].converged);
        cudaq::qec::convert_vec_soft_to_hard(dec_results[i].result,
                                             global_decoded_results[i]);
      }
    } else {
      for (std::size_t i = 0; i < num_syndromes; ++i) {
        // printf("Decoding syndrome %zu\n", i);
        // syndromes[i].dump_bits();
        auto d = global_decoder->decode(syndromes[i]);
        ASSERT_TRUE(d.converged);
        ASSERT_GT(d.result.size(), 0);
        cudaq::qec::convert_vec_soft_to_hard(d.result,
                                             global_decoded_results[i]);
      }
    }
  }
  auto t1 = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> duration_global = t1 - t0;
  printf("Global decoder time: %.3f ms, or %.3f us per syndrome\n",
         duration_global.count() * 1000,
         duration_global.count() * 1000 / num_syndromes);

  // Now decode each syndrome using a windowed approach.
  std::vector<std::vector<uint8_t>> windowed_decoded_results(num_syndromes);
  auto t2 = std::chrono::high_resolution_clock::now();
  if (run_batched) {
    printf("Running batched decoding\n");
    auto dec_results = sliding_window_decoder->decode_batch(syndromes);
    ASSERT_EQ(dec_results.size(), num_syndromes);
    for (std::size_t i = 0; i < num_syndromes; ++i) {
      ASSERT_GT(dec_results[i].result.size(), 0);
      ASSERT_TRUE(dec_results[i].converged);
      cudaq::qec::convert_vec_soft_to_hard(dec_results[i].result,
                                           windowed_decoded_results[i]);
    }
  } else {
    for (std::size_t i = 0; i < num_syndromes; ++i) {
      // printf(" ------ Decoding syndrome %zu ------ \n", i);
      auto decoded_result = sliding_window_decoder->decode(syndromes[i]);
      ASSERT_GT(decoded_result.result.size(), 0);
      ASSERT_TRUE(decoded_result.converged);
      cudaq::qec::convert_vec_soft_to_hard(decoded_result.result,
                                           windowed_decoded_results[i]);
    }
  }
  auto t3 = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> duration_windowed = t3 - t2;
  printf("Windowed decoder time: %.3f ms, or %.3f us per syndrome\n",
         duration_windowed.count() * 1000,
         duration_windowed.count() * 1000 / num_syndromes);

  // Check that the global and windowed decoders agree.
  auto print_as_bits = [](const std::vector<uint8_t> &v) {
    std::string s;
    s.reserve(v.size());
    for (auto r : v)
      s += (r == 0) ? '.' : '1';
    return s;
  };
  for (std::size_t i = 0; i < num_syndromes; ++i) {
    bool decoder_agreement =
        global_decoded_results[i] == windowed_decoded_results[i];
    EXPECT_EQ(decoder_agreement, true)
        << "Comparison failed for syndrome " << i;
    if (!decoder_agreement) {
      printf("Global   decoder result: %s\n",
             print_as_bits(global_decoded_results[i]).c_str());
      printf("Windowed decoder result: %s\n",
             print_as_bits(windowed_decoded_results[i]).c_str());
    }
  }
}

TEST(SlidingWindowDecoder, SlidingWindowDecoderTestNonBatchedStepSize1) {
  SlidingWindowDecoderTest(false, /*n_rounds=*/8, /*n_errs_per_round=*/30,
                           /*n_syndromes_per_round=*/10, /*window_size=*/3,
                           /*step_size=*/1);
}

TEST(SlidingWindowDecoder, SlidingWindowDecoderTestBatchedStepSize1) {
  SlidingWindowDecoderTest(true, /*n_rounds=*/8, /*n_errs_per_round=*/30,
                           /*n_syndromes_per_round=*/10, /*window_size=*/3,
                           /*step_size=*/1);
}

TEST(SlidingWindowDecoder, SlidingWindowDecoderTestNonBatchedStepSize2) {
  SlidingWindowDecoderTest(false, /*n_rounds=*/13, /*n_errs_per_round=*/30,
                           /*n_syndromes_per_round=*/10, /*window_size=*/3,
                           /*step_size=*/2);
}

TEST(SlidingWindowDecoder, SlidingWindowDecoderTestBatchedStepSize2) {
  SlidingWindowDecoderTest(true, /*n_rounds=*/13, /*n_errs_per_round=*/30,
                           /*n_syndromes_per_round=*/10, /*window_size=*/3,
                           /*step_size=*/2);
}

TEST(SlidingWindowDecoder, EmptyBatchReturnsNoResults) {
  const std::size_t n_rounds = 3;
  const std::size_t n_errs_per_round = 4;
  const std::size_t n_syndromes_per_round = 3;
  auto pcm = cudaq::qec::generate_random_pcm(
      n_rounds, n_errs_per_round, n_syndromes_per_round, /*weight=*/2,
      std::mt19937_64(1234));
  pcm = cudaq::qec::sort_pcm_columns(pcm, n_syndromes_per_round);

  cudaqx::heterogeneous_map params;
  params.insert("window_size", std::size_t{2});
  params.insert("step_size", std::size_t{1});
  params.insert("num_syndromes_per_round", n_syndromes_per_round);
  params.insert("inner_decoder_name", std::string("single_error_lut"));
  params.insert("inner_decoder_params", cudaqx::heterogeneous_map{});

  auto H = cudaq::qec::sparse_binary_matrix(pcm);
  auto O = cudaq::qec::sparse_binary_matrix::from_csr(0, H.num_cols(), {0}, {});
  auto decoder = cudaq::qec::decoder::get(
      "sliding_window",
      cudaq::qec::decoder_init(std::move(H), std::move(O),
                               std::vector<double>(pcm.shape()[1], 0.1)),
      params);
  ASSERT_NE(decoder, nullptr);
  EXPECT_TRUE(decoder->decode_batch({}).empty());
}

TEST(SlidingWindowDecoder, PerRoundStreamingUsesRollingWindowUnwrap) {
  const std::size_t n_rounds = 4;
  const std::size_t n_errs_per_round = 3;
  const std::size_t n_syndromes_per_round = 2;
  auto pcm = cudaq::qec::generate_random_pcm(
      n_rounds, n_errs_per_round, n_syndromes_per_round, /*weight=*/1,
      std::mt19937_64(2026));
  pcm = cudaq::qec::sort_pcm_columns(pcm, n_syndromes_per_round);

  cudaqx::heterogeneous_map params;
  params.insert("window_size", std::size_t{2});
  params.insert("step_size", std::size_t{1});
  params.insert("num_syndromes_per_round", n_syndromes_per_round);
  params.insert("inner_decoder_name", std::string("single_error_lut"));
  params.insert("inner_decoder_params", cudaqx::heterogeneous_map{});

  auto H = cudaq::qec::sparse_binary_matrix(pcm);
  auto O = cudaq::qec::sparse_binary_matrix::from_csr(0, H.num_cols(), {0}, {});
  auto decoder = cudaq::qec::decoder::get(
      "sliding_window",
      cudaq::qec::decoder_init(std::move(H), std::move(O),
                               std::vector<double>(pcm.shape()[1], 0.1)),
      params);
  ASSERT_NE(decoder, nullptr);

  cudaq::qec::decoder_result last_result;
  for (std::size_t r = 0; r < n_rounds; ++r) {
    std::vector<cudaq::qec::float_t> round(n_syndromes_per_round, 0.0);
    last_result = decoder->decode(round);
  }

  // The result is empty until the final streaming round completes all windows.
  EXPECT_TRUE(last_result.converged);
  EXPECT_EQ(last_result.result.size(), pcm.shape()[1]);
}

// H-only sliding-window model with uniform error rates, as a decoder_init.
static cudaq::qec::decoder_init
sliding_window_init(const cudaqx::tensor<uint8_t> &pcm) {
  auto H = cudaq::qec::sparse_binary_matrix(pcm);
  auto O = cudaq::qec::sparse_binary_matrix::from_csr(0, H.num_cols(), {0}, {});
  return cudaq::qec::decoder_init(std::move(H), std::move(O),
                                  std::vector<double>(pcm.shape()[1], 0.1));
}

TEST(SlidingWindowDecoder, EmptyWindowThrowsInvalidArgument) {
  // A single error column spanning rounds 0 and 1: with window_size = 1,
  // step_size = 1 and no straddling, the first window contains no columns.
  cudaqx::tensor<uint8_t> pcm({2, 1});
  pcm.at({0, 0}) = 1;
  pcm.at({1, 0}) = 1;

  cudaqx::heterogeneous_map params;
  params.insert("window_size", std::size_t{1});
  params.insert("step_size", std::size_t{1});
  params.insert("num_syndromes_per_round", std::size_t{1});
  params.insert("straddle_start_round", false);
  params.insert("straddle_end_round", false);
  params.insert("inner_decoder_name", std::string("multi_error_lut"));

  EXPECT_THROW(cudaq::qec::decoder::get("sliding_window",
                                        sliding_window_init(pcm), params),
               std::invalid_argument);
}

TEST(SlidingWindowDecoder, ForwardsCancellationTokenToInnerDecoders) {
  const std::size_t n_rounds = 4;
  const std::size_t n_errs_per_round = 3;
  const std::size_t n_syndromes_per_round = 2;
  auto pcm = cudaq::qec::generate_random_pcm(
      n_rounds, n_errs_per_round, n_syndromes_per_round, /*weight=*/1,
      std::mt19937_64(2026));
  pcm = cudaq::qec::sort_pcm_columns(pcm, n_syndromes_per_round);

  cudaqx::heterogeneous_map params;
  params.insert("window_size", std::size_t{2});
  params.insert("step_size", std::size_t{1});
  params.insert("num_syndromes_per_round", n_syndromes_per_round);
  params.insert("inner_decoder_name",
                std::string("cancellation_probe_decoder"));
  params.insert("inner_decoder_params", cudaqx::heterogeneous_map{});

  auto decoder = cudaq::qec::decoder::get("sliding_window",
                                          sliding_window_init(pcm), params);
  ASSERT_NE(decoder, nullptr);

  const std::vector<std::vector<cudaq::qec::float_t>> block(
      2, std::vector<cudaq::qec::float_t>(pcm.shape()[0], 0.0));
  cudaq::qec::cancellation_source src;
  src.request_soft_stop();

  // Whole-block batch path: the token reaches every window's inner decoder
  // unchanged, so a soft stop abandons the batch (std::nullopt), while inner
  // decoders that poll for hard stops only still return converged answers.
  EXPECT_FALSE(decoder->decode_batch(block, src.get_token()).has_value());
  cudaqx::heterogeneous_map hard_inner_params;
  hard_inner_params.insert("stop_level", std::string("hard"));
  params.insert("inner_decoder_params", hard_inner_params);
  auto hard_decoder = cudaq::qec::decoder::get(
      "sliding_window", sliding_window_init(pcm), params);
  ASSERT_NE(hard_decoder, nullptr);
  auto results = hard_decoder->decode_batch(block, src.get_token());
  ASSERT_TRUE(results.has_value());
  ASSERT_EQ(results->size(), block.size());
  for (const auto &r : *results)
    EXPECT_TRUE(r.converged);

  // Per-round streaming path through decode(syndrome, tok): round 0 is only
  // buffered (not ready), round 1 completes the first window, which the
  // stopped inner decoder abandons.
  const std::vector<cudaq::qec::float_t> round(n_syndromes_per_round, 0.0);
  auto r0 = decoder->decode(round, src.get_token());
  ASSERT_TRUE(r0.has_value());
  EXPECT_TRUE(r0->result.empty());
  EXPECT_FALSE(decoder->decode(round, src.get_token()).has_value());
}

TEST(SlidingWindowDecoder,
     MidStreamStopAbandonsEntireResultDespiteEarlierWindowConverging) {
  // Windows aren't independent: sliding_window backs a window's committed
  // corrections out of the next window's syndrome, so a later window's
  // abandonment must abandon the whole streamed result even when an earlier
  // window already converged. This is distinct from -- and not covered by --
  // ForwardsCancellationTokenToInnerDecoders above, which only ever starts
  // with the stop already requested.
  const std::size_t n_rounds = 4;
  const std::size_t n_errs_per_round = 3;
  const std::size_t n_syndromes_per_round = 2;
  auto pcm = cudaq::qec::generate_random_pcm(
      n_rounds, n_errs_per_round, n_syndromes_per_round, /*weight=*/1,
      std::mt19937_64(2026));
  pcm = cudaq::qec::sort_pcm_columns(pcm, n_syndromes_per_round);

  cudaqx::heterogeneous_map params;
  params.insert("window_size", std::size_t{2});
  params.insert("step_size", std::size_t{1});
  params.insert("num_syndromes_per_round", n_syndromes_per_round);
  params.insert("inner_decoder_name",
                std::string("cancellation_probe_decoder"));
  params.insert("inner_decoder_params", cudaqx::heterogeneous_map{});

  // Baseline: cancellation_probe_decoder converges whenever its token isn't
  // stopped, regardless of syndrome content, so an entirely uncancelled
  // stream is proof of what window 0 alone looks like when it runs against
  // an unstopped token -- exactly the state it will be in below, before the
  // stop is requested.
  {
    auto baseline = cudaq::qec::decoder::get("sliding_window",
                                             sliding_window_init(pcm), params);
    ASSERT_NE(baseline, nullptr);
    std::optional<cudaq::qec::decoder_result> last;
    for (std::size_t r = 0; r < n_rounds; ++r) {
      std::vector<cudaq::qec::float_t> round(n_syndromes_per_round, 0.0);
      last = baseline->decode(round, cudaq::qec::cancellation_token{});
    }
    ASSERT_TRUE(last.has_value());
    EXPECT_TRUE(last->converged);
  }

  auto decoder = cudaq::qec::decoder::get("sliding_window",
                                          sliding_window_init(pcm), params);
  ASSERT_NE(decoder, nullptr);
  cudaq::qec::cancellation_source src;

  // Feed rounds 0-1: window 0 (rounds 0-1) completes and is decoded against
  // an unstopped token, so it converges exactly as in the baseline above.
  // The stream has no final answer yet, so both calls report a not-ready
  // (empty) result, not abandonment.
  const std::vector<cudaq::qec::float_t> round(n_syndromes_per_round, 0.0);
  for (std::size_t r = 0; r < 2; ++r) {
    auto res = decoder->decode(round, src.get_token());
    ASSERT_TRUE(res.has_value());
    EXPECT_TRUE(res->result.empty());
  }

  // Only now, after window 0's inner decode has already succeeded, request
  // the stop that will abandon window 1.
  src.request_soft_stop();

  // Window 0's real, converged progress is discarded along with the rest of
  // the stream: the call that abandons window 1 reports std::nullopt, not a
  // converged == false decoder_result carrying window 0's committed bits.
  EXPECT_FALSE(decoder->decode(round, src.get_token()).has_value());
}

TEST(SlidingWindowDecoder, AbandonedStreamDoesNotLeakIntoNextBlock) {
  const std::size_t n_rounds = 4;
  const std::size_t n_errs_per_round = 3;
  const std::size_t n_syndromes_per_round = 2;
  auto pcm = cudaq::qec::generate_random_pcm(
      n_rounds, n_errs_per_round, n_syndromes_per_round, /*weight=*/1,
      std::mt19937_64(2026));
  pcm = cudaq::qec::sort_pcm_columns(pcm, n_syndromes_per_round);

  cudaqx::heterogeneous_map params;
  params.insert("window_size", std::size_t{2});
  params.insert("step_size", std::size_t{1});
  params.insert("num_syndromes_per_round", n_syndromes_per_round);
  params.insert("inner_decoder_name",
                std::string("cancellation_probe_decoder"));
  params.insert("inner_decoder_params", cudaqx::heterogeneous_map{});

  auto decoder = cudaq::qec::decoder::get("sliding_window",
                                          sliding_window_init(pcm), params);
  ASSERT_NE(decoder, nullptr);
  const std::vector<cudaq::qec::float_t> round(n_syndromes_per_round, 0.0);

  // A clean block with a fresh token: not ready until the final round, then
  // converged.
  auto feed_clean_block = [&]() {
    cudaq::qec::cancellation_source fresh;
    std::optional<cudaq::qec::decoder_result> last;
    for (std::size_t r = 0; r < n_rounds; ++r) {
      last = decoder->decode(round, fresh.get_token());
      ASSERT_TRUE(last.has_value());
      if (r + 1 < n_rounds)
        EXPECT_TRUE(last->result.empty());
    }
    EXPECT_TRUE(last->converged);
    EXPECT_EQ(last->result.size(), pcm.shape()[1]);
  };

  // Block A: two rounds under a hard stop. Window 0 is abandoned and the
  // partial block is dropped with it.
  cudaq::qec::cancellation_source src;
  src.request_hard_stop();
  auto r0 = decoder->decode(round, src.get_token());
  ASSERT_TRUE(r0.has_value());
  EXPECT_TRUE(r0->result.empty());
  EXPECT_FALSE(decoder->decode(round, src.get_token()).has_value());

  // Block B: a fresh block decodes as if block A never happened.
  feed_clean_block();

  // An explicit reset also drops a partial block.
  EXPECT_TRUE(decoder->decode(round).result.empty());
  decoder->reset_decoder();
  feed_clean_block();
}

TEST(AsyncDecoderResultTest, MoveConstructorTransfersFuture) {
  std::promise<cudaq::qec::decoder_result> promise;
  std::future<cudaq::qec::decoder_result> future = promise.get_future();

  cudaq::qec::async_decoder_result original(std::move(future));
  EXPECT_TRUE(original.fut.valid());

  cudaq::qec::async_decoder_result moved(std::move(original));
  EXPECT_TRUE(moved.fut.valid());
  EXPECT_FALSE(original.fut.valid());
}

TEST(AsyncDecoderResultTest, MoveAssignmentTransfersFuture) {
  std::promise<cudaq::qec::decoder_result> promise;
  std::future<cudaq::qec::decoder_result> future = promise.get_future();

  cudaq::qec::async_decoder_result first(std::move(future));
  cudaq::qec::async_decoder_result second = std::move(first);

  EXPECT_TRUE(second.fut.valid());
  EXPECT_FALSE(first.fut.valid());
}

TEST(AsyncDecoderResultTest, ReadyMethod) {
  std::promise<cudaq::qec::decoder_result> promise;
  std::future<cudaq::qec::decoder_result> future = promise.get_future();

  cudaq::qec::async_decoder_result async_result(std::move(future));

  // Initially, the result should not be ready
  EXPECT_FALSE(async_result.ready());

  // Set the promise value to make the future ready
  cudaq::qec::decoder_result result;
  result.converged = true;
  result.result = {0.1f, 0.2f, 0.3f};
  promise.set_value(result);

  // Now the result should be ready
  EXPECT_TRUE(async_result.ready());

  // We can now get the result without blocking
  auto retrieved_result = async_result.get();
  EXPECT_TRUE(retrieved_result.converged);
  EXPECT_EQ(retrieved_result.result.size(), 3);
  EXPECT_FLOAT_EQ(retrieved_result.result[0], 0.1f);
  EXPECT_FLOAT_EQ(retrieved_result.result[1], 0.2f);
  EXPECT_FLOAT_EQ(retrieved_result.result[2], 0.3f);
}

TEST(AsyncDecoderResultTest, ReadyMethodWithException) {
  std::promise<cudaq::qec::decoder_result> promise;
  std::future<cudaq::qec::decoder_result> future = promise.get_future();

  cudaq::qec::async_decoder_result async_result(std::move(future));

  // Initially, the result should not be ready
  EXPECT_FALSE(async_result.ready());

  // Set an exception to make the future ready with an error
  promise.set_exception(
      std::make_exception_ptr(std::runtime_error("Test error")));

  // The future should be ready even though it contains an exception
  EXPECT_TRUE(async_result.ready());

  // Attempting to get the result should throw the exception
  EXPECT_THROW(async_result.get(), std::runtime_error);
}

TEST(DecoderResultTest, DefaultConstructor) {
  cudaq::qec::decoder_result result;
  EXPECT_FALSE(result.converged);
  EXPECT_TRUE(result.result.empty());
  EXPECT_FALSE(result.opt_results.has_value());
}

TEST(DecoderResultTest, OptResultsAssignment) {
  cudaq::qec::decoder_result result;
  cudaqx::heterogeneous_map opt_map;
  opt_map.insert("test_key", 42);
  result.opt_results = opt_map;

  EXPECT_TRUE(result.opt_results.has_value());
  EXPECT_EQ(result.opt_results->get<int>("test_key"), 42);
}

TEST(DecoderResultTest, EqualityOperator) {
  cudaq::qec::decoder_result result1;
  cudaq::qec::decoder_result result2;

  // Test equality with no opt_results
  EXPECT_TRUE(result1 == result2);

  // Test inequality when one has opt_results
  cudaqx::heterogeneous_map opt_map;
  opt_map.insert("test_key", 42);
  result1.opt_results = opt_map;
  EXPECT_FALSE(result1 == result2);

  // Test inequality when both have opt_results (even if same)
  result2.opt_results = opt_map;
  EXPECT_FALSE(result1 == result2);
}

TEST(DecoderResultTest, EqualityOperatorConvergedAndResult) {
  cudaq::qec::decoder_result result1;
  cudaq::qec::decoder_result result2;

  // Test inequality when converged field is different
  result1.converged = true;
  result2.converged = false;
  EXPECT_FALSE(result1 == result2);
  EXPECT_TRUE(result1 != result2);

  // Reset converged fields to be the same
  result1.converged = false;
  result2.converged = false;
  EXPECT_TRUE(result1 == result2);

  // Test inequality when result vector is different
  result1.result = {0.1f, 0.2f, 0.3f};
  result2.result = {0.4f, 0.5f, 0.6f};
  EXPECT_FALSE(result1 == result2);
  EXPECT_TRUE(result1 != result2);

  // Test inequality when result vector sizes are different
  result1.result = {0.1f, 0.2f};
  result2.result = {0.1f, 0.2f, 0.3f};
  EXPECT_FALSE(result1 == result2);
  EXPECT_TRUE(result1 != result2);

  // Test equality when both converged and result are the same
  result1.converged = true;
  result1.result = {0.1f, 0.2f, 0.3f};
  result2.converged = true;
  result2.result = {0.1f, 0.2f, 0.3f};
  EXPECT_TRUE(result1 == result2);
  EXPECT_FALSE(result1 != result2);
}

TEST(DecoderTest, GetWithoutOptionsSetsBlockAndSyndromeSize) {
  std::size_t block_size = 15;
  std::size_t syndrome_size = 8;

  // Create a parity check matrix H with specific dimensions
  cudaqx::tensor<uint8_t> H({syndrome_size, block_size});

  // Initialize the tensor with some test data
  for (std::size_t i = 0; i < syndrome_size; ++i) {
    for (std::size_t j = 0; j < block_size; ++j) {
      H.at({i, j}) = (i + j) % 2;
    }
  }

  // Create a decoder instance
  auto H_sparse = cudaq::qec::sparse_binary_matrix(H);
  auto decoder = cudaq::qec::decoder::get("sample_decoder", H_sparse);
  ASSERT_NE(decoder, nullptr);

  // Test get_block_size() returns the correct block size
  EXPECT_EQ(decoder->get_block_size(), block_size);

  // Test get_syndrome_size() returns the correct syndrome size
  EXPECT_EQ(decoder->get_syndrome_size(), syndrome_size);

  // Test with different dimensions
  std::size_t new_block_size = 20;
  std::size_t new_syndrome_size = 12;
  cudaqx::tensor<uint8_t> H2({new_syndrome_size, new_block_size});

  auto H_sparse2 = cudaq::qec::sparse_binary_matrix(H2);
  auto decoder2 = cudaq::qec::decoder::get("sample_decoder", H_sparse2);
  ASSERT_NE(decoder2, nullptr);

  EXPECT_EQ(decoder2->get_block_size(), new_block_size);
  EXPECT_EQ(decoder2->get_syndrome_size(), new_syndrome_size);
}

TEST(StimDemGetDecoder, ConstructsLutDecoderFromStimDemText) {
  const std::string dem_text = R"(error(0.1) D0 L0
error(0.1) D1 L0
error(0.05) D0 D1
)";

  auto d = cudaq::qec::get_decoder("single_error_lut", dem_text);
  ASSERT_NE(d, nullptr);
  EXPECT_EQ(d->get_syndrome_size(), 2u);
  EXPECT_EQ(d->get_block_size(), 3u);

  struct Case {
    std::vector<cudaq::qec::float_t> syndrome;
    std::vector<cudaq::qec::float_t> expected;
  };
  const std::vector<Case> cases = {
      {{0.0, 0.0}, {0.0, 0.0, 0.0}},
      {{1.0, 0.0}, {1.0, 0.0, 0.0}},
      {{0.0, 1.0}, {0.0, 1.0, 0.0}},
      {{1.0, 1.0}, {0.0, 0.0, 1.0}},
  };
  for (const auto &c : cases) {
    auto result = d->decode(c.syndrome);
    EXPECT_TRUE(result.converged)
        << "syndrome {" << c.syndrome[0] << ", " << c.syndrome[1] << "}";
    ASSERT_EQ(result.result.size(), 3u);
    for (std::size_t i = 0; i < 3u; ++i)
      EXPECT_FLOAT_EQ(result.result[i], c.expected[i])
          << "error " << i << " for syndrome {" << c.syndrome[0] << ", "
          << c.syndrome[1] << "}";
  }
}

TEST(StimDemGetDecoder, StaticDecoderGetAcceptsStimDemString) {
  const std::string dem_text = R"(error(0.1) D0 L0
error(0.1) D1 L0
error(0.05) D0 D1
)";

  auto d = cudaq::qec::decoder::get("single_error_lut", dem_text);
  ASSERT_NE(d, nullptr);
  EXPECT_EQ(d->get_syndrome_size(), 2u);
  EXPECT_EQ(d->get_block_size(), 3u);
  auto result = d->decode(std::vector<cudaq::qec::float_t>{1.0, 1.0});
  EXPECT_TRUE(result.converged);
  ASSERT_EQ(result.result.size(), 3u);
  EXPECT_FLOAT_EQ(result.result[2], 1.0);
}

TEST(StimDemGetDecoder, StillAcceptsParityCheckMatrix) {
  cudaqx::tensor<uint8_t> H({2, 3});
  H.copy(std::vector<uint8_t>{1, 0, 1, 0, 1, 1}.data(), {2, 3});
  auto d = cudaq::qec::get_decoder("single_error_lut", H);
  ASSERT_NE(d, nullptr);
  EXPECT_EQ(d->get_syndrome_size(), 2u);
  EXPECT_EQ(d->get_block_size(), 3u);
}

// The handle a decoder actually receives must describe exactly the matrices the
// materialized model does. Compared through decoder_init rather than the
// internal projection helper, so a mistake wiring the projection into the
// handle cannot pass. The sparse path exists to skip a dense intermediate --
// a distance-13 dense H is ~98 MiB against under 1 MiB sparse -- not to mean
// something different.
TEST(StimDemGetDecoder, DecoderInputsMatchMaterializedModel) {
  const std::string dem_text = R"(error(0.1) D0 L0
error(0.2) D0 D1
error(0.05) D1 D2 L1
error(0.3) D2 D0 L0 L1
error(0.1) D1 D1 D2
)";

  const auto dense = cudaq::qec::dem_from_stim_text(dem_text);
  auto inputs = cudaq::qec::decoder_init::from_stim_dem(dem_text);

  EXPECT_EQ(inputs.num_detectors(), dense.num_detectors());
  EXPECT_EQ(inputs.num_error_mechanisms(), dense.num_error_mechanisms());
  EXPECT_EQ(inputs.num_observables(), dense.num_observables());
  EXPECT_EQ(inputs.error_rates(), dense.error_rates);

  // Content, compared through a common dense view so a layout difference
  // cannot hide a content difference.
  const auto H = inputs.detector_error_matrix().to_dense();
  ASSERT_EQ(H.shape(), dense.detector_error_matrix.shape());
  for (std::size_t r = 0; r < H.shape()[0]; ++r)
    for (std::size_t c = 0; c < H.shape()[1]; ++c)
      EXPECT_EQ(H.at({r, c}), dense.detector_error_matrix.at({r, c}))
          << "H differs at (" << r << ", " << c << ")";

  ASSERT_TRUE(inputs.has_observable_model());
  const auto O = inputs.observable_flips_matrix().to_dense();
  ASSERT_EQ(O.shape(), dense.observables_flips_matrix.shape());
  for (std::size_t r = 0; r < O.shape()[0]; ++r)
    for (std::size_t c = 0; c < O.shape()[1]; ++c)
      EXPECT_EQ(O.at({r, c}), dense.observables_flips_matrix.at({r, c}))
          << "O differs at (" << r << ", " << c << ")";
}

TEST(StimDemGetDecoder, RepeatedDetectorOrObservableTargetsXorFold) {
  const std::string dem_text = R"(error(0.1) D0 D0 D1
error(0.1) L0 L0 D2
)";

  auto dem = cudaq::qec::dem_from_stim_text(dem_text);
  ASSERT_EQ(dem.num_detectors(), 3u);
  ASSERT_EQ(dem.num_observables(), 1u);
  ASSERT_EQ(dem.num_error_mechanisms(), 2u);
  EXPECT_EQ(dem.detector_error_matrix.at({0u, 0u}), 0u)
      << "duplicate D0 in error 0 should XOR-cancel to 0";
  EXPECT_EQ(dem.detector_error_matrix.at({1u, 0u}), 1u) << "D1 survives";
  EXPECT_EQ(dem.observables_flips_matrix.at({0u, 1u}), 0u)
      << "duplicate L0 in error 1 should XOR-cancel to 0";
  EXPECT_EQ(dem.detector_error_matrix.at({2u, 1u}), 1u) << "D2 survives";
}

TEST(StimDemGetDecoder, DemWithoutObservablesDoesNotAddODefault) {
  auto dem = cudaq::qec::dem_from_stim_text("error(0.1) D0\n");
  auto defaults = cudaq::qec::details::dem_defaults_for_missing_keys(
      [](const std::string &) { return false; }, dem);

  EXPECT_EQ(defaults.O, nullptr);
  ASSERT_NE(defaults.error_rate_vec, nullptr);
  EXPECT_EQ(defaults.error_rate_vec->size(), 1u);
}

TEST(StimDemGetDecoder, ThrowsOnProbabilityOutOfRange) {
  const std::string dem_text = "error(1.5) D0\n";
  EXPECT_THROW(cudaq::qec::get_decoder("single_error_lut", dem_text),
               std::runtime_error);
}

TEST(StimDemGetDecoder, ThrowsOnMalformedStimDem) {
  EXPECT_THROW(cudaq::qec::get_decoder("single_error_lut", "not a valid DEM"),
               std::runtime_error);
}

TEST(StimDemGetDecoder, ThrowsOnUnknownDecoderName) {
  const std::string dem_text = "error(0.1) D0 L0\n";
  EXPECT_THROW(cudaq::qec::get_decoder("__no_such_decoder__", dem_text),
               std::runtime_error);
}

TEST(StimDemGetDecoder, ThrowsOnEmptyErrorMechanisms) {
  const std::string dem_text = "detector(0, 0, 0)\n";
  EXPECT_THROW(cudaq::qec::get_decoder("single_error_lut", dem_text),
               std::runtime_error);
}

TEST(StimDemGetDecoder, StimDemTargetCategoriesAreExhaustive) {
  const std::vector<stim::DemTarget> samples = {
      stim::DemTarget::separator(),
      stim::DemTarget::relative_detector_id(0),
      stim::DemTarget::relative_detector_id(42),
      stim::DemTarget::observable_id(0),
      stim::DemTarget::observable_id(7),
  };
  for (const auto &t : samples) {
    const int kinds = static_cast<int>(t.is_separator()) +
                      static_cast<int>(t.is_relative_detector_id()) +
                      static_cast<int>(t.is_observable_id());
    EXPECT_EQ(kinds, 1) << "DemTarget " << t.str() << " matched " << kinds
                        << " predicates; expected exactly 1";
  }
}

TEST(StimDemGetDecoder, UserOptionsAreNotOverwritten) {
  const std::string dem_text = R"(error(0.1) D0 L0
error(0.1) D1 L0
error(0.05) D0 D1
)";
  cudaqx::heterogeneous_map opts;
  opts.insert("error_rate_vec", std::vector<double>{0.5});
  EXPECT_THROW(cudaq::qec::get_decoder("single_error_lut", dem_text, opts),
               std::runtime_error);
}

TEST(StimDemGetDecoder, SeparatorTargetsAreIgnoredByFallbackParser) {
  // The fallback parser must skip Stim's '^' separator while retaining both
  // detector targets and the observable target in the same error mechanism.
  const std::string dem_text = "error(0.25) D0 ^ D1 L0\n";
  auto dem = cudaq::qec::dem_from_stim_text(dem_text);
  ASSERT_EQ(dem.num_error_mechanisms(), 1u);
  ASSERT_EQ(dem.num_detectors(), 2u);
  ASSERT_EQ(dem.num_observables(), 1u);
  EXPECT_EQ(dem.detector_error_matrix.at({0, 0}), 1u);
  EXPECT_EQ(dem.detector_error_matrix.at({1, 0}), 1u);
  EXPECT_EQ(dem.observables_flips_matrix.at({0, 0}), 1u);
}

TEST(StimDemGetDecoder, DecomposeErrorsFalseIgnoresCaret) {
  auto dem = cudaq::qec::dem_from_stim_text(
      "error(0.1) D0 D2 ^ D1 D3\nerror(0.2) D0 D2 D1 D3\n");
  ASSERT_EQ(dem.num_error_mechanisms(), 2u);
  std::size_t expected_num_detectors = 4u;
  for (std::size_t r = 0; r < expected_num_detectors; ++r) {
    EXPECT_EQ(dem.detector_error_matrix.at({r, 0u}), 1u) << "D" << r;
    EXPECT_EQ(dem.detector_error_matrix.at({r, 1u}), 1u) << "D" << r;
  }
  EXPECT_FALSE(dem.error_ids.has_value());
}

TEST(StimDemGetDecoder, DemFromStimTextErrorIds) {
  const std::string dem_text = "error(0.05) D0 D1 L0\n"
                               "error(0.03) D2 L1\n"
                               "error(0.1) D0 D2 ^ D1 D3\n";

  auto dem_no = cudaq::qec::dem_from_stim_text(dem_text);
  EXPECT_FALSE(dem_no.error_ids.has_value());

  auto dem_yes =
      cudaq::qec::dem_from_stim_text(dem_text, /*use_decomp_suggestions=*/true);
  EXPECT_FALSE(dem_yes.error_ids.has_value());
  ASSERT_EQ(dem_yes.error_rates.size(), 4u);
  EXPECT_DOUBLE_EQ(dem_yes.error_rates[0], 0.05);
  EXPECT_DOUBLE_EQ(dem_yes.error_rates[1], 0.03);
  EXPECT_DOUBLE_EQ(dem_yes.error_rates[2], 0.1);
  EXPECT_DOUBLE_EQ(dem_yes.error_rates[3], 0.1);
}

// Verify true: each ^ component becomes a separate column; each component
// inherits the parent instruction's probability; error_ids is nullopt.
TEST(StimDemGetDecoder, DecomposeErrorsTrueSplitsCaretComponents) {
  auto dem = cudaq::qec::dem_from_stim_text("error(0.1) D0 L0 ^ D1\n",
                                            /*use_decomp_suggestions=*/true);
  ASSERT_EQ(dem.num_error_mechanisms(), 2u);
  ASSERT_EQ(dem.num_detectors(), 2u);
  ASSERT_EQ(dem.num_observables(), 1u);

  // Expected result:
  //      E0 E1
  // D0 [[1, 0],
  // D1  [0, 1]]
  // L0 [[1, 0]]
  EXPECT_EQ(dem.detector_error_matrix.at({0u, 0u}), 1u);
  EXPECT_EQ(dem.detector_error_matrix.at({0u, 1u}), 0u);
  EXPECT_EQ(dem.detector_error_matrix.at({1u, 0u}), 0u);
  EXPECT_EQ(dem.detector_error_matrix.at({1u, 1u}), 1u);
  EXPECT_EQ(dem.observables_flips_matrix.at({0u, 0u}), 1u);
  EXPECT_EQ(dem.observables_flips_matrix.at({0u, 1u}), 0u);

  // Each component gets the parent probability; error_ids is always nullopt.
  EXPECT_FALSE(dem.error_ids.has_value());
  ASSERT_EQ(dem.error_rates.size(), 2u);
  EXPECT_DOUBLE_EQ(dem.error_rates[0], 0.1);
  EXPECT_DOUBLE_EQ(dem.error_rates[1], 0.1);
}

TEST(StimDemGetDecoder, DecomposeErrorsXorCancelled) {
  auto dem = cudaq::qec::dem_from_stim_text("error(0.1) D0 D0 ^ D1\n",
                                            /*use_decomp_suggestions=*/true);
  ASSERT_EQ(dem.num_error_mechanisms(), 1u)
      << "empty component after XOR cancellation must be dropped";
  EXPECT_EQ(dem.detector_error_matrix.at({0u, 0u}), 0u) << "D0 cancelled";
  EXPECT_EQ(dem.detector_error_matrix.at({1u, 0u}), 1u) << "D1 survives";
}

// ---------------------------------------------------------------------------
// Tests for enqueue_syndrome tagged-result routing
// ---------------------------------------------------------------------------

// Verify that an observable-output decoder session uses its result directly.
TEST(EnqueueSyndrome, ObsFrameDecoderUsesResultDirectly) {
  // H: 2 syndrome measurements, 4 physical errors
  cudaqx::tensor<uint8_t> H_tensor({2, 4});
  H_tensor.at({0, 0}) = 1;
  H_tensor.at({1, 1}) = 1;
  auto H = cudaq::qec::sparse_binary_matrix(H_tensor);
  auto O = cudaq::qec::sparse_binary_matrix::from_nested_csr(
      2, 4, std::vector<std::vector<std::uint32_t>>{{0}, {1}});
  auto dec = cudaq::qec::decoder::get(
      "observable_output_probe",
      // D maps the two enqueued syndrome bits directly to two detector bits.
      cudaq::qec::decoder_init(
          std::move(H), std::move(O), /*error_rates=*/{},
          cudaq::qec::sparse_binary_matrix::from_nested_csr(2, 2, {{0}, {1}})),
      cudaq::qec::decode_result_type::observables);

  bool did_decode = dec->enqueue_syndrome(std::vector<uint8_t>{1, 0});
  EXPECT_TRUE(did_decode);

  const uint8_t *corr = dec->get_obs_corrections();
  EXPECT_EQ(corr[0], 1u);
  EXPECT_EQ(corr[1], 0u);
}

// Verify that corrections XOR-accumulate correctly across multiple shots and
// that clear_corrections() resets them between shots.
TEST(EnqueueSyndrome, ObsFrameMultiShotAccumulation) {
  cudaqx::tensor<uint8_t> H_tensor({2, 4});
  H_tensor.at({0, 0}) = 1;
  H_tensor.at({1, 1}) = 1;
  auto H = cudaq::qec::sparse_binary_matrix(H_tensor);
  auto O = cudaq::qec::sparse_binary_matrix::from_nested_csr(
      2, 4, std::vector<std::vector<std::uint32_t>>{{0}, {1}});
  auto dec = cudaq::qec::decoder::get(
      "observable_output_probe",
      cudaq::qec::decoder_init(
          std::move(H), std::move(O), /*error_rates=*/{},
          cudaq::qec::sparse_binary_matrix::from_nested_csr(2, 2, {{0}, {1}})),
      cudaq::qec::decode_result_type::observables);

  // Shot 1: obs[0]=1, obs[1]=0 -> corrections become [1, 0]
  EXPECT_TRUE(dec->enqueue_syndrome(std::vector<uint8_t>{1, 0}));
  const uint8_t *corr = dec->get_obs_corrections();
  EXPECT_EQ(corr[0], 1u);
  EXPECT_EQ(corr[1], 0u);

  // Shot 2 (no reset): obs[0]=1, obs[1]=1 -> corrections XOR to [0, 1]
  EXPECT_TRUE(dec->enqueue_syndrome(std::vector<uint8_t>{1, 1}));
  corr = dec->get_obs_corrections();
  EXPECT_EQ(corr[0], 0u);
  EXPECT_EQ(corr[1], 1u);

  // After clear, corrections reset to [0, 0]
  dec->clear_corrections();
  corr = dec->get_obs_corrections();
  EXPECT_EQ(corr[0], 0u);
  EXPECT_EQ(corr[1], 0u);
}

// Verify that a tagged observable result is checked against num_observables.
TEST(EnqueueSyndrome, ObsFrameSizeMismatchThrows) {
  cudaqx::tensor<uint8_t> H_tensor({3, 4});
  H_tensor.at({0, 0}) = 1;
  H_tensor.at({1, 1}) = 1;
  H_tensor.at({2, 2}) = 1;
  auto H = cudaq::qec::sparse_binary_matrix(H_tensor);
  auto O = cudaq::qec::sparse_binary_matrix::from_nested_csr(
      2, 4, std::vector<std::vector<std::uint32_t>>{{0}, {1}});
  auto dec = cudaq::qec::decoder::get(
      "observable_output_probe",
      cudaq::qec::decoder_init(
          std::move(H), std::move(O), /*error_rates=*/{},
          cudaq::qec::sparse_binary_matrix::from_nested_csr(3, 3,
                                                            {{0}, {1}, {2}})),
      cudaq::qec::decode_result_type::observables);
  // sample_decoder returns all three detector bits as observables.
  EXPECT_THROW(dec->enqueue_syndrome(std::vector<uint8_t>{1, 0, 1}),
               std::runtime_error);
}

TEST(SlidingWindowDecoder, BaseStreamingCopiesFirstRoundDetectors) {
  // A first-round detector matrix starts with single-syndrome rows; the base
  // enqueue path should decode after one streamed round using a direct copy.
  constexpr std::size_t n_rounds = 3;
  constexpr std::size_t n_errs_per_round = 3;
  constexpr std::size_t n_syndromes_per_round = 2;
  auto pcm = cudaq::qec::generate_random_pcm(
      n_rounds, n_errs_per_round, n_syndromes_per_round, /*weight=*/1,
      std::mt19937_64(20260611));
  pcm = cudaq::qec::sort_pcm_columns(pcm, n_syndromes_per_round);

  cudaqx::heterogeneous_map params;
  params.insert("window_size", std::size_t{2});
  params.insert("step_size", std::size_t{1});
  params.insert("num_syndromes_per_round", n_syndromes_per_round);
  params.insert("inner_decoder_name", std::string("single_error_lut"));
  params.insert("inner_decoder_params", cudaqx::heterogeneous_map{});

  auto H = cudaq::qec::sparse_binary_matrix(pcm);
  auto O =
      cudaq::qec::sparse_binary_matrix::from_csr(1, H.num_cols(), {0, 1}, {0});
  // D spans every detector the model declares, as the model requires. Only the
  // first-round layer references measurements, so one round of two bits fills
  // the measurement volume and drives the first streamed layer.
  std::vector<std::vector<std::uint32_t>> m2d(H.num_rows());
  m2d[0].assign(1, 0);
  m2d[1].assign(1, 1);
  auto decoder = cudaq::qec::decoder::get(
      "sliding_window",
      cudaq::qec::decoder_init(
          std::move(H), std::move(O), std::vector<double>(pcm.shape()[1], 0.1),
          cudaq::qec::sparse_binary_matrix::from_nested_csr(
              static_cast<std::uint32_t>(m2d.size()), 2, m2d)),
      cudaq::qec::decode_result_type::observables, params);
  ASSERT_NE(decoder, nullptr);

  std::vector<uint8_t> first_round = {1, 0};
  EXPECT_FALSE(decoder->enqueue_syndrome(first_round))
      << "First-round detector copy runs, but the sliding window is not full "
         "yet so no final correction is committed.";
}

TEST(SlidingWindowDecoder, PreparePcmRejectsBadBoundaryLayout) {
  // The boundary layout is validated during construction, so an inconsistent
  // boundary layout must throw.
  auto params = [](std::size_t S, std::size_t B) {
    cudaqx::heterogeneous_map p;
    p.insert("window_size", std::size_t{1});
    p.insert("step_size", std::size_t{1});
    p.insert("num_syndromes_per_round", S);
    p.insert("num_boundary_syndromes", B);
    p.insert("inner_decoder_name", std::string("single_error_lut"));
    p.insert("inner_decoder_params", cudaqx::heterogeneous_map{});
    return p;
  };

  // Assert the constructor throws with a message identifying the boundary
  // layout as the cause
  auto expectBoundaryThrow = [](const cudaqx::tensor<uint8_t> &H,
                                const cudaqx::heterogeneous_map &p,
                                const std::string &needle) {
    try {
      auto sparse_H = cudaq::qec::sparse_binary_matrix(H);
      auto O = cudaq::qec::sparse_binary_matrix::from_csr(
          0, sparse_H.num_cols(), {0}, {});
      cudaq::qec::decoder::get(
          "sliding_window",
          cudaq::qec::decoder_init(std::move(sparse_H), std::move(O),
                                   std::vector<double>(H.shape()[1], 0.1)),
          p);
      FAIL() << "expected sliding_window construction to throw";
    } catch (const std::invalid_argument &e) {
      EXPECT_NE(std::string(e.what()).find(needle), std::string::npos)
          << "unexpected message: " << e.what();
    }
  };

  // Boundary wider than the interior (B > S).
  cudaqx::tensor<uint8_t> H4({4, 2});
  expectBoundaryThrow(
      H4, params(2, 4),
      "num_boundary_syndromes must be <= num_syndromes_per_round");

  // Row count inconsistent with a [B | K*S | B] layout (B < S).
  cudaqx::tensor<uint8_t> H17({17, 2});
  expectBoundaryThrow(H17, params(8, 3), "number of PCM rows is inconsistent");
}

namespace {

int cuda_device_count() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess)
    return 0;
  return count;
}

/// Restores the caller's CUDA device on scope exit so the persistent pin
/// made by one test does not leak into the next (gtest shares the process).
class ScopedDeviceRestore {
public:
  ScopedDeviceRestore() {
    if (cudaGetDevice(&prev_) != cudaSuccess)
      prev_ = -1;
  }
  ~ScopedDeviceRestore() {
    if (prev_ >= 0)
      (void)cudaSetDevice(prev_);
  }

private:
  int prev_ = -1;
};

/// A decoder that rejects any construction parameter it does not know,
/// proving decoder::get() strips cuda_device_id before the plugin ctor.
class strict_keys_decoder : public cudaq::qec::decoder {
public:
  strict_keys_decoder(cudaq::qec::decoder_init inputs,
                      cudaq::qec::decoder_output_request request,
                      const cudaqx::heterogeneous_map &params)
      : decoder(std::move(inputs), request) {
    if (request.has_auxiliary_outputs())
      throw std::invalid_argument(
          "strict_keys_decoder does not produce auxiliary outputs");
    auto invalid =
        cudaq::qec::validate_config_parameters(params, {"decode_to_obs"});
    if (!invalid.empty())
      throw std::runtime_error("strict_keys_decoder: unexpected key " +
                               invalid.front());
  }
  cudaq::qec::decoder_result
  decode(const std::vector<cudaq::qec::float_t> &syndrome) override {
    cudaq::qec::decoder_result r;
    r.converged = true;
    r.result = std::vector<cudaq::qec::float_t>(block_size, 0.0);
    return r;
  }
  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      strict_keys_decoder,
      static std::unique_ptr<cudaq::qec::decoder> create(
          cudaq::qec::decoder_init inputs,
          std::optional<cudaq::qec::decoder_output_request> output,
          const cudaqx::heterogeneous_map &params) {
        const auto request = output.value_or(cudaq::qec::decoder_output_request{
            cudaq::qec::decode_result_type::errors});
        return std::make_unique<strict_keys_decoder>(std::move(inputs), request,
                                                     params);
      })
};
CUDAQ_EXT_PT_REGISTER_TYPE(strict_keys_decoder)

cudaq::qec::sparse_binary_matrix make_test_H() {
  cudaqx::tensor<uint8_t> H({std::size_t{4}, std::size_t{10}});
  return cudaq::qec::sparse_binary_matrix(H);
}

/// Records the CUDA device current on the thread that runs decode(), so a
/// test can observe which device an async worker thread actually used.
class device_recording_decoder : public cudaq::qec::decoder {
public:
  std::atomic<int> last_decode_device{-2};
  device_recording_decoder(cudaq::qec::decoder_init inputs,
                           cudaq::qec::decoder_output_request request,
                           const cudaqx::heterogeneous_map &)
      : decoder(std::move(inputs), request) {
    if (request.has_auxiliary_outputs())
      throw std::invalid_argument(
          "device_recording_decoder does not produce auxiliary outputs");
  }
  cudaq::qec::decoder_result
  decode(const std::vector<cudaq::qec::float_t> &) override {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess)
      dev = -1;
    last_decode_device.store(dev);
    cudaq::qec::decoder_result r;
    r.converged = true;
    r.result = std::vector<cudaq::qec::float_t>(block_size, 0.0);
    return r;
  }
  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      device_recording_decoder,
      static std::unique_ptr<cudaq::qec::decoder> create(
          cudaq::qec::decoder_init inputs,
          std::optional<cudaq::qec::decoder_output_request> output,
          const cudaqx::heterogeneous_map &params) {
        const auto request = output.value_or(cudaq::qec::decoder_output_request{
            cudaq::qec::decode_result_type::errors});
        return std::make_unique<device_recording_decoder>(std::move(inputs),
                                                          request, params);
      })
};
CUDAQ_EXT_PT_REGISTER_TYPE(device_recording_decoder)

/// Always predicts error mechanism 0 so enqueue_syndrome's decode_to_errs
/// logging records Errors:0.
class one_error_decoder : public cudaq::qec::decoder {
public:
  one_error_decoder(cudaq::qec::decoder_init inputs,
                    cudaq::qec::decoder_output_request output,
                    const cudaqx::heterogeneous_map &)
      : decoder(std::move(inputs), output) {}
  cudaq::qec::decoder_result
  decode(const std::vector<cudaq::qec::float_t> &) override {
    cudaq::qec::decoder_result r;
    r.converged = true;
    r.result.assign(block_size, 0.0);
    if (!r.result.empty())
      r.result[0] = 1.0;
    return r;
  }
  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      one_error_decoder,
      static std::unique_ptr<cudaq::qec::decoder> create(
          cudaq::qec::decoder_init inputs,
          std::optional<cudaq::qec::decoder_output_request> output,
          const cudaqx::heterogeneous_map &params) {
        const auto request = output.value_or(cudaq::qec::decoder_output_request{
            cudaq::qec::decode_result_type::errors});
        return std::make_unique<one_error_decoder>(std::move(inputs), request,
                                                   params);
      })
};
CUDAQ_EXT_PT_REGISTER_TYPE(one_error_decoder)

} // namespace

TEST(DecoderCudaDeviceId, AbsentKeyIsNoOp) {
  auto d = cudaq::qec::decoder::get("sample_decoder", make_test_H());
  EXPECT_EQ(d->get_cuda_device_id(), -1);
  std::vector<cudaq::qec::float_t> syndrome(4);
  auto r = d->decode(syndrome);
  EXPECT_EQ(r.result.size(), 10);
}

TEST(DecoderCudaDeviceId, NegativeIdThrows) {
  cudaqx::heterogeneous_map params;
  params.insert("cuda_device_id", -2);
  try {
    auto d = cudaq::qec::decoder::get("sample_decoder", make_test_H(), params);
    FAIL() << "expected std::runtime_error";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find("cuda_device_id"), std::string::npos);
  }
}

TEST(DecoderCudaDeviceId, OutOfRangeIdThrows) {
  cudaqx::heterogeneous_map params;
  params.insert("cuda_device_id", 1 << 20);
  try {
    auto d = cudaq::qec::decoder::get("sample_decoder", make_test_H(), params);
    FAIL() << "expected std::runtime_error";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find("cuda_device_id"), std::string::npos);
  }
}

TEST(DecoderCudaDeviceId, PersistentPinAtConstruction) {
  if (cuda_device_count() < 2)
    GTEST_SKIP() << "needs >= 2 CUDA devices";
  ScopedDeviceRestore restore;
  cudaqx::heterogeneous_map params;
  params.insert("cuda_device_id", 1);
  auto d = cudaq::qec::decoder::get("sample_decoder", make_test_H(), params);
  EXPECT_EQ(d->get_cuda_device_id(), 1);
  // The pin is persistent: the constructing thread is still on device 1
  // after decoder::get() returns.
  int cur = -1;
  ASSERT_EQ(cudaGetDevice(&cur), cudaSuccess);
  EXPECT_EQ(cur, 1);
  // Decode entry points need no per-call guard on this thread.
  std::vector<cudaq::qec::float_t> syndrome(4);
  auto r = d->decode(syndrome);
  EXPECT_EQ(r.result.size(), 10);
  ASSERT_EQ(cudaGetDevice(&cur), cudaSuccess);
  EXPECT_EQ(cur, 1);
}

TEST(DecoderCudaDeviceId, KeyStrippedFromPluginParams) {
  if (cuda_device_count() < 1)
    GTEST_SKIP() << "needs >= 1 CUDA device";
  ScopedDeviceRestore restore;
  // Sanity: strict_keys_decoder does reject unknown keys.
  cudaqx::heterogeneous_map bogus;
  bogus.insert("bogus_key", 1);
  EXPECT_THROW(
      cudaq::qec::decoder::get("strict_keys_decoder", make_test_H(), bogus),
      std::runtime_error);
  // cuda_device_id must be consumed by the base and never reach the plugin,
  // while permitted keys (decode_to_obs) must survive the rebuild-and-strip.
  cudaqx::heterogeneous_map params;
  params.insert("cuda_device_id", 0);
  params.insert("decode_to_obs", true);
  EXPECT_NO_THROW(
      cudaq::qec::decoder::get("strict_keys_decoder", make_test_H(), params));
}

TEST(DecoderCudaDeviceId, AsyncWorkerPinsItself) {
  if (cuda_device_count() < 2)
    GTEST_SKIP() << "needs >= 2 CUDA devices";
  ScopedDeviceRestore restore;
  cudaqx::heterogeneous_map params;
  params.insert("cuda_device_id", 1);
  auto d = cudaq::qec::decoder::get("device_recording_decoder", make_test_H(),
                                    params);
  auto *rec = dynamic_cast<device_recording_decoder *>(d.get());
  ASSERT_NE(rec, nullptr);
  // decode_async spawns a brand-new std::async thread whose current device
  // defaults to 0, NOT the owning thread's device 1. The worker must pin
  // itself to the decoder's device for the duration of the call.
  std::vector<cudaq::qec::float_t> syndrome(4);
  auto r = d->decode_async(syndrome).get();
  EXPECT_EQ(r.result.size(), 10);
  EXPECT_EQ(rec->last_decode_device.load(), 1);
  // The owning (calling) thread's device is untouched by the async call.
  int cur = -1;
  ASSERT_EQ(cudaGetDevice(&cur), cudaSuccess);
  EXPECT_EQ(cur, 1);
}

TEST(DecoderCudaDeviceId, TwoThreadsTwoDevices) {
  if (cuda_device_count() < 2)
    GTEST_SKIP() << "needs >= 2 CUDA devices";
  auto worker = [](int id, int &observed_device, bool &decode_ok) {
    cudaqx::heterogeneous_map params;
    params.insert("cuda_device_id", id);
    auto d = cudaq::qec::decoder::get("sample_decoder", make_test_H(), params);
    std::vector<cudaq::qec::float_t> syndrome(4);
    auto r = d->decode(syndrome);
    decode_ok = (r.result.size() == 10);
    int cur = -1;
    observed_device = (cudaGetDevice(&cur) == cudaSuccess) ? cur : -1;
  };
  int dev0 = -1, dev1 = -1;
  bool ok0 = false, ok1 = false;
  std::thread t0(worker, 0, std::ref(dev0), std::ref(ok0));
  std::thread t1(worker, 1, std::ref(dev1), std::ref(ok1));
  t0.join();
  t1.join();
  EXPECT_TRUE(ok0);
  EXPECT_TRUE(ok1);
  EXPECT_EQ(dev0, 0);
  EXPECT_EQ(dev1, 1);
}

// Zero and NaN clamp into bucket 0; 1e9 us clamps into the top bucket.
// Interior ranks read those buckets; fractions 0 and 1 only return min/max.
TEST(DecoderStats, LatencyHistogramClampsLowAndHigh) {
  cudaq::qec::latency_series series;
  series.add(0.0);
  series.add(std::numeric_limits<double>::quiet_NaN());
  series.add(1.0e9);
  EXPECT_EQ(series.count, 3u);
  EXPECT_EQ(series.min_us, 0.0);
  EXPECT_DOUBLE_EQ(series.max_us, 1.0e9);
  EXPECT_DOUBLE_EQ(series.percentile_us(0.0), 0.0);
  EXPECT_DOUBLE_EQ(series.percentile_us(1.0), 1.0e9);
  // Rank 2 is the two low samples: bucket-0 midpoint, 65 ns.
  EXPECT_DOUBLE_EQ(series.percentile_us(0.5), 0.065);
  // Rank 3 is the 1e9 us sample: top-bucket midpoint, not the exact max.
  EXPECT_DOUBLE_EQ(series.percentile_us(0.9), 133169.152);
}

// collect_set_bits clears stale output and reports only the set indices.
TEST(DecoderStats, CollectSetBitsClearsAndReportsSparseIndices) {
  std::vector<uint32_t> out{99, 100};
  const uint8_t bits[] = {0, 1, 0, 1, 1};
  cudaq::qec::collect_set_bits(bits, 5, out);
  EXPECT_EQ(out, (std::vector<uint32_t>{1, 3, 4}));
}

// Fractions outside (0, 1) report the exact min/max; one sample is the whole
// distribution so every rank still equals that sample (the L72 fallback is
// unreachable because every add() increments exactly one bucket).
TEST(DecoderStats, LatencyPercentileFractionsAtBounds) {
  cudaq::qec::latency_series series;
  series.add(12.5);
  series.add(3.5);
  EXPECT_DOUBLE_EQ(series.percentile_us(-0.5), series.min_us);
  EXPECT_DOUBLE_EQ(series.percentile_us(0.0), series.min_us);
  EXPECT_DOUBLE_EQ(series.percentile_us(1.0), series.max_us);
  EXPECT_DOUBLE_EQ(series.percentile_us(2.0), series.max_us);
}

// CUDAQ_QEC_DEBUG_DECODER=y selects printf arrays mode; a frame call is
// therefore emitted.
TEST(DecoderStats, PrintfModeEmitsFrameCall) {
  ScopedEnv debugEnv("CUDAQ_QEC_DEBUG_DECODER", "y");
  testing::internal::CaptureStdout();
  {
    cudaq::qec::decoder_stats stats;
    stats.set_decoder_id(3);
    stats.emit_frame_call("get_obs_corrections", {1, 0, 1});
  }
  const auto log = testing::internal::GetCapturedStdout();
  EXPECT_NE(log.find("get_obs_corrections called"), std::string::npos);
  EXPECT_NE(log.find("ObservableCorrectionsTotal:1,0,1"), std::string::npos);
}

// info -> summary (no per-call line); debug -> arrays; a disabled level is off.
TEST(DecoderStats, DetailFollowsLogLevel) {
  {
    ScopedLogLevel scoped(cudaq::qec::detail::log_level::info);
    cudaq::qec::decoder_stats stats;
    testing::internal::CaptureStdout();
    stats.emit_frame_call("get_obs_corrections", {1});
    EXPECT_TRUE(testing::internal::GetCapturedStdout().empty());
    testing::internal::CaptureStdout();
    stats.note_submit(true);
    stats.note_decode_complete();
    stats.emit_summary();
    EXPECT_NE(testing::internal::GetCapturedStdout().find("stats_summary"),
              std::string::npos);
  }
  {
    ScopedLogLevel scoped(cudaq::qec::detail::log_level::debug);
    cudaq::qec::decoder_stats stats;
    testing::internal::CaptureStdout();
    stats.emit_frame_call("reset_decoder", {0});
    EXPECT_NE(
        testing::internal::GetCapturedStdout().find("reset_decoder called"),
        std::string::npos);
  }
  {
    ScopedLogLevel scoped(cudaq::qec::detail::log_level::error);
    cudaq::qec::decoder_stats stats;
    stats.note_submit(true);
    stats.note_decode_complete();
    testing::internal::CaptureStdout();
    stats.emit_summary();
    EXPECT_TRUE(testing::internal::GetCapturedStdout().empty());
  }
}

// Complete-before-submit records nothing. Submit then complete records a
// sample. Reset drops an open shot, so a later complete still records nothing.
TEST(DecoderStats, SubmitDecodeResetTiming) {
  ScopedLogLevel scoped(cudaq::qec::detail::log_level::info);
  {
    cudaq::qec::decoder_stats stats;
    EXPECT_DOUBLE_EQ(stats.since_last_submit_us(), 0.0);
    stats.note_decode_complete();
    stats.note_submit(/*first_of_shot=*/true);
    stats.note_decode_complete();
    testing::internal::CaptureStdout();
    stats.emit_summary();
    EXPECT_NE(testing::internal::GetCapturedStdout().find("stats_summary"),
              std::string::npos);
  }
  {
    cudaq::qec::decoder_stats stats;
    stats.note_submit(/*first_of_shot=*/true);
    stats.note_reset();
    EXPECT_DOUBLE_EQ(stats.since_last_submit_us(), 0.0);
    stats.note_decode_complete();
    testing::internal::CaptureStdout();
    stats.emit_summary();
    EXPECT_TRUE(testing::internal::GetCapturedStdout().empty());
  }
}

// Both replay-field overloads render every named field; size mismatch yields
// no flips, equal frames with XOR 1 populate both dense and sparse accessors.
TEST(DecoderStats, ReplayFieldsAndDiffFrame) {
  cudaq::qec::decoder_stats stats;
  stats.diff_frame({0, 1}, {0});
  EXPECT_TRUE(stats.frame_flips().empty());
  EXPECT_TRUE(stats.frame_flip_ids().empty());

  stats.diff_frame({0, 1, 1}, {1, 1, 0});
  EXPECT_EQ(stats.frame_flips(), (std::vector<uint8_t>{1, 0, 1}));
  EXPECT_EQ(stats.frame_flip_ids(), (std::vector<uint32_t>{0, 2}));

  cudaq::qec::sparse_scratch scratch;
  scratch.msyn.assign(1, 1);
  scratch.detectors.assign(1, 2);
  scratch.errors.assign(1, 3);
  const std::vector<uint8_t> total{1, 0, 1};
  std::string from_scratch;
  stats.append_replay_fields(from_scratch, scratch, total);
  EXPECT_NE(from_scratch.find("InputMsyn:1"), std::string::npos);
  EXPECT_NE(from_scratch.find("InputDetectors:2"), std::string::npos);
  EXPECT_NE(from_scratch.find("Errors:3"), std::string::npos);
  EXPECT_NE(from_scratch.find("Observables:0,2"), std::string::npos);
  EXPECT_NE(from_scratch.find("ObservableCorrectionsThisCall:1,0,1"),
            std::string::npos);
  EXPECT_NE(from_scratch.find("ObservableCorrectionsTotal:1,0,1"),
            std::string::npos);

  const std::vector<uint32_t> obs{0};
  const std::vector<uint8_t> this_call{1};
  const std::vector<uint8_t> corr_total{1};
  cudaq::qec::replay_fields fields{scratch.msyn,   scratch.detectors,
                                   scratch.errors, obs,
                                   this_call,      corr_total};
  std::string from_fields;
  stats.append_replay_fields(from_fields, fields);
  EXPECT_NE(from_fields.find("Observables:0"), std::string::npos);
}

TEST(SlidingWindowDecoder, BoundarySyndromeGetter) {
  constexpr std::size_t n_rounds = 4;
  constexpr std::size_t n_errs_per_round = 3;
  constexpr std::size_t n_syndromes_per_round = 2;
  auto pcm = cudaq::qec::generate_random_pcm(n_rounds, n_errs_per_round,
                                             n_syndromes_per_round,
                                             /*weight=*/1, std::mt19937_64(11));
  pcm = cudaq::qec::sort_pcm_columns(pcm, n_syndromes_per_round);
  const std::vector<double> error_rates(pcm.shape()[1], 0.1);
  auto inputs = cudaq::qec::decoder_init(cudaq::qec::sparse_binary_matrix(pcm),
                                         std::nullopt, error_rates);

  auto make_params = [&](std::optional<std::size_t> boundary) {
    cudaqx::heterogeneous_map p;
    p.insert("window_size", std::size_t{2});
    p.insert("step_size", std::size_t{1});
    p.insert("num_syndromes_per_round", n_syndromes_per_round);
    p.insert("inner_decoder_name", std::string("single_error_lut"));
    p.insert("inner_decoder_params", cudaqx::heterogeneous_map{});
    if (boundary)
      p.insert("num_boundary_syndromes", *boundary);
    return p;
  };

  auto defaulted = cudaq::qec::decoder::get("sliding_window", inputs,
                                            make_params(std::nullopt));
  auto *sw_default =
      dynamic_cast<cudaq::qec::sliding_window *>(defaulted.get());
  ASSERT_NE(sw_default, nullptr);
  // A missing boundary width is normalised to the interior round width.
  EXPECT_EQ(sw_default->get_num_boundary_syndromes(), n_syndromes_per_round);

  // 1 is a legal width (1 <= 2) and is not the normalised default, so a getter
  // that ignores num_boundary_syndromes cannot return it.
  constexpr std::size_t explicit_boundary = 1;
  auto explicit_b = cudaq::qec::decoder::get(
      "sliding_window", std::move(inputs), make_params(explicit_boundary));
  auto *sw_explicit =
      dynamic_cast<cudaq::qec::sliding_window *>(explicit_b.get());
  ASSERT_NE(sw_explicit, nullptr);
  EXPECT_EQ(sw_explicit->get_num_boundary_syndromes(), explicit_boundary);
}

// decode_to_errs with a set result bit logs Errors:0 and flips observable 0.
TEST(EnqueueSyndrome, DecodeToErrsLogsSetErrorIndex) {
  ScopedLogLevel scoped(cudaq::qec::detail::log_level::info);
  using matrix = cudaq::qec::sparse_binary_matrix;
  auto identity = [] { return matrix::from_nested_csr(1, 1, {{0}}); };
  auto dec = cudaq::qec::decoder::get(
      "one_error_decoder",
      cudaq::qec::decoder_init(identity(), identity(), {}, identity()),
      cudaq::qec::decode_result_type::errors);
  testing::internal::CaptureStdout();
  EXPECT_TRUE(dec->enqueue_syndrome(std::vector<uint8_t>{1}));
  cudaq::qec::detail::flush_logs();
  const auto log = testing::internal::GetCapturedStdout();
  EXPECT_NE(log.find("Errors:0"), std::string::npos);
  EXPECT_NE(log.find("ResultType:errs"), std::string::npos);
  EXPECT_NE(log.find("ObservableCorrectionsThisCall:1"), std::string::npos);
  EXPECT_EQ(dec->get_obs_corrections()[0], 1u);
}

// -----------------------------------------------------------------------------
// What a sliding window tells its inner decoders about their window
//
// A window is a slice of the model: columns that cross its last round keep
// only the detectors inside it. An inner decoder that relates columns to each
// other, as correlated matching does, has to know which columns were cut and
// which observables each column flips. A decoder asks for this by listing
// truncated_columns in its parameter schema; any other decoder is handed
// exactly what it was before.
// -----------------------------------------------------------------------------
namespace {

/// What one window_columns_probe was constructed with.
struct window_columns_record {
  std::size_t num_columns = 0;
  std::size_t num_observables = 0;
  /// Columns that flip an observable.
  std::vector<std::size_t> observable_columns;
  bool has_truncated_columns = false;
  std::vector<std::size_t> truncated_columns;
};

/// One record per window, in window order; cleared by each test.
std::vector<window_columns_record> window_columns_records;

/// An inner decoder that records the model and parameters of its window.
class window_columns_probe final : public cudaq::qec::decoder {
public:
  window_columns_probe(cudaq::qec::decoder_init inputs,
                       cudaq::qec::decoder_output_request request,
                       const cudaqx::heterogeneous_map &params)
      : decoder(std::move(inputs), request) {
    window_columns_record record;
    record.num_columns = block_size;
    record.num_observables = get_inputs().num_observables();
    const auto columns = get_inputs().observable_flips_matrix().to_nested_csc();
    for (std::size_t col = 0; col < columns.size(); ++col)
      if (!columns[col].empty())
        record.observable_columns.push_back(col);
    record.has_truncated_columns = params.contains("truncated_columns");
    if (record.has_truncated_columns)
      record.truncated_columns =
          params.get<std::vector<std::size_t>>("truncated_columns");
    window_columns_records.push_back(std::move(record));
  } // end - window_columns_probe()

  cudaq::qec::decoder_result
  decode(const std::vector<cudaq::qec::float_t> &) override {
    return {true, std::vector<cudaq::qec::float_t>(block_size, 0.0)};
  }

  CUDAQ_EXTENSION_CUSTOM_CREATOR_FUNCTION(
      window_columns_probe,
      static std::unique_ptr<cudaq::qec::decoder> create(
          cudaq::qec::decoder_init inputs,
          std::optional<cudaq::qec::decoder_output_request> output,
          const cudaqx::heterogeneous_map &params) {
        const auto request = output.value_or(cudaq::qec::decoder_output_request{
            cudaq::qec::decode_result_type::errors});
        return std::make_unique<window_columns_probe>(std::move(inputs),
                                                      request, params);
      })
};
CUDAQ_EXT_PT_REGISTER_TYPE(window_columns_probe)

struct window_columns_probe_schema_registrar {
  window_columns_probe_schema_registrar() {
    using k = cudaq::qec::decoding::config::param_kind;
    cudaq::qec::decoding::config::register_decoder_schema(
        {"window_columns_probe", {{"truncated_columns", k::f64_vec}}});
  }
};
window_columns_probe_schema_registrar register_window_columns_probe_schema;

// Four rounds of one detector each. Every round has a fault that flips its
// own detector and one that also flips the next round's, so the second kind
// crosses a window boundary.
//
//   column     e0   e1    e2   e3    e4   e5    e6
//   detectors  D0   D0D1  D1   D1D2  D2   D2D3  D3
//
// e1 and e5 flip the observable. With two-round windows stepping by one
// round, each window takes the columns up to the one that crosses its last
// round, which it cuts to a single detector.
cudaq::qec::decoder_init crossing_window_model(bool with_observables) {
  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 1, 0, 0, 0, 0, 0,
                                      0, 1, 1, 1, 0, 0, 0,
                                      0, 0, 0, 1, 1, 1, 0,
                                      0, 0, 0, 0, 0, 1, 1};
  // clang-format on
  const std::vector<uint8_t> O_vec = {0, 1, 0, 0, 0, 1, 0};
  cudaqx::tensor<uint8_t> H;
  cudaqx::tensor<uint8_t> O;

  H.copy(H_vec.data(), {4, 7});
  if (!with_observables)
    return cudaq::qec::decoder_init(cudaq::qec::sparse_binary_matrix(H),
                                    std::nullopt, std::vector<double>(7, 0.1));
  O.copy(O_vec.data(), {1, 7});
  return cudaq::qec::decoder_init(cudaq::qec::sparse_binary_matrix(H),
                                  cudaq::qec::sparse_binary_matrix(O),
                                  std::vector<double>(7, 0.1));
}

cudaqx::heterogeneous_map
crossing_window_params(const std::string &inner_decoder) {
  cudaqx::heterogeneous_map params;
  params.insert("window_size", std::size_t{2});
  params.insert("step_size", std::size_t{1});
  params.insert("num_syndromes_per_round", std::size_t{1});
  params.insert("inner_decoder_name", inner_decoder);
  params.insert("inner_decoder_params", cudaqx::heterogeneous_map{});
  return params;
}

} // namespace

TEST(SlidingWindowDecoder, TellsAskingInnerDecoderItsColumnsAndObservables) {
  window_columns_records.clear();
  auto decoder =
      cudaq::qec::decoder::get("sliding_window", crossing_window_model(true),
                               crossing_window_params("window_columns_probe"));
  ASSERT_NE(decoder, nullptr);
  ASSERT_EQ(window_columns_records.size(), 3u);

  // Rounds 0-1: e0 e1 e2 and e3 cut to D1. e1 flips the observable.
  const auto &first = window_columns_records[0];
  EXPECT_EQ(first.num_columns, 4u);
  EXPECT_EQ(first.num_observables, 1u);
  EXPECT_EQ(first.observable_columns, (std::vector<std::size_t>{1}));
  EXPECT_EQ(first.truncated_columns, (std::vector<std::size_t>{3}));

  // Rounds 1-2: e2 e3 e4 and e5 cut to D2. e5 flips the observable; its
  // observables come with it even though it is cut.
  const auto &second = window_columns_records[1];
  EXPECT_EQ(second.num_columns, 4u);
  EXPECT_EQ(second.observable_columns, (std::vector<std::size_t>{3}));
  EXPECT_EQ(second.truncated_columns, (std::vector<std::size_t>{3}));

  // Rounds 2-3: e4 e5 e6, all whole. The list is passed even when empty.
  const auto &last = window_columns_records[2];
  EXPECT_EQ(last.num_columns, 3u);
  EXPECT_EQ(last.observable_columns, (std::vector<std::size_t>{1}));
  EXPECT_TRUE(last.has_truncated_columns);
  EXPECT_TRUE(last.truncated_columns.empty());
}

TEST(SlidingWindowDecoder, TellsAskingInnerDecoderOnlyWhatTheModelHas) {
  // Without observables on the outer model there are none to pass on, but
  // the cut columns are still named.
  window_columns_records.clear();
  auto decoder =
      cudaq::qec::decoder::get("sliding_window", crossing_window_model(false),
                               crossing_window_params("window_columns_probe"));
  ASSERT_NE(decoder, nullptr);
  ASSERT_EQ(window_columns_records.size(), 3u);
  EXPECT_EQ(window_columns_records[0].num_observables, 0u);
  EXPECT_EQ(window_columns_records[0].truncated_columns,
            (std::vector<std::size_t>{3}));
}

TEST(SlidingWindowDecoder, LeavesOtherInnerDecodersUnchanged) {
  // strict_keys_decoder lists nothing in a schema and rejects any key it
  // does not know, so it must not be handed truncated_columns.
  EXPECT_NO_THROW((void)cudaq::qec::decoder::get(
      "sliding_window", crossing_window_model(true),
      crossing_window_params("strict_keys_decoder")));
}

TEST(SlidingWindowDecoder, BacksOutCommittedErrorsAcrossAllLayers) {
  // Committed errors spanning >2 layers must be backed out of all later
  // windows. Sorted 5x6 PCM: c0={0}, c1={0,2}, c2={1}, c3={2}, c4={3}, c5={4}.
  cudaqx::tensor<uint8_t> pcm({5, 6});
  pcm.at({0, 0}) = 1;
  pcm.at({0, 1}) = 1;
  pcm.at({2, 1}) = 1;
  pcm.at({1, 2}) = 1;
  pcm.at({2, 3}) = 1;
  pcm.at({3, 4}) = 1;
  pcm.at({4, 5}) = 1;
  // Confirm the fixture satisfies sliding_window's topological sort contract.
  ASSERT_TRUE(cudaq::qec::pcm_is_sorted(pcm, 1));

  cudaqx::heterogeneous_map params;
  params.insert("window_size", std::size_t{3});
  params.insert("step_size", std::size_t{1});
  params.insert("num_syndromes_per_round", std::size_t{1});
  params.insert("inner_decoder_name", std::string("single_error_lut"));
  params.insert("inner_decoder_params", cudaqx::heterogeneous_map{});

  auto decoder = cudaq::qec::decoder::get("sliding_window",
                                          sliding_window_init(pcm), params);
  ASSERT_NE(decoder, nullptr);

  // Inject c1 (rounds 0 and 2): window 0 commits c1, so windows 1 and 2 must
  // see round 2 cancelled rather than committing a spurious c3 error.
  const std::vector<cudaq::qec::float_t> syndrome = {1.0, 0.0, 1.0, 0.0, 0.0};
  const std::vector<uint8_t> expected = {0, 1, 0, 0, 0, 0};

  auto whole = decoder->decode(syndrome);
  // Whole-block decode must converge and recover only c1.
  ASSERT_TRUE(whole.converged);
  std::vector<uint8_t> whole_hard;
  cudaq::qec::convert_vec_soft_to_hard(whole.result, whole_hard);
  EXPECT_EQ(whole_hard, expected);

  // Streaming one detector layer per call must produce the same result.
  cudaq::qec::decoder_result streamed;
  for (const auto bit : syndrome)
    streamed = decoder->decode(std::vector<cudaq::qec::float_t>{bit});
  ASSERT_TRUE(streamed.converged);
  std::vector<uint8_t> streamed_hard;
  cudaq::qec::convert_vec_soft_to_hard(streamed.result, streamed_hard);
  EXPECT_EQ(streamed_hard, expected);
}

TEST(SlidingWindowDecoder, RejectsInterWindowColumnGap) {
  // Reject an uncovered straddling column between adjacent non-empty windows.
  // Sorted 2x3 PCM: c0={0}, c1={0,1}, c2={1}.
  cudaqx::tensor<uint8_t> pcm({2, 3});
  pcm.at({0, 0}) = 1;
  pcm.at({0, 1}) = 1;
  pcm.at({1, 1}) = 1;
  pcm.at({1, 2}) = 1;
  ASSERT_TRUE(cudaq::qec::pcm_is_sorted(pcm, 1));

  cudaqx::heterogeneous_map params;
  params.insert("window_size", std::size_t{1});
  params.insert("step_size", std::size_t{1});
  params.insert("num_syndromes_per_round", std::size_t{1});
  params.insert("straddle_start_round", false);
  params.insert("straddle_end_round", false);
  params.insert("inner_decoder_name", std::string("single_error_lut"));
  params.insert("inner_decoder_params", cudaqx::heterogeneous_map{});

  // Assert invalid_argument because c1 sits between window 0 [0,0] and
  // window 1 [2,2].
  EXPECT_THROW(cudaq::qec::decoder::get("sliding_window",
                                        sliding_window_init(pcm), params),
               std::invalid_argument);
}

TEST(SlidingWindowDecoder, RejectsNonMonotonicWindowFirstColumn) {
  // Reject adjacent windows whose first column decreases (commit underflow).
  // Sorted 4x3 PCM: c0={1,3}, c1={2}, c2={3}.
  cudaqx::tensor<uint8_t> pcm({4, 3});
  pcm.at({1, 0}) = 1;
  pcm.at({3, 0}) = 1;
  pcm.at({2, 1}) = 1;
  pcm.at({3, 2}) = 1;
  ASSERT_TRUE(cudaq::qec::pcm_is_sorted(pcm, 1));

  cudaqx::heterogeneous_map params;
  params.insert("window_size", std::size_t{3});
  params.insert("step_size", std::size_t{1});
  params.insert("num_syndromes_per_round", std::size_t{1});
  params.insert("straddle_start_round", false);
  params.insert("straddle_end_round", false);
  params.insert("inner_decoder_name", std::string("single_error_lut"));
  params.insert("inner_decoder_params", cudaqx::heterogeneous_map{});

  // Assert invalid_argument because window 0 starts at column 1 while window 1
  // starts at column 0.
  EXPECT_THROW(cudaq::qec::decoder::get("sliding_window",
                                        sliding_window_init(pcm), params),
               std::invalid_argument);
}
