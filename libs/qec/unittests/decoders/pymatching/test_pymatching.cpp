/*
 * SPDX-FileCopyrightText: Copyright (c) 2024 - 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cudaq/qec/decoder.h"
#include "cudaq/qec/decoding_task_graph.h"
#include <atomic>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

TEST(PyMatchingDecoder, checkRegularEdges) {
  using cudaq::qec::float_t;

  std::size_t block_size = 2;
  std::size_t syndrome_size = 3;
  cudaqx::heterogeneous_map custom_args;

  // clang-format off
  std::vector<uint8_t> H_vec = {1, 0,
                                1, 1,
                                0, 1};
  // clang-format on
  cudaqx::tensor<uint8_t> H;
  H.copy(H_vec.data(), {syndrome_size, block_size});
  auto d = cudaq::qec::decoder::get("pymatching", H, custom_args);

  // Activate error in column 0 and verify that the error is detected.
  std::vector<float_t> syndrome = {1, 1, 0};
  auto result = d->decode(syndrome);
  EXPECT_EQ(result.result[0], 1.0);
  EXPECT_EQ(result.result[1], 0.0);

  // Activate error in column 1 and verify that the error is detected.
  syndrome = {0, 1, 1};
  result = d->decode(syndrome);
  EXPECT_EQ(result.result[0], 0.0);
  EXPECT_EQ(result.result[1], 1.0);

  // Activate errors in columns 0 and 1 and verify that the errors are detected.
  syndrome = {1, 0, 1};
  result = d->decode(syndrome);
  EXPECT_EQ(result.result[0], 1.0);
  EXPECT_EQ(result.result[1], 1.0);
}

TEST(PyMatchingDecoder, drivesSingleWindowTaskGraph) {
  using namespace cudaq::qec;

  constexpr std::size_t block_size = 2;
  constexpr std::size_t syndrome_size = 3;
  const std::vector<uint8_t> H_vec = {1, 0, 1, 1, 0, 1};
  cudaqx::tensor<uint8_t> H;
  H.copy(H_vec.data(), {syndrome_size, block_size});

  auto direct = decoder::get("pymatching", H);
  task_graph_node_config node;
  node.id = "pymatching";
  node.kind = "single_window";
  node.d_sparse = {{0}, {1}, {2}};
  node.o_sparse = {{0}, {1}};
  node.decoder_instance = decoder::get("pymatching", H);
  std::vector<task_graph_node_config> nodes;
  nodes.push_back(std::move(node));
  auto graph = decoding_task_graph::from_topology(std::move(nodes));

  const std::vector<cudaq::qec::float_t> syndrome = {1, 1, 0};
  const auto direct_result = direct->decode(syndrome);
  std::vector<uint8_t> direct_hard;
  convert_vec_soft_to_hard(direct_result.result, direct_hard);
  ASSERT_TRUE(direct_result.converged);
  ASSERT_EQ(direct_hard, (std::vector<uint8_t>{1, 0}));

  measurement_results shot;
  shot.bits = {1, 1, 0};
  const auto batch = graph->run(shot);
  EXPECT_TRUE(batch.converged);
  EXPECT_EQ(batch.bits, direct_hard);

  graph->reset_decoder();
  ASSERT_TRUE(graph->enqueue_syndrome(shot.bits.data(), shot.bits.size()));
  EXPECT_EQ(std::vector<uint8_t>(graph->get_obs_corrections(),
                                 graph->get_obs_corrections() +
                                     graph->get_num_observables()),
            batch.bits);
}

TEST(PyMatchingDecoder, checkBoundaryEdges) {
  using cudaq::qec::float_t;

  std::size_t block_size = 3;
  std::size_t syndrome_size = 3;
  cudaqx::heterogeneous_map custom_args;

  // clang-format off
  std::vector<uint8_t> H_vec = {1, 0, 0,
                                0, 1, 0,
                                0, 0, 1};
  // clang-format on
  cudaqx::tensor<uint8_t> H;
  H.copy(H_vec.data(), {syndrome_size, block_size});
  auto d = cudaq::qec::decoder::get("pymatching", H, custom_args);

  // Activate error in column 0 and verify that the error is detected.
  std::vector<float_t> syndrome = {1, 0, 0};
  auto result = d->decode(syndrome);
  EXPECT_EQ(result.result[0], 1.0);
  EXPECT_EQ(result.result[1], 0.0);
  EXPECT_EQ(result.result[2], 0.0);

  // Activate error in column 1 and verify that the error is detected.
  syndrome = {0, 1, 0};
  result = d->decode(syndrome);
  EXPECT_EQ(result.result[0], 0.0);
  EXPECT_EQ(result.result[1], 1.0);
  EXPECT_EQ(result.result[2], 0.0);

  // Activate error in column 2 and verify that the error is detected.
  syndrome = {0, 0, 1};
  result = d->decode(syndrome);
  EXPECT_EQ(result.result[0], 0.0);
  EXPECT_EQ(result.result[1], 0.0);
  EXPECT_EQ(result.result[2], 1.0);

  syndrome = {0.5, 0, 0};
  result = d->decode(syndrome);
  EXPECT_EQ(result.result[0], 1.0);
  EXPECT_EQ(result.result[1], 0.0);
  EXPECT_EQ(result.result[2], 0.0);
}

TEST(PyMatchingDecoder, rejectsDuplicateSparseInput) {
  using index_type = cudaq::qec::sparse_binary_matrix::index_type;

  // Duplicate sparse entries are not allowed: callers that want GF(2)
  // duplicate-collapse semantics must canonicalize before constructing the
  // decoder.
  std::vector<std::vector<index_type>> nested = {{0, 0, 0}, {0, 1}, {1}};
  auto H = cudaq::qec::sparse_binary_matrix::from_nested_csc(
      /*num_rows=*/2, /*num_cols=*/3, nested);

  cudaqx::heterogeneous_map custom_args;
  EXPECT_THROW((void)cudaq::qec::decoder::get("pymatching", H, custom_args),
               std::invalid_argument);
}

TEST(PyMatchingDecoder, preservesCallerColumnOrderUnderNonCanonicalOrdering) {
  using cudaq::qec::float_t;

  std::size_t block_size = 4;
  std::size_t syndrome_size = 4;
  cudaqx::heterogeneous_map custom_args;

  // Column c is a boundary edge at row: col0->0, col1->1, col2->3, col3->2.
  // Topological order by row content is [0,1,3,2], i.e. columns 2 and 3 swap.
  // clang-format off
  std::vector<uint8_t> H_vec = {1, 0, 0, 0,
                                0, 1, 0, 0,
                                0, 0, 0, 1,
                                0, 0, 1, 0};
  // clang-format on
  cudaqx::tensor<uint8_t> H;
  H.copy(H_vec.data(), {syndrome_size, block_size});
  auto d = cudaq::qec::decoder::get("pymatching", H, custom_args);

  // Detector at row 3 is only touched by column 2. If columns were reordered to
  // [0,1,3,2], this would wrongly light up column 3.
  std::vector<float_t> syndrome = {0, 0, 0, 1};
  auto result = d->decode(syndrome);
  ASSERT_TRUE(result.converged);
  ASSERT_EQ(result.result.size(), 4u);
  EXPECT_EQ(result.result[0], 0.0);
  EXPECT_EQ(result.result[1], 0.0);
  EXPECT_EQ(result.result[2], 1.0);
  EXPECT_EQ(result.result[3], 0.0);

  // Detector at row 2 is only touched by column 3.
  syndrome = {0, 0, 1, 0};
  result = d->decode(syndrome);
  EXPECT_EQ(result.result[0], 0.0);
  EXPECT_EQ(result.result[1], 0.0);
  EXPECT_EQ(result.result[2], 0.0);
  EXPECT_EQ(result.result[3], 1.0);

  // Columns 0 and 1 are already in canonical position; verify they're
  // unaffected.
  syndrome = {1, 0, 0, 0};
  result = d->decode(syndrome);
  EXPECT_EQ(result.result[0], 1.0);
  EXPECT_EQ(result.result[1], 0.0);
  EXPECT_EQ(result.result[2], 0.0);
  EXPECT_EQ(result.result[3], 0.0);
}

TEST(PyMatchingDecoder, AcceptsAllMergeStrategiesAndRejectsUnknown) {
  cudaqx::tensor<uint8_t> H;
  std::vector<uint8_t> H_vec = {1};
  H.copy(H_vec.data(), {1, 1});

  for (const std::string &strategy :
       {"disallow", "independent", "smallest_weight", "keep_original",
        "replace"}) {
    cudaqx::heterogeneous_map params;
    params.insert("merge_strategy", strategy);
    std::unique_ptr<cudaq::qec::decoder> d;
    if (strategy == "disallow") {
      d = cudaq::qec::decoder::get("pymatching", H, params);
    } else {
      auto sparse_H = cudaq::qec::sparse_binary_matrix(H);
      auto O = cudaq::qec::sparse_binary_matrix::from_nested_csr(1, 1, {{0}});
      d = cudaq::qec::decoder::get(
          "pymatching",
          cudaq::qec::decoder_init(std::move(sparse_H), std::move(O)),
          cudaq::qec::decode_result_type::observables, params);
    }
    ASSERT_NE(d, nullptr) << strategy;
    auto result = d->decode(std::vector<cudaq::qec::float_t>{1.0});
    ASSERT_TRUE(result.converged) << strategy;
    ASSERT_EQ(result.result.size(), 1u) << strategy;
  }

  cudaqx::heterogeneous_map params;
  params.insert("merge_strategy", std::string("not_a_strategy"));
  EXPECT_THROW((void)cudaq::qec::decoder::get("pymatching", H, params),
               std::runtime_error);
}

// Parallel columns share one matching edge, so an error frame has to name one
// of them. The column named is the one whose parameters the graph actually
// holds after the merge: KEEP_ORIGINAL and INDEPENDENT retain the first
// column's observables, REPLACE adopts the last, SMALLEST_WEIGHT adopts
// whichever weight is smaller. Baseline main named the last column for every
// strategy, which contradicts the retained edge for the first two.
TEST(PyMatchingDecoder,
     ConstructionInputErrorOutputTracksMergedParallelEdgeColumn) {
  cudaqx::tensor<uint8_t> H;
  const std::vector<uint8_t> H_vec = {1, 1};
  H.copy(H_vec.data(), {1, 2});

  auto decode_with = [&](const std::string &strategy) {
    cudaqx::heterogeneous_map params;
    params.insert("merge_strategy", strategy);
    auto O = cudaq::qec::sparse_binary_matrix::from_csr(
        0, 2, std::vector<std::uint32_t>{0}, {});
    auto inputs = cudaq::qec::decoder_init(cudaq::qec::sparse_binary_matrix(H),
                                           std::move(O), {0.1, 0.2});
    auto decoder = cudaq::qec::decoder::get(
        "pymatching", std::move(inputs), cudaq::qec::decode_result_type::errors,
        params);
    return decoder->decode(std::vector<cudaq::qec::float_t>{1.0}).result;
  };

  EXPECT_EQ(decode_with("keep_original"),
            (std::vector<cudaq::qec::float_t>{1.0, 0.0}));
  EXPECT_EQ(decode_with("independent"),
            (std::vector<cudaq::qec::float_t>{1.0, 0.0}));
  EXPECT_EQ(decode_with("replace"),
            (std::vector<cudaq::qec::float_t>{0.0, 1.0}));
  EXPECT_EQ(decode_with("smallest_weight"),
            (std::vector<cudaq::qec::float_t>{0.0, 1.0}));
  EXPECT_THROW((void)decode_with("disallow"), std::invalid_argument);
}

TEST(PyMatchingDecoder, RejectsObservableMatrixWithWrongBlockSize) {
  cudaqx::tensor<uint8_t> H;
  std::vector<uint8_t> H_vec = {1, 0, 0, 1};
  H.copy(H_vec.data(), {2, 2});

  cudaqx::tensor<uint8_t> O({1, 3});
  O.at({0, 0}) = 1;
  EXPECT_THROW(
      (void)cudaq::qec::decoder_init(cudaq::qec::sparse_binary_matrix(H),
                                     cudaq::qec::sparse_binary_matrix(O)),
      std::invalid_argument);
}

TEST(PyMatchingDecoder, ObservableModelDoesNotSelectOutputBasis) {
  cudaqx::tensor<uint8_t> H;
  const std::vector<uint8_t> H_vec = {1, 0, 0, 1};
  H.copy(H_vec.data(), {2, 2});

  cudaqx::tensor<uint8_t> O;
  const std::vector<uint8_t> O_vec = {1, 1};
  O.copy(O_vec.data(), {1, 2});

  auto inputs = cudaq::qec::decoder_init(cudaq::qec::sparse_binary_matrix(H),
                                         cudaq::qec::sparse_binary_matrix(O),
                                         std::vector<double>{0.1, 0.1});

  auto error_decoder = cudaq::qec::decoder::get("pymatching", inputs);
  EXPECT_EQ(error_decoder->get_result_type(),
            cudaq::qec::decode_result_type::errors);
  const auto error_result = error_decoder->decode({1.0, 0.0});
  ASSERT_TRUE(error_result.converged);
  EXPECT_EQ(error_result.result, (std::vector<cudaq::qec::float_t>{1.0, 0.0}));

  auto observable_decoder = cudaq::qec::decoder::get(
      "pymatching", inputs, cudaq::qec::decode_result_type::observables);
  EXPECT_EQ(observable_decoder->get_result_type(),
            cudaq::qec::decode_result_type::observables);
  const auto observable_result = observable_decoder->decode({1.0, 0.0});
  ASSERT_TRUE(observable_result.converged);
  EXPECT_EQ(observable_result.result, (std::vector<cudaq::qec::float_t>{1.0}));

  EXPECT_THROW(
      (void)cudaq::qec::decoder::get(
          "pymatching", inputs,
          cudaq::qec::decoder_output_request{
              cudaq::qec::decode_result_type::observables,
              cudaq::qec::decoder_auxiliary_result_type::residual_detectors}),
      std::invalid_argument);
}

TEST(PyMatchingDecoder, ObservableModelDoesNotChangeErrorMergeDefault) {
  cudaqx::tensor<uint8_t> H;
  const std::vector<uint8_t> H_vec = {1, 1};
  H.copy(H_vec.data(), {1, 2});

  cudaqx::tensor<uint8_t> O;
  const std::vector<uint8_t> O_vec = {1, 0};
  O.copy(O_vec.data(), {1, 2});
  auto inputs = cudaq::qec::decoder_init(cudaq::qec::sparse_binary_matrix(H),
                                         cudaq::qec::sparse_binary_matrix(O),
                                         std::vector<double>{0.1, 0.2});

  // Parallel edges remain disallowed for error output even when O is model
  // data. Only an explicit observable-output request selects the independent
  // merge default used for detector-error models.
  EXPECT_THROW((void)cudaq::qec::decoder::get("pymatching", inputs),
               std::invalid_argument);
  EXPECT_THROW(
      (void)cudaq::qec::decoder::get("pymatching", inputs,
                                     cudaq::qec::decode_result_type::errors),
      std::invalid_argument);
  EXPECT_NO_THROW((void)cudaq::qec::decoder::get(
      "pymatching", inputs, cudaq::qec::decode_result_type::observables));
}

// Regression test: when two H columns share the same edge (parallel columns),
// edge2col_idx must record the column that the graph actually retains after the
// merge, not always the last one seen. Under KEEP_ORIGINAL / INDEPENDENT the
// first column wins; under SMALLEST_WEIGHT the lower-weight column wins; under
// REPLACE the last column wins.
TEST(PyMatchingDecoder, ErrorOutputTracksMergedParallelEdgeColumn) {
  using cudaq::qec::float_t;

  // Cols 0 and 1 are parallel — both connect detectors {row0, row1}.
  // Col 2 connects {row1, row2}.
  // clang-format off
  std::vector<uint8_t> H_vec = {1, 1, 0,
                                1, 1, 1,
                                0, 0, 1};
  // clang-format on
  cudaqx::tensor<uint8_t> H;
  H.copy(H_vec.data(), {3, 3});

  // KEEP_ORIGINAL retains the first column. INDEPENDENT's decoded edge
  // representation cannot distinguish parallel caller columns, so CUDA-QX
  // deterministically attributes it to the first column. Both name col 0.
  for (const std::string &strategy : {"keep_original", "independent"}) {
    cudaqx::heterogeneous_map params;
    params.insert("merge_strategy", strategy);
    auto d = cudaq::qec::decoder::get("pymatching", H, params);
    ASSERT_NE(d, nullptr) << strategy;

    std::vector<float_t> syndrome = {1.0, 1.0, 0.0};
    auto result = d->decode(syndrome);
    ASSERT_TRUE(result.converged) << strategy;
    ASSERT_EQ(result.result.size(), 3u) << strategy;
    EXPECT_EQ(result.result[0], 1.0) << strategy << ": col 0 must be flagged";
    EXPECT_EQ(result.result[1], 0.0)
        << strategy << ": col 1 must not be flagged";
    EXPECT_EQ(result.result[2], 0.0) << strategy;
  }

  // DISALLOW rejects a second parallel edge during graph construction.
  {
    cudaqx::heterogeneous_map params;
    params.insert("merge_strategy", std::string("disallow"));
    EXPECT_THROW((void)cudaq::qec::decoder::get("pymatching", H, params),
                 std::invalid_argument);
  }

  // Under SMALLEST_WEIGHT the lower-weight parallel column wins. The higher
  // error rate for col 1 gives it the lower matching weight.
  {
    cudaqx::heterogeneous_map params;
    params.insert("merge_strategy", std::string("smallest_weight"));
    auto inputs = cudaq::qec::decoder_init(
        cudaq::qec::sparse_binary_matrix(H), std::nullopt,
        std::vector<double>{0.01, 0.1, 0.01});
    auto d = cudaq::qec::decoder::get("pymatching", std::move(inputs),
                                      cudaq::qec::decode_result_type::errors,
                                      params);
    ASSERT_NE(d, nullptr);

    std::vector<float_t> syndrome = {1.0, 1.0, 0.0};
    auto result = d->decode(syndrome);
    ASSERT_TRUE(result.converged);
    ASSERT_EQ(result.result.size(), 3u);
    EXPECT_EQ(result.result[0], 0.0)
        << "col 0 must not be flagged under smallest_weight";
    EXPECT_EQ(result.result[1], 1.0)
        << "col 1 must be flagged under smallest_weight";
    EXPECT_EQ(result.result[2], 0.0);
  }

  // With equal weights, SMALLEST_WEIGHT keeps the existing edge, so the first
  // parallel column remains the result column.
  {
    cudaqx::heterogeneous_map params;
    params.insert("merge_strategy", std::string("smallest_weight"));
    auto d = cudaq::qec::decoder::get("pymatching", H, params);
    ASSERT_NE(d, nullptr);

    std::vector<float_t> syndrome = {1.0, 1.0, 0.0};
    auto result = d->decode(syndrome);
    ASSERT_TRUE(result.converged);
    ASSERT_EQ(result.result.size(), 3u);
    EXPECT_EQ(result.result[0], 1.0)
        << "col 0 must be flagged on a smallest_weight tie";
    EXPECT_EQ(result.result[1], 0.0)
        << "col 1 must not be flagged on a smallest_weight tie";
    EXPECT_EQ(result.result[2], 0.0);
  }

  // Under REPLACE the graph adopts the last column's edge — result must name
  // col 1.
  {
    cudaqx::heterogeneous_map params;
    params.insert("merge_strategy", std::string("replace"));
    auto d = cudaq::qec::decoder::get("pymatching", H, params);
    ASSERT_NE(d, nullptr);

    std::vector<float_t> syndrome = {1.0, 1.0, 0.0};
    auto result = d->decode(syndrome);
    ASSERT_TRUE(result.converged);
    ASSERT_EQ(result.result.size(), 3u);
    EXPECT_EQ(result.result[0], 0.0)
        << "col 0 must not be flagged under replace";
    EXPECT_EQ(result.result[1], 1.0) << "col 1 must be flagged under replace";
    EXPECT_EQ(result.result[2], 0.0);
  }
}

TEST(PyMatchingDecoder, PreparedLookupPreservesBoundaryMergesAndColumnOrder) {
  using namespace cudaq::qec;
  using cudaq::qec::float_t;
  // Boundary columns are separated by regular edges, and regular neighbors
  // are deliberately supplied out of order. The result must retain the
  // caller's columns, including the selected parallel boundary edge.
  const auto h =
      sparse_binary_matrix::from_nested_csc(4, 4, {{3}, {0, 2}, {3}, {0, 1}});
  for (const std::string strategy :
       {"independent", "keep_original", "smallest_weight", "replace"}) {
    cudaqx::heterogeneous_map params;
    params.insert("merge_strategy", strategy);
    auto dec = decoder::get("pymatching",
                            decoder_init(h, std::nullopt, {0.1, 0.1, 0.2, 0.1}),
                            decode_result_type::errors, params);
    const std::size_t boundary_column =
        strategy == "replace" || strategy == "smallest_weight" ? 2 : 0;
    for (std::size_t epoch = 0; epoch < 8; ++epoch)
      for (const auto &syndrome :
           std::vector<std::vector<float_t>>{{0, 0, 0, 1},
                                             {1, 0, 1, 0},
                                             {1, 1, 0, 0},
                                             {1, 1, 0, 1},
                                             {0, 0, 0, 0}}) {
        SCOPED_TRACE(strategy);
        const auto result = dec->decode(syndrome);
        ASSERT_TRUE(result.converged);
        ASSERT_EQ(result.result.size(), 4u);
        std::vector<float_t> expected(4);
        expected[boundary_column] = syndrome[3];
        expected[1] = syndrome[2];
        expected[3] = syndrome[1];
        EXPECT_EQ(result.result, expected);
      }
  }
}

TEST(PyMatchingDecoder, DecodesHighObservableIndicesAcrossPaths) {
  using cudaq::qec::float_t;

  // Exercise the packed-mask path at bit 32 and retain the vector-path
  // coverage at 64 observables; each identity edge flips only its matching bit.
  for (const std::size_t num_observables : {33u, 64u}) {
    cudaqx::tensor<uint8_t> H({num_observables, num_observables});
    cudaqx::tensor<uint8_t> O({num_observables, num_observables});
    for (std::size_t i = 0; i < num_observables; ++i) {
      H.at({i, i}) = 1;
      O.at({i, i}) = 1;
    }

    auto d = cudaq::qec::decoder::get(
        "pymatching",
        cudaq::qec::decoder_init(cudaq::qec::sparse_binary_matrix(H),
                                 cudaq::qec::sparse_binary_matrix(O)),
        cudaq::qec::decode_result_type::observables);
    // ASSERT: valid graph-like identity matrices must construct a decoder.
    ASSERT_NE(d, nullptr);

    // Decode several times on the same instance. At 64 observables PyMatching
    // writes the prediction through a caller-supplied buffer that it XORs into
    // rather than assigns, and that buffer is reused across calls, so a single
    // decode would still pass if it were not cleared per call: the flips would
    // instead leak into the following decode. Firing a different detector each
    // time, and revisiting one at the end, exercises that.
    for (const std::size_t fired : {num_observables - 1, std::size_t{0},
                                    num_observables / 2, num_observables - 1}) {
      std::vector<float_t> syndrome(num_observables, 0.0);
      syndrome[fired] = 1.0;
      auto result = d->decode(syndrome);
      // ASSERT: both observable decoding paths must successfully converge.
      ASSERT_TRUE(result.converged) << "num_observables=" << num_observables;
      // ASSERT: observable-aware decoding returns one result per O row.
      ASSERT_EQ(result.result.size(), num_observables);
      // ASSERT: the fired detector flips its own observable and nothing else,
      // so the high bit must not alias another bit through a narrow mask and no
      // flip may survive from an earlier decode.
      for (std::size_t i = 0; i < num_observables; ++i)
        EXPECT_EQ(result.result[i], i == fired ? 1.0 : 0.0)
            << "num_observables=" << num_observables << ", fired=" << fired
            << ", index=" << i;
    }
  }
}

// Hammer one decoder from two threads: every call must either return the right
// answer or be rejected, never return a corrupted one. Removing the guard fails
// this loudly, aborting on an out-of-bounds index or an escaped
// std::invalid_argument from inside PyMatching.
//
// Whether a run actually overlaps is up to the scheduler, so no rejection count
// is asserted. That the guard is released is covered by the sequential tests
// above, which decode repeatedly on one instance.
TEST(PyMatchingDecoder, RejectsOverlappingDecodeRatherThanCorrupting) {
  using cudaq::qec::float_t;

  constexpr std::size_t num_nodes = 40;
  cudaqx::tensor<uint8_t> H({num_nodes, num_nodes});
  for (std::size_t i = 0; i < num_nodes; ++i)
    H.at({i, i}) = 1;

  cudaqx::heterogeneous_map params;
  auto d = cudaq::qec::decoder::get("pymatching", H, params);
  ASSERT_NE(d, nullptr);

  std::atomic<int> rejected{0};
  std::atomic<int> corrupted{0};
  std::atomic<int> completed{0};
  // A decode runs in well under a microsecond, so without this barrier the
  // first thread finishes its loop before the second is even scheduled.
  std::atomic<bool> go{false};
  constexpr int iterations = 20000;

  // Each identity column is a boundary edge, so firing detector `fired` must
  // predict exactly error `fired`.
  auto hammer = [&](std::size_t fired) {
    std::vector<float_t> syndrome(num_nodes, 0.0);
    syndrome[fired] = 1.0;
    while (!go.load(std::memory_order_acquire))
      ;
    for (int iter = 0; iter < iterations; ++iter) {
      try {
        auto result = d->decode(syndrome);
        bool ok = result.converged && result.result.size() == num_nodes;
        for (std::size_t i = 0; ok && i < num_nodes; ++i)
          ok = result.result[i] == (i == fired ? 1.0 : 0.0);
        if (!ok)
          corrupted.fetch_add(1);
        completed.fetch_add(1);
      } catch (const std::runtime_error &) {
        rejected.fetch_add(1);
      }
    }
  };

  std::thread t0(hammer, 0);
  std::thread t1(hammer, num_nodes - 1);
  go.store(true, std::memory_order_release);
  t0.join();
  t1.join();

  EXPECT_EQ(corrupted.load(), 0);
  // No call failed in some third way.
  EXPECT_EQ(completed.load() + rejected.load(), 2 * iterations);
  // Rejecting everything would mean the guard is never released.
  EXPECT_GT(completed.load(), 0);
}

// -----------------------------------------------------------------------------
// Correlated matching (enable_correlations)
//
// These models are small enough to check by hand. A column with more than two
// detectors is one correlated mechanism: the decoder splits it into existing
// edges, and matching one of them lowers the weight of the others for a second
// matching pass. Weights below are log((1 - P) / P) of an edge's marginal P.
// -----------------------------------------------------------------------------
namespace {

using float_vec = std::vector<cudaq::qec::float_t>;

// Builds decoder inputs from dense row-major H and O. An empty O_vec gives an
// H-only model and an empty rate vector gives a model without error rates.
cudaq::qec::decoder_init make_inputs(std::size_t num_detectors,
                                     std::size_t num_observables,
                                     const std::vector<uint8_t> &H_vec,
                                     const std::vector<uint8_t> &O_vec,
                                     std::vector<double> rates) {
  const std::size_t num_errors = H_vec.size() / num_detectors;
  cudaqx::tensor<uint8_t> H;
  cudaqx::tensor<uint8_t> O;

  H.copy(H_vec.data(), {num_detectors, num_errors});
  if (O_vec.empty())
    return cudaq::qec::decoder_init(cudaq::qec::sparse_binary_matrix(H),
                                    std::nullopt, std::move(rates));
  O.copy(O_vec.data(), {num_observables, num_errors});
  return cudaq::qec::decoder_init(cudaq::qec::sparse_binary_matrix(H),
                                  cudaq::qec::sparse_binary_matrix(O),
                                  std::move(rates));
}

// Constructs a pymatching decoder with enable_correlations set as given and
// any further parameters taken from `params`.
auto get_pymatching(const cudaq::qec::decoder_init &inputs,
                    cudaq::qec::decode_result_type result_type,
                    bool enable_correlations,
                    cudaqx::heterogeneous_map params = {}) {
  params.insert("enable_correlations", enable_correlations);
  return cudaq::qec::decoder::get("pymatching", inputs, result_type, params);
}

// Returns the message of the std::invalid_argument thrown while constructing a
// correlated decoder, or an empty string when nothing (or anything else) is
// thrown.
std::string correlated_rejection(const cudaq::qec::decoder_init &inputs,
                                 cudaqx::heterogeneous_map params = {}) {
  try {
    (void)get_pymatching(inputs, cudaq::qec::decode_result_type::errors, true,
                         params);
  } catch (const std::invalid_argument &e) {
    return e.what();
  } catch (const std::exception &) {
    return {};
  }
  return {};
}

// Four detectors and one observable.
//
//   c0  D0-D1        p = 0.001
//   c1  D0-boundary  p = 0.3    flips L0
//   c2  D1-boundary  p = 0.3
//   c3  D2-D3        p = 0.15
//   c4  D0 D1 D2 D3  p = 0.1    splits into D0-D1 and D2-D3
//
// Marginals: D0-D1 0.1008 (weight 2.19), D2-D3 0.22 (weight 1.27), boundary
// edges 0.3 (weight 0.85 each, 1.69 for the pair).
//
// With all four detectors firing, D2 and D3 can only be matched to each other.
// D0 and D1 are cheaper through the two boundary edges (1.69) than directly
// (2.19), so one matching pass flips L0. Matching D2-D3 implies D0-D1 with
// probability 0.1 / 0.22 = 0.45 (weight 0.18), so the second pass takes the
// direct edge and does not flip L0.
cudaq::qec::decoder_init correlated_model() {
  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 1, 0, 0, 1,
                                      1, 0, 1, 0, 1,
                                      0, 0, 0, 1, 1,
                                      0, 0, 0, 1, 1};
  // clang-format on
  const std::vector<uint8_t> O_vec = {0, 1, 0, 0, 0};
  return make_inputs(4, 1, H_vec, O_vec, {0.001, 0.3, 0.3, 0.15, 0.1});
}

// correlated_model() with c4 already split into two graphlike columns. The
// edge marginals are identical; only the knowledge that the two halves of c4
// fire together is lost.
cudaq::qec::decoder_init decomposed_model() {
  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 1, 0, 0, 1, 0,
                                      1, 0, 1, 0, 1, 0,
                                      0, 0, 0, 1, 0, 1,
                                      0, 0, 0, 1, 0, 1};
  // clang-format on
  const std::vector<uint8_t> O_vec = {0, 1, 0, 0, 0, 0};
  return make_inputs(4, 1, H_vec, O_vec, {0.001, 0.3, 0.3, 0.15, 0.1, 0.1});
}

} // namespace

TEST(PyMatchingDecoder, CorrelationsChangeObservablePrediction) {
  using cudaq::qec::decode_result_type;

  auto correlated =
      get_pymatching(correlated_model(), decode_result_type::observables, true);
  auto uncorrelated = get_pymatching(decomposed_model(),
                                     decode_result_type::observables, false);

  const auto correlated_result = correlated->decode({1.0, 1.0, 1.0, 1.0});
  ASSERT_TRUE(correlated_result.converged);
  EXPECT_EQ(correlated_result.result, (float_vec{0.0}));

  // Same edge weights without the correlation: the boundary edges win.
  const auto uncorrelated_result = uncorrelated->decode({1.0, 1.0, 1.0, 1.0});
  ASSERT_TRUE(uncorrelated_result.converged);
  EXPECT_EQ(uncorrelated_result.result, (float_vec{1.0}));
}

TEST(PyMatchingDecoder, CorrelationsOffStillRejectsHyperedgeColumn) {
  using cudaq::qec::decode_result_type;

  // Absent and explicitly false behave alike.
  EXPECT_THROW((void)cudaq::qec::decoder::get("pymatching", correlated_model(),
                                              decode_result_type::observables),
               std::runtime_error);
  EXPECT_THROW((void)get_pymatching(correlated_model(),
                                    decode_result_type::observables, false),
               std::runtime_error);
}

// Without a column wider than two detectors there is nothing to correlate, so
// the option must not change any result.
TEST(PyMatchingDecoder, CorrelationsWithGraphlikeModelMatchUncorrelated) {
  using cudaq::qec::decode_result_type;

  cudaqx::heterogeneous_map independent;
  independent.insert("merge_strategy", std::string("independent"));

  for (const auto result_type :
       {decode_result_type::observables, decode_result_type::errors}) {
    auto correlated =
        get_pymatching(decomposed_model(), result_type, true, independent);
    auto uncorrelated =
        get_pymatching(decomposed_model(), result_type, false, independent);
    // D2 and D3 have no boundary edge, so they must fire together.
    for (const float_vec &syndrome :
         {float_vec{0, 0, 0, 0}, float_vec{1, 0, 0, 0}, float_vec{0, 1, 0, 0},
          float_vec{1, 1, 0, 0}, float_vec{0, 0, 1, 1}, float_vec{1, 0, 1, 1},
          float_vec{0, 1, 1, 1}, float_vec{1, 1, 1, 1}}) {
      const auto expected = uncorrelated->decode(syndrome);
      const auto actual = correlated->decode(syndrome);
      ASSERT_TRUE(actual.converged);
      EXPECT_EQ(actual.result, expected.result);
    }
  }
}

// An error frame names graphlike columns only: the matched edges D0-D1 and
// D2-D3 are reported as c0 and c3, never as the hyperedge column c4.
TEST(PyMatchingDecoder, CorrelatedErrorOutputNamesGraphlikeColumns) {
  using cudaq::qec::decode_result_type;

  auto correlated =
      get_pymatching(correlated_model(), decode_result_type::errors, true);
  const auto result = correlated->decode({1.0, 1.0, 1.0, 1.0});
  ASSERT_TRUE(result.converged);
  EXPECT_EQ(result.result, (float_vec{1.0, 0.0, 0.0, 1.0, 0.0}));

  // No D2-D3 match, so nothing is reweighted and the boundary edges win.
  const auto pair_result = correlated->decode({1.0, 1.0, 0.0, 0.0});
  ASSERT_TRUE(pair_result.converged);
  EXPECT_EQ(pair_result.result, (float_vec{0.0, 1.0, 1.0, 0.0, 0.0}));
}

// The second pass lowers edge weights in place. If they were not restored, the
// D0-D1 edge would stay cheap and the next decode would stop flipping L0.
TEST(PyMatchingDecoder, CorrelatedDecodeRestoresWeights) {
  using cudaq::qec::decode_result_type;

  auto reused =
      get_pymatching(correlated_model(), decode_result_type::observables, true);
  auto fresh =
      get_pymatching(correlated_model(), decode_result_type::observables, true);

  for (int repeat = 0; repeat < 3; ++repeat) {
    EXPECT_EQ(reused->decode({1.0, 1.0, 1.0, 1.0}).result, (float_vec{0.0}));
    EXPECT_EQ(reused->decode({1.0, 1.0, 0.0, 0.0}).result, (float_vec{1.0}));
  }
  EXPECT_EQ(fresh->decode({1.0, 1.0, 0.0, 0.0}).result, (float_vec{1.0}));
}

// A hyperedge with two valid splits takes the one whose edges are more probable
// on their own.
//
//   c0  D0-D1        p = 0.001
//   c1  D2-D3        p = 0.001
//   c2  D0-D2        p = 0.15
//   c3  D1-D3        p = 0.001
//   c4  D1-boundary  p = 0.3    flips L0
//   c5  D3-boundary  p = 0.3
//   c6  D0 D1 D2 D3  p = 0.1
//
// {D0-D1, D2-D3} is visited first but has probability 1e-6, against 1.5e-4 for
// {D0-D2, D1-D3}, so the second is taken. Matching D0-D2 then lowers D1-D3
// from 2.19 to 0.18, below the boundary pair (1.69), and L0 is not flipped.
// With the first split D1-D3 would stay at 6.9 and L0 would flip.
TEST(PyMatchingDecoder, CorrelatedSplitPrefersMostLikelyEdges) {
  using cudaq::qec::decode_result_type;

  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 0, 1, 0, 0, 0, 1,
                                      1, 0, 0, 1, 1, 0, 1,
                                      0, 1, 1, 0, 0, 0, 1,
                                      0, 1, 0, 1, 0, 1, 1};
  // clang-format on
  const std::vector<uint8_t> O_vec = {0, 0, 0, 0, 1, 0, 0};
  const auto inputs = make_inputs(4, 1, H_vec, O_vec,
                                  {0.001, 0.001, 0.15, 0.001, 0.3, 0.3, 0.1});

  auto decoder = get_pymatching(inputs, decode_result_type::observables, true);
  const auto result = decoder->decode({1.0, 1.0, 1.0, 1.0});
  ASSERT_TRUE(result.converged);
  EXPECT_EQ(result.result, (float_vec{0.0}));
}

// correlated_model() plus D0-D2 (p = 0.15) and D1-D3 (p = 0.001), so the
// hyperedge has two valid splits of equal probability, 1.5e-4. Splits are
// visited lowest detector first with partners in ascending order, as in Stim's
// global decomposition pass, and a tie keeps the first: {D0-D1, D2-D3}. The
// other split would correlate D0-D2 with D1-D3, leave D0-D1 at weight 6.9 and
// flip L0.
TEST(PyMatchingDecoder, CorrelatedSplitTieKeepsFirstInSearchOrder) {
  using cudaq::qec::decode_result_type;

  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 1, 0, 0, 1, 1, 0,
                                      1, 0, 1, 0, 1, 0, 1,
                                      0, 0, 0, 1, 1, 1, 0,
                                      0, 0, 0, 1, 1, 0, 1};
  // clang-format on
  const std::vector<uint8_t> O_vec = {0, 1, 0, 0, 0, 0, 0};
  const auto inputs = make_inputs(4, 1, H_vec, O_vec,
                                  {0.001, 0.3, 0.3, 0.15, 0.1, 0.15, 0.001});

  auto decoder = get_pymatching(inputs, decode_result_type::observables, true);
  const auto result = decoder->decode({1.0, 1.0, 1.0, 1.0});
  ASSERT_TRUE(result.converged);
  EXPECT_EQ(result.result, (float_vec{0.0}));
}

// Two three-part splits with the same edge probabilities in a different
// order: their summed logs differ in the last bit, and whichever is visited
// second must not win on that.
//
//   c0  D0-D1   c1  D2-D3   c2  D4-D5    visited first
//   c3  D0-D2   c4  D1-D4   c5  D3-D5
//   c6  D0 D1 D2 D3 D4 D5   p = 0.1
//
// The split taken gains the hyperedge's probability on its edges, so with
// every detector firing the error frame names its three columns.
TEST(PyMatchingDecoder, CorrelatedSplitTieSurvivesRounding) {
  using cudaq::qec::decode_result_type;

  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 0, 0, 1, 0, 0, 1,
                                      1, 0, 0, 0, 1, 0, 1,
                                      0, 1, 0, 1, 0, 0, 1,
                                      0, 1, 0, 0, 0, 1, 1,
                                      0, 0, 1, 0, 1, 0, 1,
                                      0, 0, 1, 0, 0, 1, 1};
  // clang-format on
  const std::vector<uint8_t> O_vec(7, 0);
  // Either order of the unequal rate: one rounds the first split's sum below
  // the second's, the other above.
  const std::vector<std::vector<double>> orders = {
      {0.0001, 0.0001, 0.001, 0.001, 0.0001, 0.0001, 0.1},
      {0.001, 0.0001, 0.0001, 0.0001, 0.0001, 0.001, 0.1}};

  for (const auto &rates : orders) {
    auto decoder = get_pymatching(make_inputs(6, 1, H_vec, O_vec, rates),
                                  decode_result_type::errors, true);
    const auto result = decoder->decode({1.0, 1.0, 1.0, 1.0, 1.0, 1.0});
    ASSERT_TRUE(result.converged);
    EXPECT_EQ(result.result, (float_vec{1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0}));
  }
}

// A split is valid only if its parts' observables combine to the column's.
//
//   c0  D0-D1        p = 0.01
//   c1  D2-D3        p = 0.01
//   c2  D0-D2        p = 0.15    flips L1
//   c3  D1-D3        p = 0.0001
//   c4  D1-boundary  p = 0.3     flips L0
//   c5  D3-boundary  p = 0.3
//   c6  D0 D1 D2 D3  p = 0.1     flips L1
//
// {D0-D1, D2-D3} is the more probable split (1e-4 against 1.5e-5) but flips
// nothing, so it is not valid and {D0-D2, D1-D3} is taken. Matching D0-D2 then
// lowers D1-D3 from 2.20 to 0.18, below the boundary pair (1.69): L0 is not
// flipped and L1 is. Had the first split been taken, the boundary edges would
// win and L0 would flip.
TEST(PyMatchingDecoder, CorrelatedSplitHonoursObservables) {
  using cudaq::qec::decode_result_type;

  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 0, 1, 0, 0, 0, 1,
                                      1, 0, 0, 1, 1, 0, 1,
                                      0, 1, 1, 0, 0, 0, 1,
                                      0, 1, 0, 1, 0, 1, 1};
  const std::vector<uint8_t> O_vec = {0, 0, 0, 0, 1, 0, 0,
                                      0, 0, 1, 0, 0, 0, 1};
  // clang-format on
  const auto inputs = make_inputs(4, 2, H_vec, O_vec,
                                  {0.01, 0.01, 0.15, 0.0001, 0.3, 0.3, 0.1});

  auto decoder = get_pymatching(inputs, decode_result_type::observables, true);
  const auto result = decoder->decode({1.0, 1.0, 1.0, 1.0});
  ASSERT_TRUE(result.converged);
  EXPECT_EQ(result.result, (float_vec{0.0, 1.0}));
}

// correlated_model() with c4 also flipping L0. {D0-D1, D2-D3} no longer
// accounts for the observable, but {D0-boundary, D1-boundary, D2-D3} does, so
// a split may use boundary edges and more than two parts.
TEST(PyMatchingDecoder, CorrelatedSplitMayUseBoundaryEdges) {
  using cudaq::qec::decode_result_type;

  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 1, 0, 0, 1,
                                      1, 0, 1, 0, 1,
                                      0, 0, 0, 1, 1,
                                      0, 0, 0, 1, 1};
  // clang-format on
  const std::vector<uint8_t> O_vec = {0, 1, 0, 0, 1};
  const auto inputs =
      make_inputs(4, 1, H_vec, O_vec, {0.001, 0.3, 0.3, 0.15, 0.1});

  auto decoder = get_pymatching(inputs, decode_result_type::observables, true);
  // The boundary edges now carry the hyperedge's probability as well (marginal
  // 0.34, weight 0.66 each) and D0-D1 is left at 6.9, so L0 flips.
  const auto result = decoder->decode({1.0, 1.0, 1.0, 1.0});
  ASSERT_TRUE(result.converged);
  EXPECT_EQ(result.result, (float_vec{1.0}));
}

TEST(PyMatchingDecoder, CorrelationsRejectInvalidModels) {
  // Correlations are derived from probabilities, so rates are required.
  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 1, 0, 0, 1,
                                      1, 0, 1, 0, 1,
                                      0, 0, 0, 1, 1,
                                      0, 0, 0, 1, 1};
  // clang-format on
  const std::vector<uint8_t> O_vec = {0, 1, 0, 0, 0};
  EXPECT_NE(correlated_rejection(make_inputs(4, 1, H_vec, O_vec, {}))
                .find("error_rate_vec"),
            std::string::npos);

  // The marginals assume parallel edges combine as independent events.
  cudaqx::heterogeneous_map smallest_weight;
  smallest_weight.insert("merge_strategy", std::string("smallest_weight"));
  EXPECT_NE(correlated_rejection(correlated_model(), smallest_weight)
                .find("merge_strategy"),
            std::string::npos);
  cudaqx::heterogeneous_map independent;
  independent.insert("merge_strategy", std::string("independent"));
  EXPECT_NO_THROW((void)get_pymatching(correlated_model(),
                                       cudaq::qec::decode_result_type::errors,
                                       true, independent));

  // Beside D0-D1 the wide column leaves three detectors, one more than an
  // edge of its own could hold.
  // clang-format off
  const std::vector<uint8_t> no_split_H = {1, 1,
                                           1, 1,
                                           0, 1,
                                           0, 1,
                                           0, 1};
  // clang-format on
  const std::vector<uint8_t> no_split_O = {0, 0};
  EXPECT_NE(correlated_rejection(
                make_inputs(5, 1, no_split_H, no_split_O, {0.1, 0.1}))
                .find("cannot be split"),
            std::string::npos);

  // The only split by detectors flips nothing, but the column flips L0.
  // clang-format off
  const std::vector<uint8_t> mismatch_H = {1, 0, 1,
                                           1, 0, 1,
                                           0, 1, 1,
                                           0, 1, 1};
  // clang-format on
  const std::vector<uint8_t> mismatch_O = {0, 0, 1};
  EXPECT_NE(correlated_rejection(
                make_inputs(4, 1, mismatch_H, mismatch_O, {0.1, 0.1, 0.1}))
                .find("cannot be split"),
            std::string::npos);

  // One detector more than the split search can track.
  const std::vector<uint8_t> wide_H(65, 1);
  const std::vector<uint8_t> wide_O = {0};
  EXPECT_NE(correlated_rejection(make_inputs(65, 1, wide_H, wide_O, {0.1}))
                .find("at most 64"),
            std::string::npos);
}

// The split search is exponential in the edges that join a column's own
// detectors, so it is given a budget: a column on 20 detectors with every pair
// edge has 654,729,075 splits and is refused, not searched for minutes.
TEST(PyMatchingDecoder, CorrelationsRejectASplitSearchOverBudget) {
  const std::size_t num_detectors = 20;
  const std::size_t num_pairs = num_detectors * (num_detectors - 1) / 2;
  const std::size_t num_columns = num_pairs + 1;
  std::vector<uint8_t> H_vec(num_detectors * num_columns, 0);
  const std::vector<uint8_t> O_vec(num_columns, 0);
  std::vector<double> rates(num_columns, 0.1);
  std::size_t col = 0;

  for (std::size_t a = 0; a < num_detectors; ++a)
    for (std::size_t b = a + 1; b < num_detectors; ++b, ++col) {
      H_vec[a * num_columns + col] = 1;
      H_vec[b * num_columns + col] = 1;
      // Later pairs are likelier, so each split found is beaten again.
      rates[col] = 0.001 + 0.001 * static_cast<double>(col);
    }
  for (std::size_t d = 0; d < num_detectors; ++d)
    H_vec[d * num_columns + num_pairs] = 1;

  const auto message =
      correlated_rejection(make_inputs(num_detectors, 1, H_vec, O_vec, rates));
  EXPECT_NE(message.find("column 190"), std::string::npos) << message;
  EXPECT_NE(message.find("split search"), std::string::npos) << message;
}

// The budget leaves room for a dense column of realistic width: eight
// detectors with every pair and boundary edge.
TEST(PyMatchingDecoder, CorrelationsSplitADenseColumnWithinBudget) {
  const std::size_t num_detectors = 8;
  const std::size_t num_pairs = num_detectors * (num_detectors - 1) / 2;
  const std::size_t num_columns = num_pairs + num_detectors + 1;
  std::vector<uint8_t> H_vec(num_detectors * num_columns, 0);
  const std::vector<uint8_t> O_vec(num_columns, 0);
  std::vector<double> rates(num_columns, 0.1);
  std::size_t col = 0;

  for (std::size_t a = 0; a < num_detectors; ++a)
    for (std::size_t b = a + 1; b < num_detectors; ++b, ++col) {
      H_vec[a * num_columns + col] = 1;
      H_vec[b * num_columns + col] = 1;
      rates[col] = 0.001 + 0.001 * static_cast<double>(col);
    }
  for (std::size_t d = 0; d < num_detectors; ++d, ++col) {
    H_vec[d * num_columns + col] = 1;
    H_vec[d * num_columns + num_columns - 1] = 1;
  }

  EXPECT_NO_THROW(
      (void)get_pymatching(make_inputs(num_detectors, 1, H_vec, O_vec, rates),
                           cudaq::qec::decode_result_type::errors, true));
}

// A split is only trusted once it reproduces the column's observables, so a
// model that names none is refused: absent, or present with no rows, which is
// what a windowed decoder hands its inner decoders.
TEST(PyMatchingDecoder, CorrelationsRequireObservables) {
  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 1, 0, 0, 1,
                                      1, 0, 1, 0, 1,
                                      0, 0, 0, 1, 1,
                                      0, 0, 0, 1, 1};
  // clang-format on
  const std::vector<double> rates = {0.001, 0.3, 0.3, 0.15, 0.1};
  cudaqx::tensor<uint8_t> H;
  H.copy(H_vec.data(), {4, 5});

  EXPECT_NE(correlated_rejection(make_inputs(4, 0, H_vec, {}, rates))
                .find("observable"),
            std::string::npos);

  auto no_rows = cudaq::qec::sparse_binary_matrix::from_csr(
      0, 5, std::vector<std::uint32_t>{0}, {});
  EXPECT_NE(correlated_rejection(
                cudaq::qec::decoder_init(cudaq::qec::sparse_binary_matrix(H),
                                         std::move(no_rows), rates))
                .find("observable"),
            std::string::npos);

  // Uncorrelated decoding of a graphlike model still needs no observables.
  const std::vector<uint8_t> graphlike_H = {1, 1, 0, 1, 0, 1};
  EXPECT_NO_THROW(
      (void)get_pymatching(make_inputs(2, 0, graphlike_H, {}, {0.1, 0.1, 0.1}),
                           cudaq::qec::decode_result_type::errors, false));
}

// A wide column that cannot be split into existing edges may leave at most
// two detectors as an edge of its own, a remnant edge, which then exists only
// as a part of that column.
//
//   c0  D0-D1     p = 0.01
//   c1  D0 D1 D2  p = 0.1    flips L0
//
// No column provides an edge at D2, so c1 splits into D0-D1 and a new D2
// boundary edge, which takes what is left of c1's observables: L0. In an error
// frame the new edge is c1 without its other part, that is c1 and c0 together.
TEST(PyMatchingDecoder, CorrelatedSplitAddsARemnantEdge) {
  using cudaq::qec::decode_result_type;

  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 1,
                                      1, 1,
                                      0, 1};
  // clang-format on
  const std::vector<uint8_t> O_vec = {0, 1};
  const auto inputs = make_inputs(3, 1, H_vec, O_vec, {0.01, 0.1});
  auto errors = get_pymatching(inputs, decode_result_type::errors, true);
  auto observables =
      get_pymatching(inputs, decode_result_type::observables, true);

  // D2 alone: the remnant edge. c0 and c1 together fire exactly D2.
  EXPECT_EQ(errors->decode({0.0, 0.0, 1.0}).result, (float_vec{1.0, 1.0}));
  EXPECT_EQ(observables->decode({0.0, 0.0, 1.0}).result, (float_vec{1.0}));

  // All three: D0-D1 and the remnant edge, which together are c1. c0 is
  // named once by its own edge and once by the remnant, so it cancels.
  EXPECT_EQ(errors->decode({1.0, 1.0, 1.0}).result, (float_vec{0.0, 1.0}));
  EXPECT_EQ(observables->decode({1.0, 1.0, 1.0}).result, (float_vec{1.0}));

  // D0 and D1: c0 as before.
  EXPECT_EQ(errors->decode({1.0, 1.0, 0.0}).result, (float_vec{1.0, 0.0}));
  EXPECT_EQ(observables->decode({1.0, 1.0, 0.0}).result, (float_vec{0.0}));
}

// An error result is also available as the list of columns that fired, each
// once: the columns the dense result sets. A column that a remnant edge
// names a second time cancels in the list as it does in the frame, and the
// list's earlier contents are discarded. A decoder built for observables
// has no columns to list.
TEST(PyMatchingDecoder, FiredColumnsAreTheErrorResultsColumns) {
  using cudaq::qec::decode_result_type;
  const auto expect_same = [](cudaq::qec::decoder &dec,
                              const float_vec &syndrome) {
    auto *lister = dynamic_cast<cudaq::qec::fired_column_provider *>(&dec);
    std::vector<std::uint32_t> fired{7, 7};
    std::vector<std::uint32_t> want;
    ASSERT_NE(lister, nullptr);
    const auto dense = dec.decode(syndrome);
    for (std::uint32_t c = 0; c < dense.result.size(); ++c)
      if (dense.result[c] != 0.0)
        want.push_back(c);
    EXPECT_TRUE(lister->decode_fired_columns(syndrome, fired));
    std::sort(fired.begin(), fired.end());
    EXPECT_EQ(fired, want);
  }; // end - expect_same()
  // clang-format off
  const std::vector<uint8_t> remnant_H = {1, 1,
                                          1, 1,
                                          0, 1};
  // clang-format on
  auto graphlike =
      get_pymatching(decomposed_model(), decode_result_type::errors, false,
                     {{"merge_strategy", std::string("smallest_weight")}});
  auto correlated =
      get_pymatching(correlated_model(), decode_result_type::errors, true);
  auto remnant =
      get_pymatching(make_inputs(3, 1, remnant_H, {0, 1}, {0.01, 0.1}),
                     decode_result_type::errors, true);
  auto observables =
      get_pymatching(correlated_model(), decode_result_type::observables, true);
  std::vector<std::uint32_t> fired;
  for (const auto &syndrome : {float_vec{1, 1, 1, 1}, float_vec{1, 1, 0, 0},
                               float_vec{0, 0, 1, 1}, float_vec{0, 0, 0, 0}}) {
    expect_same(*graphlike, syndrome);
    expect_same(*correlated, syndrome);
  }
  // All three detectors: c0 is named by its own edge and by the remnant.
  for (const auto &syndrome :
       {float_vec{0, 0, 1}, float_vec{1, 1, 1}, float_vec{1, 1, 0}})
    expect_same(*remnant, syndrome);

  auto *lister =
      dynamic_cast<cudaq::qec::fired_column_provider *>(observables.get());
  ASSERT_NE(lister, nullptr);
  EXPECT_THROW(lister->decode_fired_columns({1, 1, 1, 1}, fired),
               std::runtime_error);
  EXPECT_THROW(graphlike->decode({1, 1}), std::invalid_argument);
  EXPECT_THROW(
      dynamic_cast<cudaq::qec::fired_column_provider *>(graphlike.get())
          ->decode_fired_columns({1, 1}, fired),
      std::invalid_argument);
} // end - TEST(PyMatchingDecoder, FiredColumnsAreTheErrorResultsColumns)

// Two wide columns may leave the same detectors. They share one remnant edge,
// which an error frame reports through the first of them.
//
//   c0  D0-D1     p = 0.01
//   c1  D2-D3     p = 0.01
//   c2  D0 D1 D4  p = 0.1
//   c3  D2 D3 D4  p = 0.1
TEST(PyMatchingDecoder, CorrelatedRemnantEdgeIsSharedAndReportedByTheFirst) {
  using cudaq::qec::decode_result_type;

  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 0, 1, 0,
                                      1, 0, 1, 0,
                                      0, 1, 0, 1,
                                      0, 1, 0, 1,
                                      0, 0, 1, 1};
  // clang-format on
  const std::vector<uint8_t> O_vec = {0, 0, 0, 0};
  const auto inputs = make_inputs(5, 1, H_vec, O_vec, {0.01, 0.01, 0.1, 0.1});
  auto decoder = get_pymatching(inputs, decode_result_type::errors, true);

  EXPECT_EQ(decoder->decode({0.0, 0.0, 0.0, 0.0, 1.0}).result,
            (float_vec{1.0, 0.0, 1.0, 0.0}));
  // With D2 and D3 as well, D2-D3 is matched beside the remnant edge.
  EXPECT_EQ(decoder->decode({0.0, 0.0, 1.0, 1.0, 1.0}).result,
            (float_vec{1.0, 1.0, 1.0, 0.0}));
}

// Columns that share a remnant edge must agree on its observables: the edge
// can carry only one set, so a column that leaves it another would decode to
// the wrong logical.
//
//   c0  D0-D1     p = 0.01
//   c1  D2-D3     p = 0.01
//   c2  D0 D1 D4  p = 0.1
//   c3  D2 D3 D4  p = 0.1
TEST(PyMatchingDecoder, CorrelatedSharedRemnantEdgeMustAgreeOnObservables) {
  using cudaq::qec::decode_result_type;

  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 0, 1, 0,
                                      1, 0, 1, 0,
                                      0, 1, 0, 1,
                                      0, 1, 0, 1,
                                      0, 0, 1, 1};
  // clang-format on
  const std::vector<double> rates = {0.01, 0.01, 0.1, 0.1};

  // c2 leaves the D4 boundary edge no observable and c3 leaves it L0.
  const auto disagreeing = make_inputs(5, 1, H_vec, {0, 0, 0, 1}, rates);
  const auto message = correlated_rejection(disagreeing);
  EXPECT_NE(message.find("columns 2 and 3"), std::string::npos) << message;
  EXPECT_NE(message.find("observables"), std::string::npos) << message;
  EXPECT_THROW(
      (void)get_pymatching(disagreeing, decode_result_type::observables, true),
      std::invalid_argument);

  // Both leave it L0: one edge, which flips L0.
  const auto agreeing = make_inputs(5, 1, H_vec, {0, 0, 1, 1}, rates);
  auto observables =
      get_pymatching(agreeing, decode_result_type::observables, true);
  EXPECT_EQ(observables->decode({0.0, 0.0, 0.0, 0.0, 1.0}).result,
            (float_vec{1.0}));
  EXPECT_NO_THROW(
      (void)get_pymatching(agreeing, decode_result_type::errors, true));
}

// A remnant edge is a last resort: with a split into existing edges the
// column takes that, and a detector that some column already has an edge on
// is never given a second, new one.
TEST(PyMatchingDecoder, CorrelatedRemnantEdgeNeedsDetectorsNoColumnProvides) {
  using cudaq::qec::decode_result_type;

  // c2 flips L0, which D0-D1 and the D2 boundary edge of c1 do not. The edge
  // at D2 exists, so it cannot be had again with other observables.
  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 0, 1,
                                      1, 0, 1,
                                      0, 1, 1};
  // clang-format on
  const std::vector<uint8_t> O_vec = {0, 0, 1};
  EXPECT_NE(
      correlated_rejection(make_inputs(3, 1, H_vec, O_vec, {0.01, 0.15, 0.1}))
          .find("cannot be split"),
      std::string::npos);

  // correlated_model() has a full split, D0-D1 and D2-D3, and keeps it: the
  // error frame names those two columns and no remnant.
  auto decoder =
      get_pymatching(correlated_model(), decode_result_type::errors, true);
  EXPECT_EQ(decoder->decode({1.0, 1.0, 1.0, 1.0}).result,
            (float_vec{1.0, 0.0, 0.0, 1.0, 0.0}));
}

// -----------------------------------------------------------------------------
// Correlated matching on a window's model
//
// A windowed decoder hands its inner decoder a slice of the model. Two kinds
// of column in that slice are not whole fault mechanisms, and the window names
// them: truncated_columns, which a window boundary has cut, and
// virtual_columns, which stand for something other than a fault.
// -----------------------------------------------------------------------------
namespace {

// Parameters naming a window's truncated and virtual columns.
cudaqx::heterogeneous_map
window_columns(const std::vector<std::size_t> &truncated,
               const std::vector<std::size_t> &virtual_columns) {
  cudaqx::heterogeneous_map params;
  if (!truncated.empty())
    params.insert("truncated_columns", truncated);
  if (!virtual_columns.empty())
    params.insert("virtual_columns", virtual_columns);
  return params;
}

} // namespace

// A virtual column is in the graph like any other, but it is not a fault, so a
// split may not use it and it adds nothing to an edge's probability.
//
//   c0  D0-D1        p = 0.01
//   c1  D1-D2        p = 0.01
//   c2  D2-boundary  p = 0.01
//   c3  D0-boundary  p = 0.001
//   c4  D0 D1 D2     p = 0.1
//   c5  D0-boundary  p = 0.4    virtual
//
// c4 splits into {D0-D1, D2-boundary} (1e-4) or {D0-boundary, D1-D2}. The
// second is 1e-5 on the fault columns alone and 4e-3 if c5 counted. With c5
// excluded the first is taken, D0-D1 and D2-boundary carry c4's probability
// (weight 2.11 each) and explain all three detectors; had c5 counted, the
// D0 boundary edge and D1-D2 would.
TEST(PyMatchingDecoder, CorrelatedSplitIgnoresVirtualColumns) {
  using cudaq::qec::decode_result_type;

  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 0, 0, 1, 1, 1,
                                      1, 1, 0, 0, 1, 0,
                                      0, 1, 1, 0, 1, 0};
  // clang-format on
  const std::vector<uint8_t> O_vec = {0, 0, 0, 0, 0, 0};
  const auto inputs =
      make_inputs(3, 1, H_vec, O_vec, {0.01, 0.01, 0.01, 0.001, 0.1, 0.4});

  auto decoder = get_pymatching(inputs, decode_result_type::errors, true,
                                window_columns({}, {5}));
  const auto result = decoder->decode({1.0, 1.0, 1.0});
  ASSERT_TRUE(result.converged);
  EXPECT_EQ(result.result, (float_vec{1.0, 0.0, 1.0, 0.0, 0.0, 0.0}));

  // Unmarked, c5 is taken for a fault and the other split wins.
  auto unmarked = get_pymatching(inputs, decode_result_type::errors, true);
  EXPECT_EQ(unmarked->decode({1.0, 1.0, 1.0}).result,
            (float_vec{0.0, 1.0, 0.0, 1.0, 0.0, 0.0}));

  // The virtual column is still an edge the matching can use.
  EXPECT_EQ(decoder->decode({1.0, 0.0, 0.0}).result,
            (float_vec{0.0, 0.0, 0.0, 1.0, 0.0, 0.0}));
}

// Nor does a virtual column dilute what a matched edge implies for the edges
// it shares a mechanism with.
//
//   c0  D0-D1        p = 0.01
//   c1  D2-boundary  p = 0.01
//   c2  D0 D1 D2     p = 0.1    splits onto c0 and c1
//   c3  D0-D1        p = 0.4    virtual
//   c4  D2-D3        p = 0.15
//   c5  D3-boundary  p = 0.25
//
// The first pass must match D0-D1, and takes c4 (weight 1.73) over D2's
// boundary edge (2.11) and c5 (1.10). D0-D1 then implies D2-boundary with
// c2's 0.1 over the edge's fault probability 0.108, capped at 0.5 (weight 0),
// so the second pass takes c1 and c5. Had c3 counted, 0.1 over 0.42 (weight
// 1.17) would leave c4 cheaper.
TEST(PyMatchingDecoder, CorrelatedImpliedWeightsIgnoreVirtualColumns) {
  using cudaq::qec::decode_result_type;

  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 0, 1, 1, 0, 0,
                                      1, 0, 1, 1, 0, 0,
                                      0, 1, 1, 0, 1, 0,
                                      0, 0, 0, 0, 1, 1};
  // clang-format on
  const std::vector<uint8_t> O_vec = {0, 0, 0, 0, 0, 0};
  const auto inputs =
      make_inputs(4, 1, H_vec, O_vec, {0.01, 0.01, 0.1, 0.4, 0.15, 0.25});
  const float_vec syndrome = {1.0, 1.0, 1.0, 1.0};

  auto decoder = get_pymatching(inputs, decode_result_type::errors, true,
                                window_columns({}, {3}));
  const auto result = decoder->decode(syndrome);
  ASSERT_TRUE(result.converged);
  EXPECT_EQ(result.result, (float_vec{1.0, 1.0, 0.0, 0.0, 0.0, 1.0}));

  // Unmarked, c3 is taken for a fault and D2's boundary edge stays dear.
  auto unmarked = get_pymatching(inputs, decode_result_type::errors, true);
  EXPECT_EQ(unmarked->decode(syndrome).result,
            (float_vec{1.0, 0.0, 0.0, 0.0, 1.0, 0.0}));
}

// A truncated column keeps the whole mechanism's observables but has lost the
// parts outside the window, so its split cannot reproduce them and is not
// asked to.
//
//   c0  D0-D1        p = 0.01
//   c1  D2-boundary  p = 0.15
//   c2  D0 D1 D2     p = 0.1    flips L0; cut by the window
TEST(PyMatchingDecoder, CorrelatedSplitOfTruncatedColumnSkipsObservables) {
  using cudaq::qec::decode_result_type;

  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 0, 1,
                                      1, 0, 1,
                                      0, 1, 1};
  // clang-format on
  const std::vector<uint8_t> O_vec = {0, 0, 1};
  const auto inputs = make_inputs(3, 1, H_vec, O_vec, {0.01, 0.15, 0.1});

  // As a whole column it has no split that flips L0.
  EXPECT_NE(correlated_rejection(inputs).find("cannot be split"),
            std::string::npos);

  auto decoder = get_pymatching(inputs, decode_result_type::errors, true,
                                window_columns({2}, {}));
  const auto result = decoder->decode({1.0, 1.0, 1.0});
  ASSERT_TRUE(result.converged);
  EXPECT_EQ(result.result, (float_vec{1.0, 1.0, 0.0}));
}

// An error frame names, for an edge that several columns provide, the column
// a split is checked against: the first whole one, else the first truncated
// one, and a virtual one only when no fault column provides the edge.
//
//   c0  D0-boundary  p = 0.01   cut by the window; flips L0
//   c1  D0-boundary  p = 0.01
//   c2  D1-D2        p = 0.01
//   c3  D0 D1 D2     p = 0.1
//   c4  D3-boundary  p = 0.4    virtual
//   c5  D3-boundary  p = 0.01   cut by the window
//   c6  D4-boundary  p = 0.4    virtual
TEST(PyMatchingDecoder, CorrelatedErrorOutputNamesTheColumnASplitUses) {
  using cudaq::qec::decode_result_type;

  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 1, 0, 1, 0, 0, 0,
                                      0, 0, 1, 1, 0, 0, 0,
                                      0, 0, 1, 1, 0, 0, 0,
                                      0, 0, 0, 0, 1, 1, 0,
                                      0, 0, 0, 0, 0, 0, 1};
  // clang-format on
  const std::vector<uint8_t> O_vec = {1, 0, 0, 0, 0, 0, 0};
  const auto inputs =
      make_inputs(5, 1, H_vec, O_vec, {0.01, 0.01, 0.01, 0.1, 0.4, 0.01, 0.4});
  auto decoder = get_pymatching(inputs, decode_result_type::errors, true,
                                window_columns({0, 5}, {4, 6}));

  // c3 is split onto c1 and c2, so its D0 edge is c1, not the cut c0 that
  // carries another mechanism's observable.
  EXPECT_EQ(decoder->decode({1.0, 1.0, 1.0, 0.0, 0.0}).result,
            (float_vec{0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0}));
  EXPECT_EQ(decoder->decode({1.0, 0.0, 0.0, 0.0, 0.0}).result,
            (float_vec{0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0}));
  // D3: the cut fault c5 before the virtual c4. D4: only the virtual c6.
  EXPECT_EQ(decoder->decode({0.0, 0.0, 0.0, 1.0, 0.0}).result,
            (float_vec{0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0}));
  EXPECT_EQ(decoder->decode({0.0, 0.0, 0.0, 0.0, 1.0}).result,
            (float_vec{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0}));
}

// A remnant edge that a cut column and a whole column both leave is reported
// through the whole one, whose observables are its own. The cut column's
// are another matter, so the two are not compared.
//
//   c0  D0-D1     p = 0.01
//   c1  D2-D3     p = 0.01
//   c2  D0 D1 D4  p = 0.1    cut by the window; flips L0
//   c3  D2 D3 D4  p = 0.1
TEST(PyMatchingDecoder, CorrelatedSharedRemnantEdgeIsReportedByAWholeColumn) {
  using cudaq::qec::decode_result_type;

  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 0, 1, 0,
                                      1, 0, 1, 0,
                                      0, 1, 0, 1,
                                      0, 1, 0, 1,
                                      0, 0, 1, 1};
  // clang-format on
  const std::vector<uint8_t> O_vec = {0, 0, 1, 0};
  const auto inputs = make_inputs(5, 1, H_vec, O_vec, {0.01, 0.01, 0.1, 0.1});
  auto decoder = get_pymatching(inputs, decode_result_type::errors, true,
                                window_columns({2}, {}));

  // D4 alone is the remnant edge: c3 and its other part c1.
  EXPECT_EQ(decoder->decode({0.0, 0.0, 0.0, 0.0, 1.0}).result,
            (float_vec{0.0, 1.0, 0.0, 1.0}));
}

// An edge that only a truncated column provides has unknown observables. A
// truncated column may be split onto it; a whole column, whose split must
// reproduce its observables, may not.
//
//   c0  D0-D1        p = 0.01
//   c1  D2-boundary  p = 0.15   cut by the window
//   c2  D0 D1 D2     p = 0.1
TEST(PyMatchingDecoder, TruncatedEdgeServesOnlyTruncatedSplits) {
  using cudaq::qec::decode_result_type;

  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 0, 1,
                                      1, 0, 1,
                                      0, 1, 1};
  // clang-format on
  const std::vector<uint8_t> O_vec = {0, 0, 0};
  const auto inputs = make_inputs(3, 1, H_vec, O_vec, {0.01, 0.15, 0.1});

  EXPECT_NE(correlated_rejection(inputs, window_columns({1}, {}))
                .find("cannot be split"),
            std::string::npos);
  EXPECT_NO_THROW((void)get_pymatching(inputs, decode_result_type::errors, true,
                                       window_columns({1, 2}, {})));
}

TEST(PyMatchingDecoder, WindowColumnParametersAreValidated) {
  using cudaq::qec::decode_result_type;

  // clang-format off
  const std::vector<uint8_t> H_vec = {1, 0, 1,
                                      1, 0, 1,
                                      0, 1, 1};
  // clang-format on
  const std::vector<uint8_t> O_vec = {0, 0, 0};
  const auto inputs = make_inputs(3, 1, H_vec, O_vec, {0.01, 0.15, 0.1});

  // A column index must name a column.
  EXPECT_NE(correlated_rejection(inputs, window_columns({3}, {}))
                .find("truncated_columns"),
            std::string::npos);
  EXPECT_NE(correlated_rejection(inputs, window_columns({}, {7}))
                .find("virtual_columns"),
            std::string::npos);
  // A column cannot be both.
  EXPECT_NE(correlated_rejection(inputs, window_columns({1}, {1})).find("both"),
            std::string::npos);
  // A virtual column is a single edge, not something to split.
  EXPECT_NE(correlated_rejection(inputs, window_columns({}, {2}))
                .find("virtual_columns"),
            std::string::npos);
  // The value must be a list of indices.
  cudaqx::heterogeneous_map not_a_list;
  not_a_list.insert("truncated_columns", std::string("2"));
  EXPECT_NE(correlated_rejection(inputs, not_a_list).find("truncated_columns"),
            std::string::npos);
  // Indices arrive as doubles from Python and YAML.
  cudaqx::heterogeneous_map as_doubles;
  as_doubles.insert("truncated_columns", std::vector<double>{2.0});
  EXPECT_NO_THROW((void)get_pymatching(inputs, decode_result_type::errors, true,
                                       as_doubles));
  cudaqx::heterogeneous_map fractional;
  fractional.insert("truncated_columns", std::vector<double>{1.5});
  EXPECT_NE(correlated_rejection(inputs, fractional).find("truncated_columns"),
            std::string::npos);
  // A double that is no index at all is refused as it stands: one that is
  // not finite, or too large for any integer, has no defined conversion to
  // one, so it must not reach the check against the number of columns.
  for (const double bad :
       {std::numeric_limits<double>::infinity(), 1e100, 18446744073709551616.0,
        std::numeric_limits<double>::quiet_NaN(), -1.0}) {
    cudaqx::heterogeneous_map not_an_index;
    not_an_index.insert("truncated_columns", std::vector<double>{bad});
    EXPECT_NE(correlated_rejection(inputs, not_an_index)
                  .find("truncated_columns must hold column indices"),
              std::string::npos)
        << bad;
  }
  // A whole number past the last column is an index, of no column.
  cudaqx::heterogeneous_map past_the_end;
  past_the_end.insert("truncated_columns", std::vector<double>{3.0});
  EXPECT_NE(correlated_rejection(inputs, past_the_end)
                .find("truncated_columns names column 3, but H has 3 columns"),
            std::string::npos);

  // A truncated column's observables are not its own, so an observable
  // result built on them would be wrong.
  try {
    (void)get_pymatching(inputs, decode_result_type::observables, true,
                         window_columns({2}, {}));
    ADD_FAILURE() << "observable output with truncated columns was accepted";
  } catch (const std::invalid_argument &e) {
    EXPECT_NE(std::string(e.what()).find("error output"), std::string::npos);
  }

  // Without correlations there is nothing to split and the lists are ignored,
  // so a window can pass them to any decoder.
  const std::vector<uint8_t> graphlike_H = {1, 1, 0, 1, 0, 1};
  EXPECT_NO_THROW((void)get_pymatching(
      make_inputs(2, 0, graphlike_H, {}, {0.1, 0.1, 0.1}),
      decode_result_type::errors, false, window_columns({0}, {2})));
}

// A single decoder buffers a streamed shot and decodes it once, when its last
// measurements arrive, so correlated matching needs nothing extra to stream.
// correlated_model() with one measurement per detector, fed in two rounds.
TEST(PyMatchingDecoder, CorrelatedDecoderDecodesStreamedShot) {
  using cudaq::qec::decode_result_type;
  using cudaq::qec::sparse_binary_matrix;

  const auto model = correlated_model();
  cudaqx::tensor<uint8_t> D({4, 4});
  for (std::size_t i = 0; i < 4; ++i)
    D.at({i, i}) = 1;
  const cudaq::qec::decoder_init inputs(
      model.detector_error_matrix(), model.observable_flips_matrix(),
      model.error_rates(), sparse_binary_matrix(D));

  auto decoder = get_pymatching(inputs, decode_result_type::observables, true);
  // Twice, to show the second shot starts from restored weights.
  for (int shot = 0; shot < 2; ++shot) {
    EXPECT_FALSE(decoder->enqueue_syndrome(std::vector<uint8_t>{1, 1}));
    EXPECT_TRUE(decoder->enqueue_syndrome(std::vector<uint8_t>{1, 1}));
    EXPECT_EQ(decoder->get_obs_corrections()[0], 0);
    decoder->clear_corrections();
  }

  // Without the D2-D3 match nothing is reweighted and L0 is corrected.
  EXPECT_FALSE(decoder->enqueue_syndrome(std::vector<uint8_t>{1, 1}));
  EXPECT_TRUE(decoder->enqueue_syndrome(std::vector<uint8_t>{0, 0}));
  EXPECT_EQ(decoder->get_obs_corrections()[0], 1);
}
