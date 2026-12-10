/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cudaq/qec/dem_chunks_memory.h"
#include "cudaq/qec/experiments.h"
#include "cudaq/qec/pcm_utils.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cudaq::qec {
namespace {

constexpr std::size_t max_observables =
    std::numeric_limits<std::uint64_t>::digits;

[[noreturn]] void invalid(const std::string &reason) {
  throw std::invalid_argument("memory DEM chunks: " + reason);
}

void validate_measurement_map(const std::vector<std::vector<std::size_t>> &rows,
                              std::size_t measurements, const char *name) {
  for (const auto &row : rows) {
    if (!std::is_sorted(row.begin(), row.end()) ||
        std::adjacent_find(row.begin(), row.end()) != row.end())
      invalid(std::string(name) + " rows must have sorted unique indices");
    for (const auto measurement : row)
      if (measurement >= measurements)
        invalid(std::string(name) + " measurement index is out of range");
  }
}

} // namespace

dem_chunks_spec memory_dem_chunks_from_decoder_inputs(
    const decoder_inputs &inputs, std::size_t extraction_rounds,
    std::size_t measurements_per_round, std::size_t final_measurements) {
  const auto size_max = std::numeric_limits<std::size_t>::max();
  const auto index_max =
      std::numeric_limits<sparse_binary_matrix::index_type>::max();
  if (extraction_rounds == 0 || measurements_per_round == 0 ||
      final_measurements == 0)
    invalid("extraction rounds and measurement widths must be positive");
  if (extraction_rounds >= size_max - 1 ||
      extraction_rounds >
          (size_max - final_measurements) / measurements_per_round)
    throw std::overflow_error("memory DEM chunks: measurement count overflow");
  const auto measurement_count =
      extraction_rounds * measurements_per_round + final_measurements;
  if (measurement_count >
      static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
    throw std::overflow_error("memory DEM chunks: measurement index overflow");
  const auto &dem = inputs.dem;
  const auto &h = dem.detector_error_matrix;
  const auto &o = dem.observables_flips_matrix;
  if (h.rank() != 2 || o.rank() != 2)
    invalid("H and O must be rank-two matrices");
  const auto h_shape = h.shape(), o_shape = o.shape();
  const auto detectors = h_shape[0], faults = h_shape[1];
  const auto observables = o_shape[0];
  if (detectors > index_max || faults > index_max)
    throw std::overflow_error(
        "memory DEM chunks: DEM dimensions exceed uint32");
  if (detectors == 0 || inputs.m2d.rows.size() != detectors ||
      o_shape[1] != faults || dem.error_rates.size() != faults ||
      inputs.m2o.rows.size() != observables ||
      inputs.m2d.num_measurements != measurement_count ||
      inputs.m2o.num_measurements != measurement_count)
    invalid("H, O, rates and measurement-map dimensions disagree");
  if (observables > max_observables)
    invalid("at most 64 observables are supported");
  if (faults != 0 &&
      (detectors > size_max / faults || observables > size_max / faults))
    throw std::overflow_error("memory DEM chunks: dense matrix size overflow");
  const auto h_elements = detectors * faults;
  const auto o_elements = observables * faults;
  if (h.size() != h_elements || o.size() != o_elements)
    invalid("dense matrix storage size disagrees with its dimensions");
  const auto *h_data = h.data();
  const auto *o_data = o.data();
  if ((h_elements != 0 && h_data == nullptr) ||
      (o_elements != 0 && o_data == nullptr))
    invalid("a nonempty dense matrix has no storage");
  if (faults == 0)
    invalid("zero-fault phases are not supported by extended_dem on this "
            "framework revision");
  validate_measurement_map(inputs.m2o.rows, measurement_count, "m2o");
  if (dem.error_ids) {
    if (dem.error_ids->size() != faults)
      invalid("error_ids count differs from the number of faults");
    const std::set<std::size_t> ids(dem.error_ids->begin(),
                                    dem.error_ids->end());
    if (ids.size() != faults)
      invalid("correlated error_ids are not supported");
  }

  details::round_split_model model;
  model.fault_detectors.resize(faults);
  // cudaqx::tensor uses contiguous row-major storage, including transpose()
  // results. As in sparse_binary_matrix's dense conversion, borrow each row
  // once instead of constructing a tensor accessor for every matrix element.
  for (std::size_t detector = 0; detector < detectors; ++detector) {
    const auto *row = h_data + detector * faults;
    for (std::size_t fault = 0; fault < faults; ++fault) {
      const auto value = row[fault];
      if (value > 1)
        invalid("H must be binary");
      if (value)
        model.fault_detectors[fault].push_back(detector);
    }
  }
  model.fault_observables.assign(faults, 0);
  for (std::size_t observable = 0; observable < observables; ++observable) {
    const auto *row = o_data + observable * faults;
    for (std::size_t fault = 0; fault < faults; ++fault) {
      const auto value = row[fault];
      if (value > 1)
        invalid("O must be binary");
      if (value)
        model.fault_observables[fault] |= std::uint64_t{1} << observable;
    }
  }

  model.error_rates = dem.error_rates;
  model.detector_measurements = inputs.m2d.rows;
  model.num_observables = observables;
  model.round_widths.assign(extraction_rounds, measurements_per_round);
  model.round_widths.push_back(final_measurements);
  // The measurement map, the rates and the split itself are checked there.
  return details::split_rounds(model, "memory DEM chunks");
} // end - memory_dem_chunks_from_decoder_inputs()

} // namespace cudaq::qec
