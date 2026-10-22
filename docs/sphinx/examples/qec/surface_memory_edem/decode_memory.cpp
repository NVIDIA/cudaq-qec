/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.
 * All rights reserved.
 * This source code and the accompanying materials are made available under
 * the terms of the Apache License 2.0 which accompanies this distribution.
 ******************************************************************************/
#include "edem_example_utils.h"
#include "cudaq/edem/noise.hpp"
#include "cudaq/qec/decoder.h"
#include "cudaq/qec/dem_sampling.h"
#include "cudaq/qec/edem_composer.h"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

cudaq::edem::PackedEDEM load(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
  return edem_example::from_bytes(std::as_bytes(std::span(bytes)));
}

int main(int argc, char **argv) {
  if (argc < 2 || argc > 5) {
    std::cerr << "Usage: " << argv[0]
              << " gadget-directory [sec-rounds [shots [seed]]]\n";
    return 1;
  }
  const auto sec_rounds = argc >= 3 ? std::stoul(argv[2]) : 3;
  const auto shots = argc >= 4 ? std::stoull(argv[3]) : 10000;
  const auto seed = argc >= 5 ? std::stoul(argv[4]) : 13;
  if (!sec_rounds || !shots) {
    std::cerr << "SEC rounds and shots must be positive\n";
    return 1;
  }
  // [Begin Composition]
  std::filesystem::path directory(argv[1]);
  auto prep = load(directory / "prep.edemb");
  auto sec = load(directory / "sec.edemb");
  auto mz = load(directory / "mz.edemb");
  std::vector<cudaq_edem_view> occurrences{prep.view()};
  occurrences.insert(occurrences.end(), sec_rounds, sec.view());
  occurrences.push_back(mz.view());

  cudaq::edem::PackedEDEM composed, projected, independent, memory_dem;
  // This reference operation evaluates basis columns during offline setup.
  edem_example::check(cudaq::edem::compose_chain(
      occurrences.data(), static_cast<uint32_t>(occurrences.size()), composed));
  uint32_t closed;
  edem_example::check(cudaq_edem_is_dem(&composed.view(), &closed));
  assert(closed);
  std::cout << "is_DEM: " << std::boolalpha << bool(closed) << '\n';
  edem_example::check(cudaq::edem::project_DEM(composed, projected));
  // Preserve the full depolarizing response law using independent mechanisms.
  edem_example::check(cudaq::edem::factorize_dem(projected, independent));
  cudaq::edem::ColumnMapping columns;
  edem_example::check(
      cudaq::edem::coalesce_dem_columns(independent, memory_dem, columns));
  // [End Composition]

  // [Begin Decode]
  auto dem = cudaq::qec::dem_from_edem({memory_dem.view()});
  const auto &H = dem.detector_error_matrix;
  const auto &O = dem.observables_flips_matrix;
  auto [detectors, faults] =
      cudaq::qec::dem_sampler::cpu::sample_dem(H, shots, dem.error_rates, seed);
  auto truth = faults.dot(O.transpose()) % 2;
  auto decoder =
      cudaq::qec::get_decoder("pymatching", cudaq::qec::decoder_init(dem),
                              {cudaq::qec::decode_result_type::errors});
  size_t failures = 0;
  std::vector<cudaq::qec::float_t> syndrome(dem.num_detectors());
  for (size_t shot = 0; shot < shots; ++shot) {
    for (size_t row = 0; row < syndrome.size(); ++row)
      syndrome[row] = detectors.at({shot, row});
    auto result = decoder->decode(syndrome);
    // Project the estimated fault vector through the logical-Z row of O.
    bool correction = false;
    for (size_t fault = 0; fault < result.result.size(); ++fault)
      correction ^= O.at({0, fault}) &
                    cudaq::qec::convert_soft_to_hard(result.result[fault]);
    failures += !result.converged || correction != truth.at({shot, 0});
  }
  // [End Decode]
  std::cout << "detectors: " << dem.num_detectors()
            << "\nindependent mechanisms: " << dem.num_error_mechanisms()
            << "\nshots: " << shots << " (seed " << seed << ")"
            << "\nlogical errors: " << failures
            << "\nlogical error rate per experiment: " << std::setprecision(6)
            << double(failures) / shots << '\n';
}
