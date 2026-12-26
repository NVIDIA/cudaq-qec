/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/// @file playback_emulator_main.cpp
/// @brief CLI entry point for the playback emulator. Hand-parsed
/// `--flag=value` arguments, matching this repo's convention (see
/// tools/decoding-server/decoding_server.cpp) rather than a CLI-parsing
/// dependency.

#include "emulator.h"
#include "session.h"
#include "syndrome_source.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>

using namespace cudaq::qec::playback;

namespace {

bool starts_with(const std::string &s, const char *prefix) {
  return s.rfind(prefix, 0) == 0;
}

std::string read_file(const std::string &path) {
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("cannot open file: " + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

/// All of `s` as a base-10 `T`, so a fraction, sign or trailing text is an
/// error rather than silently truncated.
template <typename T>
T parse_uint(const std::string &s, const std::string &what) {
  T value{};
  const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), value);
  if (s.empty() || ec != std::errc() || end != s.data() + s.size())
    throw std::runtime_error(what + " must be a whole number that fits in " +
                             std::to_string(8 * sizeof(T)) + " bits, got '" +
                             s + "'");
  return value;
}

double parse_probability(const std::string &s, const std::string &what) {
  const auto error =
      what + " must be a finite probability in [0,1], got '" + s + "'";
  double value{};
  std::size_t end = 0;
  try {
    value = std::stod(s, &end);
  } catch (const std::invalid_argument &) {
    throw std::runtime_error(error);
  } catch (const std::out_of_range &) {
    throw std::runtime_error(error);
  }
  if (end != s.size() || !std::isfinite(value) || value < 0 || value > 1)
    throw std::runtime_error(error);
  return value;
}

/// Parses an "ID:HOST:PORT" flag value into `endpoints`.
void add_endpoint(const char *flag, const std::string &v,
                  std::unordered_map<std::uint64_t, std::string> &endpoints) {
  const auto colon = v.find(':');
  if (colon == std::string::npos)
    throw std::runtime_error(std::string(flag) + " expects ID:HOST:PORT");
  endpoints[parse_uint<std::uint64_t>(v.substr(0, colon), flag)] =
      v.substr(colon + 1);
}

void print_usage() {
  std::cout
      << "Usage: playback-emulator --schedule=<file> [options]\n"
         "\n"
         "Required:\n"
         "  --schedule=PATH     playback schedule text, one\n"
         "                      '<trigger> <op> [key=value...]' per line.\n"
         "                      See \"Playback Emulator\" in the CUDA-Q QEC\n"
         "                      docs for the schedule and CSV formats\n"
         "\n"
         "Options:\n"
         "  --config=PATH       multi_decoder_config YAML (decoders\n"
         "                      section); required for null/inproc,\n"
         "                      optional for udp/cpu_roce (which can instead\n"
         "                      derive decoder_ids from their --*-endpoint=);\n"
         "                      its 'type: final' row tags enqueue_data\n"
         "  --tick=DURATION     wall-clock width of one tick (default: 1us)\n"
         "  --sequence-counter  number each decoder's enqueue requests 0, 1, "
         "2, ... in the wire `counter` field (for servers configured with "
         "require_sequential_counter)\n"
         "  --lead-in=DURATION  setup time before the first tick (default: "
         "20ms)\n"
         "  --backend=NAME      null | inproc | udp | cpu_roce (default: "
         "inproc)\n"
         "  --udp-endpoint=ID:HOST:PORT   repeatable; required for "
         "--backend=udp\n"
         "  --udp-timeout=DURATION   per-request reply timeout (default: "
         "200ms)\n"
         "  --cpu-roce-endpoint=ID:HOST:PORT   repeatable; required for\n"
         "                      --backend=cpu_roce (the ring's rendezvous\n"
         "                      from the server's READY line)\n"
         "  --cpu-roce-device=NAME     RDMA device (e.g. mlx5_0); required\n"
         "  --cpu-roce-local-ip=ADDR   this end's RoCE IPv4; required\n"
         "  --cpu-roce-slots=N, --cpu-roce-slot-size=N   ring geometry\n"
         "                      (default: 8 x 256 B); must match the\n"
         "                      server's --num-slots/--slot-size\n"
         "  --cpu-roce-timeout=DURATION   per-request reply timeout\n"
         "                      (default: 200ms)\n"
         "  --cpu-roce-connect-timeout=DURATION   bound on the connection\n"
         "                      handshake (default: 5s)\n"
         "  --source=ID:PATH    static_source for source_id ID, one 0/1 bit\n"
         "                      string per round, one round per line in PATH\n"
         "  --stim-source=ID:key=value,...   stim_memory_source for source_id\n"
         "                      ID; repeatable. Keys: code, task, distance\n"
         "                      (required), rounds (default 3), seed (default\n"
         "                      1), and the noise probabilities\n"
         "                      before_measure_flip_probability,\n"
         "                      after_clifford_depolarization,\n"
         "                      before_round_data_depolarization,\n"
         "                      after_reset_flip_probability (default 0)\n"
         "  --out=PATH          write the run's CSV here (default: stdout)\n"
         "  --help\n";
}

std::uint64_t parse_duration_ns(const std::string &s) {
  std::size_t split = s.size();
  while (split > 0 && !std::isdigit(static_cast<unsigned char>(s[split - 1])))
    --split;
  const auto value =
      parse_uint<std::uint64_t>(s.substr(0, split), "duration '" + s + "'");
  const std::string unit = s.substr(split);
  std::uint64_t scale = 1;
  if (unit.empty() || unit == "ns")
    scale = 1;
  else if (unit == "us")
    scale = 1'000;
  else if (unit == "ms")
    scale = 1'000'000;
  else if (unit == "s")
    scale = 1'000'000'000;
  else
    throw std::runtime_error("unknown duration unit in '" + s + "'");
  std::uint64_t ns;
  if (__builtin_mul_overflow(value, scale, &ns))
    throw std::runtime_error("duration '" + s + "' overflows nanoseconds");
  return ns;
}

/// A DURATION for an option the library takes in whole milliseconds.
std::uint32_t parse_duration_ms(const std::string &s) {
  const std::uint64_t ns = parse_duration_ns(s);
  if (ns % 1'000'000 != 0 ||
      ns / 1'000'000 > std::numeric_limits<std::uint32_t>::max())
    throw std::runtime_error("duration '" + s +
                             "' must be a whole number of milliseconds");
  return static_cast<std::uint32_t>(ns / 1'000'000);
}

/// Everything one `--stim-source=ID:...` needs besides its source_id: the
/// seed (stim_memory_source's own constructor argument, not part of its
/// heterogeneous_map) and the rest of the key=value pairs, typed per key.
struct stim_source_spec {
  std::uint64_t seed = 1;
  cudaqx::heterogeneous_map params;
};

/// Parses `ID:key=value,key=value,...` (the same `ID:...` shape as
/// --source/--udp-endpoint). Keys are typed by name to match
/// stim_memory_source's params contract (see syndrome_source.cpp's
/// generate_circuit()): code/task are strings, distance/rounds are sizes,
/// the four noise knobs are doubles, seed is its own field.
std::pair<std::uint32_t, stim_source_spec>
parse_stim_source(const std::string &v) {
  const auto colon = v.find(':');
  if (colon == std::string::npos)
    throw std::runtime_error("--stim-source expects ID:key=value,...");
  const auto id =
      parse_uint<std::uint32_t>(v.substr(0, colon), "--stim-source");

  stim_source_spec spec;
  std::istringstream iss(v.substr(colon + 1));
  for (std::string pair; std::getline(iss, pair, ',');) {
    const auto eq = pair.find('=');
    if (eq == std::string::npos)
      throw std::runtime_error("--stim-source: malformed key=value '" + pair +
                               "'");
    const std::string key = pair.substr(0, eq);
    const std::string val = pair.substr(eq + 1);
    if (key == "seed") {
      spec.seed = parse_uint<std::uint64_t>(val, "--stim-source seed");
    } else if (key == "code" || key == "task") {
      spec.params.insert(key, val);
    } else if (key == "distance" || key == "rounds") {
      spec.params.insert(key,
                         parse_uint<std::size_t>(val, "--stim-source " + key));
    } else if (key == "before_measure_flip_probability" ||
               key == "after_clifford_depolarization" ||
               key == "before_round_data_depolarization" ||
               key == "after_reset_flip_probability") {
      spec.params.insert(key, parse_probability(val, "--stim-source " + key));
    } else {
      throw std::runtime_error("--stim-source: unknown key '" + key + "'");
    }
  }
  return {id, std::move(spec)};
}

std::vector<std::vector<std::uint8_t>> read_rounds(const std::string &path) {
  std::vector<std::vector<std::uint8_t>> rounds;
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("cannot open source file: " + path);
  std::string line;
  std::size_t line_number = 0;
  while (std::getline(in, line)) {
    ++line_number;
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (line.empty())
      continue;
    std::vector<std::uint8_t> bits;
    bits.reserve(line.size());
    for (char c : line) {
      if (c != '0' && c != '1')
        throw std::runtime_error(path + ":" + std::to_string(line_number) +
                                 ": malformed bit string '" + line +
                                 "': expected only '0'/'1'");
      bits.push_back(static_cast<std::uint8_t>(c - '0'));
    }
    rounds.push_back(std::move(bits));
  }
  return rounds;
}

} // namespace

int main(int argc, char **argv) {
  std::string config_path, schedule_path, backend_name = "inproc";
  std::string out_path;
  std::uint64_t tick_ns = 1000;
  run_params params;
  std::uint32_t udp_timeout_ms = 200, cpu_roce_timeout_ms = 200;
  std::unordered_map<std::uint64_t, std::string> udp_endpoints;
  std::unordered_map<std::uint64_t, std::string> cpu_roce_endpoints;
  cpu_roce_options roce_opts;
  std::unordered_map<std::uint32_t, std::string> source_files;
  std::unordered_map<std::uint32_t, stim_source_spec> stim_sources;

  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--help") {
        print_usage();
        return 0;
      } else if (starts_with(a, "--config=")) {
        config_path = a.substr(9);
      } else if (starts_with(a, "--schedule=")) {
        schedule_path = a.substr(11);
      } else if (starts_with(a, "--tick=")) {
        tick_ns = parse_duration_ns(a.substr(7));
      } else if (a == "--sequence-counter") {
        params.sequence_counter = true;
      } else if (starts_with(a, "--lead-in=")) {
        params.lead_in_ns = parse_duration_ns(a.substr(10));
      } else if (starts_with(a, "--udp-timeout=")) {
        udp_timeout_ms = parse_duration_ms(a.substr(14));
      } else if (starts_with(a, "--cpu-roce-timeout=")) {
        cpu_roce_timeout_ms = parse_duration_ms(a.substr(19));
      } else if (starts_with(a, "--cpu-roce-connect-timeout=")) {
        roce_opts.connect_timeout_ms = parse_duration_ms(a.substr(27));
      } else if (starts_with(a, "--backend=")) {
        backend_name = a.substr(10);
      } else if (starts_with(a, "--out=")) {
        out_path = a.substr(6);
      } else if (starts_with(a, "--udp-endpoint=")) {
        add_endpoint("--udp-endpoint", a.substr(15), udp_endpoints);
      } else if (starts_with(a, "--cpu-roce-endpoint=")) {
        add_endpoint("--cpu-roce-endpoint", a.substr(20), cpu_roce_endpoints);
      } else if (starts_with(a, "--cpu-roce-device=")) {
        roce_opts.device = a.substr(18);
      } else if (starts_with(a, "--cpu-roce-local-ip=")) {
        roce_opts.local_ip = a.substr(20);
      } else if (starts_with(a, "--cpu-roce-slots=")) {
        roce_opts.num_slots =
            parse_uint<std::uint32_t>(a.substr(17), "--cpu-roce-slots");
      } else if (starts_with(a, "--cpu-roce-slot-size=")) {
        roce_opts.slot_size =
            parse_uint<std::uint32_t>(a.substr(21), "--cpu-roce-slot-size");
      } else if (starts_with(a, "--source=")) {
        const std::string v = a.substr(9);
        const auto colon = v.find(':');
        if (colon == std::string::npos)
          throw std::runtime_error("--source expects ID:PATH");
        const auto id =
            parse_uint<std::uint32_t>(v.substr(0, colon), "--source");
        source_files[id] = v.substr(colon + 1);
      } else if (starts_with(a, "--stim-source=")) {
        auto [id, spec] = parse_stim_source(a.substr(14));
        stim_sources[id] = std::move(spec);
      } else {
        std::cerr << "unrecognized argument: " << a << "\n";
        print_usage();
        return 1;
      }
    }

    if (schedule_path.empty()) {
      print_usage();
      return 1;
    }

    // A decoder named by a --*-endpoint= flag talks to that server; --backend
    // covers the --config decoders left over (`inproc`/`null` need --config,
    // `udp`/`cpu_roce` may skip it and name every decoder_id by endpoint).
    cudaq::qec::decoding::config::multi_decoder_config config;
    if (!config_path.empty())
      config =
          cudaq::qec::decoding::config::multi_decoder_config::from_yaml_str(
              read_file(config_path));
    const auto claimed = [&](std::int64_t id) {
      return udp_endpoints.count(id) || cpu_roce_endpoints.count(id);
    };
    for (const auto &[id, ep] : cpu_roce_endpoints)
      if (udp_endpoints.count(id))
        throw std::runtime_error("decoder " + std::to_string(id) +
                                 " has both a --udp-endpoint= and a "
                                 "--cpu-roce-endpoint=");
    std::vector<std::uint64_t> leftover;
    for (const auto &d : config.decoders)
      if (!claimed(d.id))
        leftover.push_back(static_cast<std::uint64_t>(d.id));

    std::vector<std::pair<std::uint64_t, std::unique_ptr<session>>>
        owned_sessions;
    std::unordered_map<std::uint64_t, session *> router;

    if (backend_name == "null") {
      adopt_sessions(make_null_sessions(leftover), owned_sessions, router);
    } else if (backend_name == "inproc") {
      auto &ds = config.decoders;
      ds.erase(std::remove_if(ds.begin(), ds.end(),
                              [&](const auto &d) { return claimed(d.id); }),
               ds.end());
      adopt_sessions(make_inproc_sessions(config), owned_sessions, router);
    } else if (backend_name == "udp" || backend_name == "cpu_roce") {
      if (!leftover.empty())
        throw std::runtime_error("--backend=" + backend_name + ": decoder " +
                                 std::to_string(leftover[0]) +
                                 " in --config has no --*-endpoint=");
    } else {
      throw std::runtime_error("unknown --backend='" + backend_name + "'");
    }
    if (!udp_endpoints.empty())
      adopt_sessions(make_udp_sessions(udp_endpoints, udp_timeout_ms),
                     owned_sessions, router);
    if (!cpu_roce_endpoints.empty()) {
      if (roce_opts.device.empty() || roce_opts.local_ip.empty())
        throw std::runtime_error("--cpu-roce-endpoint= requires "
                                 "--cpu-roce-device= and --cpu-roce-local-ip=");
      adopt_sessions(make_cpu_roce_sessions(cpu_roce_endpoints, roce_opts,
                                            cpu_roce_timeout_ms),
                     owned_sessions, router);
    }
    if (router.empty())
      throw std::runtime_error("no decoders: give --config and/or "
                               "--udp-endpoint=/--cpu-roce-endpoint= flags");
    std::vector<std::uint64_t> decoder_ids;
    for (const auto &[id, s] : router)
      decoder_ids.push_back(id);
    std::sort(decoder_ids.begin(), decoder_ids.end());

    std::vector<std::unique_ptr<syndrome_source>> owned_sources;
    std::unordered_map<std::uint32_t, syndrome_source *> sources;
    for (const auto &[id, path] : source_files) {
      auto src = std::make_unique<static_source>(read_rounds(path));
      sources[id] = src.get();
      owned_sources.push_back(std::move(src));
    }
    for (const auto &[id, spec] : stim_sources) {
      if (sources.count(id))
        throw std::runtime_error("source_id " + std::to_string(id) +
                                 " given by both --source and --stim-source");
      auto src = std::make_unique<stim_memory_source>(spec.params, spec.seed);
      sources[id] = src.get();
      owned_sources.push_back(std::move(src));
    }

    auto sched = parse(read_file(schedule_path), decoder_ids, tick_ns);

    for (const auto &row : config.syndrome_mapping)
      if (row.type == "final")
        params.final_mapping_id = static_cast<std::int64_t>(row.id);
    auto p = plan(sched, router, sources, params);
    auto result = run(std::move(p));

    if (out_path.empty()) {
      write_csv(result, std::cout);
      std::cout.flush();
      if (!std::cout)
        throw std::runtime_error("cannot write CSV to stdout");
    } else {
      std::ofstream out(out_path);
      if (!out)
        throw std::runtime_error("cannot open CSV file: " + out_path);
      write_csv(result, out);
      out.flush();
      out.close();
      if (!out)
        throw std::runtime_error("cannot write CSV file: " + out_path);
    }
  } catch (const std::exception &e) {
    std::cerr << "playback-emulator: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
