/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "py_decoding_task_graph.h"
#include "type_casters.h"
#include "cudaq/qec/decoding_task_graph.h"
#include "cudaq/qec/decoding_task_types.h"
#include "cudaq/qec/window_export.h"

#include <algorithm>
#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;

namespace cudaq::qec {

void bindDecodingTaskGraph(nb::module_ &mod) {

  // The round shape a syndrome mapping row names.  FINAL is how a caller says
  // the shot ended -- there is no separate flush verb.
  nb::enum_<cudaq::qec::round_type>(mod, "round_type")
      .value("BULK", cudaq::qec::round_type::BULK)
      .value("FINAL", cudaq::qec::round_type::FINAL);

  // -------------------------------------------------------------------------
  // I/O types
  // -------------------------------------------------------------------------

  nb::class_<measurement_results>(
      mod, "MeasurementResults",
      "Raw per-shot measurement record from the QPU.\n\n"
      "bits: list of 0/1 measurement outcomes (length = num_measurements).\n"
      "tag:  round tag identifying the shot.")
      .def(nb::init<>())
      .def_rw("bits", &measurement_results::bits)
      .def_rw("tag", &measurement_results::tag);

  nb::class_<detection_events>(
      mod, "DetectionEvents",
      "Aggregated detection events: s = D * m (mod 2).\n\n"
      "bits: float detector values (0.0 or 1.0), length = num_detectors.")
      .def(nb::init<>())
      .def_rw("bits", &detection_events::bits);

  nb::class_<error_pattern>(
      mod, "ErrorPattern",
      "Predicted error vector from a decoder.\n\n"
      "result:      soft error prediction per fault column.\n"
      "converged:   False if the decoder failed to converge.\n"
      "opt_results: plugin-specific diagnostics, or None.")
      .def(nb::init<>())
      .def_rw("converged", &error_pattern::converged)
      .def_rw("result", &error_pattern::result)
      .def_rw("opt_results", &error_pattern::opt_results);

  nb::class_<logical_outcome>(
      mod, "LogicalOutcome",
      "Final observable correction.\n\n"
      "bits:      one byte per observable (0 or 1).\n"
      "converged: False if the upstream decoder failed to converge.")
      .def(nb::init<>())
      .def_rw("bits", &logical_outcome::bits)
      .def_rw("converged", &logical_outcome::converged);

  nb::enum_<task_graph_streaming_status>(mod, "TaskGraphStreamingStatus")
      .value("PENDING", task_graph_streaming_status::pending)
      .value("AVAILABLE", task_graph_streaming_status::available)
      .value("COMPLETE", task_graph_streaming_status::complete)
      .value("FAILED", task_graph_streaming_status::failed);

  nb::enum_<task_graph_closure>(mod, "TaskGraphClosure")
      .value("NOT_CHECKED", task_graph_closure::not_checked)
      .value("CLOSED", task_graph_closure::closed)
      .value("OPEN", task_graph_closure::open);

  nb::class_<task_graph_output_progress>(mod, "TaskGraphOutputProgress")
      .def_ro("name", &task_graph_output_progress::name)
      .def_ro("value_offset", &task_graph_output_progress::value_offset)
      .def_ro("value_width", &task_graph_output_progress::value_width)
      .def_ro("generation", &task_graph_output_progress::generation)
      .def_ro("coverage_begin_round",
              &task_graph_output_progress::coverage_begin_round)
      .def_ro("coverage_end_round",
              &task_graph_output_progress::coverage_end_round)
      .def_ro("status", &task_graph_output_progress::status)
      .def_ro("closure", &task_graph_output_progress::closure)
      .def_ro("released", &task_graph_output_progress::released,
              "For the logical output, 1 per bit once that logical "
              "measurement is final; empty for a correction output.");

  nb::class_<task_graph_streaming_result>(mod, "TaskGraphStreamingResult")
      .def_ro("shot_epoch", &task_graph_streaming_result::shot_epoch)
      .def_ro("result_revision", &task_graph_streaming_result::result_revision)
      .def_ro("completed_operations",
              &task_graph_streaming_result::completed_operations)
      .def_ro("generation", &task_graph_streaming_result::generation)
      .def_ro("status", &task_graph_streaming_result::status)
      .def_ro("operation_completed",
              &task_graph_streaming_result::operation_completed)
      .def_ro("error", &task_graph_streaming_result::error)
      .def_ro("outputs", &task_graph_streaming_result::outputs)
      .def_ro("values", &task_graph_streaming_result::values)
      .def_ro("closure", &task_graph_streaming_result::closure);

  // -------------------------------------------------------------------------
  // Primitive task functions
  // -------------------------------------------------------------------------

  mod.def("apply_d_sparse", &apply_d_sparse, nb::arg("m"), nb::arg("d_sparse"),
          "Aggregate MeasurementResults → DetectionEvents via D_sparse XOR.");

  mod.def("apply_o_sparse", &apply_o_sparse, nb::arg("e"), nb::arg("o_sparse"),
          "Project ErrorPattern → LogicalOutcome via O_sparse.");

  mod.def("xor_logical", &xor_logical, nb::arg("a"), nb::arg("b"),
          "GF(2) XOR of two LogicalOutcomes (L_raw ⊕ L_flip → L_obs).");

  // -------------------------------------------------------------------------
  // TaskGraphNodeConfig
  // -------------------------------------------------------------------------

  // decoder_instance is deliberately not exposed: it is a unique_ptr to a
  // C++-constructed decoder, and `decoder_type` plus `params` names one from
  // the registry instead, which is what a config-driven caller has anyway.
  nb::class_<experimental::placed_window>(
      mod, "PlacedWindowConfig",
      "A window built elsewhere and placed in a program, for\n"
      "TaskGraphNodeConfig.placed_window of a node of kind 'decode_window'.\n"
      "checks lists, per row, the columns that flip it; priors has one\n"
      "probability per column; the first committed columns are the ones the\n"
      "window answers for; observables lists, per observable of the\n"
      "program, the committed columns that flip it; measurements and\n"
      "constants give each row as a parity of the shot's measurements; and\n"
      "receives lists, per receive port, the row of this window that each\n"
      "row of the sending window is, or -1.")
      .def(nb::init<>())
      .def_rw("checks", &experimental::placed_window::checks)
      .def_rw("priors", &experimental::placed_window::priors)
      .def_rw("committed", &experimental::placed_window::committed)
      .def_rw("observables", &experimental::placed_window::observables)
      .def_rw("measurements", &experimental::placed_window::measurements)
      .def_rw("constants", &experimental::placed_window::constants)
      .def_rw("receives", &experimental::placed_window::receives);

  nb::class_<task_graph_node_config>(
      mod, "TaskGraphNodeConfig",
      "One node of a topology handed to DecodingTaskGraph.from_topology().\n\n"
      "id and kind name the node and its registered kind; the kind decides\n"
      "which of the rest are required. The model comes from exactly one of\n"
      "dem, the d_sparse/o_sparse/h_sparse triple, or stim_dem. The inner\n"
      "decoder is named by decoder_type and configured by params, while\n"
      "node_params configures the node itself (window_size, residual_from).")
      .def(nb::init<>())
      .def_rw("id", &task_graph_node_config::id)
      .def_rw("kind", &task_graph_node_config::kind)
      .def_rw("node_params", &task_graph_node_config::node_params)
      .def_rw("max_in_flight", &task_graph_node_config::max_in_flight)
      .def_rw("dem", &task_graph_node_config::dem)
      .def_rw("windows", &task_graph_node_config::windows)
      .def_rw("placed_window", &task_graph_node_config::placed_window)
      .def_rw("d_sparse", &task_graph_node_config::d_sparse)
      .def_rw("o_sparse", &task_graph_node_config::o_sparse)
      .def_rw("h_sparse", &task_graph_node_config::h_sparse)
      .def_rw("decoder_type", &task_graph_node_config::decoder_type)
      .def_rw("params", &task_graph_node_config::params)
      .def_rw("stim_dem", &task_graph_node_config::stim_dem)
      .def_prop_rw(
          "ensemble",
          [](task_graph_node_config &self) -> task_graph_ensemble_spec * {
            return self.ensemble ? &*self.ensemble : nullptr;
          },
          [](task_graph_node_config &self, task_graph_ensemble_spec &spec) {
            self.ensemble = std::move(spec);
          },
          nb::rv_policy::reference_internal,
          "The members and join of a node of kind 'ensemble', for which the "
          "fields above are ignored. Assigning consumes the spec.");

  // Member node configs are consumed, as from_topology() consumes its nodes.
  nb::class_<task_graph_ensemble_spec>(
      mod, "TaskGraphEnsembleSpec",
      "Member subgraphs raced against each other, one answer kept; set on\n"
      "TaskGraphNodeConfig.ensemble of a node of kind 'ensemble'.\n"
      "join_strategy names a selection strategy ('first', 'deadline') and\n"
      "join_params its parameters. add_member() consumes its node configs.")
      .def(nb::init<>())
      .def_rw("join_strategy", &task_graph_ensemble_spec::join_strategy)
      .def_rw("join_params", &task_graph_ensemble_spec::join_params)
      .def(
          "add_member",
          [](task_graph_ensemble_spec &self, nb::list nodes,
             std::vector<task_graph_edge> edges) {
            task_graph_ensemble_spec::member m;
            for (auto item : nodes)
              m.nodes.push_back(
                  std::move(nb::cast<task_graph_node_config &>(item)));
            m.edges = std::move(edges);
            self.members.push_back(std::move(m));
          },
          nb::arg("nodes"), nb::arg("edges"),
          "Append a member, given its node configs (consumed) and the edges "
          "among "
          "them, naming the ensemble's input 'input' and the member's answer "
          "'output'.")
      .def_prop_ro("num_members", [](const task_graph_ensemble_spec &self) {
        return self.members.size();
      });

  nb::class_<task_graph_options>(
      mod, "TaskGraphOptions", "Construction-time task-graph execution policy.")
      .def(nb::init<>())
      .def_rw("async_streaming", &task_graph_options::async_streaming)
      .def_rw("async_queue_capacity", &task_graph_options::async_queue_capacity)
      .def_rw("async_coordinator_cpu",
              &task_graph_options::async_coordinator_cpu)
      .def_rw("async_spin_pause_iters",
              &task_graph_options::async_spin_pause_iters)
      .def_rw("async_num_workers", &task_graph_options::async_num_workers,
              "Pool threads for an asynchronous graph, 1 to 1024; None\n"
              "sizes the pool from the graph.")
      .def_rw("async_worker_cpus", &task_graph_options::async_worker_cpus,
              "CPUs for the pool threads, round-robin; empty inherits the\n"
              "process's affinity.");

  // -------------------------------------------------------------------------
  // DecodingTaskGraph
  // -------------------------------------------------------------------------

  nb::class_<decoding_task_graph>(
      mod, "DecodingTaskGraph",
      "Composable decode pipeline backed by a general node/edge DAG.\n\n"
      "Factories bound here:\n"
      "  from_spec:     single decoder in a window-accumulation node.\n"
      "  from_topology: any topology of TaskGraphNodeConfig nodes and "
      "edges.\n"
      "  combine:       two independent decoders whose logical outcomes are "
      "XOR'd.\n\n"
      "A topology can also be described in configuration: set\n"
      "decoder_config.task_graph (see task_graph_spec) and let\n"
      "configure_decoders build it.\n\n"
      "One-shot graph execution:\n"
      "  run(m)         -> LogicalOutcome\n"
      "  run_all(m)     -> [LogicalOutcome]  # one per correction output\n\n"
      "Batch graph execution:\n"
      "  run_batch([m]) -> [LogicalOutcome]\n\n"
      "Streaming interface (per-round accumulation):\n"
      "  enqueue_syndrome(syndrome)       -> bool  # True when window fired\n"
      "  enqueue_syndrome(syndrome, type) -> bool  # fired, or tail committed\n"
      "  get_obs_corrections()            -> bytes # corrections buffer\n"
      "  get_logical_measurements(first, count) -> bytes | None  # released\n"
      "  clear_corrections()\n"
      "  reset_decoder()\n\n"
      "With TaskGraphOptions.async_streaming enabled, BULK enqueue calls\n"
      "return False after copying input; streaming_result() waits for "
      "accepted\n"
      "input and returns its completion state. Records overlap: a later\n"
      "record runs ahead on nodes that finished the earlier ones.\n"
      "Tagging the last round round_type.FINAL commits what a guarded window\n"
      "withheld; it is the only way to end a stream.")
      .def_static("from_spec", &decoding_task_graph::from_spec, nb::arg("spec"),
                  nb::arg("decoder_type"),
                  nb::arg("params") = cudaqx::heterogeneous_map{},
                  nb::arg("options") = task_graph_options{},
                  "Build from a DemChunksSpec and a named decoder plugin.\n\n"
                  "When spec.num_rounds is set, builds a fixed-T window.\n"
                  "When absent (streaming), builds a sliding window sized to\n"
                  "the minimum rounds required by the spec's phase structure.")
      .def_static(
          "from_topology",
          [](nb::list nodes, std::vector<task_graph_edge> edges,
             task_graph_options options) {
            // Moved out of, rather than copied: a node config owns a
            // unique_ptr, so the Python objects are consumed the way
            // combine()'s arguments are.
            std::vector<task_graph_node_config> cfgs;
            cfgs.reserve(nodes.size());
            for (auto item : nodes)
              cfgs.push_back(
                  std::move(nb::cast<task_graph_node_config &>(item)));
            return decoding_task_graph::from_topology(
                std::move(cfgs), std::move(edges), std::move(options));
          },
          nb::arg("nodes"), nb::arg("edges") = std::vector<task_graph_edge>{},
          nb::arg("options") = task_graph_options{},
          "Build a graph from TaskGraphNodeConfigs wired by task_graph_edges.\n"
          "The general builder: any registered kind, any number of outputs.\n"
          "Edges may be omitted for a single node, which is then wired from\n"
          "the raw shot to the sink.  The node configs are consumed.\n\n"
          "A graph with more than one output is read with run_all() and\n"
          "output_names(); run() and run_batch() refuse it.")
      .def_static(
          "combine", &decoding_task_graph::combine, nb::arg("left"),
          nb::arg("right"), nb::arg("options") = task_graph_options{},
          "Combine two single-node graphs: each branch decodes independently\n"
          "with its own D matrix, and their logical outcomes are XOR'd.\n"
          "Both input graphs are consumed.\n\n"
          "Branches with incompatible effective firing or commit schedules\n"
          "still form a valid one-shot and batch graph.  Such a graph reports\n"
          "supports_streaming() == False, and enqueue_syndrome() raises\n"
          "RuntimeError.")
      .def("run", &decoding_task_graph::run, nb::arg("m"),
           "Walk the node/edge DAG for one shot → LogicalOutcome.\n"
           "Does not touch the streaming accumulation buffer.\n"
           "Raises on a graph with more than one output; use run_all().")
      .def("run_all", &decoding_task_graph::run_all, nb::arg("m"),
           "Walk the DAG for one shot → one LogicalOutcome per correction\n"
           "output, in output_names() order.")
      .def("output_names", &decoding_task_graph::output_names,
           nb::rv_policy::reference_internal,
           "One name per correction output, indexing run_all() and naming\n"
           "the segments get_obs_corrections() concatenates.")
      .def("run_batch", &decoding_task_graph::run_batch, nb::arg("shots"),
           "run() for each MeasurementResults in shots.\n"
           "Single-output graphs only; loop run_all() for the rest.")
      .def(
          "enqueue_syndrome",
          [](decoding_task_graph &g, nb::bytes syndrome) {
            const auto *data =
                reinterpret_cast<const uint8_t *>(syndrome.c_str());
            const auto size = syndrome.size();
            nb::gil_scoped_release release;
            return g.enqueue_syndrome(data, size);
          },
          nb::arg("syndrome"),
          "Accumulate syndrome bytes into the window buffer.\n\n"
          "Synchronously, returns True when any window fired. With async\n"
          "streaming enabled, returns False after queueing BULK input; use\n"
          "streaming_result() to determine result readiness.\n"
          "An untagged round is a BULK round: it never ends the stream, so a\n"
          "guarded window's trailing rounds stay withheld.\n"
          "Raises RuntimeError when the graph does not support streaming.")
      .def(
          "enqueue_syndrome",
          [](decoding_task_graph &g, nb::bytes syndrome,
             cudaq::qec::round_type type) {
            const auto *data =
                reinterpret_cast<const uint8_t *>(syndrome.c_str());
            const auto size = syndrome.size();
            nb::gil_scoped_release release;
            return g.enqueue_syndrome(data, size, type);
          },
          nb::arg("syndrome"), nb::arg("type"),
          "Accumulate syndrome bytes, tagged with the round's shape.\n\n"
          "A FINAL round ends the shot, committing whatever a guarded window\n"
          "is still withholding.  Further rounds are dropped with a warning\n"
          "until clear_corrections() or reset_decoder().\n"
          "Raises ValueError for an empty FINAL round, which must carry the\n"
          "shot's final measurements, and RuntimeError when the graph does\n"
          "not support streaming.")
      .def(
          "get_obs_corrections",
          [](const decoding_task_graph &g) {
            std::vector<uint8_t> corrections;
            {
              nb::gil_scoped_release release;
              const uint8_t *data = g.get_obs_corrections();
              corrections.assign(data, data + g.get_num_observables());
            }
            return nb::bytes(reinterpret_cast<const char *>(corrections.data()),
                             corrections.size());
          },
          "Return the host-accessible corrections buffer.\n\n"
          "For an async-streaming graph, waits for records accepted before\n"
          "this call without closing or flushing the session.")
      .def(
          "get_logical_measurements",
          [](const decoding_task_graph &g, std::size_t first,
             std::optional<std::size_t> count) -> std::optional<nb::bytes> {
            std::vector<uint8_t> logical;
            bool ready = false;
            {
              nb::gil_scoped_release release;
              const auto n = count.value_or(
                  g.get_num_logical_measurements() -
                  std::min(first, g.get_num_logical_measurements()));
              const uint8_t *data = g.get_logical_measurements(first, n);
              ready = data != nullptr;
              if (ready)
                logical.assign(data, data + n);
            }
            if (!ready)
              return std::nullopt;
            return nb::bytes(reinterpret_cast<const char *>(logical.data()),
                             logical.size());
          },
          nb::arg("first") = 0, nb::arg("count") = nb::none(),
          "Return logical measurements [first, first + count) (default:\n"
          "all from first): the raw logical readout with the corrections\n"
          "applied. None until all of them are released, and after the\n"
          "shot is consumed.\n"
          "Raises RuntimeError when the graph has no logical output, and\n"
          "IndexError for a range past get_num_logical_measurements().")
      .def(
          "streaming_result",
          [](const decoding_task_graph &g) {
            task_graph_streaming_result result;
            {
              nb::gil_scoped_release release;
              result = g.streaming_result();
            }
            return result;
          },
          "Snapshot of values and per-output streaming progress. With async "
          "streaming, waits for input accepted before this call. Status and "
          "generation distinguish unavailable outputs from genuine zeros.")
      .def("clear_corrections", &decoding_task_graph::clear_corrections,
           nb::call_guard<nb::gil_scoped_release>(),
           "Consume published corrections while preserving sliding-window "
           "overlap and publication generations.")
      .def("reset_decoder", &decoding_task_graph::reset_decoder,
           nb::call_guard<nb::gil_scoped_release>(),
           "Reset all per-shot state on every node.")
      .def("get_num_msyn_per_decode",
           &decoding_task_graph::get_num_msyn_per_decode,
           "Syndrome bytes consumed per full window.")
      .def("get_num_msyn_per_round",
           &decoding_task_graph::get_num_msyn_per_round,
           "Syndrome bytes in one round, the chunk size enqueue_syndrome "
           "expects.")
      .def("get_num_observables", &decoding_task_graph::get_num_observables,
           "Number of observable correction bytes.")
      .def("get_num_logical_measurements",
           &decoding_task_graph::get_num_logical_measurements,
           "Number of logical measurement bytes; 0 without a logical output.")
      .def("supports_streaming", &decoding_task_graph::supports_streaming,
           "Whether incremental streaming execution is supported.")
      .def("streaming_incompatibility_reason",
           &decoding_task_graph::streaming_incompatibility_reason,
           nb::rv_policy::reference_internal,
           "Empty when streaming is supported; otherwise the first "
           "build-time incompatibility.");

  // The windows of a topology's schedule as plain lists, which
  // cudaq_qec.window_export turns into a window registry.
  mod.def(
      "export_windows",
      [](nb::list nodes, std::vector<task_graph_edge> edges,
         std::size_t num_rounds) {
        std::vector<task_graph_node_config> configs;
        for (auto item : nodes)
          configs.push_back(
              std::move(nb::cast<task_graph_node_config &>(item)));
        const auto exported = experimental::export_windows(
            std::move(configs), std::move(edges), num_rounds);
        nb::dict out;
        out["num_rounds"] = exported.num_rounds;
        out["num_detectors"] = exported.num_detectors;
        out["num_faults"] = exported.num_faults;
        out["num_measurements"] = exported.num_measurements;
        out["num_observables"] = exported.num_observables;
        out["detector_measurements"] = exported.detector_measurements;
        out["detector_constants"] = exported.detector_constants;
        out["observable_measurements"] = exported.observable_measurements;
        out["observable_constants"] = exported.observable_constants;
        out["fault_detectors"] = exported.fault_detectors;
        out["fault_observables"] = exported.fault_observables;
        out["fault_priors"] = exported.fault_priors;
        nb::list windows;
        for (const auto &w : exported.windows) {
          nb::dict d;
          nb::list inputs;
          d["node"] = w.node;
          d["k"] = w.k;
          d["rounds"] = std::vector<std::int64_t>{w.first_round, w.end_round};
          d["commit_rounds"] = std::vector<std::int64_t>{w.first_commit_round,
                                                         w.end_commit_round};
          d["checks"] = w.checks;
          d["observables"] = w.observables;
          d["priors"] = w.priors;
          d["detectors"] = w.detectors;
          d["faults"] = w.faults;
          d["num_fault_columns"] = w.num_fault_columns;
          d["num_virtual_outcome_columns"] = w.num_virtual_outcome_columns;
          d["num_crossing_columns"] = w.num_crossing_columns;
          d["num_logical_error_columns"] = w.num_logical_error_columns;
          d["commit_columns"] = std::vector<std::size_t>{w.first_commit_column,
                                                         w.end_commit_column};
          d["crossing_faults"] = std::vector<std::size_t>{
              w.first_crossing_fault, w.end_crossing_fault};
          for (const auto &i : w.inputs) {
            nb::dict input;
            input["from_node"] = i.from_node;
            input["k"] = i.k;
            input["to_input"] = i.to_input;
            input["exists"] = i.exists;
            inputs.append(input);
          }
          d["inputs"] = inputs;
          windows.append(d);
        }
        out["windows"] = windows;
        return out;
      },
      nb::arg("nodes"), nb::arg("edges") = std::vector<task_graph_edge>{},
      nb::arg("num_rounds"),
      "The windows a topology decodes a shot of num_rounds rounds with, "
      "each with its rows and columns in the shot's numbering. Consumes "
      "the node configs.");
}

} // namespace cudaq::qec
