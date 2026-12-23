/* -*- C++ -*-
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Plain configuration types shared by decoding_task_graph.h and the realtime
// decoder configuration (realtime/decoding_config.h), kept apart so a decoder
// configuration does not pull in the task graph itself.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cudaq::qec {

/// A directed edge of a task graph, as data: node ids and port names.
///
/// Two endpoints are implicit rather than nodes: `measurements` as the source
/// of the raw shot, and `output` as the sink. Port names default so the common
/// case stays terse; a node declaring several ports (an `xor` node's `a` and
/// `b`) names them.
struct task_graph_edge {
  std::string from_node;              ///< node id, or "measurements"
  std::string from_output = "output"; ///< named output on from_node
  std::string to_node;                ///< node id, or "output"
  std::string to_input = "input";     ///< named input on to_node
  /// Consumer instance k reads producer instance k + index_offset, between
  /// nodes that join their inputs by index. Zero or negative, and no less
  /// than -2^31.
  std::int64_t index_offset = 0;

  bool operator==(const task_graph_edge &) const = default;
};

/// Most pool threads an asynchronous graph may ask for: Linux's CPU_SETSIZE,
/// past any machine its workers can be pinned to. More would only exhaust
/// thread creation, and adding the coordinator thread must not wrap.
constexpr std::size_t max_async_num_workers = 1024;

/// Construction-time execution policy for a decoding task graph.
struct task_graph_options {
  /// Process streaming records on the graph's persistent coordinator thread.
  /// Records then overlap: a later record runs ahead on nodes that finished
  /// the earlier ones, up to 16 records in flight, or the queue's capacity if
  /// smaller.
  bool async_streaming = false;
  /// Maximum public enqueue operations queued or executing: how far the
  /// producer may run ahead of the graph.
  /// A windowed graph admits queued rounds together, so a deeper queue lets
  /// it catch up in larger batches, but a graph that falls behind returns
  /// FINAL's result only after draining it; each slot holds one enqueue.
  /// 0, the default, sizes it from the graph: max_in_flight + 1 window
  /// periods of a windowed graph's widest layer, so that many of its windows
  /// decode at once, else 32.
  std::size_t async_queue_capacity = 0;
  /// Overload policy for asynchronous streaming: the longest a non-FINAL
  /// enqueue_syndrome may wait for room in a full queue, in microseconds.
  /// Negative, the default, waits indefinitely (back-pressure). Zero refuses
  /// at once; a positive budget absorbs a short stall and refuses only if
  /// the queue is still full when it expires. A refused round is not
  /// accepted and enqueue_syndrome throws async_queue_full_error, so a
  /// real-time caller can report overload instead of stalling its intake
  /// without bound. decoding_task_graph::set_async_enqueue_wait_us() changes
  /// it later.
  std::int64_t async_enqueue_wait_us = -1;
  /// CPU reserved for the asynchronous coordinator, or -1 to inherit the
  /// constructing thread's affinity. This pins only the coordinator; decoder
  /// pool workers retain their separately configured affinity.
  int async_coordinator_cpu = -1;
  /// Pause iterations before an active coordinator parks for more input.
  /// Zero disables spinning.
  std::size_t async_spin_pause_iters = 0;
  /// Pool threads that run node fires in an asynchronous graph, not counting
  /// the coordinator. Unset sizes the pool from the graph: its parallel
  /// width, including every fire pool's copies, or, with an indexed node,
  /// every copy that may fire at once (an indexed node's single copy too)
  /// plus the worker its fires leave free, capped by hardware
  /// concurrency. Must be from 1 to 1024 when set. Synchronous graphs ignore
  /// it.
  std::optional<std::size_t> async_num_workers;
  /// CPUs those threads are pinned to, round-robin (Linux only). Empty
  /// inherits the process's affinity. A CPU listed twice or shared with
  /// `async_coordinator_cpu` is an error; one shared with another decoder's
  /// asynchronous graph is a warning. Synchronous graphs ignore it.
  std::vector<int> async_worker_cpus;
  bool operator==(const task_graph_options &) const = default;
};

} // namespace cudaq::qec
