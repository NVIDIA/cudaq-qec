# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import threading

import numpy as np

import pytest
import cudaq_qec as qec

# ---------------------------------------------------------------------------
# Helpers — same rep-5 spec used in test_dem.py
# ---------------------------------------------------------------------------


def _make_phase_entry(name_str, num_faults, H_sparse, O_sparse, error_rates):
    entry = qec.PhaseSpecEntry()
    entry.id = qec.SeamId(name_str)
    spec = qec.DemChunkSpec()
    spec.num_faults = num_faults
    spec.H_sparse = H_sparse
    spec.O_sparse = O_sparse
    spec.error_rates = error_rates
    entry.spec = spec
    return entry


def _make_connection(from_str, to_str):
    c = qec.PhaseConnection()
    c.from_phase = qec.SeamId(from_str)
    c.to_phase = qec.SeamId(to_str)
    return c


def _rep5_spec(num_rounds=5):
    seam = qec.SeamConnection()
    seam.from_seam = qec.seam_name.next_round
    seam.to_seam = qec.seam_name.prev_round

    spec = qec.DemChunksSpec()
    spec.phases = [
        _make_phase_entry("init", 9,
                          [0, 1, 5, -1, 1, 2, 6, -1, 2, 3, 7, -1, 3, 4, 8, -1],
                          [0, -1], [0.02] * 9),
        _make_phase_entry("bulk", 9,
                          [0, 1, 5, -1, 1, 2, 6, -1, 2, 3, 7, -1, 3, 4, 8, -1],
                          [0, -1], [0.02] * 9),
        _make_phase_entry("final", 5, [0, 1, -1, 1, 2, -1, 2, 3, -1, 3, 4, -1],
                          [0, -1], [0.02] * 5),
    ]
    spec.connections = [
        _make_connection("init", "bulk"),
        _make_connection("bulk", "bulk"),
        _make_connection("bulk", "final"),
    ]
    spec.seam = seam
    spec.num_rounds = num_rounds
    return spec


def _streaming_spec():
    spec = _rep5_spec(5)
    spec.num_rounds = None
    return spec


# ---------------------------------------------------------------------------
# from_spec — construction and basic properties
# ---------------------------------------------------------------------------


def test_from_spec_builds_graph():
    graph = qec.DecodingTaskGraph.from_spec(_rep5_spec(5), "single_error_lut")
    assert graph.get_num_msyn_per_decode() > 0
    assert graph.get_num_observables() > 0


def test_from_spec_streaming_builds_graph():
    graph = qec.DecodingTaskGraph.from_spec(_streaming_spec(),
                                            "single_error_lut")
    assert graph.get_num_msyn_per_decode() > 0
    assert graph.get_num_observables() > 0


# ---------------------------------------------------------------------------
# One-shot execution — run / run_all; run_batch handles multiple records
# ---------------------------------------------------------------------------


def test_run_zero_syndromes_gives_zero_corrections():
    graph = qec.DecodingTaskGraph.from_spec(_rep5_spec(5), "single_error_lut")
    n = graph.get_num_msyn_per_decode()
    m = qec.MeasurementResults()
    m.bits = [0] * n
    lo = graph.run(m)
    assert lo.converged
    assert all(b == 0 for b in lo.bits)


def _window_node(id_):
    node = qec.TaskGraphNodeConfig()
    node.id = id_
    node.kind = "single_window"
    node.dem = _rep5_spec(5)
    node.decoder_type = "single_error_lut"
    return node


def _tg_edge(from_node, to_node, from_output="output", to_input="input"):
    edge = qec.task_graph_edge()
    edge.from_node = from_node
    edge.from_output = from_output
    edge.to_node = to_node
    edge.to_input = to_input
    return edge


def test_from_topology_builds_a_multi_output_graph():
    graph = qec.DecodingTaskGraph.from_topology(
        [_window_node("a"), _window_node("b")],
        [
            _tg_edge("measurements", "a"),
            _tg_edge("measurements", "b"),
            _tg_edge("a", "output", to_input="a_out"),
            _tg_edge("b", "output", to_input="b_out"),
        ],
    )

    assert list(graph.output_names()) == ["a_out", "b_out"]

    m = qec.MeasurementResults()
    m.bits = [0] * graph.get_num_msyn_per_decode()

    outcomes = graph.run_all(m)
    assert len(outcomes) == 2
    for lo in outcomes:
        assert all(b == 0 for b in lo.bits)

    # One outcome cannot answer for two outputs, and the message says which
    # call was made.
    with pytest.raises(RuntimeError, match="run"):
        graph.run(m)


def test_from_topology_races_an_ensemble_of_windows():
    ens = qec.TaskGraphEnsembleSpec()
    ens.join_strategy = "deadline"
    ens.join_params = {"deadline_us": 200000}
    # One member answers through `output`; the other pushes its own
    # candidates and takes the token.
    ens.add_member([_window_node("a")],
                   [_tg_edge("input", "a"),
                    _tg_edge("a", "output")])
    b = _window_node("b")
    b.node_params = {"push_candidates": True, "cancellable": True}
    ens.add_member([b], [_tg_edge("input", "b")])
    assert ens.num_members == 2

    node = qec.TaskGraphNodeConfig()
    node.id = "ens"
    node.kind = "ensemble"
    node.ensemble = ens
    assert node.ensemble.join_strategy == "deadline"

    graph = qec.DecodingTaskGraph.from_topology([node])
    # Fed raw measurements, the ensemble is one-shot only: size the shot from
    # a lone window over the same DEM.
    probe = qec.DecodingTaskGraph.from_topology([_window_node("probe")])
    m = qec.MeasurementResults()
    m.bits = [0] * probe.get_num_msyn_per_decode()
    assert all(b == 0 for b in graph.run(m).bits)


def test_streaming_result_tracks_independent_outputs_consume_and_reset():
    fast = _window_node("fast")
    slow = _window_node("slow")
    slow.dem = _rep5_spec(10)
    graph = qec.DecodingTaskGraph.from_topology(
        [fast, slow],
        [
            _tg_edge("measurements", "fast"),
            _tg_edge("measurements", "slow"),
            _tg_edge("fast", "output", to_input="fast"),
            _tg_edge("slow", "output", to_input="slow"),
        ],
    )
    half_window = bytes(5 * graph.get_num_msyn_per_round())

    assert graph.enqueue_syndrome(half_window)
    partial = graph.streaming_result()
    assert partial.outputs[0].generation == 1
    assert partial.outputs[0].status == qec.TaskGraphStreamingStatus.AVAILABLE
    assert partial.outputs[1].generation == 0
    assert partial.outputs[1].status == qec.TaskGraphStreamingStatus.PENDING
    assert partial.generation == 0

    assert graph.enqueue_syndrome(half_window)
    # Python returns a snapshot, not a live alias into the graph-owned result.
    assert partial.outputs[1].generation == 0
    assert partial.generation == 0
    available = graph.streaming_result()
    assert available.generation == 1
    # No window checks its solution here, so the shot is not checked.
    assert available.closure == qec.TaskGraphClosure.NOT_CHECKED
    assert available.outputs[0].closure == qec.TaskGraphClosure.NOT_CHECKED
    epoch = available.shot_epoch
    revision = available.result_revision

    graph.clear_corrections()
    consumed = graph.streaming_result()
    assert consumed.shot_epoch == epoch
    assert consumed.result_revision == revision + 1
    assert consumed.generation == 1
    assert consumed.status == qec.TaskGraphStreamingStatus.PENDING

    graph.reset_decoder()
    reset = graph.streaming_result()
    assert reset.shot_epoch == epoch + 1
    assert reset.result_revision == 0
    assert reset.generation == 0
    assert all(output.generation == 0 for output in reset.outputs)


def test_run_all_and_output_names_agree_with_run():
    # The single-output case: run_all() returns the one outcome run() does.
    graph = qec.DecodingTaskGraph.from_spec(_rep5_spec(5), "single_error_lut")
    n = graph.get_num_msyn_per_decode()
    m = qec.MeasurementResults()
    m.bits = [0] * n

    names = graph.output_names()
    assert len(names) == 1
    outcomes = graph.run_all(m)
    assert len(outcomes) == len(names)
    assert list(outcomes[0].bits) == list(graph.run(m).bits)


def test_run_batch_matches_sequential():
    graph = qec.DecodingTaskGraph.from_spec(_rep5_spec(5), "single_error_lut")
    n = graph.get_num_msyn_per_decode()
    shots = []
    for _ in range(4):
        m = qec.MeasurementResults()
        m.bits = [0] * n
        shots.append(m)
    results = graph.run_batch(shots)
    assert len(results) == 4
    for lo in results:
        assert all(b == 0 for b in lo.bits)


# ---------------------------------------------------------------------------
# Streaming interface — enqueue_syndrome / corrections
# ---------------------------------------------------------------------------


def test_enqueue_syndrome_fires_and_returns_zero_corrections():
    graph = qec.DecodingTaskGraph.from_spec(_rep5_spec(5), "single_error_lut")
    n = graph.get_num_msyn_per_decode()
    fired = graph.enqueue_syndrome(bytes(n))
    assert fired
    corr = graph.get_obs_corrections()
    assert len(corr) == graph.get_num_observables()
    assert all(b == 0 for b in corr)
    result = graph.streaming_result()
    assert result.operation_completed
    assert result.result_revision == 1
    assert result.status == qec.TaskGraphStreamingStatus.AVAILABLE
    assert result.outputs[0].generation == 1
    assert result.outputs[0].status == qec.TaskGraphStreamingStatus.AVAILABLE
    assert list(result.values) == [0] * graph.get_num_observables()


def test_async_streaming_uses_existing_api_with_large_input():
    options = qec.TaskGraphOptions()
    options.async_streaming = True
    options.async_queue_capacity = 2
    options.async_spin_pause_iters = 17
    assert options.async_coordinator_cpu == -1
    assert options.async_spin_pause_iters == 17
    graph = qec.DecodingTaskGraph.from_spec(_streaming_spec(),
                                            "single_error_lut",
                                            options=options)
    capacity = graph.get_num_msyn_per_decode()
    assert capacity > graph.get_num_msyn_per_round()

    # BULK reports acceptance asynchronously; completion arrives in snapshots.
    assert graph.enqueue_syndrome(bytes(capacity)) is False
    result = graph.streaming_result()

    assert result.generation == 1
    assert result.operation_completed
    assert bytes(graph.get_obs_corrections()) == bytes(result.values)
    graph.clear_corrections()


def test_async_concurrent_records_match_synchronous_graph():
    options = qec.TaskGraphOptions()
    options.async_streaming = True
    options.async_queue_capacity = 4
    assert options.async_num_workers is None
    options.async_num_workers = 2
    assert options.async_num_workers == 2
    assert options.async_worker_cpus == []
    options.async_worker_cpus = [0, 1]
    assert options.async_worker_cpus == [0, 1]
    options.async_worker_cpus = []
    synchronous = qec.DecodingTaskGraph.from_spec(_streaming_spec(),
                                                  "single_error_lut")
    asynchronous = qec.DecodingTaskGraph.from_spec(_streaming_spec(),
                                                   "single_error_lut",
                                                   options=options)
    per_round = synchronous.get_num_msyn_per_round()
    rounds = [bytes(per_round) for _ in range(9)]
    for data in rounds[:-1]:
        synchronous.enqueue_syndrome(data)
        asynchronous.enqueue_syndrome(data)
    synchronous.enqueue_syndrome(rounds[-1], qec.round_type.FINAL)
    asynchronous.enqueue_syndrome(rounds[-1], qec.round_type.FINAL)
    expected = synchronous.streaming_result()
    actual = asynchronous.streaming_result()
    assert actual.generation == expected.generation
    assert bytes(actual.values) == bytes(expected.values)
    assert actual.status == expected.status

    options.async_worker_cpus = [-1]
    with pytest.raises(ValueError):
        qec.DecodingTaskGraph.from_spec(_streaming_spec(),
                                        "single_error_lut",
                                        options=options)


def test_task_graph_edge_index_offset_needs_an_indexed_consumer():
    edge = _tg_edge("a", "output")
    assert edge.index_offset == 0
    edge.index_offset = -1
    assert edge.index_offset == -1
    assert edge != _tg_edge("a", "output")
    with pytest.raises(ValueError, match="index_offset"):
        qec.DecodingTaskGraph.from_topology(
            [_window_node("a")], [_tg_edge("measurements", "a"), edge])


def test_from_topology_fire_pool_matches_a_single_copy():

    def build(max_in_flight):
        combine = qec.TaskGraphNodeConfig()
        combine.id = "combine"
        combine.kind = "xor"
        assert combine.max_in_flight == 1
        combine.max_in_flight = max_in_flight
        options = qec.TaskGraphOptions()
        options.async_streaming = True
        options.async_queue_capacity = 4
        return qec.DecodingTaskGraph.from_topology(
            [_window_node("a"), _window_node("b"), combine],
            [
                _tg_edge("measurements", "a"),
                _tg_edge("measurements", "b"),
                _tg_edge("a", "combine", to_input="a"),
                _tg_edge("b", "combine", to_input="b"),
                _tg_edge("combine", "output"),
            ],
            options=options,
        )

    serial, pooled = build(1), build(2)
    per_round = serial.get_num_msyn_per_round()
    rounds = [bytes([i % 2] * per_round) for i in range(5)]
    for data in rounds[:-1]:
        serial.enqueue_syndrome(data)
        pooled.enqueue_syndrome(data)
    serial.enqueue_syndrome(rounds[-1], qec.round_type.FINAL)
    pooled.enqueue_syndrome(rounds[-1], qec.round_type.FINAL)
    expected = serial.streaming_result()
    actual = pooled.streaming_result()
    assert actual.status == expected.status
    assert bytes(actual.values) == bytes(expected.values)

    # A kind that keeps state across deliveries cannot be pooled.
    window = _window_node("w")
    window.max_in_flight = 2
    with pytest.raises(ValueError, match="fire pool"):
        qec.DecodingTaskGraph.from_topology([window])


def _guarded_graph(async_streaming=False):
    node = qec.TaskGraphNodeConfig()
    node.id = "guarded"
    node.kind = "sliding_window"
    node.dem = _rep5_spec(5)
    node.decoder_type = "single_error_lut"
    node.node_params = {
        "window_size": 5,
        "step_size": 3,
        "start_guard": 1,
        "end_guard": 1,
    }
    options = qec.TaskGraphOptions()
    options.async_streaming = async_streaming
    options.async_queue_capacity = 1
    return qec.DecodingTaskGraph.from_topology([node], options=options)


def test_async_clear_mid_shot_matches_guarded_synchronous_graph():
    synchronous = _guarded_graph()
    asynchronous = _guarded_graph(async_streaming=True)
    window = synchronous.get_num_msyn_per_decode()
    per_round = synchronous.get_num_msyn_per_round()
    first = bytearray(window)
    first[window - per_round] = 1

    assert synchronous.enqueue_syndrome(bytes(first))
    assert asynchronous.enqueue_syndrome(bytes(first)) is False
    synchronous.clear_corrections()
    asynchronous.clear_corrections()
    sync_consumed = synchronous.streaming_result()
    async_consumed = asynchronous.streaming_result()
    assert async_consumed.generation == sync_consumed.generation
    assert bytes(async_consumed.values) == bytes(sync_consumed.values)
    assert [o.status for o in async_consumed.outputs
           ] == [o.status for o in sync_consumed.outputs]

    stride = bytes(3 * per_round)
    assert synchronous.enqueue_syndrome(stride)
    assert asynchronous.enqueue_syndrome(stride) is False
    last_round = bytes(per_round)
    assert synchronous.enqueue_syndrome(last_round, qec.round_type.FINAL)
    assert asynchronous.enqueue_syndrome(last_round, qec.round_type.FINAL)
    assert bytes(asynchronous.streaming_result().values) == bytes(
        synchronous.streaming_result().values)


def test_async_combine_uses_existing_streaming_api():
    synchronous = qec.DecodingTaskGraph.combine(
        qec.DecodingTaskGraph.from_spec(_rep5_spec(5), "single_error_lut"),
        qec.DecodingTaskGraph.from_spec(_rep5_spec(5), "single_error_lut"),
    )
    options = qec.TaskGraphOptions()
    options.async_streaming = True
    options.async_queue_capacity = 2
    asynchronous = qec.DecodingTaskGraph.combine(
        qec.DecodingTaskGraph.from_spec(_rep5_spec(5), "single_error_lut"),
        qec.DecodingTaskGraph.from_spec(_rep5_spec(5), "single_error_lut"),
        options=options,
    )
    syndrome = bytearray(synchronous.get_num_msyn_per_decode())
    syndrome[0] = 1

    assert synchronous.enqueue_syndrome(bytes(syndrome), qec.round_type.FINAL)
    assert asynchronous.enqueue_syndrome(bytes(syndrome), qec.round_type.FINAL)
    result = asynchronous.streaming_result()
    assert result.status == qec.TaskGraphStreamingStatus.COMPLETE
    assert result.operation_completed
    assert bytes(result.values) == bytes(synchronous.get_obs_corrections())


def test_async_streaming_rejects_overlapping_python_producers():
    options = qec.TaskGraphOptions()
    options.async_streaming = True
    options.async_queue_capacity = 1
    graph = qec.DecodingTaskGraph.from_spec(_rep5_spec(5),
                                            "single_error_lut",
                                            options=options)
    assert graph.enqueue_syndrome(bytes(
        graph.get_num_msyn_per_round())) is False
    graph.streaming_result()

    num_threads = 8
    iterations = 50
    rendezvous = threading.Barrier(num_threads)
    errors = []

    def produce():
        # Capacity one creates public-call backpressure while the coordinator
        # consumes the previous record. Since the binding releases the GIL,
        # competing Python threads must then hit the producer-call guard.
        syndrome = bytes(64 * graph.get_num_msyn_per_round())
        for _ in range(iterations):
            rendezvous.wait()
            try:
                graph.enqueue_syndrome(syndrome)
            except RuntimeError as error:
                errors.append(str(error))

    producers = [threading.Thread(target=produce) for _ in range(num_threads)]
    for producer in producers:
        producer.start()
    for producer in producers:
        producer.join(timeout=10)
        assert not producer.is_alive()

    # Whether producers overlap depends on thread scheduling, so a run without
    # overlap is not a failure. The C++ test
    # AsyncStreamingRejectsOverlappingProducers covers the guard itself.
    assert all("concurrent producers" in error for error in errors)
    graph.streaming_result()
    if not errors:
        pytest.skip("producers never overlapped on this runner")


def test_empty_final_round_is_rejected():
    # FINAL carries the shot's final measurements.
    graph = qec.DecodingTaskGraph.from_spec(_rep5_spec(5), "single_error_lut")
    with pytest.raises(ValueError):
        graph.enqueue_syndrome(b"", qec.round_type.FINAL)


def test_clear_corrections_zeros_buffer():
    graph = qec.DecodingTaskGraph.from_spec(_rep5_spec(5), "single_error_lut")
    n = graph.get_num_msyn_per_decode()
    graph.enqueue_syndrome(bytes(n))
    graph.clear_corrections()
    assert all(b == 0 for b in graph.get_obs_corrections())


def test_reset_decoder_clears_streaming_state():
    graph = qec.DecodingTaskGraph.from_spec(_streaming_spec(),
                                            "single_error_lut")
    n = graph.get_num_msyn_per_decode()
    graph.enqueue_syndrome(bytes(n))
    graph.reset_decoder()
    # After reset, re-filling the full window must fire again cleanly.
    assert graph.enqueue_syndrome(bytes(n))
    assert all(b == 0 for b in graph.get_obs_corrections())


def test_a_final_round_is_a_noop_on_an_unguarded_window():
    # _streaming_spec() builds an unguarded window, which withholds nothing, so
    # FINAL must not manufacture a second commit of the last window. The
    # guarded tail is pinned in C++ (AFinalRoundCommitsTheTailOnAFullWindow),
    # where guards are reachable.
    graph = qec.DecodingTaskGraph.from_spec(_streaming_spec(),
                                            "single_error_lut")
    n = graph.get_num_msyn_per_decode()
    assert graph.enqueue_syndrome(bytes(n), qec.round_type.FINAL)
    before = bytes(graph.get_obs_corrections())

    # The shot is closed: further rounds are dropped with a warning, not an
    # exception, and the corrections do not move.
    assert graph.enqueue_syndrome(bytes(n), qec.round_type.BULK) is False
    assert bytes(graph.get_obs_corrections()) == before

    # clear_corrections() is the between-shots call, so it re-opens.  Feed
    # rounds rather than a whole shot: clear_corrections zeroes the
    # accumulator, not the window buffer, so the window still holds carry-over.
    graph.clear_corrections()
    per_round = graph.get_num_msyn_per_round()
    fired = [
        graph.enqueue_syndrome(bytes(per_round)) for _ in range(n // per_round)
    ]
    assert any(fired), "the graph stayed closed after clear_corrections()"


def test_round_type_is_exposed():
    # FINAL is the only public way to end a stream now, so the enum has to be
    # reachable from Python.
    assert qec.round_type.BULK != qec.round_type.FINAL


def test_streaming_partial_fill_does_not_fire():
    graph = qec.DecodingTaskGraph.from_spec(_streaming_spec(),
                                            "single_error_lut")
    n = graph.get_num_msyn_per_decode()
    if n > 1:
        fired = graph.enqueue_syndrome(bytes(n - 1))
        assert not fired


def test_per_round_size_divides_the_window():
    graph = qec.DecodingTaskGraph.from_spec(_streaming_spec(),
                                            "single_error_lut")
    per_round = graph.get_num_msyn_per_round()
    capacity = graph.get_num_msyn_per_decode()
    assert per_round > 0
    assert capacity > per_round
    assert capacity % per_round == 0


def test_streaming_fires_every_round_once_window_is_full():
    graph = qec.DecodingTaskGraph.from_spec(_streaming_spec(),
                                            "single_error_lut")
    per_round = graph.get_num_msyn_per_round()
    rounds_per_window = graph.get_num_msyn_per_decode() // per_round
    for _ in range(rounds_per_window - 1):
        assert not graph.enqueue_syndrome(bytes(per_round))
    # Full window, then one fire per round because the stride is one round.
    assert graph.enqueue_syndrome(bytes(per_round))
    assert graph.enqueue_syndrome(bytes(per_round))


def test_oversized_enqueue_is_consumed_rather_than_dropped():
    graph = qec.DecodingTaskGraph.from_spec(_streaming_spec(),
                                            "single_error_lut")
    per_round = graph.get_num_msyn_per_round()
    capacity = graph.get_num_msyn_per_decode()
    assert capacity // per_round > 1

    # The graph meters a chunk to each node's remaining room, so more than a
    # window's worth in one call drives every fire it covers and carries the
    # remainder forward. get_num_msyn_per_decode() is a size to prefer, not a
    # limit; a caller sending whole rounds sees no difference.
    assert not graph.enqueue_syndrome(bytes(per_round))
    assert graph.enqueue_syndrome(bytes(capacity + 1))


# ---------------------------------------------------------------------------
# combine — two-decoder graph
# ---------------------------------------------------------------------------


def test_combine_zero_syndromes_zero_corrections_one_shot():
    left = qec.DecodingTaskGraph.from_spec(_rep5_spec(5), "single_error_lut")
    right = qec.DecodingTaskGraph.from_spec(_rep5_spec(5), "single_error_lut")
    combined = qec.DecodingTaskGraph.combine(left, right)
    assert combined is not None

    n = combined.get_num_msyn_per_decode()
    m = qec.MeasurementResults()
    m.bits = [0] * n
    lo = combined.run(m)
    assert lo.converged
    assert all(b == 0 for b in lo.bits)


def test_combine_streaming_xors_corrections():
    left = qec.DecodingTaskGraph.from_spec(_rep5_spec(5), "single_error_lut")
    right = qec.DecodingTaskGraph.from_spec(_rep5_spec(5), "single_error_lut")
    combined = qec.DecodingTaskGraph.combine(left, right)

    n = combined.get_num_msyn_per_decode()
    assert combined.enqueue_syndrome(bytes(n))
    corr = combined.get_obs_corrections()
    assert len(corr) == combined.get_num_observables()
    # XOR of two identical zero-syndrome results is zero.
    assert all(b == 0 for b in corr)


def test_combine_with_unequal_windows_is_batch_only():
    left = qec.DecodingTaskGraph.from_spec(_rep5_spec(5), "single_error_lut")
    right = qec.DecodingTaskGraph.from_spec(_rep5_spec(7), "single_error_lut")
    combined = qec.DecodingTaskGraph.combine(left, right)

    assert not combined.supports_streaming()
    assert "window_size" in combined.streaming_incompatibility_reason()

    m = qec.MeasurementResults()
    m.bits = [0] * combined.get_num_msyn_per_decode()
    assert combined.run(m).converged
    with pytest.raises(RuntimeError, match="window_size"):
        combined.enqueue_syndrome(bytes(combined.get_num_msyn_per_round()))


# ---------------------------------------------------------------------------
# The parallel_window pattern on the surface code
# ---------------------------------------------------------------------------


def _seam_entry(seam, rows):
    seam_spec = qec.DemSeamSpec()
    seam_spec.H_sparse = rows
    entry = qec.SeamSpecEntry()
    entry.id = seam
    entry.spec = seam_spec
    return entry


def _surface_memory(distance, p, x_checks=False):
    """Phenomenological memory over the distance-d surface code's Z checks,
    or its X checks: each round every data qubit may flip, touching its
    checks that round, and every check measurement may fail, touching that
    check that round and the next; the readout round has data faults only.
    Returns the spec and the checks and logicals, as rows of qubits."""
    css = qec.css_matrices_from_code(
        qec.get_code("surface_code", distance=distance))
    h = css.hx if x_checks else css.hz
    logical = css.lx if x_checks else css.lz
    m, n = h.shape
    checks = [[int(q) for q in np.nonzero(h[i])[0]] for i in range(m)]
    logicals = [[int(q) for q in np.nonzero(row)[0]] for row in logical]
    bulk_rows, next_rows, readout_rows, observables = [], [], [], []
    for i, qubits in enumerate(checks):
        bulk_rows += qubits + [n + i, -1]
        next_rows += [n + i, -1]
        readout_rows += qubits + [-1]
    for qubits in logicals:
        observables += qubits + [-1]
    bulk = qec.DemChunkSpec()
    bulk.num_faults = n + m
    bulk.error_rates = [p] * (n + m)
    bulk.O_sparse = observables
    bulk.seam_specs = [
        _seam_entry(qec.seam_name.prev_round, bulk_rows),
        _seam_entry(qec.seam_name.next_round, next_rows),
    ]
    readout = qec.DemChunkSpec()
    readout.num_faults = n
    readout.error_rates = [p] * n
    readout.O_sparse = observables
    readout.seam_specs = [_seam_entry(qec.seam_name.prev_round, readout_rows)]
    seam = qec.SeamConnection()
    seam.from_seam = qec.seam_name.next_round
    seam.to_seam = qec.seam_name.prev_round
    spec = qec.DemChunksSpec()
    bulk_entry = qec.PhaseSpecEntry()
    bulk_entry.id = qec.SeamId("bulk")
    bulk_entry.spec = bulk
    readout_entry = qec.PhaseSpecEntry()
    readout_entry.id = qec.SeamId("final")
    readout_entry.spec = readout
    spec.phases = [bulk_entry, readout_entry]
    spec.connections = [
        _make_connection("bulk", "bulk"),
        _make_connection("bulk", "final"),
    ]
    spec.seam = seam
    return spec, checks, logicals


def _surface_pattern(spec,
                     distance,
                     copies=1,
                     async_streaming=False,
                     logical=False):
    """The pattern over spec, decoding with pymatching into corrections, and
    with logical, which needs a readout map, into logical measurements."""
    node = qec.TaskGraphNodeConfig()
    node.id = "pw"
    node.kind = "parallel_window"
    node.dem = spec
    node.decoder_type = "pymatching"
    node.params = {"merge_strategy": "smallest_weight"}
    node.node_params = {
        "commit_rounds": distance,
        "buffer_rounds": distance,
        "gap_rounds": 3 * distance,
        "output": "corrections_and_logical" if logical else "corrections",
    }
    node.max_in_flight = copies
    options = qec.TaskGraphOptions()
    options.async_streaming = async_streaming
    return qec.DecodingTaskGraph.from_topology([node], options=options)


def _stream_shot(graph, measurements):
    """Stream one shot in records of a round, the last FINAL; its
    corrections."""
    record = graph.get_num_msyn_per_round()
    graph.reset_decoder()
    at = 0
    while at + record < len(measurements):
        graph.enqueue_syndrome(bytes(measurements[at:at + record]))
        at += record
    graph.enqueue_syndrome(bytes(measurements[at:]), qec.round_type.FINAL)
    return list(graph.get_obs_corrections())


def _measurements(checks, rounds, data=None, measurement=None):
    """One measurement per check per round, for a data qubit flipping in
    a round, as (round, qubit), or a check measurement failing in one, as
    (round, check): a data flip persists in every later round's checks."""
    out = []
    for r in range(rounds):
        for j, qubits in enumerate(checks):
            bit = 0
            if data is not None and r >= data[0] and data[1] in qubits:
                bit = 1
            if measurement is not None and measurement == (r, j):
                bit ^= 1
            out.append(bit)
    return out


@pytest.mark.parametrize("distance", [3, 5])
@pytest.mark.parametrize("x_checks", [False, True])
def test_parallel_window_decodes_surface_code_single_faults(distance, x_checks):
    """Every single data-qubit flip and check-measurement error, at the
    shot's start, middle and end, decodes exactly, synchronously and
    asynchronously with four copies of each layer: a data flip corrects the
    logicals that hold the qubit, and a measurement error corrects
    nothing."""
    rounds = 8 * distance + 1
    spec, checks, logicals = _surface_memory(distance, 0.01, x_checks)
    num_qubits = max(max(qubits) for qubits in checks) + 1
    for graph in (_surface_pattern(spec, distance),
                  _surface_pattern(spec, distance, 4, True)):
        for r in (0, rounds // 2, rounds - 1):
            for q in range(num_qubits):
                want = [int(q in qubits) for qubits in logicals]
                got = _stream_shot(graph,
                                   _measurements(checks, rounds, data=(r, q)))
                assert got == want, f"data qubit {q} in round {r}"
        for r in (0, rounds // 2, rounds - 2):
            for j in range(len(checks)):
                got = _stream_shot(
                    graph, _measurements(checks, rounds, measurement=(r, j)))
                assert got == [0] * len(logicals), f"check {j} in round {r}"


def _sliding_pattern(spec,
                     distance,
                     handoff,
                     copies=1,
                     async_streaming=False,
                     predecoder=None):
    """The sliding_window_pattern over spec with commit and buffer zones of
    distance rounds, decoding with pymatching into corrections, after
    predecoder, a decoder that returns the faults it finds, if one is
    named."""
    node = qec.TaskGraphNodeConfig()
    node.id = "sw"
    node.kind = "sliding_window_pattern"
    node.dem = spec
    node.decoder_type = "pymatching"
    node.params = {"merge_strategy": "smallest_weight"}
    node_params = {
        "commit_rounds": distance,
        "buffer_rounds": distance,
        "handoff": handoff,
        "output": "corrections",
    }
    if predecoder:
        node_params["predecoder"] = predecoder
        node_params["residual_from"] = "parity_check"
    node.node_params = node_params
    node.max_in_flight = copies
    options = qec.TaskGraphOptions()
    options.async_streaming = async_streaming
    return qec.DecodingTaskGraph.from_topology([node], options=options)


@pytest.mark.parametrize("handoff", ["forward", "none"])
@pytest.mark.parametrize("x_checks", [False, True])
def test_sliding_window_pattern_decodes_surface_code_single_faults(
        handoff, x_checks):
    """Under either hand-off, every single data-qubit flip and
    check-measurement error, at the shot's start, middle and end, decodes
    exactly, synchronously and asynchronously; without a hand-off, with four
    copies of the layer."""
    distance = 3
    rounds = 8 * distance + 1
    spec, checks, logicals = _surface_memory(distance, 0.01, x_checks)
    num_qubits = max(max(qubits) for qubits in checks) + 1
    copies = 1 if handoff == "forward" else 4
    for graph in (_sliding_pattern(spec, distance, handoff),
                  _sliding_pattern(spec, distance, handoff, copies, True)):
        for r in (0, rounds // 2, rounds - 1):
            for q in range(num_qubits):
                want = [int(q in qubits) for qubits in logicals]
                got = _stream_shot(graph,
                                   _measurements(checks, rounds, data=(r, q)))
                assert got == want, f"data qubit {q} in round {r}"
        for r in (0, rounds // 2, rounds - 2):
            for j in range(len(checks)):
                got = _stream_shot(
                    graph, _measurements(checks, rounds, measurement=(r, j)))
                assert got == [0] * len(logicals), f"check {j} in round {r}"


@pytest.mark.parametrize("handoff", ["forward", "none"])
def test_sliding_window_pattern_decodes_with_a_predecoder(handoff):
    """With a predecoder in front of every window, under either hand-off,
    every single data-qubit flip at the shot's start, middle and end decodes
    exactly, synchronously and asynchronously."""
    distance = 3
    rounds = 8 * distance + 1
    spec, checks, logicals = _surface_memory(distance, 0.01, False)
    num_qubits = max(max(qubits) for qubits in checks) + 1
    copies = 1 if handoff == "forward" else 4
    for graph in (_sliding_pattern(spec,
                                   distance,
                                   handoff,
                                   predecoder="single_error_lut"),
                  _sliding_pattern(spec,
                                   distance,
                                   handoff,
                                   copies,
                                   True,
                                   predecoder="single_error_lut")):
        for r in (0, rounds // 2, rounds - 1):
            for q in range(num_qubits):
                want = [int(q in qubits) for qubits in logicals]
                got = _stream_shot(graph,
                                   _measurements(checks, rounds, data=(r, q)))
                assert got == want, f"data qubit {q} in round {r}"


def test_sliding_window_pattern_forward_keeps_one_copy():
    """A forward hand-off's windows decode one at a time, so a second copy
    of its layer is refused."""
    spec, _, _ = _surface_memory(3, 0.01, False)
    with pytest.raises(Exception, match="max_in_flight must be 1"):
        _sliding_pattern(spec, 3, "forward", copies=2)


def test_parallel_window_surface_code_paths_agree():
    """On random surface-code shots, synchronous and asynchronous streaming
    and the one-shot run give the same corrections."""
    distance = 3
    rounds = 8 * distance + 1
    spec, checks, _ = _surface_memory(distance, 0.02)
    sync = _surface_pattern(spec, distance)
    asynchronous = _surface_pattern(spec, distance, 4, True)
    one_shot = _surface_pattern(spec, distance)
    rng = np.random.default_rng(23)
    ones = 0
    for _ in range(50):
        bits = [int(b) for b in rng.random(rounds * len(checks)) < 0.05]
        want = _stream_shot(sync, bits)
        assert _stream_shot(asynchronous, bits) == want
        m = qec.MeasurementResults()
        m.bits = bits
        assert list(one_shot.run(m).bits) == want
        ones += sum(want)
    assert ones > 0, "every shot corrected nothing"


def _both_basis_surface_memory(distance, p, y_crosses_round=False):
    """Phenomenological memory over both check types of the distance-d
    surface code, with a Y fault on each data qubit beside its X and its Z
    fault. A Y fault flips the qubit's Z checks and its X checks, so its
    column touches up to four detectors. With y_crosses_round a Y fault of a
    round before the readout strikes between the two kinds of check: the X
    checks see it a round late, so its column crosses a round. Faults are X,
    Z, Y, then one measurement fault per check; checks are the Z checks,
    then the X checks; the observables are logical Z, then logical X.
    Returns the spec, the checks, the number of Z checks and the two
    logicals, as rows of qubits."""
    css = qec.css_matrices_from_code(
        qec.get_code("surface_code", distance=distance))
    n = css.hz.shape[1]
    z_checks = [[int(q) for q in np.nonzero(row)[0]] for row in css.hz]
    x_checks = [[int(q) for q in np.nonzero(row)[0]] for row in css.hx]
    checks = z_checks + x_checks
    logicals = [[int(q) for q in np.nonzero(css.lz[0])[0]],
                [int(q) for q in np.nonzero(css.lx[0])[0]]]
    bulk_rows, next_rows, readout_rows, observables = [], [], [], []
    for i, qubits in enumerate(checks):
        first = 0 if i < len(z_checks) else n
        single = [first + q for q in qubits]
        y = [2 * n + q for q in qubits]
        late = y_crosses_round and i >= len(z_checks)
        bulk_rows += single + ([] if late else y) + [3 * n + i, -1]
        next_rows += (y if late else []) + [3 * n + i, -1]
        readout_rows += single + y + [-1]
    for first, qubits in zip((0, n), logicals):
        observables += [first + q for q in qubits]
        observables += [2 * n + q for q in qubits] + [-1]
    bulk = qec.DemChunkSpec()
    bulk.num_faults = 3 * n + len(checks)
    bulk.error_rates = [p] * bulk.num_faults
    bulk.O_sparse = observables
    bulk.seam_specs = [
        _seam_entry(qec.seam_name.prev_round, bulk_rows),
        _seam_entry(qec.seam_name.next_round, next_rows),
    ]
    readout = qec.DemChunkSpec()
    readout.num_faults = 3 * n
    readout.error_rates = [p] * readout.num_faults
    readout.O_sparse = observables
    readout.seam_specs = [_seam_entry(qec.seam_name.prev_round, readout_rows)]
    seam = qec.SeamConnection()
    seam.from_seam = qec.seam_name.next_round
    seam.to_seam = qec.seam_name.prev_round
    bulk_entry = qec.PhaseSpecEntry()
    bulk_entry.id = qec.SeamId("bulk")
    bulk_entry.spec = bulk
    readout_entry = qec.PhaseSpecEntry()
    readout_entry.id = qec.SeamId("final")
    readout_entry.spec = readout
    spec = qec.DemChunksSpec()
    spec.phases = [bulk_entry, readout_entry]
    spec.connections = [
        _make_connection("bulk", "bulk"),
        _make_connection("bulk", "final"),
    ]
    spec.seam = seam
    return spec, checks, len(z_checks), logicals


def _correlated_pattern(spec,
                        distance,
                        params,
                        copies=1,
                        async_streaming=False):
    node = qec.TaskGraphNodeConfig()
    node.id = "pw"
    node.kind = "parallel_window"
    node.dem = spec
    node.decoder_type = "pymatching"
    node.params = params
    node.node_params = {
        "commit_rounds": distance,
        "buffer_rounds": distance,
        "gap_rounds": 3 * distance,
        "output": "corrections",
    }
    node.max_in_flight = copies
    options = qec.TaskGraphOptions()
    options.async_streaming = async_streaming
    return qec.DecodingTaskGraph.from_topology([node], options=options)


def _y_fault_measurements(checks, num_z, rounds, r, q, y_crosses_round):
    """One measurement per check per round for a Y fault on qubit q in round
    r: its Z checks read 1 from round r on, and its X checks from round r,
    or with y_crosses_round and r before the readout, from round r + 1."""
    late = y_crosses_round and r < rounds - 1
    out = []
    for t in range(rounds):
        for i, qubits in enumerate(checks):
            first = r + 1 if late and i >= num_z else r
            out.append(int(q in qubits and t >= first))
    return out


@pytest.mark.parametrize("y_crosses_round", [False, True])
def test_parallel_window_decodes_correlated_faults_with_correlated_matching(
        y_crosses_round):
    """A model whose Y faults are single columns over up to four detectors
    is only accepted with correlated matching, to which each window names
    its cut and its virtual columns. Every Y fault, at the shot's start,
    middle and end, then decodes exactly, synchronously and asynchronously
    with four copies of each layer: it corrects each logical that holds its
    qubit. That holds when the Y faults cross a round too, where a window
    that imports the next round's rows holds only half of what explains
    such a fault."""
    distance = 3
    rounds = 8 * distance + 1
    spec, checks, num_z, logicals = _both_basis_surface_memory(
        distance, 0.01, y_crosses_round)
    num_qubits = max(max(qubits) for qubits in checks) + 1

    with pytest.raises(RuntimeError, match="Invalid column in H"):
        _correlated_pattern(spec, distance, {"merge_strategy": "independent"})

    params = {"enable_correlations": True}
    for graph in (_correlated_pattern(spec, distance, params),
                  _correlated_pattern(spec, distance, params, 4, True)):
        for r in (0, rounds // 2, rounds - 2, rounds - 1):
            for q in range(num_qubits):
                want = [int(q in qubits) for qubits in logicals]
                got = _stream_shot(
                    graph,
                    _y_fault_measurements(checks, num_z, rounds, r, q,
                                          y_crosses_round))
                assert got == want, f"Y fault on qubit {q} in round {r}"


def _correlated_window_node(spec, kind, node_params=None):
    """A graph of one window node of the given kind over spec, decoding with
    correlated matching."""
    node = qec.TaskGraphNodeConfig()
    node.id = "window"
    node.kind = kind
    node.dem = spec
    node.decoder_type = "pymatching"
    node.params = {"enable_correlations": True}
    if node_params:
        node.node_params = node_params
    return qec.DecodingTaskGraph.from_topology([node])


def _closed_correlated_model(window_rounds, y_crosses_round):
    """The both-basis surface-code model closed to a shot of window_rounds
    rounds: its spec, the number of checks, and a standalone correlated
    matching decoder over the closed matrices together with them."""
    spec, checks, _, _ = _both_basis_surface_memory(3, 0.01, y_crosses_round)
    spec.num_rounds = window_rounds
    dem = qec.dem_close_all(qec.dem_chunks_from_spec(spec))
    H = np.asarray(dem.detector_error_matrix)
    O = np.asarray(dem.observables_flips_matrix)
    rates = np.array(dem.error_rates)
    assert H.sum(axis=0).max() > 2, "the model has no wide column"
    decoder = qec.get_decoder("pymatching",
                              H,
                              O=O,
                              error_rate_vec=rates,
                              output="observables",
                              enable_correlations=True)
    return spec, len(checks), decoder, H, rates


def _decoded(decoder, detectors):
    """The observable flips a standalone decoder predicts, as a list."""
    return np.round(decoder.decode(detectors).result).astype(int).tolist()


@pytest.mark.parametrize("y_crosses_round", [False, True])
@pytest.mark.parametrize("kind, sliding", [("single_window", False),
                                           ("sliding_window", True)])
def test_window_nodes_decode_correlated_faults_as_a_standalone_decoder(
        kind, sliding, y_crosses_round):
    """A single_window node, and a sliding_window node whose windows tile the
    stream, give their decoder a window's whole model with its observables.
    Each corrects sampled shots of a model with wide columns as a standalone
    correlated decoder does, run at once and streamed."""
    rounds = 5
    spec, num_checks, reference, H, rates = _closed_correlated_model(
        rounds, y_crosses_round)
    node_params = {"window_size": rounds, "step_size": rounds}
    graph = _correlated_window_node(spec, kind,
                                    node_params if sliding else None)
    record = graph.get_num_msyn_per_round()
    syndromes, _ = qec.dem_sampling(H, 100, rates, seed=3)
    corrected = 0
    for detectors in np.asarray(syndromes, dtype=np.uint8):
        want = _decoded(reference, detectors)
        # A check's measurements are the running parity of its detectors.
        bits = np.bitwise_xor.accumulate(detectors.reshape(rounds, num_checks),
                                         axis=0).reshape(-1)
        shot = qec.MeasurementResults()
        shot.bits = [int(b) for b in bits]
        assert list(graph.run(shot).bits) == want
        graph.reset_decoder()
        for at in range(0, len(bits), record):
            graph.enqueue_syndrome(bytes(bits[at:at + record]))
        assert list(graph.get_obs_corrections()) == want
        graph.clear_corrections()
        corrected += any(want)
    assert corrected > 0, "no shot needed a correction"


@pytest.mark.parametrize("y_crosses_round", [False, True])
@pytest.mark.parametrize("step", [1, 2])
def test_sliding_window_node_decodes_overlapping_correlated_windows(
        step, y_crosses_round):
    """A sliding_window node without guards decodes each window as a whole
    shot. Every fire of overlapping windows corrects what a standalone
    correlated decoder corrects for that window's measurements."""
    window = 5
    spec, num_checks, reference, _, _ = _closed_correlated_model(
        window, y_crosses_round)
    graph = _correlated_window_node(spec, "sliding_window", {
        "window_size": window,
        "step_size": step
    })
    rng = np.random.default_rng(11)
    stream = (rng.random((40, num_checks)) < 0.03).astype(np.uint8)
    graph.reset_decoder()
    fires = corrected = 0
    for r, measurements in enumerate(stream):
        if not graph.enqueue_syndrome(bytes(measurements)):
            continue
        # The window's first round has no round before it to difference with.
        detectors = stream[r - window + 1:r + 1].copy()
        detectors[1:] ^= stream[r - window + 1:r]
        want = _decoded(reference, detectors.reshape(-1))
        assert list(graph.get_obs_corrections()) == want, f"round {r}"
        graph.clear_corrections()
        fires += 1
        corrected += any(want)
    assert fires == (len(stream) - window) // step + 1
    assert corrected > 0, "no window needed a correction"


_GUARDED_WINDOW = {
    "window_size": 5,
    "step_size": 3,
    "start_guard": 1,
    "end_guard": 1,
}


@pytest.mark.parametrize("y_crosses_round", [False, True])
def test_guarded_sliding_window_node_decodes_correlated_faults(y_crosses_round):
    """A sliding_window node with guard rounds asks for an error frame and
    withholds the observables, which correlated matching is given all the
    same. A shot of one window, run at once or streamed and ended, is
    corrected as a single_window node corrects it."""
    rounds = _GUARDED_WINDOW["window_size"]
    spec, num_checks, _, H, rates = _closed_correlated_model(
        rounds, y_crosses_round)
    guarded = _correlated_window_node(spec, "sliding_window", _GUARDED_WINDOW)
    whole = _correlated_window_node(spec, "single_window")
    syndromes, _ = qec.dem_sampling(H, 100, rates, seed=3)
    corrected = 0
    for detectors in np.asarray(syndromes, dtype=np.uint8):
        bits = np.bitwise_xor.accumulate(detectors.reshape(rounds, num_checks),
                                         axis=0).reshape(-1)
        shot = qec.MeasurementResults()
        shot.bits = [int(b) for b in bits]
        want = list(whole.run(shot).bits)
        assert list(guarded.run(shot).bits) == want
        assert _stream_shot(guarded, shot.bits) == want
        corrected += any(want)
    assert corrected > 0, "no shot needed a correction"


@pytest.mark.parametrize("y_crosses_round", [False, True])
def test_arbitrary_length_sliding_window_node_decodes_correlated_faults(
        y_crosses_round):
    """An arbitrary_length sliding_window node decodes in windows that cut the
    faults reaching past their last round, and names those columns. Every Y
    fault of shots of many lengths then decodes exactly."""
    spec, checks, num_z, logicals = _both_basis_surface_memory(
        3, 0.01, y_crosses_round)
    # The node needs a first phase apart from the repeating one.
    phases = spec.phases
    initial = qec.PhaseSpecEntry()
    initial.id = qec.SeamId("init")
    initial.spec = phases[0].spec
    spec.phases = [initial] + list(phases)
    spec.connections = [
        _make_connection("init", "bulk"),
        _make_connection("bulk", "bulk"),
        _make_connection("bulk", "final"),
    ]
    graph = _correlated_window_node(
        spec, "sliding_window", dict(_GUARDED_WINDOW, arbitrary_length=True))
    num_qubits = max(max(qubits) for qubits in checks) + 1
    for rounds in (3, 4, 5, 6, 7, 8, 17):
        for r in range(rounds):
            for q in range(num_qubits):
                want = [int(q in qubits) for qubits in logicals]
                got = _stream_shot(
                    graph,
                    _y_fault_measurements(checks, num_z, rounds, r, q,
                                          y_crosses_round))
                assert got == want, (
                    f"Y fault on qubit {q} in round {r} of {rounds}")


def _with_readout(spec, rows):
    """spec with rows as its readout phase's m2o_sparse."""
    phases = spec.phases
    entry = phases[1]
    readout = entry.spec
    readout.m2o_sparse = rows
    entry.spec = readout
    phases[1] = entry
    spec.phases = phases
    return spec


def test_parallel_window_returns_logical_measurements_apart():
    """With a readout map, the pattern returns its logical measurements
    apart from the corrections: None until FINAL and again once the shot is
    consumed, as the logical output's released flags say. Without one,
    asking for them is refused."""
    distance = 3
    rounds = 8 * distance + 1
    spec, checks, logicals = _surface_memory(distance, 0.01)
    plain = _surface_pattern(spec, distance)
    # Each logical reads the readout round's first measurement, check 0's.
    spec = _with_readout(spec, [0, -1] * len(logicals))
    q = checks[0][0]
    bits = _measurements(checks, rounds, data=(0, q))
    want = [int(q in qubits) for qubits in logicals]
    for graph in (_surface_pattern(spec, distance, logical=True),
                  _surface_pattern(spec, distance, 4, True, logical=True)):
        assert graph.get_num_logical_measurements() == len(logicals)
        record = len(checks)
        graph.reset_decoder()
        graph.enqueue_syndrome(bytes(bits[:-record]))
        assert graph.get_logical_measurements() is None
        released = graph.streaming_result().outputs[-1].released
        assert list(released) == [0] * len(logicals)
        graph.enqueue_syndrome(bytes(bits[-record:]), qec.round_type.FINAL)
        released = graph.streaming_result().outputs[-1].released
        assert list(released) == [1] * len(logicals)
        assert list(graph.get_obs_corrections()) == want
        # The raw readout is 1: check 0 holds the flipped qubit.
        assert list(graph.get_logical_measurements()) == [1 ^ c for c in want]
        assert list(graph.get_logical_measurements(0, 1)) == [1 ^ want[0]]
        with pytest.raises(IndexError):
            graph.get_logical_measurements(0, len(logicals) + 1)
        with pytest.raises(IndexError):
            graph.get_logical_measurements(len(logicals))
        graph.clear_corrections()
        assert graph.get_logical_measurements() is None
    assert plain.get_num_logical_measurements() == 0
    with pytest.raises(RuntimeError, match="the graph has no logical output"):
        plain.get_logical_measurements()
