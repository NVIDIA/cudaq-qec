# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The windows of a decoding task graph, written as a window registry and
decoded by ``cudaq_qec.window_tasks``."""

import numpy as np
import pytest

import cudaq_qec as qec
from cudaq_qec import window_tasks as wt
from cudaq_qec.window_export import (registry_from_export,
                                     registry_from_topology)


def exported_window(**changes):
    """What ``export_windows`` returns for a shot with three detectors, four
    faults and one observable, and one window on detectors 1 and 2. The
    window's fault columns are faults 1, 2 and 3, of which it commits the
    last two; fault 0, of the round before, flips detector 1."""
    window = {
        "node": "n",
        "k": 1,
        "rounds": [1, 3],
        "commit_rounds": [2, 3],
        "checks": [[0], [0, 1], [1]],
        "observables": [[], [0], []],
        "priors": [0.1, 0.2, 0.3],
        "detectors": [1, 2],
        "faults": [[1], [2], [3]],
        "num_fault_columns": 3,
        "num_virtual_outcome_columns": 0,
        "num_crossing_columns": 0,
        "num_logical_error_columns": 0,
        "commit_columns": [1, 3],
        "crossing_faults": [0, 1],
        "inputs": [],
    }
    window.update(changes)
    return {
        "num_rounds": 3,
        "num_detectors": 3,
        "num_faults": 4,
        "num_measurements": 3,
        "num_observables": 1,
        "detector_measurements": [[0], [0, 1], [1, 2]],
        "detector_constants": [0, 0, 1],
        "observable_measurements": [[2]],
        "observable_constants": [0],
        "fault_detectors": [[0, 1], [1], [1, 2], [2]],
        "fault_observables": [[], [], [0], []],
        "fault_priors": [0.1, 0.1, 0.2, 0.3],
        "windows": [window],
    }


def test_committed_columns_come_first():
    data = registry_from_export(exported_window())
    assert data["schema"] == wt.SCHEMA
    assert data["windows"] == [{
        "checks": [[0, 2], [0, 1]],
        "priors": [0.2, 0.3, 0.1],
        "logical": [[0]],
        "committed": 2,
    }]
    assert data["placed"] == [{
        "window": 0,
        "detectors": [1, 2],
        "observables": [[0]],
        "faults": [[2], [3], [1]],
    }]
    assert data["program"] == {
        "measurement_count": 3,
        "detector_count": 3,
        "fault_count": 4,
        "observable_count": 1,
        "detectors": [[[0], 0], [[0, 1], 0], [[1, 2], 1]],
        "observables": [[[2], 0]],
    }


def test_a_boundary_column_names_no_fault_and_logical_errors_are_dropped():
    data = registry_from_export(
        exported_window(checks=[[0], [0, 1], [1], [0]],
                        observables=[[], [0], [], [], [0]],
                        priors=[0.1, 0.2, 0.3, 0.05, 0.05],
                        num_virtual_outcome_columns=1,
                        num_logical_error_columns=1))
    assert data["windows"][0]["priors"] == [0.2, 0.3, 0.1, 0.05]
    assert data["windows"][0]["checks"] == [[0, 2, 3], [0, 1]]
    assert data["placed"][0]["faults"] == [[2], [3], [1], []]


def test_a_crossing_column_names_the_fault_before_the_window():
    crossing = dict(checks=[[0], [0, 1], [1], [0]],
                    observables=[[], [0], [], []],
                    priors=[0.1, 0.2, 0.3, 0.1],
                    num_crossing_columns=1)
    data = registry_from_export(exported_window(**crossing))
    assert data["placed"][0]["faults"] == [[2], [3], [1], [0]]
    # The faults of the round before must be as many as the columns.
    with pytest.raises(ValueError,
                       match=r"n\[1\] has 1 crossing columns, "
                       "but 0 faults"):
        registry_from_export(exported_window(crossing_faults=[0, 0],
                                             **crossing))


def test_equal_windows_are_written_once():
    exported = exported_window()
    again = dict(exported["windows"][0], k=2)
    exported["windows"].append(again)
    data = registry_from_export(exported)
    assert len(data["windows"]) == 1
    assert [placed["window"] for placed in data["placed"]] == [0, 0]


# ---------------------------------------------------------------------------
# With the task graph: a repetition code of five data qubits and four checks,
# cut into two layers of parallel windows.
# ---------------------------------------------------------------------------

needs_task_graph = pytest.mark.skipif(not hasattr(qec, "export_windows"),
                                      reason="cudaq_qec is not built here")

CHECKS = 4


def phase(name, num_faults, seams, detectors, final=False):
    spec = qec.DemChunkSpec()
    spec.num_faults = num_faults
    entries = []
    for seam, rows in seams:
        rows_spec = qec.DemSeamSpec()
        rows_spec.H_sparse = rows
        entry = qec.SeamSpecEntry()
        entry.id = seam
        entry.spec = rows_spec
        entries.append(entry)
    spec.seam_specs = entries
    spec.D_sparse = detectors
    if final:
        spec.num_measurements = 5
        spec.m2o_sparse = [0, -1]
    spec.O_sparse = [0, -1]
    spec.error_rates = [0.02] * num_faults
    entry = qec.PhaseSpecEntry()
    entry.id = qec.SeamId(name)
    entry.spec = spec
    return entry


def parallel_windows(input_boundary):
    """A node of kind parallel_window over the repetition code."""
    seams = [
        (qec.seam_name.prev_round,
         [0, 1, 5, -1, 1, 2, 6, -1, 2, 3, 7, -1, 3, 4, 8, -1]),
        (qec.seam_name.next_round, [5, -1, 6, -1, 7, -1, 8, -1]),
    ]
    seam = qec.SeamConnection()
    seam.from_seam = qec.seam_name.next_round
    seam.to_seam = qec.seam_name.prev_round
    dem = qec.DemChunksSpec()
    dem.seam = seam
    dem.measurements_per_round = CHECKS
    dem.phases = [
        phase("init", 9, seams, [0, -1, 1, -1, 2, -1, 3, -1]),
        phase("bulk", 9, seams, [0, 4, -1, 1, 5, -1, 2, 6, -1, 3, 7, -1]),
        phase("final",
              5, [(qec.seam_name.prev_round,
                   [0, 1, -1, 1, 2, -1, 2, 3, -1, 3, 4, -1])],
              [0, 4, 5, -1, 1, 5, 6, -1, 2, 6, 7, -1, 3, 7, 8, -1],
              final=True),
    ]
    connections = []
    for start, end in (("init", "bulk"), ("bulk", "bulk"), ("bulk", "final")):
        connection = qec.PhaseConnection()
        connection.from_phase = qec.SeamId(start)
        connection.to_phase = qec.SeamId(end)
        connections.append(connection)
    dem.connections = connections
    node = qec.TaskGraphNodeConfig()
    node.id = "pw"
    node.kind = "parallel_window"
    node.dem = dem
    node.node_params = {
        "commit_rounds": 3,
        "buffer_rounds": 3,
        "gap_rounds": 9,
        "output": "corrections_and_logical",
        "input_boundary": input_boundary,
    }
    node.decoder_type = "pymatching"
    node.params = {"merge_strategy": "smallest_weight"}
    return node


ROUNDS = (13, 27, 40)


@needs_task_graph
@pytest.mark.parametrize("input_boundary", ["columns", "truncate"])
@pytest.mark.parametrize("rounds", ROUNDS)
def test_the_exported_windows_are_the_task_graphs(input_boundary, rounds):
    exported = qec.export_windows([parallel_windows(input_boundary)],
                                  num_rounds=rounds)
    registry = wt.WindowRegistry.from_data(registry_from_export(exported))
    assert registry.detector_count == CHECKS * rounds
    assert not len(wt.unsettled(registry))
    # A layer A window after the first has columns for what came before it:
    # boundary columns, or the crossing faults of the round before.
    kinds = {(found["node"], found["num_virtual_outcome_columns"]
              > 0, found["num_crossing_columns"] > 0)
             for found in exported["windows"]
             if found["rounds"][0] > 0}
    assert kinds == {("pw.A", input_boundary == "columns",
                      input_boundary == "truncate"), ("pw.B", False, False)}

    # Each placed window waits for the windows the task graph hands it.
    index = {
        (found["node"], found["k"]): at
        for at, found in enumerate(exported["windows"])
    }
    inputs = tuple(
        frozenset(index[(given["from_node"], given["k"])]
                  for given in found["inputs"]
                  if given["exists"])
        for found in exported["windows"])
    assert wt.dependencies(registry) == inputs

    # Every column does on its rows what its faults do in the shot.
    flips = [frozenset(rows) for rows in exported["fault_detectors"]]
    for placed in registry.placed:
        window = registry.windows[placed.window]
        reads = frozenset(placed.detectors.tolist())
        for column, faults in enumerate(placed.faults):
            does = frozenset(placed.detectors[np.flatnonzero(
                window.checks[:, column])].tolist())
            for fault in faults:
                assert flips[fault] & reads == does
            if column < window.committed:
                assert all(flips[fault] <= reads for fault in faults)


def measurements_for(exported, detectors):
    """Measurements that give the detector values: each detector is the
    last to read one measurement, which is set to fit."""
    reads = exported["detector_measurements"]
    last = [max(row) for row in reads]
    assert len(set(last)) == len(last)
    found = np.zeros(exported["num_measurements"], dtype=np.uint8)
    for row in np.argsort(last):
        others = sum(found[m] for m in reads[row] if m != last[row])
        found[last[row]] = (detectors[row] + others +
                            exported["detector_constants"][row]) % 2
    return found


@needs_task_graph
@pytest.mark.parametrize("input_boundary", ["columns", "truncate"])
def test_the_reader_decodes_the_exported_windows_as_the_task_graph(
        input_boundary):
    """Both correct every single fault of a shot. Shots with more faults
    are not compared one by one: the registry orders a window's columns
    differently, and a decoder may break a tie by that order."""
    rounds = 27
    exported = qec.export_windows([parallel_windows(input_boundary)],
                                  num_rounds=rounds)
    data = registry_from_topology([parallel_windows(input_boundary)],
                                  num_rounds=rounds)
    assert data == registry_from_export(exported)
    reader = wt.WindowTaskGraph(wt.WindowRegistry.from_data(data),
                                "pymatching",
                                merge_strategy="smallest_weight")
    graph = qec.DecodingTaskGraph.from_topology(
        [parallel_windows(input_boundary)])
    for fault in range(exported["num_faults"]):
        detectors = np.zeros(exported["num_detectors"], dtype=np.uint8)
        detectors[exported["fault_detectors"][fault]] = 1
        truth = [
            int(observable in exported["fault_observables"][fault])
            for observable in range(exported["num_observables"])
        ]
        stream = measurements_for(exported, detectors)
        outcome = reader.run(stream)
        assert outcome.detectors.tolist() == detectors.tolist()
        assert outcome.explained.all() and not outcome.residual.any()
        assert outcome.flips.tolist() == truth, fault

        graph.reset_decoder()
        for r in range(rounds - 1):
            graph.enqueue_syndrome(
                bytes(stream[r * CHECKS:(r + 1) * CHECKS].tolist()))
        graph.enqueue_syndrome(bytes(stream[(rounds - 1) * CHECKS:].tolist()),
                               qec.round_type.FINAL)
        assert list(graph.get_obs_corrections()) == truth, fault
        graph.clear_corrections()
