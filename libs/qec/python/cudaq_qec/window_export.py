# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The windows of a decoding task graph, written as a window registry.

A topology of ``DecodingTaskGraph.from_topology`` that cuts a measurement
stream into windows builds each window's detector error model itself. This
module writes those windows, for a shot of a given number of rounds, in the
form ``cudaq_qec.window_tasks`` reads (schema
``cudaq.logical.window-registry/v1``), so that the two ways of decoding with
windows can be compared on the same windows::

    data = registry_from_topology([node], num_rounds=40)
    registry = WindowRegistry.from_data(data)

A window of the task graph becomes a window of the registry as follows. Its
committed columns are moved to the front. Its rows and its fault columns
name the detectors and faults of the shot. A boundary column of an open
input names no fault: it stands for what came before the window. A crossing
column of a truncated input names the fault of the round before the window
that it is. The logical-error columns of an open input are dropped, since no
decoder sees them.

The two ways of decoding need not agree bit for bit. Moving the committed
columns to the front changes the order of a window's columns, and a decoder
may break a tie between estimates of equal weight by that order. The two
estimates can commit different faults, so the windows that follow can
differ as well. Neither is the better one.
"""

from __future__ import annotations

from .window_tasks import SCHEMA


def registry_from_export(exported: dict) -> dict:
    """The content of ``windows.json`` from what ``export_windows``
    returns."""
    fault_rows = [frozenset(rows) for rows in exported["fault_detectors"]]
    windows, placed, known = [], [], {}
    for found in exported["windows"]:
        fault_columns = found["num_fault_columns"]
        outcomes = found["num_virtual_outcome_columns"]
        crossing = found["num_crossing_columns"]
        columns = fault_columns + outcomes + crossing
        first, end = found["commit_columns"]
        order = (list(range(first, end)) + list(range(first)) +
                 list(range(end, columns)))
        position = {column: at for at, column in enumerate(order)}
        committed = end - first

        faults = [list(group) for group in found["faults"]]
        faults += [[] for _ in range(outcomes)]
        if crossing:
            reads = frozenset(found["detectors"])
            crossed = [
                fault for fault in range(*found["crossing_faults"])
                if fault_rows[fault] & reads
            ]
            if len(crossed) != crossing:
                raise ValueError(
                    f"window {found['node']}[{found['k']}] has {crossing} "
                    f"crossing columns, but {len(crossed)} faults of the "
                    "round before it flip one of its rows")
            faults += [[fault] for fault in crossed]

        checks = [[] for _ in found["detectors"]]
        for column, rows in enumerate(found["checks"]):
            for row in rows:
                checks[row].append(position[column])
        logical = [[] for _ in range(exported["num_observables"])]
        for column in range(first, end):
            for observable in found["observables"][column]:
                logical[observable].append(position[column])
        window = {
            "checks": [sorted(row) for row in checks],
            "priors": [found["priors"][column] for column in order],
            "logical": [sorted(row) for row in logical],
            "committed": committed,
        }
        key = repr(window)
        if key not in known:
            known[key] = len(windows)
            windows.append(window)
        placed.append({
            "window": known[key],
            "detectors": list(found["detectors"]),
            "observables": [[observable]
                            for observable in range(exported["num_observables"])
                           ],
            "faults": [faults[column] for column in order],
        })
    return {
        "schema": SCHEMA,
        "program": {
            "measurement_count":
                exported["num_measurements"],
            "detector_count":
                exported["num_detectors"],
            "fault_count":
                exported["num_faults"],
            "observable_count":
                exported["num_observables"],
            "detectors": [[list(measurements),
                           int(constant)] for measurements, constant in zip(
                               exported["detector_measurements"],
                               exported["detector_constants"])],
            "observables": [[list(measurements),
                             int(constant)] for measurements, constant in zip(
                                 exported["observable_measurements"],
                                 exported["observable_constants"])],
        },
        "windows": windows,
        "placed": placed,
    }


def registry_from_topology(nodes, num_rounds: int, edges=()) -> dict:
    """The content of ``windows.json`` for the windows that the topology
    ``nodes`` and ``edges`` decodes a shot of ``num_rounds`` rounds with.
    Consumes the node configs, as ``DecodingTaskGraph.from_topology`` does.
    """
    from . import export_windows
    return registry_from_export(
        export_windows(list(nodes), list(edges), num_rounds))
