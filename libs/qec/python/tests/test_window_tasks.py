# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Tests of decoding with a window registry. The registry here is written by
# hand for a repetition-code memory: each round first measures a flag qubit
# that no detector reads, then a check between each pair of neighbouring data
# qubits, and a detector compares a check's outcome with the round before. A
# data flip shows in the round it happens in, and a flipped check outcome
# shows in its own round and in the next one. The final round reads its
# checks without error and then reads data qubit zero, with the outcome
# inverted, and the last data qubit. The program has two observables: number
# 0 is the last data qubit and number 1 is data qubit zero, flipped back. A
# compiler writes the same format for real programs.

import copy
import hashlib
import itertools
import json

import numpy as np
import pytest

import cudaq_qec as qec
from cudaq_qec import window_tasks as wt

DISTANCE, ROUNDS, PROBABILITY = 3, 18, 0.01
CHECKS = DISTANCE - 1
FAULTS = DISTANCE + CHECKS  # per round: data flips, then check flips
FIRST, BULK, FINAL = 0, 1, 2  # the three kinds of round
MEASURED = CHECKS + 1  # per round: the flag, then the checks
MEASUREMENTS = ROUNDS * MEASURED + 2
# The program observable that a flip of a data qubit flips.
OBSERVABLE_OF = {0: 1, DISTANCE - 1: 0}
# Where a flip of a logical row reaches, by the kind of row and its last
# index. A round's output wire has three logical coordinates: 0 is an X
# logical, which no flip of a data qubit changes and no observable reads, 1
# is Z of data qubit zero and 2 is Z of the last data qubit. The final round
# declares two observables: 0 is data qubit zero and 1 the last data qubit.
REACHES = {
    ("wire", 0): [],
    ("wire", 1): [OBSERVABLE_OF[0]],
    ("wire", 2): [OBSERVABLE_OF[DISTANCE - 1]],
    ("observable", 0): [OBSERVABLE_OF[0]],
    ("observable", 1): [OBSERVABLE_OF[DISTANCE - 1]],
}


def program_faults(data=True):
    """Every fault of the program: its detectors, the observables it flips,
    and its round. Without ``data``, data qubits do not fail."""
    faults = []
    for r in range(ROUNDS):
        for q in range(DISTANCE if data else 0):
            faults.append(
                ({r * CHECKS + i for i in (q - 1, q) if 0 <= i < CHECKS},
                 {OBSERVABLE_OF[q]} if q in OBSERVABLE_OF else set(), r))
        if r < ROUNDS - 1:
            for i in range(CHECKS):
                faults.append(({r * CHECKS + i,
                                (r + 1) * CHECKS + i}, set(), r))
    return faults


def window(parts, past="rough", future="rough", data=True):
    """One window as a compiler builds it, from ``(round kind, zone)``,
    with the ``by-detector`` commit rule: its DEM, and what each of its
    rows, columns and logical rows is in terms of its parts. Without
    ``data``, data qubits do not fail: their faults keep their numbers but
    no column holds them.

    This re-implements the window rules for this code on its own, so that
    the module under test is checked against an independent reading of the
    specification. Each step names the rule it follows.
    """
    last = len(parts) - 1
    # Rule 1: a detector is a row unless it answers to an open input. Every
    # detector of a round compares with the round before, so the part in
    # front of a window that opens on an input has no rows.
    opened = parts[0][0] != FIRST
    rows = [
        (part, i) for part in range(opened, len(parts)) for i in range(CHECKS)
    ]
    row_of = {row: index for index, row in enumerate(rows)}
    commit = [part for part, (_, zone) in enumerate(parts) if zone == "commit"]
    columns = {}
    for part, (kind, _) in enumerate(parts):
        # The part's elementary faults, numbered as the program numbers a
        # round's faults: its detectors, the port it crosses through an
        # open detector of the output, and the wire's logical coordinate it
        # flips (0 for none).
        faults = [({(part, i) for i in (q - 1, q) if 0 <= i < CHECKS}, None, {
            0: 1,
            DISTANCE - 1: 2
        }.get(q, 0)) for q in range(DISTANCE)]
        if kind != FINAL:
            faults += [
                ({(part, i)} | ({(part + 1, i)} if part < last else set()),
                 future if part == last else None, 0) for i in range(CHECKS)
            ]
        for fault, (detectors, crossed, coordinate) in enumerate(faults):
            if not data and fault < DISTANCE:
                continue
            flipped = tuple(sorted(row_of[d] for d in detectors if d in row_of))
            # Rule 3: a fault that also flips a detector that is not a row
            # crosses the input port.
            if len(flipped) < len(detectors):
                crossed = past
            # Commit rule by-detector: committed if it flips a row of a
            # commit part.
            committed = any(rows[row][0] in commit for row in flipped)
            # Rule 2: only a fault that flips a row is a candidate. Rule 3:
            # one that crosses a smooth port is left out.
            if not flipped or crossed == "smooth":
                continue
            # Rule 3: one that crosses a rough port is a boundary column,
            # never committed; under by-detector it may not flip a row of a
            # commit part.
            if crossed == "rough":
                assert not committed, "needs more buffer"
            # Merge: faults with the same effect, on the rows and, if
            # committed, on the logical rows, that are committed alike share
            # a column; its probability is that an odd number occur.
            key = (not committed, flipped, coordinate if committed else 0)
            p, sources = columns.get(key, (0.0, []))
            columns[key] = (p * (1 - PROBABILITY) + PROBABILITY * (1 - p),
                            sources + [[part, fault]])
    # Committed columns first.
    order = sorted(columns)
    # Logical effect: one row per observable that a commit part declares,
    # and per logical coordinate of the wire that leaves the commit parts.
    end = commit[-1]
    if parts[end][0] == FINAL:
        logical_rows = [["observable", end, k] for k in (0, 1)]
        coordinates = (1, 2)
    else:
        logical_rows = [["wire", end, 0, c] for c in (0, 1, 2)]
        coordinates = (0, 1, 2)
    return {
        "rows": rows,
        "faults": [columns[key][1] for key in order],
        "logical_rows": logical_rows,
        # The window itself: a small DEM and what it answers for.
        "window": {
            "checks": [[
                column for column, key in enumerate(order) if row in key[1]
            ] for row in range(len(rows))],
            "priors": [columns[key][0] for key in order],
            "logical": [[
                column for column, key in enumerate(order) if c and key[2] == c
            ] for c in coordinates],
            "committed": sum(1 for key in order if not key[0]),
        },
    }


def registry_data(windows, placements, maps=False):
    """The registry's data. A placement binds a window to the rounds
    ``binding`` of the program: the program detector of each row, the
    program observables each logical row flips, and the program faults of
    each column.

    With ``maps``, every window also has a detector map. A window numbers
    the measurements of its parts in order, the flag and then the checks of
    each, and a row is its check's outcome added to that of the part
    before, if the window has one. A placement then names the program's
    measurements of its rounds."""
    final = (ROUNDS - 1) * MEASURED
    data = {
        "schema": wt.SCHEMA,
        "windows": [built["window"] for built in windows],
        "placed": [{
            "window":
                index,
            "detectors": [
                binding[part] * CHECKS + i for part, i in windows[index]["rows"]
            ],
            "observables": [
                REACHES[row[0],
                        row[-1]] for row in windows[index]["logical_rows"]
            ],
            "faults": [[
                binding[part] * FAULTS + fault for part, fault in column
            ] for column in windows[index]["faults"]],
        } for index, binding in placements],
        "program": {
            "measurement_count":
                MEASUREMENTS,
            "detector_count":
                ROUNDS * CHECKS,
            "fault_count":
                ROUNDS * FAULTS - CHECKS,
            "observable_count":
                2,
            # A detector's value: its check's outcome, which follows the
            # flag, added to the outcome of the round before, if there is
            # one.
            "detectors": [[[r * MEASURED + 1 + i] +
                           [(r - 1) * MEASURED + 1 + i] * (r > 0), False]
                          for r in range(ROUNDS)
                          for i in range(CHECKS)],
            # Observable 0 is the last data qubit; observable 1 is data
            # qubit zero, read inverted.
            "observables": [[[final + MEASURED + 1], False],
                            [[final + MEASURED], True]],
        },
    }
    if maps:
        data["detector_maps"] = [[[[part * MEASURED + 1 + i] +
                                   [(part - 1) * MEASURED + 1 + i] * (part > 0),
                                   False]
                                  for part, i in built["rows"]]
                                 for built in windows]
        for placed, (_, binding) in zip(data["placed"], placements):
            placed["measurements"] = [
                r * MEASURED + m for r in binding for m in range(MEASURED)
            ]
    return data


def two_layers(data=True, maps=False):
    """Three rounds committed at a time. Every other group is a layer A
    window with buffer on both sides and rough ports; the groups between are
    layer B windows, fully committed, with smooth ports. Every window but
    the first has one more round in front, without rows."""
    commit, buffer = "commit", "buffer"
    windows = [
        window([(FIRST, commit), (BULK, commit),
                (BULK, commit)] + [(BULK, buffer)] * 3,
               data=data),
        window([(BULK, buffer)] * 4 + [(BULK, commit)] * 3 +
               [(BULK, buffer)] * 3,
               data=data),
        window([(BULK, buffer)] * 4 + [(BULK, commit)] * 3 +
               [(BULK, buffer)] * 2 + [(FINAL, buffer)],
               data=data),
        window([(BULK, buffer)] + [(BULK, commit)] * 3,
               past="smooth",
               future="smooth",
               data=data),
        window([(BULK, buffer)] + [(BULK, commit)] * 2 + [(FINAL, commit)],
               past="smooth",
               data=data),
    ]
    return registry_data(windows, [(0, range(0, 6)), (1, range(2, 12)),
                                   (2, range(8, 18)), (3, range(2, 6)),
                                   (3, range(8, 12)), (4, range(14, 18))],
                         maps=maps)


def sliding(maps=False):
    """Three rounds committed at a time, with three rounds of buffer after
    them and a smooth port before them."""
    commit, buffer = "commit", "buffer"
    windows = [
        window([(FIRST, commit), (BULK, commit), (BULK, commit)] +
               [(BULK, buffer)] * 3),
        window([(BULK, buffer)] + [(BULK, commit)] * 3 + [(BULK, buffer)] * 3,
               past="smooth"),
        window([(BULK, buffer)] + [(BULK, commit)] * 3 + [(BULK, buffer)] * 2 +
               [(FINAL, buffer)],
               past="smooth"),
        window([(BULK, buffer)] + [(BULK, commit)] * 2 + [(FINAL, commit)],
               past="smooth"),
    ]
    return registry_data(windows, [(0, range(0, 6)), (1, range(2, 9)),
                                   (1, range(5, 12)), (1, range(8, 15)),
                                   (2, range(11, 18)), (3, range(14, 18))],
                         maps=maps)


def lookup(checks, probabilities):
    """A decoder that knows every syndrome of at most two columns."""
    weights = np.log((1 - probabilities) / probabilities)
    table = {bytes(checks.shape[0]): ((), 0.0)}
    for size in (1, 2):
        for chosen in itertools.combinations(range(checks.shape[1]), size):
            syndrome = (checks[:, chosen].sum(axis=1) % 2).astype(np.uint8)
            weight = weights[list(chosen)].sum()
            if table.get(syndrome.tobytes(), ((), np.inf))[1] > weight:
                table[syndrome.tobytes()] = (chosen, weight)

    def decode(syndrome):
        estimate = np.zeros(checks.shape[1], dtype=np.uint8)
        found = table.get(np.asarray(syndrome, dtype=np.uint8).tobytes())
        if found is None:
            return estimate, False
        estimate[list(found[0])] = 1
        return estimate, True

    return decode


def shot(faults):
    """The measurements of a shot with these faults, its detector values,
    and the flips of the observables."""
    values = np.zeros(ROUNDS * CHECKS, dtype=np.uint8)
    flips = np.zeros(2, dtype=np.uint8)
    for detectors, observables, _ in faults:
        values[list(detectors)] ^= 1
        flips[list(observables)] ^= 1
    # A check's outcome is the sum of its detectors so far. No detector
    # reads a flag; it is set in every other round.
    outcomes = np.cumsum(values.reshape(ROUNDS, CHECKS), axis=0) % 2
    flags = (np.arange(ROUNDS) % 2)[:, None]
    measurements = np.append(
        np.hstack([flags, outcomes]).reshape(-1), [1 ^ flips[1], flips[0]])
    return measurements.astype(np.uint8), values, flips


def test_a_registry_places_windows_in_the_program():
    registry = wt.WindowRegistry.from_data(two_layers())
    assert len(registry.windows) == 5
    assert len(registry.placed) == 6
    assert registry.placed[3].window == registry.placed[4].window
    middle = registry.placed[1]
    window_ = registry.windows[middle.window]
    # A window is its DEM and what it answers for, and nothing else.
    assert set(vars(window_)) == {"checks", "priors", "logical", "committed"}
    # Nine of its ten rounds are read, starting with round 3 of the program.
    assert window_.checks.shape[0] == 9 * CHECKS
    assert middle.detectors.tolist() == list(range(3 * CHECKS, 12 * CHECKS))
    assert len(middle.faults) == window_.columns
    # A layer B window commits every column it has.
    between = registry.windows[registry.placed[3].window]
    assert between.committed == between.columns
    assert registry.placed[3].committed == registry.placed[3].held
    # A layer A window commits a check flip of the round before its commit
    # rounds, since that flips a detector of them.
    before = 5 * FAULTS + DISTANCE
    assert before in middle.committed
    assert before not in registry.placed[3].held
    # Logical rows map to different observables, or to none.
    assert middle.observables.tolist() == [[0, 0, 1], [0, 1, 0]]
    assert registry.placed[5].observables.tolist() == [[0, 1], [1, 0]]


def test_what_a_window_needs_of_others_follows_from_the_placements():
    layered = wt.WindowRegistry.from_data(two_layers())
    assert wt.dependencies(layered) == (frozenset(), frozenset(), frozenset(),
                                        frozenset({0, 1}), frozenset({1, 2}),
                                        frozenset({2}))
    chained = wt.WindowRegistry.from_data(sliding())
    assert wt.dependencies(chained) == (
        frozenset(), *(frozenset({index}) for index in range(5)))
    # In both, every detector has a window with the last word on it.
    assert not len(wt.unsettled(layered)) and not len(wt.unsettled(chained))


def column_of(placed, fault):
    """The column of a placed window's data that holds a program fault."""
    return next(column for column, faults in enumerate(placed["faults"])
                if fault in faults)


def spare_fault(data):
    """A fault of the program that no window holds yet: a committed column
    that gives its fault away needs another to stand for."""
    data["program"]["fault_count"] += 1
    return data["program"]["fault_count"] - 1


def test_a_window_may_not_hold_a_fault_that_a_window_it_depends_on_commits():
    data = two_layers()
    # The layer B windows also hold, as a column that flips no row, a data
    # flip of the round in front; the layer A window before them commits it.
    data["windows"][3]["priors"].append(PROBABILITY)
    data["placed"][3]["faults"].append([2 * FAULTS])
    data["placed"][4]["faults"].append([8 * FAULTS])
    with pytest.raises(ValueError,
                       match="placed window 3 depends on placed window 0, "
                       "which commits a fault that placed window 3 holds"):
        wt.dependencies(wt.WindowRegistry.from_data(data))


def test_a_column_that_a_window_holds_in_part_is_refused():
    data = two_layers()
    # The first window's column for a check flip of round 2, which the
    # second window holds as a boundary column, also stands for a data flip
    # of round 1, which the second window does not hold.
    first = data["placed"][0]
    column = column_of(first, FAULTS)
    first["faults"][column] = [spare_fault(data)]
    first["faults"][column_of(first, 2 * FAULTS + DISTANCE)].append(FAULTS)
    with pytest.raises(ValueError,
                       match="placed window 0 flips a row of placed window 1, "
                       "which holds some but not all"):
        wt.dependencies(wt.WindowRegistry.from_data(data))


def tiny(bindings):
    """A program with two measurements, detectors and faults, and windows
    of two rows whose one committed column flips both. A binding names the
    detectors of the rows; the column is the fault numbered like the first
    of them."""
    return {
        "schema": wt.SCHEMA,
        "windows": [{
            "checks": [[0], [0]],
            "priors": [0.1],
            "logical": [],
            "committed": 1,
        }],
        "placed": [{
            "window": 0,
            "detectors": list(binding),
            "observables": [],
            "faults": [[binding[0]]],
        } for binding in bindings],
        "program": {
            "measurement_count": 2,
            "detector_count": 2,
            "fault_count": 2,
            "observable_count": 0,
            "detectors": [[[0], False], [[1], False]],
            "observables": [],
        },
    }


def test_windows_that_depend_on_each_other_in_a_cycle_are_refused():
    # Each commits a fault that flips both detectors and that the other does
    # not hold; each needs the other's.
    registry = wt.WindowRegistry.from_data(tiny([[0, 1], [1, 0]]))
    with pytest.raises(ValueError, match=r"\[0, 1\] depend on each other"):
        wt.dependencies(registry)
    with pytest.raises(ValueError, match="cycle"):
        wt.WindowTaskGraph(registry, lookup)
    # Built directly, the registry is refused as well.
    windows = [wt.Window.from_data(tiny([])["windows"][0])]
    nothing = np.zeros((0, 0), dtype=np.uint8)
    placed = [
        wt.PlacedWindow.of(0, 1, [0, 1], nothing, [[0]]),
        wt.PlacedWindow.of(0, 1, [1, 0], nothing, [[1]]),
    ]
    with pytest.raises(ValueError, match="cycle"):
        wt.dependencies(wt.WindowRegistry(windows, placed, 2, 2, 0))


def test_a_window_waits_only_for_what_flips_a_row_it_settles():
    data = tiny([[0, 1]])
    # A second window reads detector 1 and commits fault 1, which flips it.
    # The first window's fault flips detector 1 too, and the second does not
    # hold it. Both settle detector 1, so each would wait for the other.
    data["windows"].append({
        "checks": [[0]],
        "priors": [0.1],
        "logical": [],
        "committed": 1,
    })
    data["placed"].append({
        "window": 1,
        "detectors": [1],
        "observables": [],
        "faults": [[1]],
    })
    with pytest.raises(ValueError, match="cycle"):
        wt.dependencies(wt.WindowRegistry.from_data(data))
    # With a column that it does not commit and that stands for what came
    # before it, the second window no longer settles detector 1 and waits
    # for nothing. The first window still settles it and waits.
    data["windows"][1].update(checks=[[0, 1]], priors=[0.1, 0.1])
    data["placed"][1]["faults"].append([])
    registry = wt.WindowRegistry.from_data(data)
    assert wt.dependencies(registry) == (frozenset({1}), frozenset())
    assert not len(wt.unsettled(registry))


def test_windows_that_do_not_wait_may_leave_a_residual():
    data = tiny([[0, 1], [1, 0]])
    # Each window holds both faults and commits one of them. Each can
    # explain both detector values with its own fault or with the other's,
    # and neither waits for the other.
    data["windows"][0].update(checks=[[0, 1], [0, 1]], priors=[0.1, 0.1])
    data["placed"][0]["faults"] = [[0], [1]]
    data["placed"][1]["faults"] = [[1], [0]]
    registry = wt.WindowRegistry.from_data(data)
    assert wt.dependencies(registry) == (frozenset(), frozenset())
    assert wt.unsettled(registry).tolist() == [0, 1]

    def first_column(checks, priors):
        return lambda syndrome: np.array([syndrome.any(), 0], dtype=np.uint8)

    # A task graph promises a zero residual unless told otherwise.
    with pytest.raises(ValueError, match="no placed window settles detector 0"):
        wt.WindowTaskGraph(registry, first_column)
    graph = wt.WindowTaskGraph(registry, first_column, zero_residual=False)
    assert graph.layers == [(0, 1)]
    assert graph.unsettled.tolist() == [0, 1]
    # Both windows choose their committed column. Both explain what they
    # read, their flips cancel, and the detectors stay set.
    outcome = graph.run([1, 1])
    assert outcome.detectors.tolist() == [1, 1]
    assert outcome.explained.all()
    assert outcome.residual.tolist() == [1, 1]


def test_a_detector_that_no_window_reads_is_not_settled():
    data = tiny([[0, 1]])
    data["program"]["detector_count"] = 3
    data["program"]["detectors"].append([[], False])
    registry = wt.WindowRegistry.from_data(data)
    assert wt.unsettled(registry).tolist() == [2]
    with pytest.raises(ValueError, match="no placed window settles detector 2"):
        wt.WindowTaskGraph(registry, lookup)
    data["windows"][0]["checks"].append([])
    data["placed"][0]["detectors"].append(2)
    graph = wt.WindowTaskGraph(wt.WindowRegistry.from_data(data), lookup)
    assert graph.depends == (frozenset(),)


def test_a_column_may_stand_for_something_outside_the_program():
    """A column that is not committed may name no fault of the program."""
    data = copy.deepcopy(two_layers())
    before = wt.WindowTaskGraph(wt.WindowRegistry.from_data(data), lookup)
    window = data["windows"][0]
    # On a buffer row, which the window does not settle anyway.
    row = next(row for row in reversed(window["checks"])
               if any(column >= window["committed"] for column in row))
    row.append(len(window["priors"]))
    window["priors"].append(0.01)
    data["placed"][0]["faults"].append([])
    registry = wt.WindowRegistry.from_data(data)
    assert registry.placed[0].faults[-1] == frozenset()
    graph = wt.WindowTaskGraph(registry, lookup)
    assert graph.depends == before.depends
    assert graph.unsettled.tolist() == before.unsettled.tolist()


def test_the_program_gives_two_tasks_and_each_placed_window_three():
    graph = wt.WindowTaskGraph(wt.WindowRegistry.from_data(two_layers()),
                               lookup)
    assert graph.layers == [(0, 1, 2), (3, 4, 5)]
    assert [task.kind for task in graph.tasks
           ] == ["detect", "readout"] + ["decode", "commit", "handoff"] * 6
    task = {
        (task.kind, task.placed): index
        for index, task in enumerate(graph.tasks)
    }
    # The detector values and the raw observables are the program's, from
    # the measurements; no window has a part in that.
    detect = task["detect", None]
    assert not graph.tasks[detect].inputs
    assert not graph.tasks[task["readout", None]].inputs
    # A layer A window decodes what was measured.
    assert graph.tasks[task["decode", 1]].inputs == (detect,)
    # A layer B window first adds the deltas of the layer A windows on both
    # sides.
    assert graph.tasks[task["decode",
                            3]].inputs == (detect, task["handoff",
                                                        0], task["handoff", 1])
    for placed in range(6):
        assert graph.tasks[task["commit", placed]].inputs == (task["decode",
                                                                   placed],)
        assert graph.tasks[task["handoff", placed]].inputs == (task["commit",
                                                                    placed],)


@pytest.mark.parametrize("plan", [two_layers, sliding])
def test_with_detector_maps_each_placed_window_detects_for_itself(plan):
    whole = wt.WindowTaskGraph(wt.WindowRegistry.from_data(plan()), lookup)
    registry = wt.WindowRegistry.from_data(plan(maps=True))
    graph = wt.WindowTaskGraph(registry, lookup)
    assert [task.kind for task in graph.tasks
           ] == ["readout"] + ["detect", "decode", "commit", "handoff"] * 6
    for index, task in enumerate(graph.tasks):
        if task.kind == "detect":
            assert task.placed is not None and not task.inputs
        elif task.kind == "decode":
            # Its own detect task, then the deltas it waits for.
            assert task.inputs[0] == index - 1
            assert graph.tasks[index - 1] == wt.Task("detect", task.placed, ())
            assert len(task.inputs) == 1 + len(graph.depends[task.placed])
    assert graph.depends == whole.depends
    faults = program_faults()
    for chosen in [[]] + [[fault] for fault in faults]:
        measurements, values, _ = shot(chosen)
        found, expected = graph.run(measurements), whole.run(measurements)
        for name in ("flips", "raw", "detectors", "residual", "explained"):
            assert np.array_equal(getattr(found, name), getattr(expected,
                                                                name)), name
        assert np.array_equal(found.detectors, values)
        assert np.array_equal(
            graph.run_detectors(values).flips,
            whole.run_detectors(values).flips)
    # A placed window's detect task reads its own measurements only: the
    # first window is given the right values whatever the later rounds say.
    measurements, values, _ = shot([faults[0]])
    first = registry.placed[0]
    scrambled = 1 - measurements
    scrambled[first.measurements] = measurements[first.measurements]
    assert np.array_equal(
        registry.detector_maps[first.window](scrambled[first.measurements]),
        values[first.detectors])


def test_a_detector_that_no_window_reads_comes_from_the_programs_map():
    data = two_layers(maps=True)
    # The last window no longer reads its last row.
    for key in ("checks",):
        data["windows"][4][key].pop()
    data["detector_maps"][4].pop()
    lost = data["placed"][5]["detectors"].pop()
    registry = wt.WindowRegistry.from_data(data)
    graph = wt.WindowTaskGraph(registry, lookup, zero_residual=False)
    fault = next(fault for fault in program_faults() if lost in fault[0])
    measurements, values, _ = shot([fault])
    assert graph.run(measurements).detectors[lost] == values[lost] == 1


def test_the_programs_map_is_kept_sparse():
    """Dense, a map of this size would take 6.4 GB."""
    size = 80_000
    parities = wt._Parities.from_data(
        [[[i, (i + 1) % size], i % 2] for i in range(size)], size, "a parity")
    assert len(parities.indices) == 2 * size
    measurements = np.zeros(size, dtype=np.uint8)
    measurements[5] = 1
    found = parities(measurements)
    expected = np.arange(size) % 2
    expected[[4, 5]] ^= 1
    assert np.array_equal(found, expected)


@pytest.mark.parametrize("plan", [two_layers, sliding])
def test_every_single_fault_is_corrected(plan):
    graph = wt.WindowTaskGraph(wt.WindowRegistry.from_data(plan()), lookup)
    quiet = graph.run(shot([])[0])
    assert not quiet.flips.any() and not quiet.residual.any()
    assert not quiet.raw.any()
    for fault in program_faults():
        measurements, values, flips = shot([fault])
        outcome = graph.run(measurements)
        # The windows' measurement maps give the program's detector values
        # and the raw observables; the decoder's flips undo the fault.
        assert outcome.detectors.tolist() == values.tolist()
        assert outcome.raw.tolist() == flips.tolist()
        assert outcome.flips.tolist() == flips.tolist()
        assert outcome.logical.tolist() == [0, 0]
        assert not outcome.residual.any()
        assert outcome.explained.all()


@pytest.mark.parametrize("plan", [two_layers, sliding])
def test_faults_far_apart_are_corrected_together(plan):
    graph = wt.WindowTaskGraph(wt.WindowRegistry.from_data(plan()), lookup)
    faults = program_faults()
    early = [fault for fault in faults if fault[2] < 3]
    late = [fault for fault in faults if fault[2] >= 12]
    rng = np.random.default_rng(5)
    shots = [
        shot([early[rng.integers(len(early))], late[rng.integers(len(late))]])
        for _ in range(200)
    ]
    outcomes = graph.run_batch(np.array([shot_[0] for shot_ in shots]))
    assert not any(outcome.logical.any() for outcome in outcomes)
    assert not any(outcome.residual.any() for outcome in outcomes)
    assert [outcome.raw.tolist() for outcome in outcomes
           ] == [shot_[2].tolist() for shot_ in shots]


def test_detector_values_can_be_given_in_place_of_measurements():
    graph = wt.WindowTaskGraph(wt.WindowRegistry.from_data(two_layers()),
                               lookup)
    for fault in program_faults()[::7]:
        measurements, values, flips = shot([fault])
        measured, given = graph.run(measurements), graph.run_detectors(values)
        assert given.flips.tolist() == measured.flips.tolist() == flips.tolist()
        assert given.residual.tolist() == measured.residual.tolist()
        assert not given.raw.any()
    with pytest.raises(ValueError, match="measurements"):
        graph.run(np.zeros(MEASUREMENTS - 1))
    with pytest.raises(ValueError, match="detector values"):
        graph.run_detectors(np.zeros(MEASUREMENTS))
    # Values other than 0 and 1 are refused, not reduced.
    with pytest.raises(ValueError, match="0 or 1"):
        graph.run(np.full(MEASUREMENTS, 2))
    with pytest.raises(ValueError, match="0 or 1"):
        graph.run_detectors(np.full(ROUNDS * CHECKS, -1))


def test_a_window_that_cannot_explain_its_syndrome_says_so():
    graph = wt.WindowTaskGraph(
        wt.WindowRegistry.from_data(two_layers()),
        lambda checks, probabilities: lambda syndrome: np.zeros(checks.shape[1],
                                                                dtype=np.uint8))
    measurements, values, _ = shot(
        [fault for fault in program_faults() if fault[2] == 7][:1])
    outcome = graph.run(measurements)
    assert not outcome.explained.all()
    assert outcome.residual.tolist() == values.tolist()
    with pytest.raises(ValueError, match="all columns"):
        wt.WindowTaskGraph(
            wt.WindowRegistry.from_data(two_layers()),
            lambda checks, probabilities: lambda syndrome: np.zeros(1)).run(
                measurements)


@pytest.mark.parametrize("form", [
    lambda estimate, converged: tuple(int(bit) for bit in estimate),
    lambda estimate, converged: (0.75 * estimate, converged),
    lambda estimate, converged: 0.6 * estimate + 0.2,
])
def test_a_decoder_function_may_return_a_tuple_or_floats(form):

    def decoder(checks, probabilities):
        decode = lookup(checks, probabilities)
        return lambda syndrome: form(*decode(syndrome))

    graph = wt.WindowTaskGraph(wt.WindowRegistry.from_data(two_layers()),
                               decoder)
    for fault in program_faults()[::5]:
        outcome = graph.run(shot([fault])[0])
        assert not outcome.logical.any()
        assert not outcome.residual.any()
    with pytest.raises(ValueError, match="bits"):
        wt.WindowTaskGraph(
            wt.WindowRegistry.from_data(two_layers()),
            lambda checks, probabilities: lambda syndrome: np.full(
                checks.shape[1], 2)).run(shot([])[0])


def test_an_estimate_of_two_columns_is_not_read_as_whether_it_converged():
    # One window with two committed columns, the faults of both parts.
    data = tiny([[0, 1]])
    data["windows"][0].update(committed=2,
                              checks=[[0], [0, 1]],
                              priors=[0.1, 0.1])
    data["placed"][0]["faults"] = [[0], [1]]
    registry = wt.WindowRegistry.from_data(data)
    for found, explained in [((0, 1), True), ((np.array([0,
                                                         1]), False), False)]:
        outcome = wt.WindowTaskGraph(
            registry,
            lambda checks, probabilities: lambda syndrome: found).run([0, 1])
        assert outcome.detectors.tolist() == [0, 1]
        assert outcome.residual.tolist() == [0, 0]
        assert outcome.explained.tolist() == [explained]


def change(*steps):
    """A change of a registry's data: each step is a path of keys and a
    function of the value there, or a value to put there."""

    def apply(data):
        for path, what in steps:
            *keys, last = path
            target = data
            for key in keys:
                target = target[key]
            if callable(what):
                what(target[last])
            else:
                target[last] = what

    return apply


def remove(value, item=-1):
    value.pop(item)


REFUSED = [
    (change((("schema",), "something else")), "schema"),
    # The same window placed twice commits its faults twice.
    (lambda data: data["placed"].append(dict(data["placed"][3])),
     "commit the same fault"),
    (change((("placed", 1, "detectors"), remove)), "one detector per row"),
    (change((("windows", 1, "checks"), remove)), "one detector per row"),
    (change(
        (("placed", 1, "detectors", 1), 3 * CHECKS)), "names a detector twice"),
    (change((("placed", 1, "detectors", 0), ROUNDS * CHECKS)),
     "names a detector that does not exist"),
    (change((("windows", 1, "checks", 0), lambda row: row.append(10**6))),
     "does not exist"),
    (change((("windows", 1, "checks", 0), lambda row: row.append(row[0]))),
     "a row of checks names a column twice"),
    (change((("windows", 1, "logical", 1), lambda row: row.append(row[0]))),
     "a logical row names a committed column twice"),
    (change(
        (("windows", 1, "priors", 0), float("nan"))), "between zero and one"),
    (change((("windows", 1, "committed"), 10**6)),
     "commits more columns than it has"),
    (change((("program", "detectors", 0, 0),
             lambda parity: parity.append(MEASUREMENTS))),
     "measurement that does not exist"),
    (change((("program", "detectors", 0, 0),
             lambda parity: parity.append(parity[0]))), "measurement twice"),
    (change((("program", "detectors"), remove)),
     "one measurement parity per detector"),
    (change((("program", "observables", 0, 1), 2)), "is not a bit"),
    # A check flip of the final round, which has none.
    (lambda data: data["placed"][5]["faults"][0].append(ROUNDS * FAULTS),
     "names a fault that does not exist"),
    (change((("placed", 1, "faults"), remove)), "faults of each column"),
    (change((("placed", 1, "observables"), remove)),
     "observables of each logical row"),
    (lambda data: data["windows"][1].pop("checks"), "has no 'checks'"),
    (lambda data: data["program"].pop("fault_count"), "has no 'fault_count'"),
    (lambda data: data["program"].pop("detectors"), "has no 'detectors'"),
    (lambda data: data["placed"][0].pop("observables"),
     "placed window 0 has no 'observables'"),
    # A fault stands for at most one column of a placed window; otherwise
    # one of the two would go unchecked.
    (lambda data: data["placed"][0]["faults"][0].append(data["placed"][0][
        "faults"][-1][0]), "placed window 0 has a fault in two of its columns"),
    # Only a column that is not committed may stand for no fault.
    (change((("placed", 0, "faults", 0), [])),
     "placed window 0 has a committed column that names no fault"),
    (lambda data: data["placed"][0].__setitem__("measurements", [0]),
     "placed window 0 has measurements, but the registry has no detector "
     "maps"),
    (change((("placed", 0, "observables", 1), [2])),
     "names an observable that does not exist"),
    # The first window no longer commits the check flip of round 2, which the
    # second still holds.
    (lambda data: data["placed"][0]["faults"].__setitem__(
        column_of(data["placed"][0], 2 * FAULTS + DISTANCE),
        [spare_fault(data)]),
     f"placed window 1 holds fault {2 * FAULTS + DISTANCE} as a column, "
     "but no placed window commits it"),
]


@pytest.mark.parametrize("alter, message", REFUSED)
def test_a_registry_that_does_not_fit_together_is_refused(alter, message):
    data = copy.deepcopy(two_layers())
    alter(data)
    with pytest.raises(ValueError, match=message):
        wt.WindowRegistry.from_data(data)


REFUSED_MAPS = [
    (change((("detector_maps",), remove)), "one detector map per window"),
    (change((("detector_maps", 1), remove)), "one parity per row"),
    (lambda data: data["placed"][1].pop("measurements"),
     "placed window 1 has no 'measurements'"),
    (change((("placed", 1, "measurements", 0), MEASUREMENTS)),
     "placed window 1 names a measurement that does not exist"),
    (lambda data: data["placed"][1]["measurements"].__setitem__(
        0, data["placed"][1]["measurements"][1]),
     "placed window 1 names a measurement twice"),
    (change((("detector_maps", 1, 0, 0), lambda row: row.append(10**6))),
     "the detector map of window 1 names a measurement that placed window 1 "
     "lacks"),
    # The flag in place of the check.
    (lambda data: data["detector_maps"][1][0][0].__setitem__(
        0, data["detector_maps"][1][0][0][0] - 1),
     "the detector map of placed window 1 does not give the program's "
     "detector"),
    (change((("detector_maps", 1, 0, 1), True)),
     "the detector map of placed window 1 does not give the program's "
     "detector"),
    # The measurements of another round.
    (lambda data: data["placed"][4].__setitem__(
        "measurements", data["placed"][3]["measurements"]),
     "the detector map of placed window 4 does not give the program's "
     "detector"),
]


@pytest.mark.parametrize("alter, message", REFUSED_MAPS)
def test_detector_maps_that_do_not_fit_the_program_are_refused(alter, message):
    data = copy.deepcopy(two_layers(maps=True))
    alter(data)
    with pytest.raises(ValueError, match=message):
        wt.WindowRegistry.from_data(data)


def test_a_registry_is_read_from_its_file(tmp_path):
    data = two_layers()
    (tmp_path / "windows.json").write_text(json.dumps(data))
    assert len(wt.WindowRegistry.load(tmp_path).placed) == 6
    # With a digest, the program beside it must be the one it was written
    # for.
    program = b'{"program": "a memory"}\n'
    (tmp_path / "program.json").write_bytes(program)
    data["program"]["digest"] = "sha256:" + hashlib.sha256(program).hexdigest()
    (tmp_path / "windows.json").write_text(json.dumps(data))
    assert wt.WindowRegistry.load(
        tmp_path / "windows.json").digest == data["program"]["digest"]
    (tmp_path / "program.json").write_bytes(program + b" ")
    with pytest.raises(ValueError, match="not the program"):
        wt.WindowRegistry.load(tmp_path)
    data["program"]["digest"] = "md5:0"
    with pytest.raises(ValueError, match="digest"):
        wt.WindowRegistry.from_data(data)


def recording_decoder(monkeypatch, decode):
    """Replace ``get_decoder`` by one whose decoders run ``decode`` and
    record what they were built with and given."""
    built, given = [], []

    class Decoder:

        def decode(self, syndrome):
            given.append(syndrome)
            return decode(syndrome)

    def get_decoder(name, checks, **arguments):
        built.append((name, checks.shape, arguments))
        return Decoder()

    monkeypatch.setattr(qec, "get_decoder", get_decoder, raising=False)
    return built, given


def no_matching(syndrome):
    raise ValueError("No perfect matching could be found. This likely means "
                     "that the syndrome has odd parity.")


def test_a_named_decoder_is_built_per_window_and_may_find_no_matching(
        monkeypatch):
    built, given = recording_decoder(monkeypatch, no_matching)
    registry = wt.WindowRegistry.from_data(two_layers())
    graph = wt.WindowTaskGraph(registry,
                               "some_decoder",
                               merge_strategy="smallest_weight")
    # One decoder per window, not per placement, with the window's own
    # probabilities, by default as error_rate_vec.
    assert len(built) == len(registry.windows)
    for (name, shape, arguments), window_ in zip(built, registry.windows):
        assert name == "some_decoder"
        assert shape == window_.checks.shape
        assert arguments == {
            "merge_strategy": "smallest_weight",
            "error_rate_vec": window_.priors.tolist()
        }
    measurements, values, _ = shot(
        [fault for fault in program_faults() if fault[2] == 7][:1])
    outcome = graph.run(measurements)
    # The syndrome is handed over as floats in a NumPy array.
    assert all(
        isinstance(syndrome, np.ndarray) and syndrome.dtype == np.float64
        for syndrome in given)
    # Without a matching a window commits nothing.
    assert not outcome.explained.any()
    assert not outcome.flips.any()
    assert outcome.residual.tolist() == values.tolist()


def test_the_probabilities_may_go_by_another_name_or_not_at_all(monkeypatch):
    built, _ = recording_decoder(monkeypatch, no_matching)
    registry = wt.WindowRegistry.from_data(two_layers())
    wt.WindowTaskGraph(registry, "some_decoder", pass_probabilities=None)
    wt.WindowTaskGraph(registry, "some_decoder", pass_probabilities="weights")
    count = len(registry.windows)
    assert all(arguments == {} for _, _, arguments in built[:count])
    assert all(
        list(arguments) == ["weights"] for _, _, arguments in built[count:])
    with pytest.raises(TypeError, match="error_rate_vec"):
        wt.WindowTaskGraph(registry, "some_decoder", error_rate_vec=[0.1])


def test_a_decoder_error_other_than_no_matching_is_not_hidden(monkeypatch):

    def broken(syndrome):
        raise ValueError("syndrome size mismatch")

    recording_decoder(monkeypatch, broken)
    graph = wt.WindowTaskGraph(wt.WindowRegistry.from_data(two_layers()),
                               "some_decoder")
    with pytest.raises(ValueError, match="size mismatch"):
        graph.run(shot([])[0])


def test_decoder_arguments_do_not_apply_to_a_decoder_function():
    registry = wt.WindowRegistry.from_data(two_layers())
    with pytest.raises(TypeError, match="named decoder"):
        wt.WindowTaskGraph(registry, lookup, merge_strategy="smallest_weight")
    with pytest.raises(TypeError, match="named decoder"):
        wt.WindowTaskGraph(registry, lookup, pass_probabilities=None)
    with pytest.raises(TypeError, match="name of a cudaq-qec decoder"):
        wt.WindowTaskGraph(registry, 3)


def cudaq_qec_decoder(registry, name):
    if not hasattr(qec, "get_decoder"):
        pytest.skip("cudaq_qec is not built here")
    return wt.WindowTaskGraph(registry, name)


@pytest.mark.parametrize("name", ["single_error_lut", "pymatching"])
def test_a_cudaq_qec_decoder_runs_the_tasks(name):
    graph = cudaq_qec_decoder(wt.WindowRegistry.from_data(two_layers()), name)
    for fault in program_faults():
        measurements, _, flips = shot([fault])
        outcome = graph.run(measurements)
        assert outcome.flips.tolist() == flips.tolist()
        assert not outcome.logical.any()
        assert not outcome.residual.any()
        assert outcome.explained.all()


def test_a_layer_b_window_without_a_matching_is_not_explained():
    # Data qubits do not fail, so a layer B window has no boundary: a single
    # detector of its middle round, which neither layer A window commits a
    # fault for, has no matching in it.
    graph = cudaq_qec_decoder(
        wt.WindowRegistry.from_data(two_layers(data=False)), "pymatching")
    for fault in program_faults(data=False)[::3]:
        outcome = graph.run(shot([fault])[0])
        assert not outcome.logical.any() and outcome.explained.all()
    outcome = graph.run(shot([({4 * CHECKS}, set(), 4)])[0])
    assert outcome.explained.tolist() == [True] * 3 + [False] + [True] * 2
    assert outcome.residual.tolist() == shot([({4 * CHECKS}, set(), 4)
                                             ])[1].tolist()


# ---------------------------------------------------------------------------
# The same registry on a DecodingTaskGraph.
# ---------------------------------------------------------------------------


def on_a_task_graph(registry, name="pymatching", **options):
    if not hasattr(qec, "PlacedWindowConfig"):
        pytest.skip("cudaq_qec is not built here")
    return wt.task_graph_from_registry(registry, name, **options)


def task_graph_flips(graph, measurements):
    record = qec.MeasurementResults()
    record.bits = np.asarray(measurements, dtype=np.uint8).tolist()
    return list(graph.run(record).bits)


@pytest.mark.parametrize("make", [two_layers, sliding])
def test_a_decoding_task_graph_decodes_a_registry_as_the_tasks_do(make):
    registry = wt.WindowRegistry.from_data(make())
    graph = on_a_task_graph(registry)
    reader = wt.WindowTaskGraph(registry, "pymatching")
    faults = program_faults()
    chosen = np.random.default_rng(3).choice(len(faults), size=(40, 2))
    shots = [[fault] for fault in faults]
    shots += [[faults[a], faults[b]] for a, b in chosen.tolist() if a != b]
    for happened in shots:
        measurements, _, _ = shot(happened)
        outcome = reader.run(measurements)
        assert task_graph_flips(graph, measurements) == outcome.flips.tolist()
    # A single fault is corrected.
    for fault in faults:
        measurements, _, flips = shot([fault])
        assert task_graph_flips(graph, measurements) == flips.tolist()


def test_a_registry_becomes_one_node_per_placed_window():
    registry = wt.WindowRegistry.from_data(two_layers())
    if not hasattr(qec, "PlacedWindowConfig"):
        pytest.skip("cudaq_qec is not built here")
    nodes, edges = wt.topology_from_registry(registry, "pymatching")
    depends = wt.dependencies(registry)
    assert [node.kind for node in nodes] == ["decode_window"] * 6 + ["xor"]
    # Nodes come in an order in which each follows the ones it waits for.
    placed = [int(node.id.split("_")[1]) for node in nodes[:-1]]
    assert sorted(placed) == list(range(6))
    for at, index in enumerate(placed):
        assert depends[index] <= set(placed[:at])
    # A delta goes to each window that waits, and to no other.
    deltas = {(edge.from_node, edge.to_node)
              for edge in edges
              if edge.from_output == "delta"}
    assert deltas == {(f"placed_{sender}", f"placed_{index}")
                      for index, senders in enumerate(depends)
                      for sender in senders}
    for node in nodes[:-1]:
        index = int(node.id.split("_")[1])
        held = node.placed_window
        window = registry.windows[registry.placed[index].window]
        assert held.committed == window.committed
        assert len(held.receives) == len(depends[index])
        for sender, rows in zip(sorted(depends[index]), held.receives):
            theirs = registry.placed[sender].detectors.tolist()
            mine = registry.placed[index].detectors.tolist()
            assert rows == [mine.index(d) if d in mine else -1 for d in theirs]


def test_a_task_graph_refuses_what_the_tasks_refuse():
    data = tiny([[0, 1], [1, 0]])
    data["windows"][0].update(checks=[[0, 1], [0, 1]], priors=[0.1, 0.1])
    data["placed"][0]["faults"] = [[0], [1]]
    data["placed"][1]["faults"] = [[1], [0]]
    registry = wt.WindowRegistry.from_data(data)
    with pytest.raises(ValueError, match="no placed window settles"):
        wt.topology_from_registry(registry, "pymatching")
    empty = wt.WindowRegistry([], [], 0, 0, 0)
    with pytest.raises(ValueError, match="no measurement map|places no"):
        wt.topology_from_registry(empty, "pymatching")


def test_a_placed_window_that_does_not_fit_is_refused():
    registry = wt.WindowRegistry.from_data(two_layers())
    if not hasattr(qec, "PlacedWindowConfig"):
        pytest.skip("cudaq_qec is not built here")
    for change, message in (
        (lambda held: setattr(held, "committed",
                              len(held.priors) + 1), "commits"),
        (lambda held: setattr(held, "constants", []), "constant of each"),
        (lambda held: setattr(held, "receives", [[0]]), "num_receives"),
        (lambda held: setattr(held, "checks", [[len(held.priors)]]),
         "names column"),
    ):
        nodes, edges = wt.topology_from_registry(registry, "pymatching")
        held = nodes[0].placed_window
        change(held)
        nodes[0].placed_window = held
        with pytest.raises(Exception, match=message):
            qec.DecodingTaskGraph.from_topology(nodes, edges)
