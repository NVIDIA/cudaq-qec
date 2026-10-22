# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.
# All rights reserved.
# This source code and the accompanying materials are made available under
# the terms of the Apache License 2.0 which accompanies this distribution.
# ============================================================================ #
"""Build reusable A/B windows and check task-side updates with fixed estimates."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cudaq_edem as edem


def coordinate(binding):
    return binding.occurrence, binding.port, binding.coordinate


def bindings(program, begin, end, attribute):
    return [
        edem.WindowBinding(index + 1, port)
        for index in range(begin, end)
        for port in range(len(getattr(program[index], attribute)))
    ]


def coordinates(program, attribute):
    return tuple((index + 1, port, column)
                 for index, model in enumerate(program)
                 for port, partition in enumerate(getattr(model, attribute))
                 for column in range(partition.size if attribute ==
                                     "faults" else partition))


@dataclass(frozen=True)
class ParallelMemory:
    dem: edem.DEM
    a0: edem.Window
    a1: edem.Window
    b: edem.Window
    sources: tuple
    detectors: tuple
    observables: tuple


def build_windows(prep, sec, mz, region_rounds=3):
    """Two A endcaps and one B seam; all intervals use occurrence order."""
    if not isinstance(region_rounds, int) or region_rounds < 1:
        raise ValueError("region_rounds must be a positive integer")
    r = region_rounds
    program = [prep] + [sec] * (6 * r - 2) + [mz]

    def project(begin, end, commit_begin, commit_end, smooth=False):
        tail = edem.compose_chain(program[end:]) if end < len(program) else None
        imports = []
        for kind, attribute in ((edem.PortKind.DETECTOR, "detectors"),
                                (edem.PortKind.OBSERVABLE, "observables")):
            if kind == edem.PortKind.DETECTOR and not smooth:
                continue
            imports.extend(
                edem.WindowImport(edem.Endpoint(kind, port), binding)
                for port, binding in enumerate(
                    bindings(program, end, len(program), attribute)))
        return edem.project_window(
            edem.compose_chain(program[begin:end]),
            occurrences=[
                edem.WindowOccurrence(
                    index + 1, 1 if index < commit_begin else
                    (0 if index < commit_end else 2))
                for index in range(begin, end)
            ],
            faults=bindings(program, begin, end, "faults"),
            detectors=bindings(program, begin, end, "detectors"),
            observables=bindings(program, begin, end, "observables"),
            input=(edem.WindowPort.physical()
                   if begin == 0 else edem.WindowPort.smooth()
                   if smooth else edem.WindowPort.rough(.5)),
            output=(edem.WindowPort.physical()
                    if end == len(program) else edem.WindowPort.smooth()
                    if smooth else edem.WindowPort.rough()),
            continuation=tail,
            imports=imports)

    # [Begin Windows]
    # A windows overlap B's candidates but commit only their own regions.
    # Physical endcaps extend A's commit regions to cover preparation/readout.
    a0 = project(0, 3 * r, 0, 2 * r)
    a1 = project(3 * r, 6 * r, 4 * r, 6 * r)
    b = project(2 * r, 4 * r, 2 * r, 4 * r, smooth=True)
    # [End Windows]
    memory = ParallelMemory(edem.project_DEM(edem.compose_chain(program)), a0,
                            a1, b, coordinates(program, "faults"),
                            coordinates(program, "detectors"),
                            coordinates(program, "observables"))
    ownership = Counter()
    for window in (a0, a1, b):
        sources = window.source_bindings
        ownership.update(
            coordinate(sources[column]) for column in window.commit_columns)
    if ownership != Counter(memory.sources):
        raise ValueError("window commits must cover each original source once")
    return memory


def committed_response(window, estimates):
    """A decoder supplies all candidate estimates; mask before applying H/O."""
    sources = window.source_bindings
    if len(estimates) != len(sources):
        raise ValueError("one estimate is required per candidate column")
    committed = [0] * len(sources)
    for column in window.commit_columns:
        committed[column] = estimates[column]
    result = window.dem.apply(committed)
    rows = window.detector_bindings
    return ({
        coordinate(row): result[i] for i, row in enumerate(rows)
    }, {
        coordinate(row): result[len(rows) + i]
        for i, row in enumerate(window.observable_bindings)
    })


def update_detectors(window, values, *corrections):
    """Task-owned buffers align by occurrence, local port and row coordinate."""
    result = []
    for row in window.detector_bindings:
        key = coordinate(row)
        value = values[key]  # Missing detector data is an error, even if zero.
        for correction in corrections:
            # An absent correction row is structurally zero for this fixture's
            # buffered regions. Tests check the span against the full DEM.
            value ^= correction.get(key, 0)
        result.append(value)
    return result


def check_fixed_estimates(memory, estimates):
    """Check the graph algebra under identical commits, without a decoder."""
    source_set = set(memory.sources)
    if any(key not in source_set or bit not in (0, 1)
           for key, bit in estimates.items()):
        raise ValueError("estimates must be binary original-source coordinates")
    response = memory.dem.apply(
        [estimates.get(key, 0) for key in memory.sources])
    raw = dict(zip(memory.detectors, response[:len(memory.detectors)]))

    def candidate_estimates(window):
        return [
            estimates.get(coordinate(source), 0)
            if source.kind == edem.PortKind.FAULT else 1
            for source in window.source_bindings
        ]

    # [Begin Updates]
    # These two solves can run independently. The fixture supplies estimates;
    # a decoder would return vectors in each window's candidate-column basis.
    left, left_o = committed_response(memory.a0, candidate_estimates(memory.a0))
    right, right_o = committed_response(memory.a1,
                                        candidate_estimates(memory.a1))
    # B becomes ready after its own detector data and both A results exist.
    b_detectors = update_detectors(memory.b, raw, left, right)
    seam, seam_o = committed_response(memory.b, candidate_estimates(memory.b))
    assert b_detectors == [
        seam[coordinate(row)] for row in memory.b.detector_bindings
    ]
    # [End Updates]
    summed = []
    for keys, parts in ((memory.detectors, (left, right, seam)),
                        (memory.observables, (left_o, right_o, seam_o))):
        for key in keys:
            value = 0
            for part in parts:
                value ^= part.get(key, 0)
            summed.append(value)
    assert summed == response
    return b_detectors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",
                        type=Path,
                        help="Directory of gadget EDEMs")
    args = parser.parse_args(argv)
    prep, sec, mz = (edem.EDEM.from_bytes(
        (args.directory / f"{name}.edemb").read_bytes())
                     for name in ("prep", "sec", "mz"))
    memory = build_windows(prep, sec, mz)
    # A deterministic candidate pattern, with one alternative per fault port.
    widths = Counter(key[:2] for key in memory.sources)
    estimates = {
        key: 1
        for key in memory.sources
        if key[2] == (17 * key[0]) % widths[key[:2]]
    }
    check_fixed_estimates(memory, estimates)
    for name, window in (("A0", memory.a0), ("A1", memory.a1), ("B", memory.b)):
        print(f"{name}: {len(window.source_bindings)} candidates, "
              f"{len(window.detector_bindings)} detector rows, "
              f"{len(window.commit_columns)} committed columns")
    print("A/B fixed-estimate updates and observable sum match the full DEM")


if __name__ == "__main__":
    main()
