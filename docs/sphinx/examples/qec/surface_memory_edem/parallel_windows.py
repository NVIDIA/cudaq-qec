# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.
# All rights reserved.
# This source code and the accompanying materials are made available under
# the terms of the Apache License 2.0 which accompanies this distribution.
# ============================================================================ #
"""Compare monolithic decoding with three A windows followed by two B windows."""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cudaq_edem as edem
import numpy as np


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
    a2: edem.Window
    b0: edem.Window
    b1: edem.Window
    sources: tuple
    detectors: tuple
    observables: tuple

    @property
    def windows(self):
        return self.a0, self.a1, self.a2, self.b0, self.b1


def build_windows(prep, sec, mz, region_rounds=3):
    """Three A regions and two B seams; intervals use occurrence order."""
    if not isinstance(region_rounds, int) or region_rounds < 1:
        raise ValueError("region_rounds must be a positive integer")
    r = region_rounds
    program = [prep] + [sec] * (9 * r - 2) + [mz]

    def project(begin,
                end,
                commit_begin,
                commit_end,
                smooth=False,
                detector_end=None):
        tail = edem.compose_chain(program[end:]) if end < len(program) else None
        imports = []
        for kind, attribute in ((edem.PortKind.DETECTOR, "detectors"),
                                (edem.PortKind.OBSERVABLE, "observables")):
            if kind == edem.PortKind.DETECTOR and not smooth:
                continue
            stop = detector_end if kind == edem.PortKind.DETECTOR else len(
                program)
            imports.extend(
                edem.WindowImport(edem.Endpoint(kind, port), binding)
                for port, binding in enumerate(
                    bindings(program, end, stop, attribute)))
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
    a1 = project(3 * r, 6 * r, 4 * r, 5 * r)
    a2 = project(6 * r, 9 * r, 7 * r, 9 * r)
    b0 = project(2 * r, 4 * r, 2 * r, 4 * r, smooth=True, detector_end=5 * r)
    b1 = project(5 * r, 7 * r, 5 * r, 7 * r, smooth=True, detector_end=9 * r)
    # [End Windows]
    memory = ParallelMemory(edem.project_DEM(edem.compose_chain(program)), a0,
                            a1, a2, b0, b1, coordinates(program, "faults"),
                            coordinates(program, "detectors"),
                            coordinates(program, "observables"))
    ownership = Counter()
    for window in memory.windows:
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
    """Reference update using occurrence, local port and row coordinates."""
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
    """Check composition under identical commits, without a decoder."""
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

    left, left_o = committed_response(memory.a0, candidate_estimates(memory.a0))
    middle, middle_o = committed_response(memory.a1,
                                          candidate_estimates(memory.a1))
    right, right_o = committed_response(memory.a2,
                                        candidate_estimates(memory.a2))
    b0_detectors = update_detectors(memory.b0, raw, left, middle)
    b1_detectors = update_detectors(memory.b1, raw, middle, right)
    seam0, seam0_o = committed_response(memory.b0,
                                        candidate_estimates(memory.b0))
    seam1, seam1_o = committed_response(memory.b1,
                                        candidate_estimates(memory.b1))
    for window, detectors, response_part in ((memory.b0, b0_detectors, seam0),
                                             (memory.b1, b1_detectors, seam1)):
        assert detectors == [
            response_part[coordinate(row)] for row in window.detector_bindings
        ]
    summed = []
    for keys, parts in ((memory.detectors, (left, middle, right, seam0, seam1)),
                        (memory.observables, (left_o, middle_o, right_o,
                                              seam0_o, seam1_o))):
        for key in keys:
            value = 0
            for part in parts:
                value ^= part.get(key, 0)
            summed.append(value)
    assert summed == response
    return b0_detectors, b1_detectors


def response_matrices(model):
    """Materialize H and O in the DEM's semantic row and column order."""
    widths = [fault.size for fault in model.faults]
    columns = sum(widths)
    offsets = np.cumsum([0] + widths[:-1])
    H = np.zeros((sum(model.detectors), columns), dtype=np.uint8)
    O = np.zeros((sum(model.observables), columns), dtype=np.uint8)
    row_offsets = {}
    for kind, sizes in ((edem.PortKind.DETECTOR, model.detectors),
                        (edem.PortKind.OBSERVABLE, model.observables)):
        start = 0
        for port, width in enumerate(sizes):
            row_offsets[kind, port] = start
            start += width
    for block in model.blocks:
        target = H if block.output.kind == edem.PortKind.DETECTOR else O
        start = row_offsets[block.output.kind, block.output.index]
        for row, column in block.matrix.entries:
            target[start + row, offsets[block.input.index] + column] = 1
    return H, O


def dem_matrices(model):
    """Materialize a closed independent DEM's H, O and rates for QEC."""
    H, O = response_matrices(model)
    widths = [fault.size for fault in model.faults]
    offsets = np.cumsum([0] + widths[:-1])
    columns = H.shape[1]
    probabilities = np.zeros(columns, dtype=np.float64)
    for offset, fault in zip(offsets, model.faults):
        for group in fault.groups:
            assert group.kind == edem.GroupKind.INDEPENDENT
            for column, probability in zip(group.fault_ids,
                                           group.probabilities):
                probabilities[offset + column] = probability
    return H, O, probabilities


@dataclass(frozen=True)
class PreparedWindow:
    raw_rows: np.ndarray
    commit_columns: np.ndarray
    commit_H: np.ndarray
    commit_O: np.ndarray


@dataclass(frozen=True)
class RowMap:
    source_rows: np.ndarray
    target_rows: np.ndarray

    def apply(self, detectors, delta):
        detectors[self.target_rows] ^= delta[self.source_rows]


@dataclass(frozen=True)
class PreparedMemory:
    windows: tuple
    b0_from_a0: RowMap
    b0_from_a1: RowMap
    b1_from_a1: RowMap
    b1_from_a2: RowMap


def positions(keys):
    result = {key: index for index, key in enumerate(keys)}
    if len(result) != len(keys):
        raise ValueError("coordinate bindings must be unique")
    return result


def prepare_windows(memory):
    """Check bindings against the full DEM, then retain only arrays and indices."""
    full_H, full_O = response_matrices(memory.dem)
    source_positions = positions(memory.sources)
    detector_positions = positions(memory.detectors)
    observable_positions = positions(memory.observables)
    if (full_H.shape != (len(memory.detectors), len(memory.sources)) or
            full_O.shape != (len(memory.observables), len(memory.sources))):
        raise ValueError(
            "full DEM dimensions must match its coordinate bindings")
    windows, original_columns = [], []
    for window in memory.windows:
        H, O = response_matrices(window.dem)
        detector_keys = [coordinate(row) for row in window.detector_bindings]
        observable_keys = [
            coordinate(row) for row in window.observable_bindings
        ]
        positions(detector_keys)
        positions(observable_keys)
        raw_rows = np.array([detector_positions[key] for key in detector_keys],
                            dtype=np.intp)
        observable_rows = np.array(
            [observable_positions[key] for key in observable_keys],
            dtype=np.intp)
        sources = window.source_bindings
        commits = np.asarray(window.commit_columns, dtype=np.intp)
        if any(sources[column].kind != edem.PortKind.FAULT or
               sources[column].zone != 0 for column in commits):
            raise ValueError(
                "only original fault columns in zone zero may commit")
        columns = np.array([
            source_positions[coordinate(sources[column])] for column in commits
        ],
                           dtype=np.intp)
        # Missing response rows must be structural zeros, including beyond the
        # window's buffer. Check every committed column, not sampled estimates.
        scattered_H = np.zeros((full_H.shape[0], len(commits)), dtype=np.uint8)
        scattered_O = np.zeros((full_O.shape[0], len(commits)), dtype=np.uint8)
        scattered_H[raw_rows] = H[:, commits]
        scattered_O[observable_rows] = O[:, commits]
        if not np.array_equal(scattered_H, full_H[:, columns]):
            raise ValueError(
                "window detector responses do not match the full DEM")
        if not np.array_equal(scattered_O, full_O[:, columns]):
            raise ValueError(
                "window observable responses do not match the full DEM")
        windows.append(
            PreparedWindow(raw_rows, commits, H[:, commits], scattered_O))
        original_columns.append(columns)
    if sorted(np.concatenate(original_columns).tolist()) != list(
            range(len(memory.sources))):
        raise ValueError("window commits must cover each original source once")

    def row_map(source, target):
        lookup = positions(windows[source].raw_rows)
        pairs = [(lookup[row], index)
                 for index, row in enumerate(windows[target].raw_rows)
                 if row in lookup]
        return RowMap(np.array([pair[0] for pair in pairs], dtype=np.intp),
                      np.array([pair[1] for pair in pairs], dtype=np.intp))

    for target, neighbors in ((3, (0, 1)), (4, (1, 2))):
        outside = np.ones(len(memory.sources), dtype=bool)
        for source in (target, *neighbors):
            outside[original_columns[source]] = False
        if full_H[np.ix_(windows[target].raw_rows,
                         np.flatnonzero(outside))].any():
            raise ValueError("B detector rows depend on an unconnected window")
    return PreparedMemory(tuple(windows), row_map(0, 3), row_map(1, 3),
                          row_map(1, 4), row_map(2, 4))


@dataclass
class MatchingDecoder:
    decoder: object
    columns: np.ndarray
    O: np.ndarray

    def decode(self, syndrome):
        result = self.decoder.decode([float(value) for value in syndrome])
        # Scatter the backend's errors into the DEM's original column order.
        estimates = np.zeros(self.O.shape[1], dtype=np.uint8)
        estimates[self.columns] = np.asarray(result.result) > .5
        return estimates.tolist(), result.converged


def matching_decoder(independent):
    import cudaq_qec as qec

    H, O, probabilities = dem_matrices(independent)
    # PyMatching requires one or two detector entries per column. Silent and
    # zero-probability candidates have estimate zero but retain their positions.
    columns = np.flatnonzero(H.any(axis=0) & (probabilities > 0))
    decoder = qec.get_decoder("pymatching",
                              H[:, columns],
                              O=O[:, columns],
                              error_rate_vec=probabilities[columns],
                              output="errors",
                              merge_strategy="smallest_weight")
    return MatchingDecoder(decoder, columns, O)


def decode_window(window, decoder, detectors):
    """Decode an aligned detector vector with incoming corrections already applied."""
    estimates, converged = decoder.decode(detectors)
    committed = np.asarray(estimates, dtype=np.uint8)[window.commit_columns]
    return ((window.commit_H @ committed) % 2,
            (window.commit_O @ committed) % 2, converged)


def decode_two_stage(memory, decoders, raw):
    a0, a1, a2, b0, b1 = memory.windows
    decode_a0, decode_a1, decode_a2, decode_b0, decode_b1 = decoders
    # [Begin Updates]
    # Three independent A decodes, each committing only its own region.
    d0, o0, c0 = decode_window(a0, decode_a0, raw[a0.raw_rows])
    d1, o1, c1 = decode_window(a1, decode_a1, raw[a1.raw_rows])
    d2, o2, c2 = decode_window(a2, decode_a2, raw[a2.raw_rows])
    # Each B gets its own buffer; the sampled raw detectors stay unchanged.
    det_b0 = raw[b0.raw_rows].copy()
    memory.b0_from_a0.apply(det_b0, d0)
    memory.b0_from_a1.apply(det_b0, d1)
    d3, o3, c3 = decode_window(b0, decode_b0, det_b0)
    det_b1 = raw[b1.raw_rows].copy()
    memory.b1_from_a1.apply(det_b1, d1)
    memory.b1_from_a2.apply(det_b1, d2)
    d4, o4, c4 = decode_window(b1, decode_b1, det_b1)
    flips = o0 ^ o1 ^ o2 ^ o3 ^ o4
    # [End Updates]
    converged = all((c0, c1, c2, c3, c4))
    if converged:
        correction = np.zeros_like(raw)
        for window, delta in zip(memory.windows, (d0, d1, d2, d3, d4)):
            correction[window.raw_rows] ^= delta
        assert np.array_equal(raw, correction)
    return flips, converged


def compare_decoding(memory, shots=1000, seed=13):
    import cudaq_qec as qec

    independent = edem.factorize_dem(memory.dem)
    # Only the full sampler's DEM is coalesced. Window candidates and commit
    # selections keep their column coordinates throughout decoder preparation.
    sampling_dem, _ = edem.coalesce_dem_columns(independent)
    H, O, probabilities = dem_matrices(sampling_dem)
    # [Begin Comparison]
    detectors, faults = qec.dem_sampling(H,
                                         shots,
                                         probabilities,
                                         seed=seed,
                                         backend="cpu")
    truth = (faults @ O.T) % 2
    full_decoder = matching_decoder(independent)
    decoders = [
        matching_decoder(edem.factorize_dem(window.dem))
        for window in memory.windows
    ]
    prepared = prepare_windows(memory)
    counts = dict(shots=shots,
                  monolithic_failures=0,
                  two_stage_failures=0,
                  prediction_disagreements=0,
                  monolithic_nonconverged=0,
                  two_stage_nonconverged=0)
    for shot in range(shots):
        syndrome = detectors[shot]
        estimates, full_ok = full_decoder.decode(syndrome)
        full_flips = (
            full_decoder.O @ np.asarray(estimates, dtype=np.uint8)) % 2
        staged_flips, staged_ok = decode_two_stage(prepared, decoders, syndrome)
        counts["monolithic_failures"] += int(not full_ok or
                                             np.any(full_flips != truth[shot]))
        counts["two_stage_failures"] += int(not staged_ok or
                                            np.any(staged_flips != truth[shot]))
        counts["prediction_disagreements"] += int(
            np.any(full_flips != staged_flips))
        counts["monolithic_nonconverged"] += int(not full_ok)
        counts["two_stage_nonconverged"] += int(not staged_ok)
    # [End Comparison]
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",
                        type=Path,
                        help="Directory of gadget EDEMs")
    parser.add_argument("--region-rounds", type=int, default=3)
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args(argv)
    if args.region_rounds < 1 or args.shots < 1:
        parser.error("--region-rounds and --shots must be positive")
    prep, sec, mz = (edem.EDEM.from_bytes(
        (args.directory / f"{name}.edemb").read_bytes())
                     for name in ("prep", "sec", "mz"))
    memory = build_windows(prep, sec, mz, args.region_rounds)
    for name, window in zip(("A0", "A1", "A2", "B0", "B1"), memory.windows):
        print(
            f"{name}: {len(window.source_bindings)} candidates, "
            f"{len(window.detector_bindings)} detector rows, "
            f"{len(window.commit_columns)} committed columns",
            flush=True)
    counts = compare_decoding(memory, args.shots, args.seed)
    print(f"shots: {args.shots} (seed {args.seed})")
    for label in ("monolithic", "two_stage"):
        failures = counts[f"{label}_failures"]
        print(f"{label}: {failures} logical failures, "
              f"rate {failures / args.shots:.6g}, "
              f"{counts[f'{label}_nonconverged']} nonconverged")
    print(f"logical prediction disagreements: "
          f"{counts['prediction_disagreements']}")


if __name__ == "__main__":
    main()
