# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.
# All rights reserved.
# This source code and the accompanying materials are made available under
# the terms of the Apache License 2.0 which accompanies this distribution.
# ============================================================================ #
"""Manual A/B windows over compiler-generated surface-code memory gadgets."""

from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import random
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cudaq.logical", reason="example requires cudaq-logical")
edem = pytest.importorskip("cudaq_edem")


@pytest.fixture(scope="module", params=[3, 5])
def parallel_memory(request):
    folder = (Path(__file__).resolve().parents[4] /
              "docs/sphinx/examples/qec/surface_memory_edem")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(folder))
        compiler = runpy.run_path(str(folder / "compile_edems.py"))
        example = runpy.run_path(str(folder / "parallel_windows.py"))
    models = compiler["compile_gadget_edems"](distance=request.param)
    return example, models, example["build_windows"](*models)


def laws(distributions):
    return [(fault.size, [(g.kind, g.fault_ids, g.probabilities)
                          for g in fault.groups])
            for fault in distributions]


def test_port_treatments_and_original_laws(parallel_memory):
    _, (prep, sec, mz), memory = parallel_memory
    assert memory.a0.input.boundary == edem.WindowBoundary.PHYSICAL
    assert memory.a0.output.boundary == edem.WindowBoundary.ROUGH
    assert memory.a1.input.boundary == edem.WindowBoundary.ROUGH
    assert memory.a1.output.boundary == edem.WindowBoundary.ROUGH
    assert memory.a2.input.boundary == edem.WindowBoundary.ROUGH
    assert memory.a2.output.boundary == edem.WindowBoundary.PHYSICAL
    for window, definitions in ((memory.a0, [prep] + [sec] * 8),
                                (memory.a1, [sec] * 9), (memory.a2,
                                                         [sec] * 8 + [mz]),
                                (memory.b0, [sec] * 6), (memory.b1, [sec] * 6)):
        original = [fault for model in definitions for fault in model.faults]
        assert laws(window.dem.faults[:len(original)]) == laws(original)
        sources = window.source_bindings
        for column in window.commit_columns:
            source = sources[column]
            assert source.kind == edem.PortKind.FAULT and source.zone == 0
    for window, first, last, imported in ((memory.b0, 7, 12, range(13, 16)),
                                          (memory.b1, 16, 21, range(22, 28))):
        assert window.input.boundary == edem.WindowBoundary.SMOOTH
        assert window.output.boundary == edem.WindowBoundary.SMOOTH
        assert len(
            window.source_bindings) == 6 * sum(f.size for f in sec.faults)
        assert all(first <= source.occurrence <= last
                   for source in window.source_bindings)
        assert {
            row.occurrence for row in window.detector_bindings if row.imported
        } == set(imported)
        assert any(g.kind == edem.GroupKind.EXCLUSIVE
                   for f in window.dem.faults
                   for g in f.groups)


def test_fixed_estimate_updates_match_full_dem(parallel_memory):
    example, _, memory = parallel_memory
    by_occurrence = defaultdict(list)
    for source in memory.sources:
        by_occurrence[source[0]].append(source)
    rng = random.Random(103)
    # One original alternative per occurrence is a physically valid pattern.
    # Boundary guesses are deliberately nonzero inside check_fixed_estimates.
    for _ in range(8):
        estimates = {rng.choice(keys): 1 for keys in by_occurrence.values()}
        first = example["check_fixed_estimates"](memory, estimates)
        assert example["check_fixed_estimates"](memory, estimates) == first
    assert not any(bit for part in example["check_fixed_estimates"](memory, {})
                   for bit in part)


def test_crossing_faults_reach_adjacent_regions(parallel_memory):
    example, _, memory = parallel_memory
    offsets, start = [], 0
    for fault in memory.dem.faults:
        offsets.append(start)
        start += fault.size
    rows, start = [], 0
    for width in memory.dem.detectors:
        rows.append(start)
        start += width
    support = defaultdict(set)
    for block in memory.dem.blocks:
        if block.output.kind != edem.PortKind.DETECTOR:
            continue
        for row, column in block.matrix.entries:
            source = memory.sources[offsets[block.input.index] + column]
            detector = memory.detectors[rows[block.output.index] + row]
            support[source].add(detector[0])
    # Exercise both seams: A commits reaching B, and B candidates reaching
    # imported rows belonging to the next A commit region.
    for occurrence in (6, 12, 15, 21):
        source = next(key for key, detectors in support.items()
                      if key[0] == occurrence and {occurrence, occurrence +
                                                   1} <= detectors)
        updated = example["check_fixed_estimates"](memory, {source: 1})
        if occurrence in (6, 15):
            assert not any(bit for part in updated for bit in part)
        else:
            index = 0 if occurrence == 12 else 1
            window = memory.b0 if index == 0 else memory.b1
            assert any(
                value and row.imported
                for value, row in zip(updated[index], window.detector_bindings))
            assert not any(updated[1 - index])


def test_task_buffers_and_commit_mask(parallel_memory):
    example, _, memory = parallel_memory
    for window in memory.windows:
        commits = set(window.commit_columns)
        guesses = [
            int(i not in commits) for i in range(len(window.source_bindings))
        ]
        detectors, observables = example["committed_response"](window, guesses)
        assert not any(detectors.values()) and not any(observables.values())
    # Numeric zero is data. Missing data must not become a zero-valued input.
    with pytest.raises(KeyError):
        example["update_detectors"](memory.b0, {})
    with pytest.raises(ValueError):
        example["check_fixed_estimates"](memory, {(999, 0, 0): 1})


def test_manual_decode_order_and_neighbor_deltas(parallel_memory):
    example, _, memory = parallel_memory
    selected = {key: int(key[2] == key[0] % 13) for key in memory.sources}
    full = memory.dem.apply([selected[key] for key in memory.sources])
    raw = np.asarray(full[:len(memory.detectors)], dtype=np.uint8)
    row_indices = {key: index for index, key in enumerate(memory.detectors)}
    calls = []

    class ControlledDecoder:

        def __init__(self, name, window):
            self.name, self.window = name, window

        def decode(self, syndrome):
            calls.append(self.name)
            sources = self.window.source_bindings
            if self.name.startswith("B"):
                own = {example["coordinate"](source) for source in sources}
                response = memory.dem.apply([
                    selected[key] if key in own else 0 for key in memory.sources
                ])
                assert np.array_equal(syndrome, [
                    response[row_indices[example["coordinate"](row)]]
                    for row in self.window.detector_bindings
                ])
            estimates = [1] * len(sources)
            for column in self.window.commit_columns:
                estimates[column] = selected[example["coordinate"](
                    sources[column])]
            return estimates, True

    decoders = [
        ControlledDecoder(name, window)
        for name, window in zip(("A0", "A1", "A2", "B0", "B1"), memory.windows)
    ]
    prepared = example["prepare_windows"](memory)
    flips, converged = example["decode_two_stage"](prepared, decoders, raw)
    assert calls == ["A0", "A1", "A2", "B0", "B1"]
    assert converged
    assert flips.tolist() == full[len(memory.detectors):]
    assert raw.tolist() == full[:len(memory.detectors)]


def test_prepared_arrays_match_metadata_reference(parallel_memory):
    example, _, memory = parallel_memory
    prepared = example["prepare_windows"](memory)
    rng = random.Random(109)
    raw = np.asarray([rng.randrange(2) for _ in memory.detectors],
                     dtype=np.uint8)
    raw_before = raw.copy()
    values = dict(zip(memory.detectors, raw.tolist()))
    deltas, responses = [], []
    for window, layout in zip(memory.windows, prepared.windows):
        estimates = [rng.randrange(2) for _ in window.source_bindings]
        decoder = SimpleNamespace(decode=lambda detectors: (estimates, True))
        delta, flips, converged = example["decode_window"](layout, decoder,
                                                           raw[layout.raw_rows])
        expected_d, expected_o = example["committed_response"](window,
                                                               estimates)
        assert converged
        assert delta.tolist() == [
            expected_d[example["coordinate"](row)]
            for row in window.detector_bindings
        ]
        assert flips.tolist() == [
            expected_o.get(key, 0) for key in memory.observables
        ]
        deltas.append(delta)
        responses.append(expected_d)

    for index, neighbors, routes in ((3, (0, 1), (prepared.b0_from_a0,
                                                  prepared.b0_from_a1)),
                                     (4, (1, 2), (prepared.b1_from_a1,
                                                  prepared.b1_from_a2))):
        residual = raw[prepared.windows[index].raw_rows].copy()
        for neighbor, route in zip(neighbors, routes):
            route.apply(residual, deltas[neighbor])
        expected = example["update_detectors"](
            memory.windows[index], values,
            *(responses[neighbor] for neighbor in neighbors))
        assert residual.tolist() == expected
    np.testing.assert_array_equal(raw, raw_before)


def test_prepare_rejects_incorrect_bindings(parallel_memory):
    example, _, memory = parallel_memory
    with pytest.raises(ValueError, match="unique"):
        example["prepare_windows"](replace(memory,
                                           detectors=(memory.detectors[0],) +
                                           memory.detectors[:-1]))
    with pytest.raises(ValueError, match="dimensions"):
        example["prepare_windows"](replace(memory,
                                           detectors=memory.detectors[1:]))

    window = memory.a0
    rows = list(window.detector_bindings)
    rows[0], rows[1] = rows[1], rows[0]
    mismatched = SimpleNamespace(dem=window.dem,
                                 source_bindings=window.source_bindings,
                                 detector_bindings=rows,
                                 observable_bindings=window.observable_bindings,
                                 commit_columns=window.commit_columns)
    with pytest.raises(ValueError, match="detector responses"):
        example["prepare_windows"](replace(memory, a0=mismatched))


def test_matching_error_frame_returns_to_original_columns(
        parallel_memory, monkeypatch):
    example, _, memory = parallel_memory
    model = edem.factorize_dem(memory.a1.dem)
    H, O, probabilities = example["dem_matrices"](model)
    columns = np.flatnonzero(H.any(axis=0) & (probabilities > 0))
    wanted = next(column for column in reversed(memory.a1.commit_columns)
                  if H[:, column].any() and O[:, column].any())
    backend_frame = [float(column == wanted) for column in columns]
    backend = SimpleNamespace(decode=lambda syndrome: SimpleNamespace(
        result=backend_frame, converged=True))
    monkeypatch.setitem(
        sys.modules, "cudaq_qec",
        SimpleNamespace(get_decoder=lambda *args, **kwargs: backend))
    decoder = example["matching_decoder"](model)
    estimates, converged = decoder.decode([0] * H.shape[0])
    assert converged
    assert len(estimates) == len(memory.a1.source_bindings)
    assert np.flatnonzero(estimates).tolist() == [wanted]
    response = memory.a1.dem.apply(estimates)
    assert (decoder.O @ estimates % 2).tolist() == response[H.shape[0]:]
