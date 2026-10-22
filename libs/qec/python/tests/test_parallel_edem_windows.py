# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.
# All rights reserved.
# This source code and the accompanying materials are made available under
# the terms of the Apache License 2.0 which accompanies this distribution.
# ============================================================================ #
"""Manual A/B windows over compiler-generated surface-code memory gadgets."""

from collections import defaultdict
from pathlib import Path
import random
import runpy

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
    assert memory.a1.output.boundary == edem.WindowBoundary.PHYSICAL
    assert memory.b.input.boundary == edem.WindowBoundary.SMOOTH
    assert memory.b.output.boundary == edem.WindowBoundary.SMOOTH
    for window, definitions in ((memory.a0, [prep] + [sec] * 8),
                                (memory.a1, [sec] * 8 + [mz]), (memory.b,
                                                                [sec] * 6)):
        original = [fault for model in definitions for fault in model.faults]
        assert laws(window.dem.faults[:len(original)]) == laws(original)
        sources = window.source_bindings
        for column in window.commit_columns:
            source = sources[column]
            assert source.kind == edem.PortKind.FAULT and source.zone == 0
    assert len(memory.b.source_bindings) == 6 * sum(f.size for f in sec.faults)
    assert all(
        7 <= source.occurrence <= 12 for source in memory.b.source_bindings)
    assert {
        row.occurrence for row in memory.b.detector_bindings if row.imported
    } == set(range(13, 19))
    assert any(g.kind == edem.GroupKind.EXCLUSIVE
               for f in memory.b.dem.faults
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
    assert not any(example["check_fixed_estimates"](memory, {}))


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
    # A0's last committed occurrence reaches B; B's last candidate reaches
    # imported A1 rows. These exercise both sides of the smooth B problem.
    for occurrence in (6, 12):
        source = next(key for key, detectors in support.items()
                      if key[0] == occurrence and {occurrence, occurrence +
                                                   1} <= detectors)
        updated = example["check_fixed_estimates"](memory, {source: 1})
        if occurrence == 6:
            assert not any(updated)  # A0's committed correction was removed.
        else:
            assert any(
                value and row.imported
                for value, row in zip(updated, memory.b.detector_bindings))


def test_task_buffers_and_commit_mask(parallel_memory):
    example, _, memory = parallel_memory
    for window in (memory.a0, memory.a1, memory.b):
        commits = set(window.commit_columns)
        guesses = [
            int(i not in commits) for i in range(len(window.source_bindings))
        ]
        detectors, observables = example["committed_response"](window, guesses)
        assert not any(detectors.values()) and not any(observables.values())
    # Numeric zero is data. Missing data must not become a zero-valued input.
    with pytest.raises(KeyError):
        example["update_detectors"](memory.b, {})
    with pytest.raises(ValueError):
        example["check_fixed_estimates"](memory, {(999, 0, 0): 1})
