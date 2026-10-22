# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.
# All rights reserved.
# This source code and the accompanying materials are made available under
# the terms of the Apache License 2.0 which accompanies this distribution.
# ============================================================================ #
"""Check the compiled memory example against an independent circuit DEM."""

from pathlib import Path
import runpy

import pytest

pytest.importorskip("cudaq.logical", reason="example requires cudaq-logical")
edem = pytest.importorskip("cudaq_edem")
stim = pytest.importorskip("stim", minversion="1.16")


def edem_terms(model):
    """Read the independent complete-response columns of a coalesced DEM."""
    columns = [0] * model.vector_sizes[0]
    fault_offsets, offset = [], 0
    for fault in model.faults:
        fault_offsets.append(offset)
        offset += fault.size
    row_offsets = {}
    offset = 0
    for kind, sizes in ((edem.PortKind.DETECTOR, model.detectors),
                        (edem.PortKind.OBSERVABLE, model.observables)):
        for index, size in enumerate(sizes):
            row_offsets[kind, index] = offset
            offset += size
    for block in model.blocks:
        for row, column in block.matrix.entries:
            columns[fault_offsets[block.input.index] + column] ^= (
                1 << (row_offsets[block.output.kind, block.output.index] + row))
    result = {}
    for start, fault in zip(fault_offsets, model.faults):
        for group in fault.groups:
            assert group.kind == edem.GroupKind.INDEPENDENT
            for column, probability in zip(group.fault_ids,
                                           group.probabilities):
                support = columns[start + column]
                assert support and support not in result
                result[support] = probability
    return result


def stim_terms(model, selected_rows):
    """Marginalize the reference's independent errors onto the requested rows."""
    rows = {
        original: selected for selected, original in enumerate(selected_rows)
    }
    result = {}
    for instruction in model.flattened():
        if instruction.type != "error":
            continue
        support = 0
        for target in instruction.targets_copy():
            if target.is_relative_detector_id() and target.val in rows:
                support ^= 1 << rows[target.val]
            elif target.is_logical_observable_id():
                support ^= 1 << (len(rows) + target.val)
        if support:
            probability, = instruction.args_copy()
            previous = result.get(support, 0)
            result[
                support] = previous + probability - 2 * previous * probability
    return result


@pytest.fixture(scope="module")
def memory_example(tmp_path_factory):
    folder = (Path(__file__).resolve().parents[4] /
              "docs/sphinx/examples/qec/surface_memory_edem")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(folder))
        example = runpy.run_path(str(folder / "compile_edems.py"))
    directory = tmp_path_factory.mktemp("surface-memory")
    example["main"](["--output", str(directory)])
    assert {path.name for path in directory.iterdir()
           } == {"prep.edemb", "sec.edemb", "mz.edemb"}
    models = [
        edem.EDEM.from_bytes((directory / f"{name}.edemb").read_bytes())
        for name in ("prep", "sec", "mz")
    ]
    prep, sec, mz = models
    composed = edem.compose_chain([prep, sec, sec, sec, mz])
    projected = edem.project_DEM(composed)
    memory_dem, _ = edem.coalesce_dem_columns(edem.factorize_dem(projected))
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z",
                                     distance=3,
                                     rounds=5,
                                     after_clifford_depolarization=.001,
                                     before_round_data_depolarization=.001,
                                     before_measure_flip_probability=.001,
                                     after_reset_flip_probability=.001)
    return models, composed, projected, memory_dem, circuit


def test_gadget_artifacts_compose_to_closed_dem(memory_example):
    models, composed, projected, _, _ = memory_example
    assert [(len(model.inputs), len(model.outputs)) for model in models
           ] == [(0, 1), (1, 1), (1, 0)]
    assert all(not model.is_dem for model in models)
    assert composed.is_dem
    assert projected.is_dem
    assert sum(projected.detectors) == 24
    assert sum(projected.observables) == 1
    assert any(group.kind == edem.GroupKind.EXCLUSIVE
               for fault in projected.faults
               for group in fault.groups)


def test_z_memory_dem_preserves_full_circuit_noise(memory_example):
    _, _, _, model, circuit = memory_example
    # In the reference rotated lattice, Z checks have (x + y) divisible by four.
    rows = [
        index
        for index, coordinate in circuit.get_detector_coordinates().items()
        if (coordinate[0] + coordinate[1]) % 4 == 0
    ]
    assert sum(model.detectors) == len(rows) == 24
    expected = stim_terms(circuit.detector_error_model(), rows)
    assert edem_terms(model) == pytest.approx(expected, abs=1e-12, rel=0)
    # Each retained mechanism must be an edge or a boundary edge.
    for support in edem_terms(model):
        assert 1 <= (support & ((1 << len(rows)) - 1)).bit_count() <= 2
