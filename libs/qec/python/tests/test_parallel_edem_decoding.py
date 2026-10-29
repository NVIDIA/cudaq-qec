# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.
# All rights reserved.
# This source code and the accompanying materials are made available under
# the terms of the Apache License 2.0 which accompanies this distribution.
# ============================================================================ #
"""Native QEC sampling and decoding through the five-window example."""

from pathlib import Path
import runpy

import pytest

edem = pytest.importorskip("cudaq_edem")
qec = pytest.importorskip("cudaq_qec")


def gadget(kind, probability):
    """Adjacent measurement-fault responses plus an undetectable logical flip."""
    p = edem.PortKind
    blocks = []

    def block(output, source, rows, columns, entries):
        blocks.append(
            edem.MatrixBlock(edem.Endpoint(output), edem.Endpoint(source),
                             edem.SparseMatrix(rows, columns, entries)))

    block(p.DETECTOR, p.FAULT, 1, 2, [(0, 0)])
    if kind != "prep":
        block(p.DETECTOR, p.SYNDROME, 1, 1, [(0, 0)])
    if kind == "mz":
        block(p.OBSERVABLE, p.FAULT, 1, 2, [(0, 1)])
        block(p.OBSERVABLE, p.LOGICAL, 1, 2, [(0, 0)])
    else:
        block(p.SYNDROME, p.FAULT, 1, 2, [(0, 0)])
        block(p.LOGICAL, p.FAULT, 2, 2, [(0, 1)])
        if kind != "prep":
            block(p.LOGICAL, p.LOGICAL, 2, 2, [(0, 0), (1, 1)])
    return edem.EDEM(
        codes=[edem.CodePresentation("parallel-decoding-test", 1, 1, 1)],
        inputs=[] if kind == "prep" else [0],
        outputs=[] if kind == "mz" else [0],
        faults=[edem.FaultDistribution.independent([probability, probability])],
        detectors=[1],
        observables=[1] if kind == "mz" else [],
        blocks=blocks)


@pytest.mark.parametrize("probability", [0, .01])
def test_five_window_native_sampling_and_decoding(probability):
    folder = (Path(__file__).resolve().parents[4] /
              "docs/sphinx/examples/qec/surface_memory_edem")
    example = runpy.run_path(str(folder / "parallel_windows.py"))
    models = [gadget(kind, probability) for kind in ("prep", "sec", "mz")]
    memory = example["build_windows"](*models, region_rounds=1)
    result = example["compare_decoding"](memory, shots=256, seed=13)
    assert result["monolithic_nonconverged"] == 0
    assert result["two_stage_nonconverged"] == 0
    assert result["prediction_disagreements"] == 0
    assert result["monolithic_failures"] == result["two_stage_failures"]
    if probability:
        # Silent detector columns still contribute to the sampled logical truth.
        assert 0 < result["monolithic_failures"] < result["shots"]
    else:
        assert result["monolithic_failures"] == 0
