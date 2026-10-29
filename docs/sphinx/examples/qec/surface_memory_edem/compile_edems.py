# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.
# All rights reserved.
# This source code and the accompanying materials are made available under
# the terms of the Apache License 2.0 which accompanies this distribution.
# ============================================================================ #
"""Compile and save preparation, SEC, and Z-readout gadget EDEMs."""

import argparse
from math import isfinite
from pathlib import Path

from surface_memory_gadgets import surface_memory_gadgets


def select_z_detectors(model, detector_rows):
    """Select rows of the compiler's detector output, keeping open interfaces."""
    import cudaq_edem as edem

    rows = {
        original: selected for selected, original in enumerate(detector_rows)
    }
    blocks = []
    for block in model.blocks:
        if block.output.kind != edem.PortKind.DETECTOR:
            blocks.append(block)
            continue
        entries = [(rows[row], column)
                   for row, column in block.matrix.entries
                   if row in rows]
        if entries:
            blocks.append(
                edem.MatrixBlock(
                    edem.Endpoint(edem.PortKind.DETECTOR, 0), block.input,
                    edem.SparseMatrix(len(rows), block.matrix.shape[1],
                                      entries)))
    return edem.EDEM(codes=model.codes,
                     inputs=model.inputs,
                     outputs=model.outputs,
                     faults=model.faults,
                     detectors=[len(rows)],
                     observables=model.observables,
                     successes=model.successes,
                     blocks=blocks)


def compile_gadget_edems(distance=3, probability=.001):
    import cudaq.logical as cql

    definitions = surface_memory_gadgets(distance)
    noise = cql.compiler.StandardDepolarizingNoise(
        after_clifford_depolarization=probability,
        before_measure_flip_probability=probability,
        after_reset_flip_probability=probability)
    # [Begin Compile]
    models = []
    for contract, z_rows in definitions:
        build = cql.compile(contract)
        projection = cql.compiler.project_clifford(build,
                                                   gadget=contract.gadget.name)
        port, = projection.interface.inputs or projection.interface.outputs
        entry = next(op for op in projection.instructions if op.kind != "R")
        placements = (cql.compiler.Depolarize1Placement(entry.site_id,
                                                        port.data_carriers,
                                                        probability),)
        faults = cql.analysis.standard_depolarizing_faults(
            projection, noise, depolarizations=placements)
        model = cql.analysis.derive_edem(build, faults=faults)
        models.append(select_z_detectors(model, z_rows))
    # [End Compile]
    return models


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distance", type=int, default=3)
    parser.add_argument("--p",
                        type=float,
                        default=.001,
                        help="Circuit noise probability (default: 0.001)")
    parser.add_argument("--output", type=Path, default=Path("surface-memory"))
    args = parser.parse_args(argv)
    if args.distance < 3 or args.distance % 2 != 1:
        parser.error("--distance must be odd and at least three")
    if not isfinite(args.p) or not 0 <= args.p <= .75:
        parser.error("--p must be finite and in [0, 0.75]")
    models = compile_gadget_edems(args.distance, args.p)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, model in zip(("prep", "sec", "mz"), models):
        (args.output / f"{name}.edemb").write_bytes(model.to_bytes())
    print(f"distance: {args.distance}, p: {args.p}")
    print(f"gadget EDEMs: {args.output / 'prep.edemb'}, "
          f"{args.output / 'sec.edemb'}, {args.output / 'mz.edemb'}")


if __name__ == "__main__":
    main()
