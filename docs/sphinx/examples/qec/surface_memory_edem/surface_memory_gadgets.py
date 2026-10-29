# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.
# All rights reserved.
# This source code and the accompanying materials are made available under
# the terms of the Apache License 2.0 which accompanies this distribution.
# ============================================================================ #
"""Surface-code gadget contracts and Z-detector bindings for the memory example."""


def surface_memory_gadgets(distance):
    """Return preparation, SEC, and readout contracts with their Z-detector rows.

    Use the rotated-memory schedule from cudaq-logical's surface-memory
    example: horizontal X hooks and vertical Z hooks cross the corresponding
    logical strings. Preparation and readout each include an extraction.
    """
    import cudaq.logical as cql
    from cudaq.logical.architecture.geometry import rotated_surface_lattice

    code = cql.codes.Surface[distance]
    lattice = rotated_surface_lattice(distance)
    data = {point: i for i, point in enumerate(lattice.coordinates)}
    xs = tuple(face for face in lattice.faces if face.sublattice == 1)
    zs = tuple(face for face in lattice.faces if face.sublattice == 0)
    x_order = ((1, 1), (-1, 1), (1, -1), (-1, -1))
    z_order = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    ancillas = sorted(
        [(face.coordinate, "sx", i) for i, face in enumerate(xs)] +
        [(face.coordinate, "sz", i) for i, face in enumerate(zs)],
        key=lambda item: (item[0][1], item[0][0]))
    z_boundary_order = sorted(range(len(zs)), key=lambda i: zs[i].coordinate)

    def define(function, name, objective, result):
        function.__name__ = function.__qualname__ = f"surface_d{distance}_{name}"
        function.__annotations__ = {"block": cql.patch[code], "return": result}
        return cql.gadget(function, implements=objective)

    def extract(block):
        block = cql.h(block.sx)
        for x_delta, z_delta in zip(x_order, z_order):
            for faces, delta, x_check in ((xs, x_delta, True), (zs, z_delta,
                                                                False)):
                for i, face in enumerate(faces):
                    point = (face.coordinate[0] + delta[0],
                             face.coordinate[1] + delta[1])
                    if point not in data:
                        continue
                    if x_check:
                        block = cql.cx(block.sx[(i,)],
                                       block.data[(data[point],)])
                    else:
                        block = cql.cx(block.data[(data[point],)],
                                       block.sz[(i,)])
        block = cql.h(block.sx)
        for _, partition, i in ancillas:
            block, _ = cql.ops.mz(getattr(block, partition)[(i,)],
                                  record=f"{partition}{i}")
        return block

    extraction = define(extract, "extract", cql.logical.idle, cql.patch[code])

    def syndrome_round(block):
        block = cql.reset(block.sx)
        block = cql.reset(block.sz)
        return extraction(block)

    sec = define(syndrome_round, "sec", cql.logical.idle, cql.patch[code])

    def prepare(block):
        block = cql.reset(block.data)
        block = cql.reset(block.sx)
        block = cql.reset(block.sz)
        return extraction(block)

    prep = define(prepare, "prep0", cql.logical.prepare_zero, cql.patch[code])

    def readout(block):
        block = sec(block)
        # Keep the terminal reset fault sites, even though they have no response.
        block = cql.reset(block.sx)
        block = cql.reset(block.sz)
        logical = []
        for i in range(code.n):
            block, outcome = cql.ops.mz(block.data[(i,)], record=f"data{i}")
            if i in code.lz[0]:
                logical.append(outcome)
        cql.discard(block)
        return cql.ops.parity(*logical)

    mz = define(readout, "readout_z", cql.logical.measure_z, bool)

    def contract(gadget, kind):
        projection = cql.compiler.project_clifford(cql.compile(gadget))
        port, = projection.interface.inputs or projection.interface.outputs
        measured = {
            row.carriers[0]: gadget.record(row.record)
            for row in projection.interface.measurements
            if row.symbol == extraction.name
        }
        records = {
            (partition, i): measured[q] for partition in ("sx", "sz")
            for i, q in enumerate(port.carriers(partition))
        }
        graph = cql.gadgets.GadgetContractBuilder(gadget.interface)
        z_rows, row = [], 0

        def detector(parity, is_z):
            nonlocal row
            graph.detector(parity)
            if is_z:
                z_rows.append(row)
            row += 1

        if kind == "prep":
            for i in z_boundary_order:
                detector(records["sz", i], True)
        else:
            incoming = gadget.interface.inputs.only().syndrome
            for _, partition, i in ancillas:
                index = i if partition == "sx" else len(xs) + i
                detector(incoming[index] ^ records[partition, i],
                         partition == "sz")
        if kind == "readout":
            for i in z_boundary_order:
                parity = cql.gadgets.ProfileParity()
                for q in code.hz[i]:
                    parity ^= gadget.record(f"data{q}.data0")
                detector(parity ^ records["sz", i], True)
        else:
            graph.bind(
                gadget.interface.outputs.only().syndrome,
                tuple(records[partition, i]
                      for partition, faces in (("sx", xs), ("sz", zs))
                      for i in range(len(faces))))
        return graph.freeze(), tuple(z_rows)

    return (contract(prep, "prep"), contract(sec,
                                             "sec"), contract(mz, "readout"))
