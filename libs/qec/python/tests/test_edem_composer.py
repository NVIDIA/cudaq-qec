# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.
# All rights reserved.
# This source code and the accompanying materials are made available under
# the terms of the Apache License 2.0 which accompanies this distribution.
# ============================================================================ #
"""Window models, offsets and folds of a two-block program, against a
reference that pushes one fault at a time through the gadgets."""

from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import random
import sys

import numpy as np
import pytest

edem = pytest.importorskip("cudaq_edem")
if not hasattr(edem, "Diagram"):
    pytest.skip("this cudaq-edem has no Diagram", allow_module_level=True)

try:
    from cudaq_qec import edem_composer as composer
except ImportError:
    # The module needs cudaq_edem and NumPy only, so it can be tested where
    # the cudaq_qec extension is not built.
    _path = (Path(__file__).resolve().parents[1] / "cudaq_qec" /
             "edem_composer.py")
    _spec = importlib.util.spec_from_file_location("edem_composer", _path)
    composer = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = composer
    _spec.loader.exec_module(composer)

P = edem.PortKind
CODE = (P.VIRTUAL, P.SYNDROME, P.LOGICAL)
WIDTHS = {P.VIRTUAL: 1, P.SYNDROME: 2, P.LOGICAL: 2}
PREPARE = ["factorize", "merge_parallel"]
EXACT = ["factorize", "coalesce"]

# Two blocks that meet in a gate. Occurrence: (gadget, blocks).
#   0 prep -- 2 round --+        +-- 5 round -- 7 round -- 9 measure
#                       4 gate --+
#   1 prep -- 3 round --+        +-- 6 round -- 8 round -- 10 measure
LAYOUT = [("prep", [0]), ("prep", [1]), ("round", [0]), ("round", [1]),
          ("gate", [0, 1]), ("round", [0]), ("round", [1]), ("round", [0]),
          ("round", [1]), ("measure", [0]), ("measure", [1])]
SHAPES = {"prep": (0, 1, 0), "round": (1, 1, 0), "gate": (2, 2, 0),
          "measure": (1, 0, 1)}


def gadget(rng, inputs, outputs, observables):
    """A random map with the given numbers of code bundles and observables,
    and independent faults."""
    faults = [edem.FaultDistribution.independent(
        [rng.uniform(.01, .2) for _ in range(rng.randint(1, 3))])
        for _ in range(rng.randint(1, 2))]
    detectors = [rng.randint(1, 3) for _ in range(rng.randint(1, 2))]
    sources = [(P.FAULT, i, fault.size) for i, fault in enumerate(faults)]
    sources += [(kind, i, WIDTHS[kind]) for i in range(inputs)
                for kind in CODE]
    targets = [(P.DETECTOR, i, size) for i, size in enumerate(detectors)]
    targets += [(P.OBSERVABLE, i, 1) for i in range(observables)]
    targets += [(kind, i, WIDTHS[kind]) for i in range(outputs)
                for kind in CODE]
    blocks = []
    for out, o, rows in targets:
        for into, i, columns in sources:
            # An incoming virtual syndrome reaches detectors, observables and
            # the outgoing virtual syndrome only.
            if into == P.VIRTUAL and out in (P.SYNDROME, P.LOGICAL):
                continue
            entries = [(row, column) for row in range(rows)
                       for column in range(columns) if rng.random() < .5]
            if entries:
                blocks.append(edem.MatrixBlock(
                    edem.Endpoint(out, o), edem.Endpoint(into, i),
                    edem.SparseMatrix(rows, columns, entries)))
    return edem.EDEM(codes=[edem.CodePresentation("c", 2, 1, 1)],
                     inputs=[0] * inputs, outputs=[0] * outputs,
                     faults=faults, detectors=detectors,
                     observables=[1] * observables, blocks=blocks)


class Reference:
    """The program, and what one fault does, gadget by gadget."""

    def __init__(self, folder, seed):
        rng = random.Random(seed)
        names = sorted(SHAPES)
        definitions = {name: gadget(rng, *SHAPES[name]) for name in names}
        self.models = [definitions[name] for name, _ in LAYOUT]
        self.driver, self.consumer, last = {}, {}, {}
        occurrences = []
        for node, (name, blocks) in enumerate(LAYOUT):
            model = self.models[node]
            for bundle, block in enumerate(blocks):
                if model.inputs:
                    self.driver[node, bundle] = last.pop(block)
                    self.consumer[self.driver[node, bundle]] = (node, bundle)
                if model.outputs:
                    last[block] = (node, bundle)
            occurrences.append({
                "gadget": name, "model": names.index(name), "blocks": blocks,
                "detectors": [[0]] * sum(model.detectors)})
        self.detector_row, self.observable_row = {}, {}
        for rows, attribute in ((self.detector_row, "detectors"),
                                (self.observable_row, "observables")):
            count = 0
            for node, model in enumerate(self.models):
                for port, size in enumerate(getattr(model, attribute)):
                    rows[node, port] = count
                    count += size
        self.detectors = sum(sum(model.detectors) for model in self.models)
        self.observables = sum(
            sum(model.observables) for model in self.models)
        for index, name in enumerate(names):
            (folder / f"gadget-{index}.edemb").write_bytes(
                definitions[name].to_bytes())
        (folder / "program.json").write_text(json.dumps({
            "schema": "cudaq.logical.decoding-program/v1+grid",
            "constant_measurement": None,
            "models": [f"gadget-{index}.edemb"
                       for index in range(len(names))],
            "occurrences": occurrences,
            "observables": [[0]] * self.observables}))
        self.folder = folder

    def faults(self, nodes):
        """(node, port, indicator, probability) of every fault of ``nodes``
        in the order a window lists its columns."""
        for node in sorted(nodes):
            for port, fault in enumerate(self.models[node].faults):
                for group in fault.groups:
                    assert list(group.fault_ids) == list(range(fault.size))
                    for indicator, prior in enumerate(group.probabilities):
                        yield node, port, indicator, prior

    def spread(self, node, port, indicator):
        """The bits one fault sets: (node, kind, index) -> rows."""
        values = {}
        for current in range(node, len(self.models)):
            model, arriving = self.models[current], {}
            if current == node:
                arriving[P.FAULT, port] = {indicator}
            for bundle in range(len(model.inputs)):
                source = self.driver[current, bundle]
                for kind in CODE:
                    bits = values.get((source[0], kind, source[1]))
                    if bits:
                        arriving[kind, bundle] = bits
            leaving = defaultdict(set)
            for block in model.blocks:
                bits = arriving.get((block.input.kind, block.input.index))
                if not bits:
                    continue
                columns = defaultdict(set)
                for row, column in block.matrix.entries:
                    columns[column].add(row)
                for bit in bits:
                    leaving[block.output.kind,
                            block.output.index] ^= columns[bit]
            for (kind, index), bits in leaving.items():
                if bits:
                    values[current, kind, index] = bits
        return values

    def flips(self, values, nodes=None):
        """Plan detectors and observables a fault flips, on ``nodes``."""
        detectors, observables = set(), set()
        for (node, kind, index), bits in values.items():
            if nodes is not None and node not in nodes:
                continue
            if kind == P.DETECTOR:
                detectors |= {self.detector_row[node, index] + bit
                              for bit in bits}
            elif kind == P.OBSERVABLE:
                observables |= {self.observable_row[node, index] + bit
                                for bit in bits}
        return detectors, observables

    def bits(self, values, ports):
        """The bits of code ports ``(node, position, size)`` side by side."""
        result = []
        for node, position, size in ports:
            found = values.get((node, CODE[position % 3], position // 3), ())
            result += [int(bit in found) for bit in range(size)]
        return np.array(result, dtype=np.uint8)


@pytest.fixture(scope="module", params=[1, 2, 3])
def program(request, tmp_path_factory):
    reference = Reference(tmp_path_factory.mktemp("bundle"), request.param)
    return reference, composer.Composer(reference.folder)


def columns_of(model, rows=None):
    """The columns of a model as (detectors, observables, interface bits,
    committed) with plan numbers."""
    result = []
    for column in range(model.checks.shape[1]):
        result.append((
            frozenset(model.rows[np.flatnonzero(model.checks[:, column])]
                      .tolist()),
            frozenset(np.flatnonzero(model.observables[:, column]).tolist()),
            tuple(model.interface[:, column].tolist()),
            bool(model.commit[column])))
    return result


def merged(pairs):
    """name -> probability that an odd number of the faults named so
    occurs."""
    result = {}
    for name, prior in pairs:
        old = result.get(name, 0.0)
        result[name] = old * (1 - prior) + prior * (1 - old)
    return result


def test_the_whole_program_is_every_fault_once(program):
    reference, store = program
    nodes = list(range(len(LAYOUT)))
    model = store.resolve({"window": {"calls": nodes, "commit": nodes},
                           "prepare": EXACT})
    expected = merged(
        (tuple(map(frozenset, reference.flips(reference.spread(*fault[:3])))),
         fault[3]) for fault in reference.faults(nodes))
    expected = {name: prior for name, prior in expected.items()
                if name[0] or name[1]}
    found = {(detectors, observables): prior
             for (detectors, observables, _, _), prior in
             zip(columns_of(model), model.priors)}
    assert found.keys() == expected.keys()
    assert all(abs(found[name] - expected[name]) < 1e-12 for name in found)
    assert model.interface.shape[0] == 0 and model.exits == ()
    assert model.commit.all() and model.inside.all()
    assert model.rows.tolist() == list(range(reference.detectors))
    assert model.observables.shape[0] == reference.observables


@pytest.mark.parametrize("region", [[2, 3], [4], [2, 3, 4], [5, 6, 7, 8],
                                    [0, 2]])
def test_a_commitment_is_carried_by_its_interface(program, region):
    """Offsets and folds reproduce, from the interface alone, what a
    committed fault does outside its region."""
    reference, store = program
    model = store.resolve({"window": {"calls": region, "commit": region},
                           "prepare": EXACT})
    later = sorted(set(range(len(LAYOUT))) - set(region))
    offsets = store.resolve({"offsets": {"calls": later,
                                         "commits": [region]}})
    everything = list(range(len(LAYOUT)))
    fold = store.resolve({"fold": {"calls": everything,
                                   "commits": [region]}})
    assert offsets.sources == (model.exits,) == fold.sources
    assert fold.entries == () and fold.exits == ()
    # Split at the end of the region: a frame leaves the first part and
    # enters the second.
    cut = max(region) + 1
    first = store.resolve({"fold": {"calls": everything[:cut],
                                    "commits": [region]}})
    second = store.resolve({"fold": {"calls": everything[cut:],
                                     "commits": []}})
    assert set(second.entries) == set(first.exits)
    order = [first.exits.index(port) for port in second.entries]
    starts = np.cumsum([0] + [size for _, _, size in first.exits])

    names = []
    for fault in reference.faults(region):
        values = reference.spread(*fault[:3])
        inside = reference.flips(values, set(region))
        interface = reference.bits(values, model.exits)
        if inside[0] or inside[1] or interface.any():
            names.append((frozenset(inside[0]), frozenset(inside[1]),
                          tuple(interface.tolist()), True))
        outside = reference.flips(values, set(later))
        shifted = offsets.matrix @ interface % 2
        assert set(offsets.rows[np.flatnonzero(shifted)].tolist()) == \
            outside[0]
        carried = set(np.flatnonzero(fold.observables @ interface % 2)
                      .tolist())
        assert carried == outside[1]
        frame = first.carry @ interface % 2
        arriving = np.concatenate(
            [frame[starts[index]:starts[index + 1]] for index in order] +
            [np.zeros(0, dtype=np.uint8)])
        chained = (first.observables @ interface +
                   second.observables @ arriving) % 2
        assert set(np.flatnonzero(chained).tolist()) == carried
    assert set(columns_of(model)) == set(names)
    assert offsets.rows.tolist() == sorted(
        reference.detector_row[node, port] + row for node in later
        for port, size in enumerate(reference.models[node].detectors)
        for row in range(size))


def test_two_interfaces_pass_through_each_other(program):
    """A fold over two commit regions in a row adds what each interface
    does, the first one through the second region."""
    reference, store = program
    everything = list(range(len(LAYOUT)))
    regions = [[2, 3], [4], [5, 6]]
    fold = store.resolve({"fold": {"calls": everything, "commits": regions}})
    separate = [store.resolve({"fold": {"calls": everything,
                                        "commits": [region]}})
                for region in regions]
    assert fold.sources == tuple(item.sources[0] for item in separate)
    assert (fold.observables == np.hstack(
        [item.observables for item in separate])).all()
    offsets = store.resolve({"offsets": {"calls": [7, 8, 9, 10],
                                         "commits": regions}})
    assert (offsets.matrix == np.hstack([store.resolve(
        {"offsets": {"calls": [7, 8, 9, 10], "commits": [region]}}).matrix
        for region in regions])).all()


def test_open_wires_are_columns_that_are_never_committed(program):
    reference, store = program
    window = {"calls": [5, 6, 7, 8], "commit": [5, 6], "visible": [9, 10]}
    closed = store.resolve({"window": window, "prepare": PREPARE})
    opened = store.resolve({"window": {**window, "open": [[4, 0], [4, 1]],
                                       "prior": .5}, "prepare": PREPARE})
    assert closed.rows.tolist() == opened.rows.tolist()
    assert closed.exits == opened.exits == tuple(
        (node, position, size) for node in (5, 6) for position, size in
        enumerate((1, 2, 2)))
    assert closed.inside.sum() == sum(
        sum(reference.models[node].detectors) for node in (5, 6))
    # Rows of the occurrences that are only seen: no fault of theirs is a
    # column, so a row no call reaches is empty.
    expected = merged(
        (frozenset(reference.flips(reference.spread(*fault[:3]),
                                   set(range(5, 11)))[0]), fault[3])
        for fault in reference.faults([5, 6, 7, 8]))
    signatures = {column[0] for column in columns_of(closed)}
    assert signatures == {name for name in expected if name}
    assert signatures <= {column[0] for column in columns_of(opened)}
    assert opened.checks.shape[1] > closed.checks.shape[1]
    assert .5 in opened.priors and .5 not in closed.priors
    assert not opened.commit[opened.priors == .5].any()
    # A committed column passes on what its fault does at the region's end.
    for detectors, observables, interface, commit in columns_of(closed):
        assert commit or not any(interface)


def test_windows_of_one_structure_are_built_once(program):
    _, store = program
    before = dict(store.stats["shape"])
    early = store.resolve({"window": {"calls": [5, 7], "commit": [5]},
                           "prepare": PREPARE})
    late = store.resolve({"window": {"calls": [6, 8], "commit": [6]},
                          "prepare": PREPARE})
    after = store.stats["shape"]
    assert after["builds"] == before["builds"] + 1
    assert after["hits"] == before["hits"] + 1
    assert (early.checks == late.checks).all()
    assert (early.priors == late.priors).all()
    assert early.rows.tolist() != late.rows.tolist()
    assert store.resolve({"window": {"calls": [5, 7], "commit": [5]},
                          "prepare": PREPARE}) is early


def test_requests_and_programs_that_are_refused(program, tmp_path):
    reference, store = program
    for request in (
            {"model": {}},
            {"window": {"calls": [2, 4], "commit": [2]}, "prepare": ["x"]},
            {"window": {"calls": [2, 5], "commit": [2]}, "prepare": PREPARE},
            {"window": {"calls": [2, 4], "commit": [5]}, "prepare": PREPARE},
            {"window": {"calls": [2, 4], "commit": []}, "prepare": PREPARE},
            {"window": {"calls": [2, 4], "commit": [2], "open": [[2, 0]]},
             "prepare": PREPARE},
            {"window": {"calls": [2, 4], "commit": [2], "open": [[0, 0]]},
             "prepare": PREPARE},
            {"window": {"calls": [2, 4], "commit": [2]}, "prepare": EXACT},
            {"window": {"calls": [11], "commit": [11]}, "prepare": PREPARE},
            {"offsets": {"calls": [11], "commits": []}},
            {"fold": {"calls": [2, 5], "commits": []}},
            {"fold": {"calls": [2, 4], "commits": [[5]]}}):
        with pytest.raises(composer.Missing):
            store.resolve(request)
    data = json.loads((reference.folder / "program.json").read_text())
    for change in ({"constant_measurement": 3},
                   {"occurrences": data["occurrences"][:-1]},
                   {"occurrences": data["occurrences"][1:]},
                   {"observables": []}):
        for name in ("gadget-0.edemb", "gadget-1.edemb", "gadget-2.edemb",
                     "gadget-3.edemb"):
            (tmp_path / name).write_bytes(
                (reference.folder / name).read_bytes())
        (tmp_path / "program.json").write_text(json.dumps({**data, **change}))
        with pytest.raises(composer.Unsupported):
            composer.Composer(tmp_path)
    assert store.sha256 == composer.Composer(reference.folder).sha256
    assert store.key({"a": 1, "b": 2}) == store.key({"b": 2, "a": 1})
