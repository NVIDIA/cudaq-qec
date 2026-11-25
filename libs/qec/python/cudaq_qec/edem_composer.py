# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
"""Compose the artifacts of decoding tasks from gadget EDEMs.

Experimental: the request and artifact formats follow the decode graph
(``decode-ir/v2``) that cudaq.logical emits, and will change with it.

A program is a diagram of gadget occurrences, wired by code blocks. A
``Composer`` reads it from a program bundle (``program.json`` and the packed
gadget models it names) and answers requests. Every artifact is a function of
the program and the request alone, so a composer is a cache and nothing else:

``{"window": {...}, "prepare": [...]}`` gives a ``Model``
    What a decoder needs for one window, and what the faults it commits pass
    on. The window names ``calls`` (a convex set of occurrences whose faults
    are columns), ``commit`` (the calls whose faults the task is authoritative
    for), ``visible`` (further occurrences whose detector rows it sees) and
    ``open`` (incoming wires ``[producer, bundle]`` treated as unknown, each
    coordinate with probability ``prior``). Every other incoming wire is
    closed. ``prepare`` is ``["factorize", "merge_parallel"]`` or
    ``["factorize", "coalesce"]``.
``{"offsets": {"calls": [...], "commits": [[...], ...]}}`` gives ``Offsets``
    How the interfaces of some commit regions shift the detector rows of
    some occurrences.
``{"fold": {"calls": [...], "commits": [[...], ...]}}`` gives a ``Fold``
    How a frame arriving at a region, and the interfaces of the commit
    regions inside it, become the frame leaving it and the flips of the
    observables it declares.

An interface is the effect of committed faults on the code ports that leave
their commit region. A port is named ``(occurrence, position, size)``.
Positions number the code ports of one side of a gadget bundle by bundle,
``3 * bundle + (0 virtual, 1 syndrome, 2 logical)``; fault ports follow on the
input side, detector and then observable ports on the output side.

All matrices come from contracting convex node sets of the diagram with
cudaq-edem (``cudaq_edem.Diagram``). NumPy is the only other dependency.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np

CODE = ("virtual", "syndrome", "logical")


class Missing(LookupError):
    """A request that cannot be answered."""


class Unsupported(ValueError):
    """A program this composer cannot read."""


@dataclass(frozen=True)
class Model:
    """A decoder-ready window: rows are plan detectors, columns are faults."""

    key: str
    rows: np.ndarray  # plan detector of each row
    checks: np.ndarray  # rows x columns
    observables: np.ndarray  # plan observables x columns: declared in the
    #                          commit region only
    priors: np.ndarray
    commit: np.ndarray  # per column: corrected by this task
    interface: np.ndarray  # interface bits x columns
    exits: tuple  # the ports those bits belong to, in order
    inside: np.ndarray  # per row: of a committed occurrence


@dataclass(frozen=True)
class Offsets:
    """Detector shifts caused by interfaces: ``matrix`` is rows x bits."""

    key: str
    rows: np.ndarray  # plan detectors
    matrix: np.ndarray
    sources: tuple  # per commit region, the ports its bits belong to


@dataclass(frozen=True)
class Fold:
    """A region's fault-free action on a frame and on interfaces inside it.

    The columns of ``carry`` and ``observables`` are the bits of ``entries``,
    then the bits of each of ``sources`` in order.
    """

    key: str
    entries: tuple  # ports arriving at the region
    sources: tuple  # per commit region, the ports its bits belong to
    exits: tuple  # ports leaving the region
    carry: np.ndarray  # exit bits x columns
    observables: np.ndarray  # plan observables x columns


def _digest(value) -> str:
    if not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True,
                           separators=(",", ":")).encode()
    return hashlib.sha256(value).hexdigest()


# -- column preparation ------------------------------------------------------


def _dense(names, rows):
    matrix = np.zeros((rows, len(names)), dtype=np.uint8)
    for column, name in enumerate(names):
        matrix[list(name), column] = 1
    return matrix


def _merge_parallel(shape):
    """Merge columns that look the same inside the window.

    Columns with equal rows, effects and commit status add their
    probabilities. Of columns with equal rows that differ otherwise, the most
    likely is kept: a lossy tie-break. Columns that flip no row are dropped.
    The result is ordered by rows.
    """
    merged = {}
    for rows, effect, prior, commit in zip(shape["checks"], shape["effects"],
                                           shape["priors"], shape["commit"]):
        if not rows or prior <= 0:
            continue
        name = (rows, effect, commit)
        old = merged.get(name, 0.0)
        merged[name] = old * (1 - prior) + prior * (1 - old)
    best = {}
    for (rows, effect, commit), prior in merged.items():
        if rows not in best or prior > best[rows][0]:
            best[rows] = (prior, effect, commit)
    ordered = sorted(best)
    return (_dense(ordered, shape["rows"]),
            _dense([best[rows][1] for rows in ordered], shape["bits"]),
            np.array([best[rows][0] for rows in ordered]),
            np.array([best[rows][2] for rows in ordered], dtype=bool))


def _coalesce(shape):
    """Merge columns with equal rows and effects; drop columns with neither.

    For a window that commits every column: nothing is thrown away.
    """
    if not all(shape["commit"]):
        raise Missing("coalesce needs a window that commits every column")
    merged = {}
    for rows, effect, prior in zip(shape["checks"], shape["effects"],
                                   shape["priors"]):
        if not rows and not effect:
            continue
        old = merged.get((rows, effect), 0.0)
        merged[rows, effect] = old * (1 - prior) + prior * (1 - old)
    ordered = sorted(merged)
    return (_dense([rows for rows, _ in ordered], shape["rows"]),
            _dense([effect for _, effect in ordered], shape["bits"]),
            np.array([merged[name] for name in ordered]),
            np.ones(len(ordered), dtype=bool))


_PREPARATIONS = {("factorize", "merge_parallel"): _merge_parallel,
                 ("factorize", "coalesce"): _coalesce}


def _by_column(rows, columns, total):
    """Per column, the sorted rows of its entries, as a tuple."""
    result = [()] * total
    if rows:
        rows, columns = np.concatenate(rows), np.concatenate(columns)
        order = np.lexsort((rows, columns))
        rows, columns = rows[order], columns[order]
        bounds = np.flatnonzero(np.diff(columns)) + 1
        for chunk, start in zip(np.split(rows, bounds), np.r_[0, bounds]):
            if len(chunk):
                result[columns[start]] = tuple(chunk.tolist())
    return result


# -- the program -------------------------------------------------------------


class _Gadget:
    """One gadget model: its ports, its fault-free twin and its priors."""

    def __init__(self, edem, model, key):
        if any(model.successes):
            raise Unsupported("success bits are not supported")
        self.model, self.key = model, key
        kinds = edem.PortKind

        def widths(bundles):
            return [(model.codes[code].virtual_outcome_count,
                     model.codes[code].syndrome_count,
                     2 * model.codes[code].logical_qubit_count)
                    for code in bundles]

        self.inputs, self.outputs = widths(model.inputs), widths(model.outputs)
        self.faults = [fault.size for fault in model.faults]
        self.detectors = list(model.detectors)
        self.observables = list(model.observables)
        blocks = list(model.blocks)
        # Offsets and folds read no fault: they are contracted on this twin.
        self.quiet = edem.EDEM(
            codes=list(model.codes), inputs=list(model.inputs),
            outputs=list(model.outputs), faults=[],
            detectors=self.detectors, observables=self.observables,
            blocks=[block for block in blocks
                    if block.input.kind != kinds.FAULT])
        # Exclusive fault groups (depolarizing channels) as independent
        # columns, by cudaq-edem's own rule, on a model with every response
        # of a fault as a detector.
        sizes, responses = [], []
        for block in blocks:
            if block.input.kind == kinds.FAULT:
                responses.append(edem.MatrixBlock(
                    edem.Endpoint(kinds.DETECTOR, len(sizes)), block.input,
                    block.matrix))
                sizes.append(block.matrix.shape[0])
        flat = edem.factorize_dem(edem.DEM.from_bytes(edem.EDEM(
            codes=[], inputs=[], outputs=[], faults=list(model.faults),
            detectors=sizes, observables=[], successes=[],
            blocks=responses).to_bytes()))
        self.priors = []
        for fault in flat.faults:
            priors = np.zeros(fault.size)
            for group in fault.groups:
                priors[list(group.fault_ids)] = list(group.probabilities)
            self.priors.append(priors)

    def size(self, kind, index, side="outputs"):
        if kind in CODE:
            return getattr(self, side)[index][CODE.index(kind)]
        return {"fault": self.faults, "detector": self.detectors,
                "observable": self.observables}[kind][index]


class _Program:
    """Occurrences, their gadgets, and the wires between them."""

    def __init__(self, bundle):
        try:
            import cudaq_edem as edem
        except ImportError as error:
            raise Unsupported("the composer needs cudaq-edem") from error
        if not hasattr(edem, "Diagram"):
            raise Unsupported("this cudaq-edem has no Diagram; the composer "
                              "needs diagram contraction")
        self.edem = edem
        bundle = Path(bundle)
        data = (bundle / "program.json").read_bytes()
        program = json.loads(data)
        self.sha256 = hashlib.sha256(data).hexdigest()
        if program.get("constant_measurement") is not None:
            raise Unsupported("the constant measurement bit is not supported")
        gadgets = []
        for name in program["models"]:
            raw = (bundle / name).read_bytes()
            gadgets.append(_Gadget(edem, edem.EDEM.from_bytes(raw),
                                   _digest(raw)))
        occurrences = program["occurrences"]
        self.count = len(occurrences)
        self.gadgets = [gadgets[item["model"]] for item in occurrences]
        self.models = [item["model"] for item in occurrences]
        self.observables = len(program["observables"])

        # One wire per code block, from the occurrence that last produced
        # the block to the next that consumes it.
        self.wires, self.driver, self.consumer, last = [], {}, {}, {}
        self.diagram = edem.Diagram()
        for node, item in enumerate(occurrences):
            gadget = self.gadgets[node]
            self.diagram.add(gadget.model)
            blocks = tuple(item.get("blocks", (0,)))
            for side in (gadget.inputs, gadget.outputs):
                if len(side) not in (0, len(blocks)):
                    raise Unsupported("a gadget whose bundles are not one "
                                      "per block")
            if sum(gadget.detectors) != len(item["detectors"]):
                raise Unsupported("an occurrence whose detector rows are "
                                  "not its gadget's")
            if gadget.inputs:
                for bundle_index, block in enumerate(blocks):
                    if block not in last:
                        raise Unsupported("an occurrence that consumes a "
                                          "block nothing produced")
                    source, output = last.pop(block)
                    self.diagram.connect(source, output, node, bundle_index)
                    self.wires.append((source, output, node, bundle_index))
                    self.driver[node, bundle_index] = (source, output)
                    self.consumer[source, output] = (node, bundle_index)
            if gadget.outputs:
                for bundle_index, block in enumerate(blocks):
                    last[block] = (node, bundle_index)
        if last:
            raise Unsupported("a program that ends with open code wires")
        self.after, self.before = defaultdict(set), defaultdict(set)
        for source, _, target, _ in self.wires:
            self.after[source].add(target)
            self.before[target].add(source)

        # Plan rows of every detector and observable port.
        self.detector_row, self.observable_row = [], []
        detectors = observables = 0
        for gadget in self.gadgets:
            self.detector_row.append(
                (detectors + np.cumsum([0] + gadget.detectors[:-1])).tolist())
            detectors += sum(gadget.detectors)
            self.observable_row.append((observables + np.cumsum(
                [0] + gadget.observables[:-1])).tolist())
            observables += sum(gadget.observables)
        if observables != self.observables:
            raise Unsupported("observables that the gadgets do not declare")

    def reach(self, nodes, forward=True):
        """The nodes and everything after (or before) them along wires."""
        step = self.after if forward else self.before
        seen, todo = set(), list(nodes)
        while todo:
            node = todo.pop()
            if node not in seen:
                seen.add(node)
                todo += step.get(node, ())
        return seen

    def exit_bundles(self, region):
        """Output bundles that leave a set of occurrences."""
        inside = set(region)
        return [(node, bundle) for node in sorted(inside)
                for bundle in range(len(self.gadgets[node].outputs))
                if self.consumer.get((node, bundle), (None,))[0] not in inside]

    def entry_bundles(self, region):
        """Input bundles fed from outside a set of occurrences."""
        inside = set(region)
        return [(node, bundle) for node in sorted(inside)
                for bundle in range(len(self.gadgets[node].inputs))
                if self.driver.get((node, bundle), (None,))[0] not in inside]

    def exits(self, region):
        """The code ports of ``exit_bundles``: (node, position, size)."""
        return [(node, 3 * bundle + index, size)
                for node, bundle in self.exit_bundles(region)
                for index, size in enumerate(
                    self.gadgets[node].outputs[bundle])]


# -- the composer ------------------------------------------------------------


class Composer:
    """Artifacts of one program. A store: ``resolve(request)``."""

    def __init__(self, bundle):
        self.program = _Program(bundle)
        self.stats = defaultdict(lambda: {"builds": 0, "hits": 0,
                                          "seconds": 0.0})
        self._memo = {}

    @property
    def sha256(self) -> str:
        """The program these artifacts are of."""
        return self.program.sha256

    def key(self, request) -> str:
        return _digest({"program": self.program.sha256, "request": request})

    def resolve(self, request):
        kind = next((name for name in ("window", "offsets", "fold")
                     if name in request), None)
        if kind is None:
            raise Missing(f"no artifact is named by {sorted(request)}")
        return self._cached("artifact", self.key(request), lambda: getattr(
            self, f"_{kind}")(request))

    def _cached(self, layer, key, build):
        record = self.stats[layer]
        if (layer, key) in self._memo:
            record["hits"] += 1
            return self._memo[layer, key]
        started = time.perf_counter()
        value = self._memo[layer, key] = build()
        record["builds"] += 1
        record["seconds"] += time.perf_counter() - started
        return value

    # -- contraction ---------------------------------------------------------

    def _contract(self, nodes, noisy, cut=()):
        """The contraction of ``nodes`` (sorted), with the wires in ``cut``
        left out and the faults of ``noisy`` only.

        Returns blocks ``(output port, input port, rows, columns)`` with
        ports as ``(occurrence, kind, index)``; the index of a code port is
        its bundle. Cached by structure: the gadgets, which of them keep
        their faults, and the wiring among them, not where the set sits in
        the program.
        """
        program = self.program
        local = {node: index for index, node in enumerate(nodes)}
        wires = sorted((local[source], output, local[target], bundle)
                       for source, output, target, bundle in program.wires
                       if source in local and target in local and
                       (source, output, target, bundle) not in cut)
        key = (tuple((program.models[node], node in noisy) for node in nodes),
               tuple(wires))
        blocks = self._cached("contraction", key,
                              lambda: self._contraction(nodes, noisy, wires))
        return [((nodes[out[0]],) + out[1:], (nodes[into[0]],) + into[1:],
                 rows, columns) for out, into, rows, columns in blocks]

    def _contraction(self, nodes, noisy, wires):
        program, kinds = self.program, self.program.edem.PortKind
        diagram = program.edem.Diagram()
        for node in nodes:
            gadget = program.gadgets[node]
            diagram.add(gadget.model if node in noisy else gadget.quiet)
        for wire in wires:
            diagram.connect(*wire)
        result = diagram.contract()
        # The result's ports follow node order, then local order.
        inputs, outputs = {}, {}
        for kind, name, ports in ((kinds.FAULT, "faults", inputs),
                                  (kinds.DETECTOR, "detectors", outputs),
                                  (kinds.OBSERVABLE, "observables", outputs)):
            count = 0
            for index, node in enumerate(nodes):
                if kind == kinds.FAULT and node not in noisy:
                    continue
                for port in range(len(getattr(program.gadgets[node], name))):
                    ports[kind, count] = (index, name[:-1], port)
                    count += 1
        code = (kinds.VIRTUAL, kinds.SYNDROME, kinds.LOGICAL)
        for ports, exposed in ((inputs, diagram.exposed_inputs()),
                               (outputs, diagram.exposed_outputs())):
            for number, (index, bundle) in enumerate(exposed):
                for kind, name in zip(code, CODE):
                    ports[kind, number] = (index, name, bundle)
        blocks = []
        for block in result.blocks:
            entries = np.array(block.matrix.entries, dtype=np.intp)
            if len(entries):
                blocks.append((outputs[block.output.kind, block.output.index],
                               inputs[block.input.kind, block.input.index],
                               entries[:, 0], entries[:, 1]))
        return blocks

    # -- windows -------------------------------------------------------------

    def _window_parts(self, window):
        """A window request, checked and in canonical form."""
        program = self.program
        calls = sorted(set(window["calls"]))
        commit = set(window["commit"])
        visible = sorted(set(window.get("visible", ())) - set(calls))
        named = calls + visible
        if any(not 0 <= node < program.count for node in named):
            raise Missing("a window names occurrences of the program")
        convex = program.diagram.is_convex
        if not convex(calls) or not convex(sorted(named)):
            raise Missing("a window's calls must be convex, with and without "
                          "the calls it only sees")
        if not (commit and commit <= set(calls) and convex(sorted(commit))):
            raise Missing("a commit region is a convex, non-empty part of the "
                          "window's calls")
        opened = set()
        for producer, bundle in window.get("open", ()):
            target = program.consumer.get((producer, bundle))
            if target is None or target[0] not in calls or producer in calls:
                raise Missing("an open wire must enter the window")
            opened.add(target)
        return calls, commit, visible, opened, window.get("prior")

    def _window(self, request):
        program = self.program
        prepare = _PREPARATIONS.get(tuple(request["prepare"]))
        if prepare is None:
            raise Missing(f"no preparation {request['prepare']}")
        calls, commit, visible, opened, prior = self._window_parts(
            request["window"])
        if opened and not (isinstance(prior, (int, float)) and
                           0 < prior < 1):
            raise Missing("open wires need a prior between zero and one")
        key = self._shape_key(calls, commit, visible, opened, prior)
        shape = self._cached("shape", key, lambda: self._shape(
            calls, commit, visible, opened, prior))
        checks, effects, priors, committed = self._cached(
            "prepared", (key, tuple(request["prepare"])),
            lambda: prepare(shape))
        nodes = calls + visible
        rows = np.array([program.detector_row[nodes[index]][port] + row
                         for index, port, row in shape["labels"]],
                        dtype=np.intp)
        declared = program.observables
        return Model(
            self.key(request), rows, checks, effects[:declared], priors,
            committed, effects[declared:],
            tuple((nodes[index], position, size)
                  for index, position, size in shape["exits"]),
            np.array(shape["inside"], dtype=bool))

    def _shape_key(self, calls, commit, visible, opened, prior):
        """What a window's local model depends on, and nothing else.

        Gadgets, roles and the wiring among the window's own calls. Not
        where the window sits, and nothing after it. (The plan rows of
        observables declared in the commit region are the one exception.)
        """
        program = self.program
        nodes = calls + visible
        local = {node: index for index, node in enumerate(nodes)}
        inside, parts, declared = set(calls), [], []
        for node in nodes:
            gadget = program.gadgets[node]
            role = ("commit" if node in commit else
                    "domain" if node in inside else "visible")
            arriving = []
            for bundle in range(len(gadget.inputs)):
                source = program.driver.get((node, bundle))
                arriving.append(
                    "open" if (node, bundle) in opened else
                    [local[source[0]], source[1]]
                    if source and source[0] in local else "closed")
            parts.append([gadget.key, role, arriving])
            if node in commit:
                declared += [[local[node], port,
                              program.observable_row[node][port]]
                             for port in range(len(gadget.observables))]
        return _digest({"nodes": parts, "observables": declared,
                        "prior": prior, "total": program.observables})

    def _shape(self, calls, commit, visible, opened, prior):
        """A window's model before preparation, rows in local order.

        Columns are the faults of the calls, call by call, then the
        coordinates of the open wires. Each column is the tuple of rows it
        flips, and the tuple of effect bits it sets: the program's
        observables (only those the commit region declares can be set), then
        the bits of every code port leaving the commit region.
        """
        program = self.program
        nodes = calls + visible
        start, priors, committed, total = {}, [], [], 0
        for node in calls:
            gadget = program.gadgets[node]
            for port, size in enumerate(gadget.faults):
                start[node, "fault", port] = total
                total += size
                priors += gadget.priors[port].tolist()
                committed += [node in commit] * size
        for node, bundle in sorted(opened):
            for kind, size in zip(CODE, program.gadgets[node].inputs[bundle]):
                start[node, kind, bundle] = total
                total += size
                priors += [prior] * size
                committed += [False] * size

        first, labels, height = {}, [], 0
        for index, node in enumerate(nodes):
            for port, size in enumerate(program.gadgets[node].detectors):
                first[node, port] = height
                height += size
                labels += [(index, port, row) for row in range(size)]

        # The window: the calls with their faults, what it only sees without.
        # A wire that is open is cut even if its producer is seen.
        chosen = set(nodes)
        cut = {wire for wire in program.wires
               if wire[0] in chosen and (wire[2], wire[3]) in opened}
        rows, columns = [], []
        for out, into, found, where in self._contract(
                sorted(nodes), set(calls), cut):
            if out[1] == "detector" and into in start:
                rows.append(first[out[0], out[2]] + found)
                columns.append(start[into] + where)
        checks = _by_column(rows, columns, total)

        # What the committed faults pass on: the commit region on its own.
        region = sorted(commit)
        exits = program.exits(region)
        leaving, offset = {}, program.observables
        for node, position, size in exits:
            leaving[node, CODE[position % 3], position // 3] = offset
            offset += size
        rows, columns = [], []
        for out, into, found, where in self._contract(region, commit):
            if into[1] != "fault":
                continue
            if out[1] == "observable":
                base = program.observable_row[out[0]][out[2]]
            elif out in leaving:
                base = leaving[out]
            else:
                continue
            rows.append(base + found)
            columns.append(start[into] + where)
        local = {node: index for index, node in enumerate(nodes)}
        return {
            "priors": priors, "commit": committed, "checks": checks,
            "effects": _by_column(rows, columns, total),
            "rows": height, "bits": offset, "labels": labels,
            "exits": [(local[node], position, size)
                      for node, position, size in exits],
            "inside": [nodes[index] in commit for index, _, _ in labels],
        }

    # -- carrying interfaces -------------------------------------------------

    def _sources(self, commits):
        program = self.program
        for commit in commits:
            if any(not 0 <= node < program.count for node in commit):
                raise Missing("a commit region names occurrences of the "
                              "program")
        sources = tuple(tuple(program.exits(commit)) for commit in commits)
        injected = [bundle for commit in commits
                    for bundle in program.exit_bundles(commit)]
        return sources, injected

    def _transfer(self, nodes, entries, injected):
        """What bits on wires do, with no fault, inside ``nodes`` (sorted).

        The columns are the bits of the input bundles ``entries``, then the
        bits of the output bundles ``injected``, which each carry one more
        variable than what the occurrence itself puts there. Returns, per
        output port ``(occurrence, kind, index)`` that something reaches, a
        matrix over the columns, and the number of columns.

        Injected variables enter at the inputs their wires feed. Those wires
        are cut in one contraction, and the values u on the cut inputs are
        found in topological order from u = v + A u, where v are the
        variables and A takes cut inputs to the outputs that fed them: an
        interface also passes through the regions after it. An injected
        output that leaves ``nodes`` carries its variable itself.
        """
        program, inside = self.program, set(nodes)
        start, total = {}, 0
        for node, bundle in entries:
            for kind, size in zip(CODE, program.gadgets[node].inputs[bundle]):
                start[node, kind, bundle] = total
                total += size
        extra = {}
        for node, bundle in injected:
            for kind, size in zip(CODE,
                                  program.gadgets[node].outputs[bundle]):
                extra[node, kind, bundle] = total
                total += size
        values = {}

        def value(port):
            if port not in values:
                size = program.gadgets[port[0]].size(port[1], port[2])
                values[port] = np.zeros((size, total), dtype=np.float32)
            return values[port]

        def dense(rows, columns, into, out):
            matrix = np.zeros(
                (program.gadgets[out[0]].size(out[1], out[2]),
                 program.gadgets[into[0]].size(into[1], into[2], "inputs")),
                dtype=np.float32)
            matrix[rows, columns] = 1
            return matrix

        if start:
            for out, into, rows, columns in self._contract(nodes, ()):
                if into in start:
                    value(out)[rows, start[into] + columns] = 1

        feeder, fed, leaving, severed = {}, {}, [], set()
        for node, bundle in injected:
            if node not in inside:
                continue
            target = program.consumer.get((node, bundle))
            for kind in CODE:
                if target is None or target[0] not in inside:
                    leaving.append((node, kind, bundle))
                else:
                    feeder[node, kind, bundle] = (target[0], kind, target[1])
                    fed[target[0], kind, target[1]] = extra[node, kind,
                                                            bundle]
            if target is not None and target[0] in inside:
                severed.add((node, bundle) + target)
        if fed:
            passing, read = defaultdict(list), defaultdict(list)
            for out, into, rows, columns in self._contract(
                    nodes, (), frozenset(severed)):
                if into in fed:
                    (passing[feeder[out]] if out in feeder else
                     read[out]).append((into, dense(rows, columns, into,
                                                    out)))
            carried = {}
            for port in sorted(fed, key=lambda port: port[0]):
                size = program.gadgets[port[0]].size(port[1], port[2],
                                                     "inputs")
                arriving = np.zeros((size, total), dtype=np.float32)
                arriving[np.arange(size), fed[port] + np.arange(size)] = 1
                for into, matrix in passing.get(port, ()):
                    arriving += matrix @ carried[into]
                carried[port] = arriving % 2
            for out, parts in read.items():
                result = value(out)
                for into, matrix in parts:
                    result += matrix @ carried[into]
                result %= 2
        for port in leaving:
            size = program.gadgets[port[0]].size(port[1], port[2])
            result = value(port)
            result[np.arange(size), extra[port] + np.arange(size)] += 1
            result %= 2
        return values, total

    def _offsets(self, request):
        """Interfaces of commit regions to the detector rows of some calls.

        The walk covers everything between them: after a region's leaving
        ports and before the calls. Each region's interface is added on its
        own leaving ports, so one region's interface also passes through
        another region on its way.
        """
        program = self.program
        seen = sorted(set(request["offsets"]["calls"]))
        if any(not 0 <= node < program.count for node in seen):
            raise Missing("offsets name occurrences of the program")
        sources, injected = self._sources(request["offsets"]["commits"])
        producers = {node for node, _ in injected}
        between = sorted(program.reach(producers) &
                         program.reach(seen, forward=False))
        values, total = self._transfer(between, [], injected)
        rows, bands = [], [np.zeros((0, total), dtype=np.float32)]
        for node in seen:
            for port, size in enumerate(program.gadgets[node].detectors):
                matrix = values.get((node, "detector", port))
                bands.append(np.zeros((size, total), dtype=np.float32)
                             if matrix is None else matrix)
                first = program.detector_row[node][port]
                rows += range(first, first + size)
        return Offsets(self.key(request), np.array(rows, dtype=np.intp),
                       np.vstack(bands).astype(np.uint8), sources)

    def _fold(self, request):
        """A region's action on a frame and on the interfaces inside it."""
        program = self.program
        region = sorted(set(request["fold"]["calls"]))
        commits = request["fold"]["commits"]
        if any(not 0 <= node < program.count for node in region) or \
                not program.diagram.is_convex(region) or not all(
                    set(commit) <= set(region) for commit in commits):
            raise Missing("a fold's region is convex and holds its commit "
                          "regions")
        entries = program.entry_bundles(region)
        sources, injected = self._sources(commits)
        values, total = self._transfer(region, entries, injected)
        exits = tuple(program.exits(region))
        carry = [np.zeros((0, total), dtype=np.float32)]
        for node, position, size in exits:
            matrix = values.get((node, CODE[position % 3], position // 3))
            carry.append(np.zeros((size, total), dtype=np.float32)
                         if matrix is None else matrix)
        observables = np.zeros((program.observables, total), dtype=np.uint8)
        for node in region:
            for port, size in enumerate(program.gadgets[node].observables):
                matrix = values.get((node, "observable", port))
                if matrix is not None:
                    first = program.observable_row[node][port]
                    observables[first:first + size] ^= matrix.astype(np.uint8)
        # An arriving port is named by the port that feeds it.
        named = []
        for node, bundle in entries:
            if (node, bundle) not in program.driver:
                raise Missing("a fold's region is entered by wires only")
            source, output = program.driver[node, bundle]
            named += [(source, 3 * output + index, size) for index, size in
                      enumerate(program.gadgets[source].outputs[output])]
        return Fold(self.key(request), tuple(named), sources, exits,
                    np.vstack(carry).astype(np.uint8), observables)
