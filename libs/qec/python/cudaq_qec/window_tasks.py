# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decoding with windows that are handed over, as a graph of tasks.

A window registry is a set of decoding windows that a compiler has built and
placed in a program. This module reads one (``windows.json``, schema
``cudaq.logical.window-registry/v1``) and decodes with it. It cuts no windows
of its own and knows nothing of how they were built.

The three things are kept apart:

* A window is a small detector error model and what it answers for: a
  parity-check matrix ``H`` over its rows, one prior per column, the number
  ``C`` of committed columns, which come first, and their logical effect
  ``L``. It names nothing of a program.
* The registry holds the distinct windows and their placements. A placed
  window says which program detector each row is, which program observables
  each row of ``L`` flips, and which program faults each column stands for.
  A column that is not committed may stand for no fault of the program,
  but for what the window does not know, such as an unknown neighbor.
  The registry also has the program's measurement maps: each detector, and
  the raw value of each observable, as a parity of the measurements. It may
  have a detector map per window as well: each row of the window as a parity
  of measurements that are numbered within the window, which a placed window
  binds to the program's with its ``measurements``.
* The task graph is everything that happens. It turns measurements into
  detector values, decides which placed window waits for which, and adds up
  what they commit::

      detect     d        = detector map * measurements      (the program's,
                                                              or per placed
                                                              window)
      readout    raw      = observable map * measurements    (the program's)
      decode     s        = d[its rows] ^ deltas of the windows it waits for
                 e        = decode(s)
      commit     e_commit = e[0:C]
                 l_flip   = L * e_commit
      hand off   delta    = H[:, 0:C] * e_commit

A delta is a flip on the rows of the window that hands it off, and reaches
another window through the program detectors they share. A placed window
settles a row if it commits every one of its columns that flips the row. It
waits for the placed windows that commit a fault which flips a row it
settles and is not among its columns. A row that it does not settle it can
explain with a column it does not commit, such as one that stands for an
unknown neighbor, so it need not wait for what flips that row. Those edges
follow from the placements and are not stored. For example::

    registry = WindowRegistry.load("bundle/windows.json")
    graph = WindowTaskGraph(registry, "pymatching")
    outcome = graph.run(measurements)
    outcome.logical  # the observables' values with the decoder's flips

With a detector map per window, each placed window has a detect task of its
own, which needs the measurements of that window only. Without, one detect
task finds every detector from the program's map.

A window that waits for no other is independent. Windows that are all
independent can be decoded at once, but where they overlap no window has the
last word on a detector, and a residual may be left there; see
``unsettled``. A task graph refuses such a registry unless it is made with
``zero_residual=False``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import operator
from pathlib import Path

import numpy as np

__all__ = [
    "SCHEMA", "Outcome", "PlacedWindow", "Task", "Window", "WindowRegistry",
    "WindowTaskGraph", "dependencies", "task_graph_from_registry",
    "topology_from_registry", "unsettled"
]

SCHEMA = "cudaq.logical.window-registry/v1"


def _require(data, key: str, what: str):
    """``data[key]``, or ``ValueError`` if ``data`` is not an object with
    that key."""
    if not isinstance(data, dict) or key not in data:
        raise ValueError(f"{what} has no {key!r}")
    return data[key]


def _list(value, what: str) -> list:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{what} is not a list")
    return list(value)


def _index(value, what: str) -> int:
    try:
        return operator.index(value)
    except TypeError:
        raise ValueError(f"{what} is not an integer") from None


def _dense(rows, size: int, what: str, noun: str = "a column") -> np.ndarray:
    """Sparse rows, each a list of indices, as a dense bit matrix."""
    matrix = np.zeros((len(rows), size), dtype=np.uint8)
    for index, row in enumerate(rows):
        row = [_index(entry, what) for entry in _list(row, what)]
        if any(not 0 <= entry < size for entry in row):
            raise ValueError(f"{what} names {noun} that does not exist")
        if len(set(row)) != len(row):
            raise ValueError(f"{what} names {noun} twice")
        matrix[index, row] = 1
    return matrix


def _layers(depends) -> list[tuple[int, ...]]:
    """Group placed windows so that each depends only on earlier groups."""
    layers, done = [], set()
    while len(done) < len(depends):
        layer = tuple(index for index, needed in enumerate(depends)
                      if index not in done and needed <= done)
        if not layer:
            left = sorted(set(range(len(depends))) - done)
            raise ValueError(f"placed windows {left} depend on each other in "
                             "a cycle")
        layers.append(layer)
        done |= set(layer)
    return layers


@dataclass(frozen=True)
class _Parities:
    """Parities of measurements, kept sparse.

    Row ``i`` is the sum of the measurements ``indices[starts[i]:starts[i +
    1]]`` plus ``constant[i]``. ``size`` is one more than the largest
    measurement named.
    """

    indices: np.ndarray
    starts: np.ndarray
    constant: np.ndarray

    def __len__(self) -> int:
        return len(self.constant)

    @property
    def size(self) -> int:
        return int(self.indices.max()) + 1 if len(self.indices) else 0

    def __call__(self, m: np.ndarray) -> np.ndarray:
        total = np.concatenate(([0], np.cumsum(m[self.indices],
                                               dtype=np.int64)))
        return (
            (total[self.starts[1:]] - total[self.starts[:-1]] + self.constant) %
            2).astype(np.uint8)

    def row(self, index: int) -> tuple[np.ndarray, bool]:
        """The measurements and the constant of one row."""
        return (self.indices[self.starts[index]:self.starts[index + 1]],
                bool(self.constant[index]))

    @classmethod
    def from_data(cls, group, count: int | None, what: str) -> _Parities:
        """Parities from a list of ``[measurements, constant]``, over a
        stream of ``count`` measurements, or of any number if ``count`` is
        ``None``."""
        indices, starts, constants = [], [0], []
        for parity in group:
            parity = _list(parity, what)
            if len(parity) != 2:
                raise ValueError(f"{what} is not a list of measurements and "
                                 "a constant")
            measurements, constant = parity
            measurements = [
                _index(measurement, what)
                for measurement in _list(measurements, what)
            ]
            if any(measurement < 0 or
                   (count is not None and measurement >= count)
                   for measurement in measurements):
                raise ValueError(f"{what} names a measurement that does not "
                                 "exist")
            if len(set(measurements)) != len(measurements):
                raise ValueError(f"{what} names a measurement twice")
            if constant not in (0, 1):
                raise ValueError(f"the constant of {what} is not a bit")
            indices += measurements
            starts.append(len(indices))
            constants.append(bool(constant))
        return cls(np.asarray(indices, dtype=np.int64),
                   np.asarray(starts, dtype=np.int64),
                   np.asarray(constants, dtype=np.uint8))


@dataclass(frozen=True)
class Window:
    """A small detector error model and the columns it answers for.

    ``checks`` is ``H``, rows by columns, and ``priors`` has the probability
    of each column. The first ``committed`` columns are the ones the window
    answers for, and ``logical`` is ``L``, logical rows by committed columns.
    """

    checks: np.ndarray
    priors: np.ndarray
    logical: np.ndarray
    committed: int

    @property
    def columns(self) -> int:
        return self.checks.shape[1]

    @classmethod
    def from_data(cls, data: dict) -> Window:
        """A window from one entry of ``windows`` in ``windows.json``.

        Checks that every index names a column that exists, that no row of
        ``checks`` or ``logical`` names a column twice, that the window
        commits no more columns than it has, and that the priors lie between
        zero and one. Raises ``ValueError`` saying what is wrong.
        """
        what = "a window"
        try:
            priors = np.asarray(_list(_require(data, "priors", what),
                                      "the priors of a window"),
                                dtype=np.float64)
        except (TypeError, ValueError):
            raise ValueError("a window's priors are not numbers") from None
        if priors.ndim != 1:
            raise ValueError("a window needs one prior per column")
        columns = len(priors)
        committed = _index(_require(data, "committed", what),
                           "a window's committed columns")
        if not 0 <= committed <= columns:
            raise ValueError("a window commits more columns than it has")
        # Written so that NaN fails too.
        if not np.all((priors >= 0) & (priors <= 1)):
            raise ValueError("a prior is not between zero and one")
        checks = _list(_require(data, "checks", what), "a window's checks")
        logical = _list(_require(data, "logical", what), "a window's logical")
        return cls(checks=_dense(checks, columns, "a row of checks"),
                   priors=priors,
                   logical=_dense(logical, committed, "a logical row",
                                  "a committed column"),
                   committed=committed)


@dataclass(frozen=True)
class PlacedWindow:
    """A window bound to a program.

    ``detectors`` has the program detector of each row. ``observables`` is a
    bit matrix, program observables by logical rows: what a flip of a
    logical row does. ``faults`` has the program faults of each column, and
    ``committed`` and ``held`` are the program faults of its committed
    columns and of all its columns. ``measurements``, if given, has the
    program measurement of each measurement that the detector map of its
    window names.
    """

    window: int
    detectors: np.ndarray
    observables: np.ndarray
    faults: tuple[frozenset, ...]
    committed: frozenset
    held: frozenset
    measurements: np.ndarray | None = None

    @classmethod
    def of(cls,
           window: int,
           committed: int,
           detectors,
           observables,
           faults,
           measurements=None) -> PlacedWindow:
        """A placed window from its binding; ``committed`` is the number of
        committed columns of its window. Raises ``ValueError`` if a fault
        is in two columns."""
        faults = tuple(frozenset(column) for column in faults)
        held = frozenset().union(*faults)
        if len(held) != sum(len(column) for column in faults):
            raise ValueError("a placed window has a fault in two of its "
                             "columns")
        return cls(window=window,
                   detectors=np.asarray(detectors, dtype=np.int64),
                   observables=np.asarray(observables, dtype=np.uint8),
                   faults=faults,
                   committed=frozenset().union(*faults[:committed]),
                   held=held,
                   measurements=None if measurements is None else np.asarray(
                       measurements, dtype=np.int64))


class WindowRegistry:
    """Windows and their placements in one program.

    ``detector_map`` and ``observable_map`` are functions of the program's
    measurements, as a vector of bits: the value of each detector and the
    raw value of each observable. A registry without them decodes detector
    values only. ``detector_maps``, if given, has per window a function of
    the measurements of one of its placements, in the order of that
    placement's ``measurements``: the value of each row. Nothing here says
    in which order the placed windows are decoded; see
    :func:`dependencies`.
    """

    def __init__(self,
                 windows,
                 placed,
                 measurement_count: int,
                 detector_count: int,
                 observable_count: int,
                 *,
                 detector_map=None,
                 observable_map=None,
                 detector_maps=None,
                 fault_count: int | None = None,
                 digest: str | None = None):
        self.windows = tuple(windows)
        self.placed = tuple(placed)
        self.measurement_count = measurement_count
        self.detector_count = detector_count
        self.observable_count = observable_count
        self.detector_map = detector_map
        self.observable_map = observable_map
        self.detector_maps = (None if detector_maps is None else
                              tuple(detector_maps))
        if self.detector_maps is not None and (
                len(self.detector_maps) != len(self.windows) or
                any(placed.measurements is None for placed in self.placed)):
            raise ValueError("a registry with detector maps needs one per "
                             "window and the measurements of every placed "
                             "window")
        self.fault_count = fault_count
        self.digest = digest

    @classmethod
    def load(cls, path) -> WindowRegistry:
        """Read ``windows.json``, given its path or its directory.

        If the registry has a digest of the program and a ``program.json``
        lies beside ``windows.json``, raises ``ValueError`` unless that file
        has the digest.
        """
        path = Path(path)
        if path.is_dir():
            path = path / "windows.json"
        registry = cls.from_data(json.loads(path.read_text()))
        program = path.parent / "program.json"
        if registry.digest is not None and program.is_file():
            found = "sha256:" + hashlib.sha256(program.read_bytes()).hexdigest()
            if found != registry.digest:
                raise ValueError(f"{program} is not the program that {path} "
                                 f"was written for: its digest is {found}, "
                                 f"not {registry.digest}")
        return registry

    @classmethod
    def from_data(cls, data: dict) -> WindowRegistry:
        """A registry from the content of ``windows.json``.

        Raises ``ValueError``, saying what is wrong, if the content is
        malformed or does not fit together: among others, if a placed window
        does not bind every row, logical row and column of its window, if
        two placed windows commit the same fault, or if a placed window
        holds a fault as a column that no placed window commits, if a
        placed window has a fault in two columns, or if the detector map of
        a window does not give, through the measurements of a placement, the
        program's parity of each detector. Whether
        every fault of the program is committed, and whether a column does
        what its faults do, is the compiler's to check: this module does not
        know the program's faults.
        """
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            found = data.get("schema") if isinstance(data, dict) else None
            raise ValueError(f"expected schema {SCHEMA!r}, not {found!r}")
        windows = [
            Window.from_data(window) for window in _list(
                _require(data, "windows", "a registry"), "the windows")
        ]
        program = _require(data, "program", "a registry")

        def count(key):
            value = _index(_require(program, key, "the program"),
                           f"the program's {key}")
            if value < 0:
                raise ValueError(f"the program's {key} is negative")
            return value

        measurement_count = count("measurement_count")
        detector_count = count("detector_count")
        fault_count = count("fault_count")
        observable_count = count("observable_count")
        maps = []
        for key, size, noun in (("detectors", detector_count, "detector"),
                                ("observables", observable_count,
                                 "observable")):
            group = _list(_require(program, key, "the program"),
                          f"the program's {key}")
            if len(group) != size:
                raise ValueError(f"the program needs one measurement parity "
                                 f"per {noun}")
            maps.append(
                _Parities.from_data(group, measurement_count,
                                    f"the measurement parity of a {noun}"))
        digest = program.get("digest")
        if digest is not None and (not isinstance(digest, str) or
                                   not digest.startswith("sha256:")):
            raise ValueError("the program's digest is not 'sha256:<hex>'")

        detector_maps = program_rows = None
        if "detector_maps" in data:
            group = _list(data["detector_maps"], "the detector maps")
            if len(group) != len(windows):
                raise ValueError("the registry needs one detector map per "
                                 "window")
            detector_maps = [
                _Parities.from_data(_list(entry, "a detector map"), None,
                                    "a parity of a detector map")
                for entry in group
            ]
            if any(
                    len(found) != window.checks.shape[0]
                    for found, window in zip(detector_maps, windows)):
                raise ValueError("a detector map needs one parity per row "
                                 "of its window")
            program_rows = [
                (frozenset(row.tolist()), constant)
                for row, constant in map(maps[0].row, range(detector_count))
            ]
        placed, owner = [], {}
        for index, entry in enumerate(
                _list(_require(data, "placed", "a registry"),
                      "the placed windows")):
            what = f"placed window {index}"
            number = _index(_require(entry, "window", what),
                            f"the window of {what}")
            if not 0 <= number < len(windows):
                raise ValueError(f"{what} names a window that is missing")
            window = windows[number]
            detectors = [
                _index(detector, f"a detector of {what}")
                for detector in _list(_require(entry, "detectors", what),
                                      f"the detectors of {what}")
            ]
            if len(detectors) != window.checks.shape[0]:
                raise ValueError(f"{what} needs one detector per row")
            if any(not 0 <= detector < detector_count
                   for detector in detectors):
                raise ValueError(f"{what} names a detector that does not "
                                 "exist")
            if len(set(detectors)) != len(detectors):
                raise ValueError(f"{what} names a detector twice")
            flips = _list(_require(entry, "observables", what),
                          f"the observables of {what}")
            if len(flips) != window.logical.shape[0]:
                raise ValueError(f"{what} needs the observables of each "
                                 "logical row")
            observables = _dense(flips, observable_count,
                                 f"a logical row of {what}", "an observable").T
            faults = [[
                _index(fault, f"a fault of {what}")
                for fault in _list(column, f"the faults of a column of {what}")
            ]
                      for column in _list(_require(entry, "faults", what),
                                          f"the faults of {what}")]
            if len(faults) != window.columns:
                raise ValueError(f"{what} needs the faults of each column")
            if any(not 0 <= fault < fault_count
                   for column in faults
                   for fault in column):
                raise ValueError(f"{what} names a fault that does not exist")
            if len({fault for column in faults for fault in column
                   }) != sum(map(len, faults)):
                raise ValueError(f"{what} has a fault in two of its columns")
            # A column that is not committed may name no fault: it stands
            # for something outside the program, with the prior it has.
            if any(not column for column in faults[:window.committed]):
                raise ValueError(f"{what} has a committed column that names "
                                 "no fault of the program")
            measurements = None
            if detector_maps is None:
                if "measurements" in entry:
                    raise ValueError(f"{what} has measurements, but the "
                                     "registry has no detector maps")
            else:
                measurements = [
                    _index(measurement, f"a measurement of {what}")
                    for measurement in _list(
                        _require(entry, "measurements", what),
                        f"the measurements of {what}")
                ]
                if any(not 0 <= measurement < measurement_count
                       for measurement in measurements):
                    raise ValueError(f"{what} names a measurement that does "
                                     "not exist")
                if len(set(measurements)) != len(measurements):
                    raise ValueError(f"{what} names a measurement twice")
                found = detector_maps[number]
                if found.size > len(measurements):
                    raise ValueError(f"the detector map of window {number} "
                                     f"names a measurement that {what} lacks")
                for row, detector in enumerate(detectors):
                    local, constant = found.row(row)
                    if (frozenset(measurements[m] for m in local.tolist()),
                            constant) != program_rows[detector]:
                        raise ValueError(
                            f"the detector map of {what} does not give the "
                            f"program's detector {detector}")
            bound = PlacedWindow.of(number, window.committed, detectors,
                                    observables, faults, measurements)
            for fault in bound.committed:
                if owner.setdefault(fault, index) != index:
                    raise ValueError(
                        f"placed windows {owner[fault]} and {index} commit "
                        "the same fault")
            placed.append(bound)
        for index, bound in enumerate(placed):
            orphan = bound.held - owner.keys()
            if orphan:
                raise ValueError(f"placed window {index} holds fault "
                                 f"{min(orphan)} as a column, but no placed "
                                 "window commits it")
        return cls(windows,
                   placed,
                   measurement_count,
                   detector_count,
                   observable_count,
                   detector_map=maps[0],
                   observable_map=maps[1],
                   detector_maps=detector_maps,
                   fault_count=fault_count,
                   digest=digest)


def dependencies(registry: WindowRegistry) -> tuple[frozenset, ...]:
    """Per placed window, the placed windows whose deltas it adds.

    A placed window settles a row if it commits every one of its columns
    that flips the row. It depends on the placed windows that commit a fault
    which flips a row it settles and is not among its columns. That is
    decided per committed column of the other window that flips a program
    detector this one settles: if this one holds every fault of that column,
    the column creates no dependency, and if it holds none, it does. A row
    that a window does not settle creates no dependency: the window can
    explain it with a column it does not commit, and another window settles
    it or it is unsettled (see :func:`unsettled`). Raises ``ValueError`` if
    a window holds some but not all faults of a committed column of another
    that flips one of its rows, if a placed window depends on one that
    commits a fault it holds as a column, or if the dependencies form a
    cycle.
    """
    # Per placed window, its committed columns as the program detectors they
    # flip and the program faults they stand for.
    sent = []
    for placed in registry.placed:
        window = registry.windows[placed.window]
        sent.append([(frozenset(placed.detectors[np.flatnonzero(
            window.checks[:, column])].tolist()), placed.faults[column])
                     for column in range(window.committed)])
    depends = []
    for index, placed in enumerate(registry.placed):
        window = registry.windows[placed.window]
        tentative = window.checks[:, window.committed:].any(axis=1)
        reads = frozenset(placed.detectors.tolist())
        settles = frozenset(placed.detectors[~tentative].tolist())
        needed = set()
        for other, columns in enumerate(sent):
            if other == index:
                continue
            for detectors, faults in columns:
                if not detectors & reads:
                    continue
                kept = faults & placed.held
                if kept and kept != faults:
                    raise ValueError(
                        f"a committed column of placed window {other} "
                        f"flips a row of placed window {index}, which "
                        "holds some but not all of its faults")
                if not kept and detectors & settles:
                    needed.add(other)
            if other in needed and registry.placed[
                    other].committed & placed.held:
                raise ValueError(
                    f"placed window {index} depends on placed window "
                    f"{other}, which commits a fault that placed window "
                    f"{index} holds as a column")
        depends.append(frozenset(needed))
    _layers(depends)
    return tuple(depends)


def unsettled(registry: WindowRegistry) -> np.ndarray:
    """The program detectors that no placed window settles.

    A placed window settles a detector if it reads it and commits every one
    of its columns that flips it. Whatever else flips the detector then
    reaches the window as a delta, so once the window has explained its
    syndrome, what all windows committed accounts for the detector. A
    detector that no window settles may keep a residual: every window that
    reads it can explain it with a column it does not commit. A detector
    that no window reads is not settled either.
    """
    settled = np.zeros(registry.detector_count, dtype=bool)
    for placed in registry.placed:
        window = registry.windows[placed.window]
        tentative = window.checks[:, window.committed:]
        settled[placed.detectors[~tentative.any(axis=1)]] = True
    return np.flatnonzero(~settled)


@dataclass(frozen=True)
class Task:
    """One node of a window task graph.

    ``kind`` is ``readout``, which belongs to the program and has no
    ``placed``; ``detect``, which belongs to the program, or to the placed
    window ``placed`` if the registry has a detector map per window; or
    ``decode``, ``commit`` or ``handoff``, which belong to the placed window
    ``placed``. ``inputs`` are the tasks whose results it reads.
    """

    kind: str
    placed: int | None
    inputs: tuple[int, ...]


@dataclass(frozen=True)
class Outcome:
    """What a window task graph found for one shot.

    ``flips`` are the predicted flips of the program's observables and
    ``raw`` their values as measured; ``logical`` is their sum. ``detectors``
    are the detector values of the program and ``residual`` those values
    with every delta added. In a graph made with ``zero_residual``, the
    residual is zero when every window explains its input: each detector
    then has a placed window that commits every one of its columns that
    flips it, after adding the deltas of the windows it waits for. In a
    graph made without, the detectors of ``WindowTaskGraph.unsettled`` may
    keep a residual although every window explains its input.

    ``explained`` says, per placed window, whether its decoder reported that
    it converged and its estimate reproduced the window's syndrome. It is
    false in two cases. If the decoder found no estimate (a matching decoder
    that found no matching), the window committed nothing. If the decoder
    returned an estimate but reported that it did not converge, or the
    estimate does not reproduce the syndrome, the estimate was still
    committed.
    """

    flips: np.ndarray
    raw: np.ndarray
    detectors: np.ndarray
    residual: np.ndarray
    explained: np.ndarray

    @property
    def logical(self) -> np.ndarray:
        return self.flips ^ self.raw


def _named_decoder(name: str, arguments: dict):
    """A decoder factory over ``cudaq_qec.get_decoder``."""
    from . import get_decoder

    def build(checks, probabilities):
        decoder = get_decoder(name, checks, **arguments)
        columns = checks.shape[1]

        def decode(syndrome):
            try:
                result = decoder.decode(np.asarray(syndrome, dtype=np.float64))
            except (RuntimeError, ValueError) as error:
                if "No perfect matching" not in str(error):
                    raise
                # No matching explains the syndrome: commit nothing.
                return np.zeros(columns, dtype=bool), False
            return (np.asarray(result.result, dtype=np.float64)
                    > 0.5, bool(result.converged))

        return decode

    return build


def _estimate(found, columns: int) -> tuple[np.ndarray, bool]:
    """A decoder function's result as bits over all columns and whether it
    converged."""
    if (isinstance(found, tuple) and len(found) == 2 and
            isinstance(found[1], (bool, np.bool_)) and np.ndim(found[0]) == 1):
        estimate, converged = found
    else:
        estimate, converged = found, True
    estimate = np.asarray(estimate)
    if estimate.shape != (columns,):
        raise ValueError("a decoder must return an estimate over all columns "
                         "of its window")
    if estimate.dtype.kind == "f":
        return (estimate > 0.5).astype(np.uint8), bool(converged)
    if estimate.dtype.kind in "biu" and np.isin(estimate, (0, 1)).all():
        return estimate.astype(np.uint8), bool(converged)
    raise ValueError("a decoder must return bits, or floats that are "
                     "thresholded at 0.5")


def _bits(values, count: int, what: str) -> np.ndarray:
    values = np.asarray(values)
    if values.shape != (count,):
        raise ValueError(f"expected {count} {what}, not {values.shape}")
    if not np.isin(values, (0, 1)).all():
        raise ValueError(f"the {what} must each be 0 or 1")
    return values.astype(np.uint8)


class _ErrorRateVec:
    """The default of ``pass_probabilities``, told apart from a value."""

    def __repr__(self):
        return "'error_rate_vec'"


_ERROR_RATE_VEC = _ErrorRateVec()


class WindowTaskGraph:
    """The tasks that decode a program with the windows of a registry.

    ``decoder`` is the name of a cudaq-qec decoder, created per window with
    ``get_decoder(name, H, **decoder_args)``, or a function ``(H,
    probabilities)`` that returns a function from a syndrome to an estimate
    over all columns. The estimate is bits, or floats that are thresholded
    at 0.5, optionally followed by whether the decoder converged, as a pair
    ``(estimate, converged)`` with ``converged`` a ``bool``.

    A named decoder is also given the probabilities of the window's columns,
    as a list under the keyword ``pass_probabilities``, which is
    ``"error_rate_vec"`` unless given; ``None`` passes them not at all. A
    decoder function is given them itself, so ``pass_probabilities`` and
    ``decoder_args`` apply only to a named decoder, and ``TypeError`` is
    raised if they are given with a function.

    A decoder is set up once per window and shared by all placements of that
    window. The tasks are run one at a time, in order, so a decoder need not
    be thread-safe.

    If a named decoder raises because no matching explains the syndrome (a
    ``ValueError`` or ``RuntimeError`` whose message contains ``No perfect
    matching``), the window commits nothing and the outcome reports it as
    not explained; any other exception propagates. If a decoder returns an
    estimate but reports that it did not converge, or the estimate does not
    reproduce the syndrome, the estimate is still committed and the window
    is reported as not explained.

    ``depends`` has, per placed window, the placed windows whose deltas it
    adds (see :func:`dependencies`), and ``layers`` groups the placed
    windows: those of one layer need nothing of each other. ``unsettled``
    are the program detectors that no placed window settles (see
    :func:`unsettled`). With ``zero_residual``, which is the default, a
    registry that leaves any is refused with ``ValueError``; windows that
    are decoded without waiting for each other leave them where they
    overlap, and ``zero_residual=False`` accepts that.
    """

    def __init__(self,
                 registry: WindowRegistry,
                 decoder,
                 *,
                 zero_residual: bool = True,
                 pass_probabilities: str | None = _ERROR_RATE_VEC,
                 **decoder_args):
        if isinstance(decoder, str):
            keyword = ("error_rate_vec" if pass_probabilities is _ERROR_RATE_VEC
                       else pass_probabilities)
            if keyword is not None and not isinstance(keyword, str):
                raise TypeError("pass_probabilities must be a keyword name "
                                "or None")
            if keyword in decoder_args:
                raise TypeError(f"{keyword!r} is given as a decoder argument "
                                "and as the probabilities of the windows; "
                                "pass pass_probabilities=None to give it "
                                "yourself")
        elif callable(decoder):
            if decoder_args or pass_probabilities is not _ERROR_RATE_VEC:
                raise TypeError("pass_probabilities and decoder arguments "
                                "apply only to a named decoder; a decoder "
                                "function is given the probabilities itself")
        else:
            raise TypeError("decoder must be the name of a cudaq-qec decoder "
                            "or a function")
        self.registry = registry
        self.depends = dependencies(registry)
        self.unsettled = unsettled(registry)
        if zero_residual and len(self.unsettled):
            raise ValueError(
                f"no placed window settles detector {self.unsettled[0]} (a "
                "window must read it and commit every one of its columns "
                "that flips it); pass zero_residual=False to accept windows "
                "that leave a residual")
        self._decoders = {}
        for placed in registry.placed:
            if placed.window in self._decoders:
                continue
            window = registry.windows[placed.window]
            if isinstance(decoder, str):
                arguments = dict(decoder_args)
                if keyword is not None:
                    arguments[keyword] = window.priors.tolist()
                build = _named_decoder(decoder, arguments)
            else:
                build = decoder
            self._decoders[placed.window] = build(window.checks, window.priors)

        # The tasks of the program, then those of each placed window, in an
        # order in which each task follows its inputs. With a detector map
        # per window, each placed window has its own detect task.
        local = registry.detector_maps is not None
        self.tasks: list[Task] = [] if local else [Task("detect", None, ())]
        self.tasks.append(Task("readout", None, ()))
        read = np.zeros(registry.detector_count, dtype=bool)
        for placed in registry.placed:
            read[placed.detectors] = True
        self._unread = np.flatnonzero(~read)
        self.layers: list[tuple[int, ...]] = _layers(self.depends)
        handoff = {}
        for layer in self.layers:
            for index in layer:
                if local:
                    self.tasks.append(Task("detect", index, ()))
                first = len(self.tasks)
                self.tasks += [
                    Task("decode", index, (first - 1 if local else 0, *sorted(
                        handoff[other] for other in self.depends[index]))),
                    Task("commit", index, (first,)),
                    Task("handoff", index, (first + 1,)),
                ]
                handoff[index] = first + 2

    def run(self, measurements) -> Outcome:
        """Decode one shot from the measurements of the program, each 0 or
        1."""
        if (self.registry.detector_map is None and
                self.registry.detector_maps is None):
            raise ValueError("the registry has no measurement maps; give "
                             "detector values to run_detectors")
        return self._run(
            _bits(measurements, self.registry.measurement_count,
                  "measurements"), None)

    def run_detectors(self, detectors) -> Outcome:
        """Decode one shot from the detector values of the program, each 0
        or 1, without the measurement maps. The raw observable values are
        then not known and are reported as zero."""
        return self._run(
            None,
            _bits(detectors, self.registry.detector_count, "detector values"))

    def run_batch(self, measurements) -> list[Outcome]:
        """Decode several shots, one row of measurements each."""
        return [self.run(shot) for shot in np.atleast_2d(measurements)]

    def _run(self, stream, values) -> Outcome:
        registry = self.registry
        flips = np.zeros(registry.observable_count, dtype=np.uint8)
        raw = np.zeros(registry.observable_count, dtype=np.uint8)
        detectors = values
        if stream is not None and registry.detector_maps is not None:
            # Assembled from the placed windows; a detector that none of
            # them reads is taken from the program's map.
            detectors = np.zeros(registry.detector_count, dtype=np.uint8)
            if len(self._unread) and registry.detector_map is not None:
                detectors[self._unread] = registry.detector_map(stream)[
                    self._unread]
        deltas = np.zeros(registry.detector_count, dtype=np.uint8)
        explained = np.ones(len(registry.placed), dtype=bool)
        results = [None] * len(self.tasks)
        for index, task in enumerate(self.tasks):
            if task.kind == "detect" and task.placed is None:
                if stream is not None:
                    detectors = registry.detector_map(stream)
                results[index] = detectors
                continue
            if task.kind == "readout":
                if stream is not None and registry.observable_map is not None:
                    raw = registry.observable_map(stream)
                continue
            placed = registry.placed[task.placed]
            window = registry.windows[placed.window]
            if task.kind == "detect":
                # The rows of this placed window, from its measurements.
                if stream is None:
                    results[index] = values[placed.detectors]
                else:
                    results[index] = registry.detector_maps[placed.window](
                        stream[placed.measurements])
                    detectors[placed.detectors] = results[index]
            elif task.kind == "decode":
                found = results[task.inputs[0]]
                if self.tasks[task.inputs[0]].placed is None:
                    found = found[placed.detectors]
                syndrome = found.copy()
                for sender in task.inputs[1:]:
                    syndrome ^= results[sender][placed.detectors]
                estimate, converged = _estimate(
                    self._decoders[placed.window](syndrome), window.columns)
                explained[task.placed] = converged and np.array_equal(
                    (window.checks @ estimate) % 2, syndrome)
                results[index] = estimate
            elif task.kind == "commit":
                kept = results[task.inputs[0]][:window.committed]
                flips ^= ((placed.observables @ ((window.logical @ kept) % 2)) %
                          2).astype(np.uint8)
                results[index] = kept
            else:
                kept = results[task.inputs[0]]
                delta = np.zeros(registry.detector_count, dtype=np.uint8)
                delta[placed.detectors] = (
                    window.checks[:, :window.committed] @ kept) % 2
                deltas ^= delta
                results[index] = delta
        return Outcome(flips, raw, detectors, detectors ^ deltas, explained)


def topology_from_registry(registry: WindowRegistry,
                           decoder: str,
                           *,
                           zero_residual: bool = True,
                           verify_residual: str | None = None,
                           **decoder_args):
    """The registry as nodes and edges of a ``DecodingTaskGraph``.

    Each placed window is a node of kind ``decode_window`` that holds the
    window, the measurements each of its rows is the parity of, and, per
    placed window it waits for (see :func:`dependencies`), which of its
    rows each row of that window is. The node decodes with the cudaq-qec
    decoder named ``decoder``, built from the window's checks and priors
    with ``decoder_args``. Its ``delta`` output feeds the windows that wait
    for it, and an ``xor`` node adds up what all of them commit, which is
    the graph's output: the predicted flips of the program's observables.
    ``verify_residual`` is the node parameter of that name; with ``"fail"``
    a window whose estimate does not reproduce its syndrome raises.

    Raises ``ValueError`` as :class:`WindowTaskGraph` does for a registry
    that leaves a detector unsettled, unless ``zero_residual`` is false, and
    if the registry has no measurement map for the program's detectors.
    Returns ``(nodes, edges)`` for ``DecodingTaskGraph.from_topology``.
    """
    import cudaq_qec as qec

    if registry.detector_map is None:
        raise ValueError("the registry has no measurement map for the "
                         "program's detectors")
    if not registry.placed:
        raise ValueError("the registry places no window")
    depends = dependencies(registry)
    left = unsettled(registry)
    if zero_residual and len(left):
        raise ValueError(
            f"no placed window settles detector {left[0]} (a window must "
            "read it and commit every one of its columns that flips it); "
            "pass zero_residual=False to accept windows that leave a "
            "residual")

    def edge(start, output, end, port):
        made = qec.task_graph_edge()
        made.from_node, made.from_output = start, output
        made.to_node, made.to_input = end, port
        return made

    nodes, edges, names = [], [], {}
    order = [index for layer in _layers(depends) for index in layer]
    for index in order:
        placed = registry.placed[index]
        window = registry.windows[placed.window]
        senders = sorted(depends[index])
        row_of = {
            detector: row
            for row, detector in enumerate(placed.detectors.tolist())
        }
        held = qec.PlacedWindowConfig()
        held.checks = [np.flatnonzero(row).tolist() for row in window.checks]
        held.priors = window.priors.tolist()
        held.committed = window.committed
        flips = (placed.observables @ window.logical) % 2
        held.observables = [np.flatnonzero(row).tolist() for row in flips]
        parities = [
            registry.detector_map.row(detector)
            for detector in placed.detectors.tolist()
        ]
        held.measurements = [found.tolist() for found, _ in parities]
        held.constants = [int(constant) for _, constant in parities]
        held.receives = [[
            row_of.get(detector, -1)
            for detector in registry.placed[sender].detectors.tolist()
        ]
                         for sender in senders]
        node = qec.TaskGraphNodeConfig()
        node.id = names[index] = f"placed_{index}"
        node.kind = "decode_window"
        node.placed_window = held
        node.decoder_type = decoder
        node.params = dict(decoder_args)
        params = {"num_receives": len(senders)}
        if verify_residual is not None:
            params["verify_residual"] = verify_residual
        node.node_params = params
        nodes.append(node)
        edges.append(edge("measurements", "output", node.id, "input"))
        for port, sender in enumerate(senders):
            edges.append(
                edge(names[sender], "delta", node.id, f"receive_{port}"))
    if len(nodes) == 1:
        edges.append(edge(nodes[0].id, "output", "output", "input"))
        return nodes, edges
    total = qec.TaskGraphNodeConfig()
    total.id = "flips"
    total.kind = "xor"
    total.node_params = {"num_inputs": len(order)}
    for port, index in enumerate(order):
        edges.append(edge(names[index], "output", total.id, f"in_{port}"))
    edges.append(edge(total.id, "output", "output", "input"))
    return nodes + [total], edges


def task_graph_from_registry(registry: WindowRegistry, decoder: str, **options):
    """A ``DecodingTaskGraph`` that decodes complete shots with the placed
    windows of ``registry``; see :func:`topology_from_registry` for the
    arguments. ``graph.run(measurements)`` returns the predicted flips of
    the program's observables, as :attr:`Outcome.flips` has them. The graph
    takes a whole shot at a time and does not stream.
    """
    import cudaq_qec as qec

    nodes, edges = topology_from_registry(registry, decoder, **options)
    return qec.DecodingTaskGraph.from_topology(nodes, edges)
