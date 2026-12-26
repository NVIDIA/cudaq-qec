#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate CUDA-Q QEC decoder configuration YAML files offline.

Checks ``multi_decoder_config`` YAML documents -- the files the decoding
server loads -- against the JSON Schema that CUDA-Q QEC exports
(``cudaq_qec.decoder_config_json_schema()``). No GPU is needed and no decoder
is loaded. The only dependencies are ``pyyaml`` and ``jsonschema``;
``cudaq_qec`` itself is needed only to produce the schema file::

    pip install pyyaml jsonschema
    python3 validate_decoder_config.py --schema decoder_config.schema.json a.yml b.yml

On a machine where ``cudaq_qec`` is installed the ``--schema`` argument may
be omitted (the schema is generated from the installed package), and
``--export-schema OUT.json`` writes that schema out for machines that do not
have the package. A decoding-server installation that has the CUDA-Q QEC
libraries but not the Python package exports its own schema with
``--lib-dir /path/to/lib`` (the directory holding
``libcudaq-qec-realtime-decoding.so`` and the ``decoder-plugins`` folder):
the libraries are loaded through ``ctypes`` and the schema then lists exactly
the decoder plugins that installation has.

Exit status is 0 when every file validates, 1 when at least one does not,
and 2 for a usage or schema error.

What is checked: key names and their placement, value types, which model
form a decoder entry uses (flat ``H_sparse``/``O_sparse``/``D_sparse``
matrices, ``dem_chunks``, or ``stim_dem``/``stim_dem_path``), the parameter names of each
decoder type, and the cross-field rules the server applies while parsing
(required fields per form, ``H_sparse``/``D_sparse`` row counts against
``syndrome_size``, matrix entries below ``block_size``, fields a form
derives and therefore forbids, and the ``dem_chunks`` connection graph and
the seam widths each connection joins). What cannot be checked here: the
per-decoder ``validate`` hooks, the DEM-chunk seam checks made when the
chunks are built, and anything that needs the constructed decoder. Those
run only when the server loads the configuration, so a file that passes
here may still be rejected at load.

Task-graph configurations (a decoder entry with a ``task_graph`` block) are
reported as invalid unless ``--allow-task-graph`` is given.

Scalars are read the way the server's LLVM YAML parser reads them, which is
not how PyYAML reads them by default. The server takes every scalar as raw
text and converts it according to the type of the field it lands in, so
quoting does not matter (``'3'`` is a valid integer, ``yes`` in a string
field is the string ``yes``), integers accept ``0x``/``0b``/``0o`` prefixes
and a leading ``0`` for octal but no sign ``+`` and no ``_``, floats accept
anything ``strtod`` accepts (``6e-05``, ``1.``, ``inf``, hex floats) but not
``_`` or YAML's ``.inf``, and booleans are exactly LLVM's set
(``y yes true on`` / ``n no false off`` in their usual capitalisations, not
``1``/``0``). A plain empty value or ``~`` is an empty sequence for a list
field and an error for a number or boolean; ``~`` in a string field is the
text ``~``. Tags (``!!int``, ``!foo``) are ignored. Duplicate mapping keys
and YAML anchors/aliases are rejected; only the first document of a stream
is read.
This script loads every scalar as text and applies those rules while
checking the schema, so its verdicts match the server's for scalars.
"""

import argparse
import copy
import json
import os
import re
import sys

try:
    import jsonschema
    import yaml
except ImportError as exc:  # pragma: no cover - exercised by hand
    sys.stderr.write(f"{exc.name} is not installed; run: "
                     "pip install pyyaml jsonschema\n")
    sys.exit(2)

# --- YAML loading: raw scalars, no duplicates, no aliases -------------------


class EmptyScalar(str):
    """A plain (unquoted) empty value: ``key:`` with nothing after it.

    llvm::yaml reads it as an empty sequence for a sequence field, as an
    empty mapping for an optional mapping with a default (``transport``),
    and rejects it for a scalar or required mapping field. A quoted empty
    string is an ordinary string and is not marked.
    """


class PlainNull(str):
    """A plain ``~``, ``null``, ``Null`` or ``NULL``.

    llvm::yaml reads it as an empty sequence for a sequence field and as the
    literal text for a string field; numbers, booleans and mappings reject it.
    """


_PLAIN_NULLS = {"~", "null", "Null", "NULL"}


class RawLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` that mirrors the server's structural rules.

    Every scalar stays a string whatever its spelling or tag (the server
    types scalars by the field they land in, see ``LlvmScalars``, and ignores
    tags), duplicate mapping keys are an error, and anchors/aliases are an
    error.
    """

    def compose_node(self, parent, index):
        if self.check_event(yaml.events.AliasEvent):
            event = self.peek_event()
            raise yaml.constructor.ConstructorError(
                None, None, "YAML aliases are not supported by the decoder "
                "configuration parser", event.start_mark)
        return super().compose_node(parent, index)

    def construct_object(self, node, deep=False):
        # Build by node kind only; resolvers and tags (``!!int``, ``!foo``)
        # do not take part, exactly like llvm::yaml.
        if isinstance(node, yaml.ScalarNode):
            if node.style is None:  # plain scalar
                if node.value == "":
                    return EmptyScalar("")
                if node.value in _PLAIN_NULLS:
                    return PlainNull(node.value)
            return node.value
        if isinstance(node, yaml.SequenceNode):
            return [self.construct_object(child, True) for child in node.value]
        mapping = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, True)
            if not isinstance(key, str):
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping", node.start_mark,
                    "mapping keys must be scalars", key_node.start_mark)
            if key in mapping:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping", node.start_mark,
                    f"duplicated mapping key '{key}'", key_node.start_mark)
            mapping[key] = self.construct_object(value_node, True)
        return mapping


_DIRECTIVE = re.compile(r"^%(\S+)")


def load_yaml(text):
    """Parse ``text`` with ``RawLoader``: scalars are strings.

    Like ``llvm::yaml::Input``, only the first document of a stream is read;
    anything after a ``---`` separator is ignored. An unknown directive
    (``%FOO``) is an error, as on the server; PyYAML would ignore it.
    """
    for line in text.splitlines():
        if line.startswith("---") or line.startswith("..."):
            break
        match = _DIRECTIVE.match(line)
        if match and match.group(1) not in ("YAML", "TAG"):
            raise yaml.YAMLError(f"unknown directive '%{match.group(1)}'")
    return next(yaml.load_all(text, Loader=RawLoader), None)


# --- scalar conversion rules of the server (LLVM YAML ScalarTraits) --------


class LlvmScalars:
    """Convert raw scalar text like ``llvm::yaml`` does, or return ``None``."""

    TRUE = {
        "y", "Y", "yes", "Yes", "YES", "true", "True", "TRUE", "on", "On", "ON"
    }
    FALSE = {
        "n", "N", "no", "No", "NO", "false", "False", "FALSE", "off", "Off",
        "OFF"
    }

    # What strtod consumes in full: decimal, hex float, inf/infinity, nan.
    _FLOAT = re.compile(
        r"""^[+-]?(?:
              (?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?
            | 0[xX](?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)(?:[pP][+-]?[0-9]+)?
            | inf(?:inity)?
            | nan
            )$""", re.X | re.I)

    @classmethod
    def boolean(cls, text):
        if isinstance(text, bool):
            return text
        if not isinstance(text, str):
            return None
        if text in cls.TRUE:
            return True
        if text in cls.FALSE:
            return False
        return None

    @classmethod
    def integer(cls, text):
        """``StringRef::getAsInteger(0)``: auto radix, ``-`` but no ``+``."""
        if isinstance(text, bool):
            return None
        if isinstance(text, int):
            return text
        if not isinstance(text, str):
            return None
        negative = text.startswith("-")
        digits = text[1:] if negative else text
        radix = 10
        if digits[:2] in ("0x", "0X"):
            digits, radix = digits[2:], 16
        elif digits[:2] in ("0b", "0B"):
            digits, radix = digits[2:], 2
        elif digits.startswith("0o"):
            digits, radix = digits[2:], 8
        elif len(digits) > 1 and digits[0] == "0" and digits[1].isdigit():
            digits, radix = digits[1:], 8
        if not digits or not re.fullmatch(r"[0-9a-fA-F]+", digits):
            return None
        try:
            value = int(digits, radix)
        except ValueError:
            return None
        value = -value if negative else value
        # Widest C++ targets are 64-bit; anything beyond overflows there.
        if value > 2**64 - 1 or value < -2**63:
            return None
        return value

    @classmethod
    def number(cls, text):
        """``StringRef::getAsDouble``: strtod that must consume everything."""
        if isinstance(text, bool):
            return None
        if isinstance(text, (int, float)):
            return text
        if not isinstance(text, str) or isinstance(text, EmptyScalar):
            return None
        if text == "":
            return 0.0
        if not cls._FLOAT.match(text):
            return None
        try:
            return float.fromhex(text) if "x" in text.lower() else float(text)
        except ValueError:
            return None


def _is_empty_sequence_scalar(value):
    return isinstance(value, (EmptyScalar, PlainNull))


def _type_checker():
    base = jsonschema.Draft202012Validator.TYPE_CHECKER
    return base.redefine_many({
        "integer":
            lambda _, v: LlvmScalars.integer(v) is not None,
        "number":
            lambda _, v: LlvmScalars.number(v) is not None,
        "boolean":
            lambda _, v: LlvmScalars.boolean(v) is not None,
        # ``key:`` and ``key: ~`` are empty sequences to llvm::yaml.
        "array":
            lambda _, v: isinstance(v, list) or _is_empty_sequence_scalar(v),
        # ``key:`` with nothing after it is an error for a string field.
        "string":
            lambda _, v: isinstance(v, str) and not isinstance(v, EmptyScalar),
    })


def _bound(keyword, compare, describe):
    lower = keyword in ("minimum", "exclusiveMinimum")

    def check(validator, limit, instance, schema):
        if not isinstance(instance,
                          (str, int, float)) or isinstance(instance, bool):
            return
        if lower and isinstance(
                instance, str) and instance.startswith("-") and limit >= 0:
            # The field is unsigned on the server; its parser rejects the
            # sign outright, even for -0.
            yield jsonschema.ValidationError(
                f"{instance!r} is negative but the field is unsigned")
            return
        value = LlvmScalars.integer(instance)
        if value is None:
            value = LlvmScalars.number(instance)
        if value is None:
            return  # The type check reports it.
        if not compare(value, limit):
            yield jsonschema.ValidationError(
                f"{instance!r} is {describe} {limit}")

    return check


def _lists_only(keyword):
    """Run a list keyword only on real lists: a null-ish scalar standing in
    for an empty sequence has no items to check."""
    original = jsonschema.Draft202012Validator.VALIDATORS[keyword]

    def check(validator, value, instance, schema):
        if isinstance(instance, list):
            yield from original(validator, value, instance, schema)

    return check


def _validator_class():
    return jsonschema.validators.extend(
        jsonschema.Draft202012Validator,
        validators={
            "items":
                _lists_only("items"),
            "prefixItems":
                _lists_only("prefixItems"),
            "contains":
                _lists_only("contains"),
            "minItems":
                _lists_only("minItems"),
            "maxItems":
                _lists_only("maxItems"),
            "uniqueItems":
                _lists_only("uniqueItems"),
            "minimum":
                _bound("minimum", lambda v, m: v >= m,
                       "less than the minimum of"),
            "maximum":
                _bound("maximum", lambda v, m: v <= m,
                       "greater than the maximum of"),
            "exclusiveMinimum":
                _bound("exclusiveMinimum", lambda v, m: v > m,
                       "less than or equal to the minimum of"),
            "exclusiveMaximum":
                _bound("exclusiveMaximum", lambda v, m: v < m,
                       "greater than or equal to the maximum of"),
        },
        type_checker=_type_checker())


def make_validator(schema):
    """A jsonschema validator for ``schema`` with the server's scalar rules."""
    cls = _validator_class()
    cls.check_schema(schema)
    return cls(schema)


# --- schema handling ----------------------------------------------------------


def schema_from_installed_package():
    """Return the schema exported by the installed ``cudaq_qec`` package."""
    import cudaq_qec  # Only needed on the machine that produces the schema.
    return json.loads(cudaq_qec.decoder_config_json_schema())


_REALTIME_DECODING_LIBRARY = "libcudaq-qec-realtime-decoding.so"
_SCHEMA_C_SYMBOL = "cudaq_qec_decoder_config_json_schema"


def schema_from_library_dir(lib_dir):
    """Return the schema of the installation whose libraries sit in ``lib_dir``.

    Loads ``libcudaq-qec-realtime-decoding.so`` with ``ctypes``; it pulls in
    the decoder library, whose initialiser loads the ``decoder-plugins``
    directory next to it, so the schema reflects the plugins that
    installation has. No Python package is needed.
    """
    import ctypes
    path = os.path.join(lib_dir, _REALTIME_DECODING_LIBRARY)
    if not os.path.exists(path):
        raise RuntimeError(f"{path} not found; --lib-dir must name the "
                           "directory that holds the CUDA-Q QEC libraries")
    try:
        library = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    except OSError as exc:
        raise RuntimeError(f"cannot load {path}: {exc} (dependent libraries "
                           "are looked up next to it and on LD_LIBRARY_PATH)")
    try:
        export = getattr(library, _SCHEMA_C_SYMBOL)
    except AttributeError:
        raise RuntimeError(f"{path} has no {_SCHEMA_C_SYMBOL}; the library "
                           "predates the schema export, use a newer release")
    export.restype = ctypes.c_char_p
    export.argtypes = []
    return json.loads(export().decode("utf-8"))


def forbid_task_graph(schema):
    """Return a copy of ``schema`` in which ``task_graph`` is not a known key.

    ``decoder_config`` sets ``additionalProperties: false``, so dropping the
    property makes any ``task_graph`` block an unexpected key.
    """
    schema = copy.deepcopy(schema)
    schema.get("$defs", {}).get("decoder_config",
                                {}).get("properties",
                                        {}).pop("task_graph", None)
    return schema


def known_decoder_types(schema):
    """Decoder ``type`` names whose parameters the schema describes."""
    return set(schema.get("$defs", {}).get("decoder_params", {}))


# --- document checks ----------------------------------------------------------


def task_graph_locations(doc):
    """Yield the document paths of decoder entries that use a task graph."""
    decoders = doc.get("decoders") if isinstance(doc, dict) else None
    if not isinstance(decoders, list):
        return
    for index, decoder in enumerate(decoders):
        if isinstance(decoder, dict) and "task_graph" in decoder:
            yield f"decoders/{index}"


def unknown_type_locations(doc, known_types):
    """Yield ``(path, type)`` for decoders whose type the schema does not know.

    The server rejects a ``decoder_custom_args`` section, even an empty one,
    for a type with no registered parameter schema; jsonschema would report
    that by dumping the whole args mapping. Decoders without the section are
    left to the schema.
    """
    decoders = doc.get("decoders") if isinstance(doc, dict) else None
    if not isinstance(decoders, list):
        return
    for index, decoder in enumerate(decoders):
        if not isinstance(decoder, dict):
            continue
        type_name = decoder.get("type")
        if (isinstance(type_name, str) and type_name not in known_types and
                "decoder_custom_args" in decoder):
            yield f"decoders/{index}", type_name


# --- the server's parse-time cross-field checks -----------------------------
#
# llvm::yaml's MappingTraits<decoder_config> runs these right after reading a
# decoder entry, so they are part of parsing and the offline validator applies
# them too. They are a transcription of that code and use its wording. Only
# the per-decoder validate hooks and the checks that need the constructed
# decoder (D row count against a Stim model, seams of built DEM chunks) stay
# server-only.


def _ints(value):
    if not isinstance(value, list):
        return []
    out = [LlvmScalars.integer(v) for v in value]
    return [] if any(v is None for v in out) else out


# kMaxSyndromeMappingRows in decoder_rpc_limits.h; the parser refuses ids at
# or above it.
_MAX_SYNDROME_MAPPING_ROWS = 16


def _is_int_list(value):
    return isinstance(value, list) and all(
        LlvmScalars.integer(v) is not None for v in value)


def _args_rates(args, path="decoder_custom_args"):
    """Every ``error_rate_vec`` in ``args`` and the parameter sections nested
    in it, as ``(path, value)`` pairs in document order.

    The parser takes rates from any section a registered schema nests (a
    subschema or a discriminated parameter, such as ``sliding_window``'s
    ``inner_decoder_params``) and moves them to the decoder. In arguments
    that passed the schema every mapping is such a section, since no other
    parameter kind holds one.
    """
    found = []
    if not isinstance(args, dict):
        return found
    for key, value in args.items():
        if key == "error_rate_vec":
            found.append((f"{path}.{key}", value))
        elif isinstance(value, dict):
            found.extend(_args_rates(value, f"{path}.{key}"))
    return found


def _number_list(value):
    if _is_empty_sequence_scalar(value):
        return []
    if not isinstance(value, list):
        return None
    out = [LlvmScalars.number(v) for v in value]
    return None if any(v is None for v in out) else out


def dem_chunks_checks(chunks, who, where):
    """The dem_chunks structure and dem_chunks_spec::validate(), as the parser
    applies them. The exported schema types seam/connections/phases loosely,
    so the shapes are checked here."""
    problems = []

    def fail(message):
        problems.append((where, message))
        return problems

    if isinstance(chunks, str) and not isinstance(chunks, EmptyScalar):
        # A name of a data_artifacts entry; the schema decides whether that
        # form is allowed, nothing structural to check here.
        return problems
    if not isinstance(chunks, dict):
        return fail(f"{who}: dem_chunks must be a mapping")

    def check_endpoint_mapping(value, label):
        if not isinstance(value, dict):
            return f"{who}: dem_chunks.{label} must be a mapping with from and to"
        unknown = set(value) - {"from", "to"}
        if unknown:
            return (f"{who}: unknown key '{sorted(unknown)[0]}' in "
                    f"dem_chunks.{label}")
        for key in ("from", "to"):
            if key not in value:
                return f"{who}: dem_chunks.{label} is missing '{key}'"
            if not isinstance(value[key], str):
                return f"{who}: dem_chunks.{label}.{key} must be a name"
        return None

    message = check_endpoint_mapping(chunks.get("seam"), "seam")
    if message:
        return fail(message)
    connections = chunks.get("connections")
    if not isinstance(connections, list):
        return fail(f"{who}: dem_chunks.connections must be a list")
    for index, conn in enumerate(connections):
        message = check_endpoint_mapping(conn, f"connections[{index}]")
        if message:
            return fail(message)
    if not connections:
        return fail(f"Invalid dem_chunks for {who}: dem_chunks_spec: "
                    "connections must not be empty")

    phases = chunks.get("phases")
    if not isinstance(phases, list):
        return fail(f"{who}: dem_chunks.phases must be a list")
    if not phases:
        return fail(f"Invalid dem_chunks for {who}: dem_chunks_spec: phases "
                    "must not be empty")
    spec_keys = {
        "num_faults", "H_sparse", "seam_specs", "O_sparse", "error_rates",
        "D_sparse", "num_measurements"
    }
    for index, phase in enumerate(phases):
        label = f"dem_chunks.phases[{index}]"
        if not isinstance(phase, dict):
            return fail(f"{who}: {label} must be a mapping with name and spec")
        unknown = set(phase) - {"name", "spec"}
        if unknown:
            return fail(f"{who}: unknown key '{sorted(unknown)[0]}' in {label}")
        if "name" not in phase or "spec" not in phase:
            return fail(f"{who}: {label} needs both name and spec")
        if not isinstance(phase["name"], str) or isinstance(
                phase["name"], EmptyScalar):
            return fail(f"{who}: {label}.name must be a name")
        name = phase["name"]
        spec = phase["spec"]
        if not isinstance(spec, dict):
            return fail(f"{who}: {label}.spec must be a mapping")
        unknown = set(spec) - spec_keys
        if unknown:
            return fail(f"{who}: unknown key '{sorted(unknown)[0]}' in "
                        f"{label}.spec")
        for key in ("num_faults", "error_rates"):
            if key not in spec:
                return fail(f"{who}: {label}.spec is missing '{key}'")
        num_faults = LlvmScalars.integer(spec["num_faults"])
        if num_faults is None or num_faults < 0:
            return fail(f"{who}: {label}.spec.num_faults must be an unsigned "
                        "integer")
        if num_faults == 0:
            return fail(f"Invalid dem_chunks for {who}: dem_chunks.{name}."
                        "num_faults must be positive")
        rates = _number_list(spec["error_rates"])
        if rates is None:
            return fail(f"{who}: {label}.spec.error_rates must be a list of "
                        "numbers")
        if len(rates) != num_faults:
            return fail(f"Invalid dem_chunks for {who}: dem_chunks.{name}."
                        f"error_rates has {len(rates)} entries but "
                        f"num_faults={num_faults}")
        for r_index, rate in enumerate(rates):
            if not 0.0 <= rate <= 1.0:
                return fail(f"Invalid dem_chunks for {who}: dem_chunks.{name}."
                            f"error_rates[{r_index}] out of [0,1]")
        for key in ("H_sparse", "O_sparse", "D_sparse"):
            if key in spec and not _is_int_list(spec[key]):
                return fail(f"{who}: {label}.spec.{key} must be a list of "
                            "integers")
    # Every connection endpoint must name a phase that has a spec.
    names = {phase["name"] for phase in phases}
    for conn in connections:
        for key in ("from", "to"):
            if conn[key] not in names:
                return fail(f"Invalid dem_chunks for {who}: dem_chunks_spec: "
                            f"a connection names phase '{conn[key]}', which "
                            "has no spec")
    message = _connection_problem(chunks["seam"], connections, phases)
    if message:
        return fail(f"Invalid dem_chunks for {who}: dem_chunks_spec: {message}")
    return problems


def _reachable(seeds, adjacent):
    """The phases reachable from ``seeds`` along ``adjacent``."""
    seen = set(seeds)
    queue = list(seeds)
    while queue:
        for name in adjacent[queue.pop()]:
            if name not in seen:
                seen.add(name)
                queue.append(name)
    return seen


def _seam_rows(spec, seam):
    """seam_rows() in extended_dem.cpp: the rows a phase puts in seam
    ``seam``. Shorthand H_sparse rows fill every seam, else the seam's own
    rows count; 0 without either."""
    entries = spec.get("seam_specs")
    if not isinstance(entries, list) or not entries:
        return _ints(spec.get("H_sparse")).count(-1)
    for entry in entries:
        if isinstance(entry, dict) and entry.get("name") == seam:
            inner = entry.get("spec")
            if isinstance(inner, dict):
                return _ints(inner.get("H_sparse")).count(-1)
    return 0


def _connection_problem(seam, connections, phases):
    """validate_connections() in extended_dem.cpp, on connections whose
    phases all have specs: the connection shape, read from the connections
    directly, then the seam bands each connection joins. Returns the
    message of the first violation, or None."""
    order = []  # phases by first mention, as the server indexes them
    succ, pred = {}, {}  # non-self successors and predecessors
    listed = set()
    for conn in connections:
        edge = (conn["from"], conn["to"])
        if edge in listed:
            return f"connection '{edge[0]}' -> '{edge[1]}' is listed twice"
        listed.add(edge)
        for name in edge:
            if name not in succ:
                order.append(name)
                succ[name], pred[name] = [], []
        if edge[0] != edge[1]:
            succ[edge[0]].append(edge[1])
            pred[edge[1]].append(edge[0])

    starts = [name for name in order if not pred[name]]
    terminals = [name for name in order if not succ[name]]
    if not starts:
        return (f"no start phase; every phase, '{order[0]}' included, is "
                "entered from another phase")
    if len(starts) > 1:
        return (f"phases '{starts[0]}' and '{starts[1]}' are both start "
                "phases (entered from no other phase); a shot has one")
    if not terminals:
        return (f"no terminal phase; every phase, '{order[0]}' included, "
                "leads to another phase")
    reached = _reachable(starts, succ)
    ending = _reachable(terminals, pred)
    for name in order:
        if name not in reached:
            return (f"phase '{name}' is not reachable from start phase "
                    f"'{starts[0]}'")
    for name in order:
        if name not in ending:
            return (f"phase '{name}' cannot reach a terminal phase, so a "
                    "shot that enters it never ends")

    specs = {}
    for phase in phases:
        specs.setdefault(phase["name"], phase["spec"])
    for conn in connections:
        width_from = _seam_rows(specs[conn["from"]], seam["from"])
        width_to = _seam_rows(specs[conn["to"]], seam["to"])
        if width_from and width_to and width_from != width_to:
            return (f"connection '{conn['from']}' -> '{conn['to']}': seam "
                    f"width mismatch ({width_from} vs {width_to})")
    return None


def syndrome_mapping_checks(rows, where):
    """multi_decoder_config::validate_syndrome_mapping(), run by the parser."""
    problems = []
    if not isinstance(rows, list):
        return problems  # The schema reports the type.
    seen = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        row_id = LlvmScalars.integer(row.get("id"))
        row_type = row.get("type", "bulk")
        if row_type not in ("bulk", "final"):
            problems.append(
                (f"{where}/{index}", f"syndrome_mapping row {row_id} "
                 f"has type \"{row_type}\", but the only round "
                 "shapes are \"bulk\" and \"final\"."))
            return problems
        if row_id is None:
            continue
        if row_id in seen:
            problems.append((f"{where}/{index}",
                             f"Duplicate syndrome_mapping id {row_id}."))
            return problems
        seen.add(row_id)
        if row_id >= _MAX_SYNDROME_MAPPING_ROWS:
            problems.append(
                (f"{where}/{index}", f"syndrome_mapping id {row_id} "
                 "is out of range; ids must be below "
                 f"{_MAX_SYNDROME_MAPPING_ROWS}."))
            return problems
    return problems


def input_integrity_checks(doc):
    """multi_decoder_config::validate_input_integrity(), run by the parser."""
    rows = doc.get("syndrome_mapping")
    has_final = isinstance(rows, list) and any(
        isinstance(row, dict) and row.get("type") == "final" for row in rows)
    for index, decoder in enumerate(doc["decoders"]):
        if not isinstance(decoder, dict):
            continue
        where = f"decoders/{index}"
        who = f"decoder {decoder.get('id', '?')}"
        counter = LlvmScalars.boolean(decoder.get("require_sequential_counter"))
        if counter and decoder.get("dispatch") == "device_graph":
            return [(where,
                     f"{who}: require_sequential_counter is not supported with "
                     "dispatch: device_graph, which does not check the counter")
                   ]
        if not LlvmScalars.integer(decoder.get("enqueues_per_shot", 0)):
            continue
        if not counter:
            return [(where, f"{who}: enqueues_per_shot needs "
                     "require_sequential_counter: true")]
        if not has_final:
            return [(where,
                     f"{who}: enqueues_per_shot needs a syndrome_mapping "
                     "row with type: final to mark the end of a shot")]
    return []


def server_checks_for_decoder(decoder, where):
    """Cross-field rules the server enforces while parsing one decoder entry."""
    who = f"decoder {decoder.get('id', '?')}"
    problems = []

    def fail(message):
        problems.append((where, message))
        return problems

    H = _ints(decoder.get("H_sparse"))
    O = _ints(decoder.get("O_sparse"))
    D = _ints(decoder.get("D_sparse"))
    block_size = LlvmScalars.integer(decoder.get("block_size", "0")) or 0
    syndrome_size = LlvmScalars.integer(decoder.get("syndrome_size", "0")) or 0
    args_rates = _args_rates(decoder.get("decoder_custom_args"))
    if len(args_rates) > 1:
        return fail("error_rate_vec is supplied more than once in "
                    f"decoder_custom_args: '{args_rates[0][0]}' and "
                    f"'{args_rates[1][0]}'. Supply model error rates in "
                    "exactly one location.")
    if "error_rate_vec" in decoder and args_rates:
        return fail("error_rate_vec is supplied both at the decoder "
                    f"configuration level and at '{args_rates[0][0]}'. "
                    "Supply model error rates in exactly one location.")
    rates = decoder.get("error_rate_vec") or (args_rates[0][1]
                                              if args_rates else None) or []
    if _is_empty_sequence_scalar(rates):
        rates = []
    has_chunks = "dem_chunks" in decoder
    from_dem = bool(decoder.get("stim_dem_path") or decoder.get("stim_dem"))
    dem_key = "stim_dem_path" if decoder.get("stim_dem_path") else "stim_dem"

    if "task_graph" in decoder:
        if not has_chunks and not H:
            return fail(f"{who}: task_graph requires either dem_chunks or "
                        "H_sparse to supply the DEM")
        if not H:
            return problems  # Chunk form carries its own DEM.

    if decoder.get("stim_dem_path") and decoder.get("stim_dem"):
        return fail(f"{who} sets both stim_dem and stim_dem_path; the model "
                    "comes in exactly one form, inline or by file")

    if has_chunks and from_dem:
        return fail(f"dem_chunks and {dem_key} must not both be set for "
                    f"{who}; each describes the whole DEM on its own.")

    def reject_derived(key, present, source):
        if present:
            fail(f"{key} must not be set for {who} because it is derived from "
                 f"{source}. Remove it, or describe the whole experiment with "
                 f"H_sparse instead of {source}.")

    if has_chunks and not H:
        chunks = decoder.get("dem_chunks")
        structural = dem_chunks_checks(chunks, who, where)
        if structural:
            return structural
        if isinstance(chunks, dict) and "num_rounds" in chunks:
            num_rounds = LlvmScalars.integer(chunks["num_rounds"])
            if num_rounds is not None and num_rounds < 2:
                fail(f"dem_chunks.num_rounds must be at least 2 for {who}; "
                     f"got {num_rounds}.")
        reject_derived("block_size", block_size != 0, "dem_chunks")
        reject_derived("syndrome_size", syndrome_size != 0, "dem_chunks")
        reject_derived("O_sparse", bool(O), "dem_chunks")
        reject_derived("D_sparse", bool(D), "dem_chunks")
        reject_derived("error_rate_vec", bool(rates), "dem_chunks")
        if problems:
            return problems
    elif from_dem:
        reject_derived("H_sparse", bool(H), dem_key)
        reject_derived("O_sparse", bool(O), dem_key)
        reject_derived("error_rate_vec", bool(rates), dem_key)
        if problems:
            return problems
        if not D:
            return fail(f"D_sparse is required for {who} alongside "
                        f"{dem_key}, which describes the DEM but not the "
                        "detectors this decoder is sent.")
    else:
        missing = [
            k for k in ("block_size", "syndrome_size", "H_sparse", "O_sparse",
                        "D_sparse") if k not in decoder
        ]
        if missing:
            return fail(f"{who} is missing required field(s): "
                        f"{', '.join(missing)}. A flat DEM names block_size, "
                        "syndrome_size, H_sparse, O_sparse and D_sparse "
                        "together; use dem_chunks to describe the same DEM one "
                        "round at a time, or stim_dem or stim_dem_path to "
                        "give the model text itself, inline or by file, "
                        "instead.")
        if not H and syndrome_size > 0:
            return fail(f"H_sparse is required for {who} unless dem_chunks is "
                        "present, which describes the same DEM one round at a "
                        "time instead.")
        if block_size == 0 and H:
            return fail(f"block_size is required for {who}")
        rows = H.count(-1)
        if rows != syndrome_size:
            return fail("Number of rows in H_sparse vector is not equal to "
                        f"syndrome_size: {rows} != {syndrome_size}")

    for name, matrix in (("H_sparse", H), ("O_sparse", O)):
        for value in matrix:
            if value < -1 or (value >= 0 and value >= block_size):
                return fail(f"Value in {name} vector is out of range: {value}")

    if D:
        rows = D.count(-1)
        if not from_dem and rows != syndrome_size:
            return fail("Number of rows in D_sparse vector is not equal to "
                        f"syndrome_size: {rows} != {syndrome_size}")
        if D[0] == -1 or any(a == -1 and b == -1 for a, b in zip(D, D[1:])):
            return fail(f"D_sparse row is empty for {who}")
    return problems


def server_checks(doc):
    """Apply ``server_checks_for_decoder`` to every decoder of ``doc``."""
    problems = []
    decoders = doc.get("decoders") if isinstance(doc, dict) else None
    if not isinstance(decoders, list):
        return problems
    for index, decoder in enumerate(decoders):
        if isinstance(decoder, dict):
            problems.extend(
                server_checks_for_decoder(decoder, f"decoders/{index}"))
    if "syndrome_mapping" in doc:
        problems.extend(
            syndrome_mapping_checks(doc["syndrome_mapping"],
                                    "syndrome_mapping"))
    problems.extend(input_integrity_checks(doc))
    return problems


def _model_form_problems(doc, error):
    """The parser's message for a decoder entry that fits no model form.

    The schema's oneOf over the model forms only says that the entry matches
    none of them. When that is the only schema error, the parser's
    cross-field checks name the rule the entry breaks, such as a Stim model
    given both inline and by file. Returns [] for any other error.
    """
    path = list(error.absolute_path)
    if error.validator != "oneOf" or len(path) != 2 or path[0] != "decoders":
        return []
    return server_checks_for_decoder(doc["decoders"][path[1]],
                                     f"decoders/{path[1]}")


def validate_document(doc, validator, allow_task_graph=False, known_types=None):
    """Return ``[(where, message), ...]`` for ``doc``; empty when it is valid."""
    if isinstance(doc, dict) and isinstance(doc.get("transport"), EmptyScalar):
        # ``transport:`` with nothing after it is the default (empty) section.
        doc = dict(doc, transport={})
    problems = []
    if not allow_task_graph:
        for where in task_graph_locations(doc):
            problems.append((where, "task_graph configurations are not "
                             "supported by this validator (pass "
                             "--allow-task-graph to check them against the "
                             "schema)"))
        if problems:
            return problems

    skip_prefixes = []
    if known_types is not None:
        for where, type_name in unknown_type_locations(doc, known_types):
            problems.append((where, f"decoder type '{type_name}' has no "
                             "parameter schema in this schema file, so its "
                             "decoder_custom_args cannot be checked (the type "
                             "name is misspelled, or its plugin was not loaded "
                             "when the schema was exported)"))
            skip_prefixes.append(f"{where}/decoder_custom_args")

    errors = sorted(validator.iter_errors(doc), key=lambda e: list(e.path))
    # A missing required key also trips the "which model form is this" oneOf,
    # whose message just dumps the document; keep the specific errors only.
    specific = [e for e in errors if e.validator not in ("oneOf", "anyOf")]
    for err in specific or errors:
        best = jsonschema.exceptions.best_match([err])
        where = "/".join(str(p) for p in best.absolute_path) or "<root>"
        if any(where == p or where.startswith(p + "/") for p in skip_prefixes):
            continue
        form = _model_form_problems(doc, err)
        if form:
            problems.extend(form)
            continue
        problems.append((where, best.message))
    if not problems:
        # The server runs its cross-field checks on a document that parsed;
        # do the same, so a type error is reported before a shape error.
        problems.extend(server_checks(doc))
    return problems


def validate_text(text, validator, allow_task_graph=False, known_types=None):
    """Validate one YAML document given as text; returns the problem list."""
    try:
        doc = load_yaml(text)
    except yaml.YAMLError as exc:
        detail = " ".join(line.strip() for line in str(exc).splitlines())
        return [("<yaml>", f"not valid YAML: {detail}")]
    if not isinstance(doc, dict):
        return [("<root>", "the document must be a mapping with a "
                 "'decoders' list")]
    return validate_document(doc, validator, allow_task_graph, known_types)


def validate_file(path, validator, allow_task_graph=False, known_types=None):
    """Validate one file; returns the problem list (empty when valid)."""
    try:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    except OSError as exc:
        return [("<file>", str(exc))]
    return validate_text(text, validator, allow_task_graph, known_types)


# --- command line -------------------------------------------------------------


def build_parser():
    parser = argparse.ArgumentParser(
        description="Validate decoding-server YAML configurations against "
        "the CUDA-Q QEC decoder configuration JSON Schema.")
    parser.add_argument("configs",
                        nargs="*",
                        metavar="CONFIG.yml",
                        help="configuration files to validate")
    parser.add_argument(
        "--schema",
        metavar="SCHEMA.json",
        help="JSON Schema file; when omitted the schema is generated from "
        "the installed cudaq_qec package")
    parser.add_argument(
        "--lib-dir",
        metavar="DIR",
        help="generate the schema from the CUDA-Q QEC libraries in DIR "
        "(the directory with libcudaq-qec-realtime-decoding.so and "
        "decoder-plugins/) instead of the Python package; for a "
        "decoding-server installation without cudaq_qec")
    parser.add_argument(
        "--allow-task-graph",
        action="store_true",
        help="accept task_graph configurations (rejected by default)")
    parser.add_argument(
        "--export-schema",
        metavar="OUT.json",
        help="write the schema in use (task_graph removed unless "
        "--allow-task-graph) to OUT.json and exit")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    try:
        if args.schema:
            with open(args.schema, encoding="utf-8") as handle:
                schema = json.load(handle)
        elif args.lib_dir:
            schema = schema_from_library_dir(args.lib_dir)
        else:
            schema = schema_from_installed_package()
    except ImportError:
        sys.stderr.write("cudaq_qec is not installed; pass --schema with a "
                         "schema exported by `--export-schema`, or --lib-dir "
                         "with the directory of a decoding-server "
                         "installation's libraries\n")
        return 2
    except (OSError, ValueError, RuntimeError) as exc:
        sys.stderr.write(f"cannot read schema: {exc}\n")
        return 2

    if not args.allow_task_graph:
        schema = forbid_task_graph(schema)
    elif "task_graph" not in schema.get("$defs",
                                        {}).get("decoder_config",
                                                {}).get("properties", {}):
        sys.stderr.write("note: this schema has no task_graph definition "
                         "(exported without --allow-task-graph?); task_graph "
                         "entries will be reported as unexpected keys\n")

    try:
        validator = make_validator(schema)
    except jsonschema.SchemaError as exc:
        sys.stderr.write(f"not a valid JSON Schema: {exc.message}\n")
        return 2

    if args.export_schema:
        with open(args.export_schema, "w", encoding="utf-8") as handle:
            json.dump(schema, handle, indent=2, sort_keys=True)
            handle.write("\n")
        print(f"schema written to {args.export_schema}")
        if not args.configs:
            return 0

    if not args.configs:
        build_parser().error("no configuration files given")

    known_types = known_decoder_types(schema)
    status = 0
    for path in args.configs:
        problems = validate_file(path, validator, args.allow_task_graph,
                                 known_types)
        if not problems:
            print(f"{path}: OK")
            continue
        status = 1
        print(f"{path}: FAIL")
        for where, message in problems:
            print(f"  {where}: {message}")
    return status


if __name__ == "__main__":
    sys.exit(main())
