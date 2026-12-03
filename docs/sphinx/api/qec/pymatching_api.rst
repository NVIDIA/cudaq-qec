.. class:: pymatching

    A minimum-weight perfect matching (MWPM) decoder for matchable quantum error
    correction codes (such as the surface code), built on the open-source
    `PyMatching <https://github.com/oscarhiggott/PyMatching>`_ library. It is a
    CPU decoder: each syndrome bit becomes a detector node, and each error (column
    of the parity-check matrix) with one or two set entries becomes a (boundary)
    edge whose weight is derived from the error prior.

    .. warning::
      **Breaking change:** Supplying an observable matrix ``O`` no longer
      selects observable output. ``O`` is model data and may be used even when
      the requested result is an error frame. PyMatching returns errors when
      ``output`` is omitted. Pass ``output="observables"`` in Python or
      :cpp:enumerator:`cudaq::qec::decode_result_type::observables` in C++ to
      request observable flips explicitly.

    .. note::
      To use the decoder, use the `get_decoder` API with a parity-check matrix
      as the decoder input:

      .. tab:: Python

        .. code-block:: python

            import cudaq_qec as qec
            import numpy as np

            # Parity check matrix. Each column (error mechanism) must have one
            # or two set entries so the graph is matchable.
            H = np.array([[1, 1, 0],
                          [0, 1, 1]], dtype=np.uint8)
            O = np.array([[1, 0, 1]], dtype=np.uint8)

            # O does not change the default: this decoder returns an error
            # frame with one entry per column of H.
            error_dec = qec.get_decoder(
                "pymatching", H, O=O,
                error_rate_vec=[0.1, 0.1, 0.1],
                merge_strategy="smallest_weight")

            # Request observable flips explicitly.
            observable_dec = qec.get_decoder(
                "pymatching", H, O=O, output="observables",
                error_rate_vec=[0.1, 0.1, 0.1],
                merge_strategy="smallest_weight")

      .. tab:: C++

        .. code-block:: cpp

            #include "cudaq/qec/decoder.h"

            cudaqx::tensor<uint8_t> H;
            const std::vector<uint8_t> h_data{1, 1, 0, 0, 1, 1};
            H.copy(h_data.data(), {2, 3});
            cudaqx::tensor<uint8_t> O;
            const std::vector<uint8_t> o_data{1, 0, 1};
            O.copy(o_data.data(), {1, 3});

            cudaqx::heterogeneous_map params;
            params.insert("merge_strategy", std::string("smallest_weight"));
            std::vector<double> error_rates{0.1, 0.1, 0.1};
            cudaq::qec::decoder_init inputs(
                cudaq::qec::sparse_binary_matrix(H),
                cudaq::qec::sparse_binary_matrix(O),
                error_rates);

            // O is present, but omitting the result type still requests the
            // PyMatching default: an error frame.
            auto error_dec = cudaq::qec::get_decoder(
                "pymatching", inputs, params);

            // Observable output is explicit and fixed at construction.
            auto observable_dec = cudaq::qec::get_decoder(
                "pymatching", inputs,
                cudaq::qec::decode_result_type::observables, params);

    .. note::
      The `"pymatching"` decoder implements the :class:`cudaq_qec.Decoder`
      interface for Python and the :cpp:class:`cudaq::qec::decoder` interface for
      C++, so it supports all the methods in those respective classes.

    :param H: Parity check matrix. Each column must have one or two set entries
              (matchable graph), unless ``enable_correlations`` is set. In
              Python, a ``scipy.sparse`` matrix or a dense NumPy ``uint8`` array
              may be passed.
    :param params: Decoder model inputs and heterogeneous parameters:

        - `error_rate_vec` (vector<double>): Per-error prior probabilities, one
          per column of ``H`` (length ``block_size``). Python accepts this as a
          keyword. C++ supplies it through :cpp:class:`cudaq::qec::decoder_init`,
          not the heterogeneous parameter map. Each value must lie in
          ``(0, 0.5]`` and sets the matching edge weight ``-log(p / (1 - p))``.
          When omitted, all edge weights default to ``1.0``.
        - `merge_strategy` (string): How to combine parallel edges that map to
          the same pair of detectors. One of ``"disallow"`` (default for the
          ``H``-only path), ``"independent"``, ``"smallest_weight"``,
          ``"keep_original"``, or ``"replace"``.
        - `enable_correlations` (bool): Run PyMatching's two-pass correlated
          matching. Defaults to ``false``. See the note below.
        - `truncated_columns`, `virtual_columns` (lists of column indices):
          How a windowed decoder describes its slice of the model to
          correlated matching. Read only with ``enable_correlations``. See the
          note below.
        - `O` (tensor, optional): A ``num_observables x block_size`` binary
          matrix used to project error frames into observable flips. Its
          presence does not select the result basis. Request observable output
          explicitly with ``output="observables"`` in Python or
          :cpp:enumerator:`cudaq::qec::decode_result_type::observables` in C++.
          When observable output is requested, ``merge_strategy`` defaults to
          ``"independent"`` to match PyMatching's detector-error-model
          construction. Supplying ``O`` while requesting error output leaves
          the default as ``"disallow"``.


    .. note::
      **Correlated matching.** With ``enable_correlations`` set, a column of
      ``H`` with more than two set entries is accepted and treated as one
      correlated error mechanism, for example a Y error that fires two X-type
      and two Z-type detectors. The decoder splits each such column into
      existing edges and, on every decode, matches once, lowers the weight of
      the edges that the matched edges make likely, and matches again. Pass the
      detector error model without decomposing it, since columns that have
      already been split no longer say which edges fire together.

      - ``error_rate_vec`` and ``O`` are required, and ``merge_strategy`` must
        be ``"independent"`` (the default when the option is set). ``O`` is
        needed even for an error-frame result: a split is only trusted once
        it reproduces the column's observables, and without them a logically
        wrong split can decode worse than uncorrelated matching.
      - Every part of a split must be an edge that some column of ``H`` with
        one or two set entries already provides, and the parts' observables
        must combine to the column's own. Where no such split exists, one
        part may instead be one or two detectors that no column of ``H`` has
        an edge on: the decoder adds that edge itself, with what the other
        parts leave of the column's observables. Columns that leave the same
        such edge must leave it the same observables. A column with neither
        kind of split, or with more than 64 set entries, is rejected at
        construction with ``std::invalid_argument`` (``ValueError`` in
        Python), as are columns that disagree on an added edge, missing
        ``error_rate_vec`` or ``O`` and any other ``merge_strategy``.
      - When several columns provide the same edge, the first one in ``H``
        supplies its observables and is the column an error-frame result
        names.
      - An error-frame result names columns with one or two set entries,
        with one exception. An edge that the decoder added for a column is
        named as that column together with the columns of its other parts,
        which fire exactly the edge's detectors.
      - Each decode runs two matching passes, and the first also traces the
        matched edges, so a decode takes more than twice as long.
      - The two-pass rule is a heuristic and, unlike uncorrelated matching,
        does not guarantee that every single error is corrected. At distance
        3 a few single errors are decoded wrongly, so at low physical error
        rates the result can be less accurate than uncorrelated matching. No
        such error was found at distances 5 and 7.
      - As the inner decoder of ``sliding_window`` the option is supported
        when the sliding window itself is given ``O``: it passes each window
        its observables and ``truncated_columns``, described below.
      - In a decoding task graph the option is supported by every window
        node. A ``single_window`` node and a ``sliding_window`` node give
        their decoder the whole model of a window with its observables; with
        guard rounds they still ask it for an error frame. An
        ``arbitrary_length`` ``sliding_window`` node and the
        ``parallel_window`` pattern decode slices of the model, and also pass
        ``truncated_columns`` and, for the pattern, ``virtual_columns``.

      When a column has more than one valid split, the one whose edges are
      most probable on their own is taken: each edge has the combined
      probability of the one- and two-entry columns that provide it, and a
      split is scored by the product over its edges. Equally probable splits
      are resolved in the order of the last pass of Stim's
      ``decompose_errors``: the lowest detector is paired with each later one
      in ascending order, then tried alone as a boundary edge, and the first
      split found is kept.

      The result can differ from the decomposition Stim writes for the same
      circuit. Stim decomposes each error within its own noise channel, which a
      matrix cannot express, and it also splits some two-detector errors into
      two boundary edges, which this decoder keeps as one edge. Stim adds an
      edge of its own in more cases than this decoder does.

      A decoder that works on a slice of the model, such as one window of a
      longer experiment, names the columns of its ``H`` that are not whole
      error mechanisms. Both lists hold column indices, are read only with
      ``enable_correlations``, and require an error-frame result.

      - ``truncated_columns``: columns that the slice has cut, so that some
        of their detectors are missing. The ``sliding_window`` decoder
        supplies this list for each of its windows. Such a column still carries the
        observables of the whole mechanism, which the detectors that are left
        cannot reproduce, so its split is not checked against the observables.
        An edge that only truncated columns provide can be part of a truncated
        column's split, but not of a whole column's. Where whole and truncated
        columns provide the same edge, the first whole one stands for it, in
        a split and in an error-frame result. A window of a decoding task
        graph also lists its crossing columns here.
      - ``virtual_columns``: columns with one or two set entries that do not
        stand for an error, such as the unknown state a window starts from
        (the virtual-outcome columns of a decoding task graph window).
        They remain edges of the matching graph, but no split uses them and
        they add nothing to an edge's probability. An error-frame result
        names one only for an edge that no error column provides.

      .. tab:: Python

        .. literalinclude:: ../../examples/qec/python/pymatching_correlated.py
            :language: python
            :start-after: [Begin Documentation]

      .. tab:: C++

        .. literalinclude:: ../../examples/qec/cpp/pymatching_correlated.cpp
            :language: cpp
            :start-after: [Begin Documentation]
