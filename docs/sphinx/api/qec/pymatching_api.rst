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
      ``H`` with more than two set entries is one correlated error mechanism,
      such as a Y error that fires two X-type and two Z-type detectors. The
      decoder splits it into edges, and each decode matches, lowers the weights
      that the matched edges imply, and matches again. Pass the detector error
      model undecomposed: columns that are already split no longer say which
      edges fire together.

      - **Requires** ``error_rate_vec``, ``O`` and ``merge_strategy``
        ``"independent"``, which is the default with the option. ``O`` is
        needed even for an error-frame result, because a split is checked
        against the observables.
      - **Split.** Each part must be an edge that a column with one or two set
        entries provides, and the parts' observables must combine to the
        column's. Of the valid splits the most probable is taken, scored by the
        product of the edges' probabilities; ties follow the order of the last
        pass of Stim's ``decompose_errors``. Where no split exists, one part
        may be an edge that no column provides: the decoder adds it with the
        observables that are left over, and columns that share such an edge
        must agree on them.
      - **Search limit.** The search for a split is exponential in the number
        of edges that join a column's own detectors. It is limited to one
        million steps per column, enough for 12 detectors with every pair and
        boundary edge.
      - **Rejected** at construction with ``std::invalid_argument``
        (``ValueError`` in Python): a missing requirement, a column with no
        split, with more than 64 set entries or whose search passes the limit,
        and columns that disagree on an added edge.
      - **Error frames** name columns with one or two set entries; for an edge
        that several provide, the first in ``H``. An added edge is named as its
        column together with the columns of that column's other parts.
      - **Cost and accuracy.** A decode takes more than twice as long. The
        two-pass rule is a heuristic: at distance 3 a few single errors are
        decoded wrongly, so at low physical error rates the result can be less
        accurate than uncorrelated matching. No such error was found at
        distances 5 and 7.
      - **Stim.** The split can differ from the decomposition Stim writes for
        the same circuit. Stim decomposes each error within its noise channel,
        which a matrix cannot express, splits some two-detector errors into two
        boundary edges, and adds edges of its own more often.

      **Windows.** The option works as the inner decoder of ``sliding_window``,
      when the sliding window is given ``O``, and in every window node of a
      decoding task graph. A window that decodes a slice of the model describes
      it with two lists of column indices, which are read only with
      ``enable_correlations`` and require an error-frame result.

      - ``truncated_columns``: columns the slice has cut. They carry the
        observables of the whole mechanism, so their split is not checked
        against them. An edge that only truncated columns provide can be part
        of a truncated column's split only; where a whole column provides it
        too, the first whole one stands for the edge in a split and in an error
        frame. ``sliding_window`` supplies this list, and a task graph window
        adds its crossing columns.
      - ``virtual_columns``: columns with one or two set entries that are not
        errors, such as the virtual-outcome columns of a task graph window.
        They stay edges of the graph, but no split uses them, they add nothing
        to an edge's probability, and an error frame names one only for an edge
        that no error column provides.

      .. tab:: Python

        .. literalinclude:: ../../examples/qec/python/pymatching_correlated.py
            :language: python
            :start-after: [Begin Documentation]

      .. tab:: C++

        .. literalinclude:: ../../examples/qec/cpp/pymatching_correlated.cpp
            :language: cpp
            :start-after: [Begin Documentation]
