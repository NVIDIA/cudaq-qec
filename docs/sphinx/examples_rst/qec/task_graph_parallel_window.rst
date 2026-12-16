.. _task_graph_parallel_window:

Parallel Window
---------------

A ``parallel_window`` task graph decodes a stream of any number of rounds in
fixed-size windows that can decode concurrently. With ``async_streaming``,
windows decode on the graph's worker threads while later rounds arrive.

When decoding keeps up with the incoming measurement rate, the work remaining
after the final round depends on the window sizes rather than the shot's
length. This requires enough processing capacity to avoid an accumulating
backlog. If decoding falls behind, the final result must also wait for queued
work to finish.

This page builds on the :doc:`Decoding Task Graphs
</components/qec/decoding_task_graph>` guide.

How it works
++++++++++++

.. image:: ../../../../assets/docs/task_graph_parallel_window_layout.svg
   :alt: Layer A windows commit 3 rounds each, with 3 buffer rounds on either
         side. Layer B windows commit the 9 rounds between consecutive A
         windows. The layout repeats every 12 rounds.

The windows form two layers:

* Each **A** window corrects ``commit_rounds`` rounds, decoding them with
  ``buffer_rounds`` of context on each side. It needs nothing from any other
  window, so it decodes as soon as its rounds arrive.
* Each **B** window corrects the ``gap_rounds`` between two A windows. It
  decodes once both neighbors have passed it their corrections at its edges.

Every round is corrected by exactly one window. Windows finish in any order,
but the graph releases corrections in round order: mid-shot, a read covers
rounds up to the frontier, the first round whose window has not finished.
Coverage starts at round 0, or where ``clear_corrections()`` last consumed
the corrections. The ``FINAL`` round ends the shot and decodes the last
windows.

.. _the-model:

Detector Error Model
++++++++++++++++++++

The graph uses a dynamic detector error model (DEM), specified by
``dem_chunks``, with:

* a repeating phase, so shots may have any length;
* one round per phase;
* faults that reach at most the next round, as measurement errors do.

A phase may have no faults, such as a preparation round that no modeled
fault touches.

See :doc:`Dynamic Detector Error Models </components/qec/dynamic_dem>` for
phases, connections, and measurement mappings.

For surface-code memory experiments, ``memory-experiment-generator`` writes
the DEM and a ``parallel_window`` configuration for you; see
:doc:`/components/qec/realtime_decoding`.

Configuration
+++++++++++++

This configuration decodes a distance-5 repetition-code memory experiment
and returns both results, its corrections and its logical measurement:

.. literalinclude:: ../../examples/qec/yaml/task_graph_parallel_window.yaml
   :language: yaml
   :start-at: decoders:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Parameter
     - Meaning
   * - ``commit_rounds``
     - Rounds each A window corrects. Required.
   * - ``buffer_rounds``
     - Rounds of context on each side of an A window. Required.
   * - ``gap_rounds``
     - Rounds each B window corrects. Default:
       ``commit_rounds + 2 * buffer_rounds``.
   * - ``output``
     - ``corrections_and_logical``: the corrections and the logical
       measurements (see :ref:`task_graph_logical_measurements`).
       ``corrections``: the corrections only, which a client may consume
       mid-shot. Required when the DEM has ``m2o_sparse``; without it, the
       default is ``corrections``.
   * - ``inner``
     - The decoder every window uses, with its parameters. It must report the
       faults it finds, not only observable flips. Windows have parallel
       fault columns, so for PyMatching set
       ``merge_strategy: smallest_weight``.
   * - ``max_in_flight``
     - Windows of each layer that may decode at once. Needs
       ``async_streaming``.
   * - ``merge_identical``
     - Merge fault columns with identical effects into one. Default
       ``false``.
   * - ``verify_residual``
     - Check each window's solution against its detectors: ``none``
       (default), ``report`` a failed check in each output's ``closure``, or
       ``fail`` the graph.

A good starting point is ``commit_rounds`` and ``buffer_rounds`` equal to the
code distance, with the default ``gap_rounds``. Larger buffers give each
window more context; larger windows take longer to decode.

Advanced options
~~~~~~~~~~~~~~~~

.. include:: task_graph_provisional.rst

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Parameter
     - Meaning
   * - ``input_boundary``
     - How an A window stands in for faults from the round before it:
       ``columns`` (default) adds one boundary fault per detector, with a
       shared prior; ``truncate`` keeps those faults, with their own priors,
       and never corrects them.
   * - ``boundary_prior``
     - The shared prior of ``columns``. Default: the largest chance that an
       odd number of the faults crossing into a detector fire.
   * - ``conflicting_parallel``
     - Fault columns that look identical in a window but flip different
       observables: ``reject`` (default) the configuration, or keep the
       ``most_likely``.

Predecoding each window
~~~~~~~~~~~~~~~~~~~~~~~

A ``predecoder`` is a second decoder that runs first on every window. The
window's ``inner`` decoder then decodes only the detectors the predecoder
left unexplained, and is not run at all on a window the predecoder explains
completely. The two results are combined before the window corrects its
rounds, so the choice of predecoder does not change which rounds a window
corrects.

The pattern builds a ``predecode_window`` node for the predecoder in front of
each layer's ``decode_window`` node. It takes the layer's windows from
``ingest``, and for layer B the corrections A hands over, and passes each
window on with what the predecoder found:

.. image:: ../../../../assets/docs/task_graph_parallel_window_predecoder.svg
   :alt: ingest feeds a predecode_window node in front of each layer:
         A.pre, which feeds A, and B.pre, which feeds B. A hands corrections
         to B.pre through its forward and backward ports, and an xor node,
         sum, adds both layers' corrections for the corrections output.

The nodes that read the logical value are the same as without a predecoder
and are left out here; see `What the pattern builds`_.

.. literalinclude:: ../../examples/qec/yaml/task_graph_parallel_window_predecoder.yaml
   :language: yaml
   :start-at: nodes:
   :end-before: edges:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Parameter
     - Meaning
   * - ``predecoder``
     - The decoder that runs first on every window.
   * - ``predecoder_params``
     - The predecoder's own parameters, as a nested mapping. The predecoder
       runs on the entry's ``cuda_device_id``, as the inner decoder does.
   * - ``predecoder_params_a``, ``predecoder_params_b``
     - Layer A's or layer B's predecoder parameters, in place of
       ``predecoder_params``, for a predecoder that is built for one
       layer's windows.
   * - ``residual_from``
     - What the predecoder returns. Required with ``predecoder``:
       ``parity_check``, for a decoder that reports the faults it finds, or
       ``model``, for one that reports the observables it flips and the
       detectors it leaves.
   * - ``predecoder_reach``
     - The detectors of a window a ``model`` predecoder may change.
       ``commit`` (default): those of the rounds the window corrects or
       hands to the other layer. ``window``: any of them; layer A then also
       hands layer B what changed in the rounds before and after the ones
       it corrects, which needs ``gap_rounds`` of at least
       ``buffer_rounds``. ``window`` is accepted only with
       ``residual_from: model``.
   * - ``predecoder_variants``
     - ``all`` (default): predecode every window. ``bulk``: predecode only
       the windows of a shot's interior, which all share one model; the
       windows at a shot's start and end go to ``inner`` unchanged.
   * - ``predecoder_max_in_flight``
     - Windows of each layer the predecoder may work on at once. Default:
       ``max_in_flight``.

A predecoder that does not converge on a window leaves that window to
``inner`` unchanged, as does a ``model`` predecoder that changes a detector
outside its reach.

``predecoder_reach: window`` needs some care. An A window is only part of
the shot. Near its first and last rounds, some detectors fire because of
faults outside the window. The predecoder cannot see those faults, so it may
explain the detectors wrongly. With the default reach it is not allowed to
change those rounds. With ``window`` it is, and its changes are kept. A
predecoder built for whole shots, such as a network trained on complete
experiments, should therefore leave the first and last few rounds of an A
window alone. This does not apply to B windows: their neighbors have already
corrected the rounds on either side.

A TensorRT engine that returns observables and residual detectors
(``engine_output_format: observables_and_residual_detectors``) is a
``model`` predecoder. An engine takes one input shape, so each layer names
its own, for the detectors of its interior windows:

.. literalinclude:: ../../examples/qec/yaml/task_graph_parallel_window_trt_predecoder.yaml
   :language: yaml
   :start-at: nodes:
   :end-before: edges:

Building a graph in code
++++++++++++++++++++++++

The same graph, built with
:meth:`~cudaq_qec.DecodingTaskGraph.from_topology`:

.. tab:: Python

   .. literalinclude:: ../../examples/qec/python/task_graph_parallel_window.py
      :language: python
      :start-after: [Begin parallel_window]
      :end-before: [End parallel_window]

.. tab:: C++

   .. literalinclude:: ../../examples/qec/cpp/task_graph_parallel_window.cpp
      :language: cpp
      :start-after: [Begin parallel_window]
      :end-before: [End parallel_window]
      :dedent: 2

Decoding a shot
+++++++++++++++

Stream the shot one round at a time and tag the last round, the data-qubit
readout, ``FINAL``:

.. tab:: Python

   .. literalinclude:: ../../examples/qec/python/task_graph_parallel_window.py
      :language: python
      :start-after: [Begin stream]
      :end-before: [End stream]

.. tab:: C++

   .. literalinclude:: ../../examples/qec/cpp/task_graph_parallel_window.cpp
      :language: cpp
      :start-after: [Begin stream]
      :end-before: [End stream]
      :dedent: 2

.. code-block:: text

   after round 30: rounds [0, 15) committed
   corrections: [1]
   logical measurements: [0]

Data qubit 0 flipped, so the readout reads 1 and the correction flips it
back: the logical measurement is 0. It is ready only after ``FINAL``, which
also lets ``clear_corrections()`` start the next shot.

* With ``async_streaming``, windows decode while later rounds arrive. Without
  it, each ``enqueue_syndrome`` call finishes its windows before it returns.
* ``run`` and ``run_batch`` decode complete shots through the same windows.
  Their result's ``converged`` is true when every window's decoder converged.
* With ``verify_residual``, each output's ``closure`` in
  ``streaming_result().outputs`` is ``CLOSED`` when every window's solution
  held, ``OPEN`` when one did not, and ``NOT_CHECKED`` otherwise.

Serving with the decoding server
++++++++++++++++++++++++++++++++

.. image:: ../../../../assets/docs/task_graph_parallel_window_serving.svg
   :alt: A quantum kernel enqueues each round with syndrome_mapping row 0
         (bulk) and the last round with row 1 (final), then reads the
         logical measurements or the corrections back from the decoding
         server.

The decoding server serves the configuration above as written. Three settings
matter:

* **A** ``final`` **syndrome_mapping row.** The kernel tags each shot's last
  enqueue with that row's id, through ``enqueue_syndromes_mapped``. It may
  carry earlier rounds too, but must end with the shot's last round. Without
  a ``final`` row, a shot never ends.
* ``async_streaming: true``, so windows decode while rounds arrive.
* ``dispatch: host``, the default. Parallel-window graphs do not support
  ``device_graph``.

The server logs a warning for a parallel-window decoder that breaks any of
these.

The kernel reads the results back with ``get_logical_measurements`` and
``get_corrections``. A read with ``reset`` consumes the shot. With
``corrections_and_logical``, that is possible only after the ``final`` round;
before it, such a read is not ready. With ``output: corrections``, a client
may reset mid-shot, and each read returns the corrections committed since the
last. See
:doc:`/components/qec/realtime_decoding` and the
:ref:`realtime decoding API <python_realtime_decoding_api>`.

What the pattern builds
+++++++++++++++++++++++

``parallel_window`` is a pattern: it builds the graph below from the
configuration above.

.. image:: ../../../../assets/docs/task_graph_parallel_window_lowered.svg
   :alt: ingest feeds layer A and layer B. A hands corrections to B through
         its forward and backward ports, and an xor node, sum, adds both
         layers' corrections for the corrections output. A logical_readout
         node, readout, reads the raw logical value, and an xor node,
         logical, applies the corrections to it for the logical output.

Written out node by node, the same graph is below. The keys of ``ingest``'s
``windows`` block are provisional.

.. include:: task_graph_provisional.rst

.. literalinclude:: ../../examples/qec/yaml/task_graph_parallel_window_lowered.yaml
   :language: yaml
   :start-at: task_graph:
   :end-before: syndrome_mapping:
   :dedent: 4

Write the graph out to give the layers different decoders or to change the
windows themselves; :doc:`task_graph_sliding_window` writes two sliding
windows this way.

* The ``windows`` block of ``ingest`` defines each layer's windows: the
  rounds each commits and buffers, and what it receives and sends.
* ``ingest`` reads its model from ``dem_chunks``. Where the decoder is
  described by flat matrices instead (``H_sparse``, ``O_sparse``,
  ``D_sparse`` and ``error_rate_vec``), ``ingest`` takes them as one phase
  holding the whole shot, which a single window spans. To slide windows
  over such a model, give the ``ingest`` node its rounds:
  ``num_syndromes_per_round``, the measurements in each round, with
  ``num_final_measurements`` when the last round has another number. The
  model is then split into rounds, and the rounds that repeat let a shot
  have any length. It must have such rounds; each detector may read its own
  round and the one before, and each fault may flip detectors of its own
  round and the next. ``num_rounds`` is the model's, as in ``dem_chunks``:
  give it when every shot has that many rounds.
* ``index_offset`` maps window indices: window ``k`` of the edge's
  destination reads window ``k + index_offset`` of its source. Here, B[k]
  receives A[k-1]'s ``forward`` corrections and A[k]'s ``backward`` ones.
* ``readout`` and ``logical`` form the logical output; with
  ``output: corrections`` the pattern leaves them out. See
  :ref:`task_graph_logical_output`.

Sharing data across decoders
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. include:: task_graph_provisional.rst

A top-level ``data_artifacts`` section declares a detector error model, a
window, or a Stim DEM file once and names it wherever a block is expected:

.. code-block:: yaml

   data_artifacts:
     rep_memory:
       dem_chunks: {...}            # the model above
     pw_A:
       window:
         context: rep_memory        # the model the window is built on
         period: 12
         zones: {buffers: [[-3, 0], [3, 6]], commit: [0, 3]}
         ports:
           input: {disposition: open, prior: 0.02}
           output: {disposition: open}
         sends: [{id: forward}, {id: backward}]
   decoders:
     - id: 0
       dem_chunks: rep_memory
       task_graph:
         nodes:
           - id: ingest
             type: ingest
             windows:
               A: pw_A
               B: {...}             # as above
           # A, B and sum as above

Each entry is built once and shared by every decoder that names it.
