.. _task_graph_sliding_window:

Sliding Windows
---------------

A sliding window decodes a stream in windows that each correct a few rounds,
reading a few more around them as context. In a task graph, a
``sliding_window_pattern`` node decodes one. Like a parallel window, it
decodes shots of any length. Its ``handoff`` chooses how neighboring windows
meet:

* A **sequential** window (``handoff: forward``, the default) passes each
  window the corrections the previous one made across their seam. Every round
  is checked, but windows decode one at a time.
* A **guard** window (``handoff: none``) gives each window rounds on both
  sides and passes nothing. Windows decode at the same time, but the round
  where two windows meet is not checked.

.. image:: ../../../../assets/docs/task_graph_sliding_window_layout.svg
   :alt: Sequential windows each commit 3 rounds and read the 3 after them,
         and each passes its forward corrections to the next. Guard windows
         each commit 3 rounds between 3-round buffers and pass nothing; the
         first round of each commit zone after the first is unchecked.

This page builds on the :doc:`Decoding Task Graphs
</components/qec/decoding_task_graph>` guide. Both examples decode the model
of :doc:`task_graph_parallel_window`.

Sequential window
+++++++++++++++++

Each window corrects 3 rounds, reads the 3 after them, and starts 3 rounds
after the previous window:

.. literalinclude:: ../../examples/qec/yaml/task_graph_sliding_window.yaml
   :language: yaml
   :start-at: task_graph:
   :end-before: syndrome_mapping:
   :dedent: 4

Window ``k`` waits for window ``k-1``, so to keep up with the stream a window
must decode within ``commit_rounds`` round times.

Guard window
++++++++++++

Each window corrects 3 rounds, reads 3 on each side, and decodes on its own:

.. literalinclude:: ../../examples/qec/yaml/task_graph_guard_window.yaml
   :language: yaml
   :start-at: task_graph:
   :end-before: syndrome_mapping:
   :dedent: 4

``max_in_flight: 4`` lets four windows decode at once with
``async_streaming``. To keep up, four windows must decode within four times
``commit_rounds`` round times.

Where one window's trailing buffer meets the next window's leading one, no
window finalizes the first round of the commit zone. Each window explains
that round its own way, and accuracy there depends on the buffer sizes.
Building the graph logs a warning that says how many detectors are left so.

Parameters
++++++++++

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Parameter
     - Meaning
   * - ``commit_rounds``
     - Rounds each window corrects, and the step between windows. Required.
   * - ``buffer_rounds``
     - Rounds of context after the rounds a window corrects. Required.
   * - ``handoff``
     - ``forward`` (default): a sequential window. ``none``: a guard window.
   * - ``lead_rounds``
     - Rounds of context before the rounds a guard window corrects. Default:
       ``buffer_rounds``. Only with ``handoff: none``.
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
     - Guard windows that may decode at once. Needs ``async_streaming``. A
       sequential window takes only 1.
   * - ``merge_identical``
     - Merge fault columns with identical effects into one. Default
       ``false``.
   * - ``verify_residual``
     - Check each window's solution against its detectors: ``none``
       (default), ``report`` a failed check in each output's ``closure``, or
       ``fail`` the graph.

A good starting point is ``commit_rounds`` and ``buffer_rounds`` equal to the
code distance. Larger buffers give each window more context; a smaller
``commit_rounds`` returns corrections sooner, and leaves a sequential window
less time to decode.

Advanced options
~~~~~~~~~~~~~~~~

.. include:: task_graph_provisional.rst

These apply to a guard window, whose first round stands in for the faults
before it:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Parameter
     - Meaning
   * - ``input_boundary``
     - ``columns`` (default) adds one boundary fault per detector, with a
       shared prior; ``truncate`` keeps the faults from the round before,
       with their own priors, and never corrects them.
   * - ``boundary_prior``
     - The shared prior of ``columns``. Default: the largest chance that an
       odd number of the faults crossing into a detector fire.

``conflicting_parallel`` applies to both forms, as for
:doc:`task_graph_parallel_window`.

Predecoding each window
+++++++++++++++++++++++

A ``predecoder`` runs first on every window of either form, as it does for a
:ref:`parallel window <task_graph_parallel_window_predecoder>`: the window's
``inner`` decoder then decodes only what the predecoder left unexplained.
The sequential window with one:

.. literalinclude:: ../../examples/qec/yaml/task_graph_sliding_window_predecoder.yaml
   :language: yaml
   :start-at: nodes:
   :end-before: edges:

``predecoder``, ``predecoder_params``, ``residual_from``,
``predecoder_variants`` and ``predecoder_max_in_flight`` are as described
for a parallel window. A sequential window takes one copy of its
predecoder, as of its decoder. ``predecoder_reach`` and the parameters of
one layer are the parallel window's alone; a ``model`` predecoder here has
the default reach, ``commit``.

Choosing a form
+++++++++++++++

.. list-table::
   :header-rows: 1

   * -
     - Sequential window
     - Guard window
     - :doc:`Parallel window <task_graph_parallel_window>`
   * - Between windows
     - Forward corrections
     - Nothing
     - Corrections from A windows to B windows
   * - Every round checked
     - Yes
     - No: the first round of each commit zone
     - Yes
   * - Windows at once
     - One
     - Up to ``max_in_flight``
     - All A windows, then the B windows between them

For shots served by the decoding server, the ``final`` ``syndrome_mapping``
row and ``async_streaming`` settings of
:doc:`task_graph_parallel_window` apply here too.

What the pattern builds
+++++++++++++++++++++++

``sliding_window_pattern`` is a pattern: it builds one ``ingest`` layer of
windows feeding one ``decode_window`` node. Written out node by node, the
graphs of the two examples are below. The keys of ``ingest``'s ``windows``
block are provisional. With a ``predecoder``, the pattern also builds a
``predecode_window`` node between the two, which takes ``W``'s receive in
its place.

.. include:: task_graph_provisional.rst

The sequential window:

.. literalinclude:: ../../examples/qec/yaml/task_graph_sliding_window_lowered.yaml
   :language: yaml
   :start-at: task_graph:
   :end-before: syndrome_mapping:
   :dedent: 4

* ``period`` is the step between windows; ``commit`` holds the rounds a
  window corrects and ``buffers`` the rounds it only reads.
* The input port is ``closed``: window ``k`` starts from what window ``k-1``
  committed, which its ``forward`` send carries over the edge with
  ``index_offset: -1``. ``num_receives: 1`` gives ``W`` the port to receive
  it.

The guard window:

.. literalinclude:: ../../examples/qec/yaml/task_graph_guard_window_lowered.yaml
   :language: yaml
   :start-at: task_graph:
   :end-before: syndrome_mapping:
   :dedent: 4

* The input port is ``open``: the window's first round gets boundary columns
  for the errors before it, at ``prior``. Nothing passes between windows, so
  there is no edge from ``W`` to itself.
* ``soundness_class: unchecked_seams`` accepts the seams. A task graph
  normally requires one window to finalize each detector, so that the
  stitched corrections satisfy every detector. Without the key, building the
  graph fails, naming the first such row.

Write a graph out to change the windows themselves.

Coming from the ``sliding_window`` node
+++++++++++++++++++++++++++++++++++++++

A ``sliding_window`` node with ``arbitrary_length: true`` also decodes
sequentially over shots of any length. The pattern takes its windows in
these terms:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ``sliding_window``
     - ``sliding_window_pattern``
   * - ``step_size``
     - ``commit_rounds``
   * - ``end_guard``
     - ``buffer_rounds``
   * - ``guard_rounds``
     - ``buffer_rounds``; a guard window's ``lead_rounds`` defaults to the
       same.
   * - ``start_guard``
     - None with ``handoff: forward``: a window starts at the rounds it
       corrects. ``lead_rounds`` with ``handoff: none``.
   * - ``window_size``
     - Not set: ``commit_rounds + buffer_rounds``, plus ``lead_rounds`` for
       a guard window.
   * - ``arbitrary_length``
     - Not set: every shot length decodes.

The pattern also decodes models whose rounds have different numbers of
measurements, such as a circuit-level memory experiment with its final data
readout. Its corrections can differ from the node's on individual shots:
each window gets a model of its own rounds.

A ``sliding_window`` node that decodes a ``predecoder`` node's residual
decodes one block of rounds of fixed length. The pattern takes the
predecoder itself, on shots of any length; see `Predecoding each window`_.
