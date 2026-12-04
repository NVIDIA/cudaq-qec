.. _task_graph_sliding_window:

Sliding Windows
---------------

A sliding window decodes a stream in windows that each correct a few rounds,
reading a few more around them as context. In a task graph, a sliding window
is one ``ingest`` layer of windows feeding one ``decode_window`` node, written
by hand. Like a parallel window, it decodes shots of any length. Its two forms
differ in how neighboring windows meet:

* A **sequential** window passes each window the corrections the previous one
  made across their seam. Every round is checked, but windows decode one at a
  time.
* A **guard** window gives each window rounds on both sides and passes
  nothing. Windows decode at the same time, but the round where two windows
  meet is not checked.

.. image:: ../../../../assets/docs/task_graph_sliding_window_layout.svg
   :alt: Sequential windows each commit 3 rounds and read the 3 after them,
         and each passes its forward corrections to the next. Guard windows
         each commit 3 rounds between 3-round buffers and pass nothing; the
         first round of each commit zone after the first is unchecked.

Both examples decode the model of :doc:`task_graph_parallel_window`, and are
built like its graph written out node by node.

.. include:: task_graph_provisional.rst

Sequential window
+++++++++++++++++

Each window corrects 3 rounds, reads the 3 after them, and starts 3 rounds
after the previous window:

.. literalinclude:: ../../examples/qec/yaml/task_graph_sliding_window.yaml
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
* Window ``k`` waits for window ``k-1``, so to keep up with the stream a
  window must decode within ``period`` round times.

Guard window
++++++++++++

Each window corrects 3 rounds, reads 3 on each side, and decodes on its own:

.. literalinclude:: ../../examples/qec/yaml/task_graph_guard_window.yaml
   :language: yaml
   :start-at: task_graph:
   :end-before: syndrome_mapping:
   :dedent: 4

* The input port is ``open``: the window's first round gets boundary columns
  for the errors before it, at ``prior``. Nothing passes between windows, so
  there is no edge from ``W`` to itself.
* ``max_in_flight: 4`` lets four windows decode at once with
  ``async_streaming``. To keep up, four windows must decode within four
  periods.
* ``soundness_class: unchecked_seams`` accepts the seams. A task graph
  normally requires one window to finalize each detector, so that the
  stitched corrections satisfy every detector. Where one window's trailing
  buffer meets the next window's leading one, no window finalizes the first
  round of the commit zone; each window explains that round its own way, and
  accuracy there depends on the buffer sizes. Without the key, building the
  graph fails, naming the first such row.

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
