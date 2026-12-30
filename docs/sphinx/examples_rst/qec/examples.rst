*************************
CUDA-Q QEC by Example
*************************

Start with the :doc:`Quick Start </quickstart/quick_start>` to check your
installation on a CPU. Then choose an example based on what you want to do.
The requirements below refer to the linked example, not every feature in that
topic. None of these starting examples needs a physical QPU or FPGA.

.. list-table:: Choose an Example
   :header-rows: 1
   :widths: 30 40 30

   * - Task
     - Starting point and result
     - What you need
   * - Check your installation
     - :doc:`Quick Start </quickstart/quick_start>`: recover four known error cases.
     - QEC Python package and NumPy; CPU.
   * - Study errors under sampled noise
     - :ref:`Code-capacity experiment <code_capacity_noise_example>`: count
       logical errors in a Steane-code experiment.
     - QEC Python package and NumPy; CPU.
   * - Decode a parity-check matrix with matching
     - :ref:`PyMatching example <pymatching_decoder_example>`: turn a syndrome
       into a predicted error pattern.
     - QEC Python package with PyMatching and NumPy; CPU.
   * - Try NVIDIA QLDPC decoding
     - :ref:`NVIDIA QLDPC example <qldpc_decoder_example>`: configure BP methods
       and decode a batch of test syndromes.
     - Compatible NVIDIA GPU; standalone package or QEC with the nv-qldpc
       plugin; SciPy and Requests. The script downloads test data.
   * - Connect decoder stages
     - :doc:`Getting Started with Decoding Task Graphs <getting_started_decoding_task_graph>`:
       submit a syndrome to a graph and read its correction.
     - QEC Python package and NumPy; CPU for this example.
   * - Try realtime playback in software
     - :doc:`Decoding Server and Playback Emulator <decoding_server_playback>`:
       send synthetic syndromes through an in-process decoder.
     - QEC Python bindings built with realtime support; CPU for this example.
       See the example's installation check.

Browse by Topic
---------------

Examples are available in Python and C++ where the API supports both languages.

* :doc:`Decoders <decoders>`
* :doc:`Working with Detector Error Models <detector_error_models>`
* :doc:`Decoding Task Graph <decoding_task_graph>`
* :doc:`Realtime Decoding <realtime_decoding>`
* :doc:`Experiments and Noise Modeling <modeling_noise>`
* :doc:`Learning Noise and Decoding with Learned Rates <noise_learning>`
* :doc:`Creating New QEC Codes <creating_qec_codes>`

.. _qec_learning_resources:

Learn the Concepts with CUDA-Q Academic
---------------------------------------

`CUDA-Q Academic <https://nvidia.github.io/cuda-q-academic/>`_ provides guided
notebooks and interactive explanations. Use these resources alongside the
QEC examples when you want more background:

* `Quick Start to Quantum Computing
  <https://nvidia.github.io/cuda-q-academic/learningpath.html?track=track-quickstart>`_
  introduces qubits, measurements, and CUDA-Q programming.
* `QEC 101
  <https://nvidia.github.io/cuda-q-academic/learningpath.html?track=track-qec>`_
  develops repetition codes, syndromes, stabilizers, and more advanced QEC
  topics. Start here if you know basic quantum computing and want to understand
  what the decoders are doing.
* `Detector Error Models and Real-Time Decoding
  <https://github.com/NVIDIA/cuda-q-academic/blob/main/qec101/09_QEC_Detector_Error_Models.ipynb>`_
  is an advanced notebook that uses ``cudaq_qec`` to connect detector error
  models to realtime decoding. It assumes the earlier QEC lessons; it is not
  an installation check.

The learning-path pages also list cloud notebook environments. Follow each
notebook's setup instructions for its software and hardware requirements.
For this library's installation, supported APIs, and runnable product examples,
use the QEC documentation for your installed version.
