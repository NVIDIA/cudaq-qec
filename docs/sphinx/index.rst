CUDA-Q QEC - The CUDA-Q Quantum Error Correction Library
=========================================================

CUDA-Q QEC provides Python and C++ tools for quantum error correction: construct
codes, simulate noisy experiments, and decode syndromes to predict corrections.
You can start with a small CPU experiment, then use GPU decoders or realtime
integration as your workload requires.

Start Here
----------

* **Run your first decoding experiment:** follow the
  :doc:`Installation Guide <quickstart/installation>` and
  :doc:`Quick Start <quickstart/quick_start>`. The quick start checks four known
  error cases on a CPU. It needs no GPU, QPU, or FPGA.
* **Decode existing data on an NVIDIA GPU:** choose between the
  :doc:`QEC library decoders <components/qec/qec_library_decoders>` and
  :doc:`standalone NVIDIA QLDPC package <components/qec/standalone_decoders>`.
  The standalone package accepts prepared matrices and syndromes without a
  CUDA-Q or QEC installation.
* **Find an example for your task:** the
  :doc:`examples guide <examples_rst/qec/examples>` lists starting points and
  their requirements.
* **Learn the concepts:** see :ref:`CUDA-Q Academic learning resources <qec_learning_resources>`
  for notebooks on quantum computing and error correction.

.. note::

   If you're looking for CUDA-Q Algorithms (formerly known as CUDA-Q Solvers),
   see the `CUDA-Q Algorithms documentation
   <https://nvidia.github.io/cudaq-algorithms/>`__.

.. toctree::
   :maxdepth: 1
   :caption: Getting Started

   quickstart/installation
   quickstart/quick_start

.. toctree::
   :maxdepth: 1
   :includehidden:
   :caption: Library Guide

   Overview <components/qec/index>
   QEC Decoders <components/qec/decoders>
   Detector Error Models <components/qec/detector_error_models>
   Decoding Task Graphs <components/qec/decoding_task_graph>
   Realtime Decoding <components/qec/realtime_decoding>
   Experiments and Noise Modeling <components/qec/numerical_experiments>
   Noise Learning <components/qec/noise_learning>
   QEC Codes <components/qec/codes>
   Conventions <components/qec/conventions>

.. toctree::
   :maxdepth: 1
   :caption: Examples

   Overview <examples_rst/qec/examples>
   Decoders <examples_rst/qec/decoders>
   Working with Detector Error Models <examples_rst/qec/detector_error_models>
   Decoding Task Graph <examples_rst/qec/decoding_task_graph>
   Realtime Decoding <examples_rst/qec/realtime_decoding>
   Experiments and Noise Modeling <examples_rst/qec/modeling_noise>
   Learning Noise and Decoding with Learned Rates <examples_rst/qec/noise_learning>
   Creating New QEC Codes <examples_rst/qec/creating_qec_codes>

.. toctree::
   :maxdepth: 1
   :includehidden:
   :caption: Performance Studies

   Overview <performance/index>
   Improving Relay BP Decoding With Gamma Ensembles <performance/nv_qldpc_gamma_ensemble_user_guide>
   Sweeping Relay BP Stopping Criteria From a Single Run <performance/nv_qldpc_relay_solutions_user_guide>
   Relay BP Performance Across CUDA-Q QEC Releases <performance/nv_qldpc_relay_bp_release_perf_user_guide>
   Improving BP+OSD Decoding With Min-LLR OSD Initialization <performance/nv_qldpc_minllr_osd_user_guide>
   Accuracy and Latency of TCBP+JOBS <performance/nv_qldpc_tcbp_jobs_user_guide>
   Bounding realtime decode latency with NV-Fusion <performance/nv_fusion_latency_user_guide>
   Learning Noise From Detector Data and Decoding With the Learned Rates <performance/nv_qldpc_noise_learning_user_guide>

.. toctree::
   :maxdepth: 1
   :caption: API Reference

   api/core/cpp_api
   api/qec/cpp_api
   api/qec/python_api
   api/decoders/nv_qldpc

.. toctree::
   :maxdepth: 1
   :caption: Releases
   :includehidden:

   Release History <releases>

Key Features
-------------

* :doc:`QEC Codes <components/qec/codes>`
* :doc:`QEC Decoders <components/qec/decoders>`
* :doc:`Decoding task graphs <components/qec/decoding_task_graph>`
* :doc:`Realtime decoding <components/qec/realtime_decoding>`
* :doc:`Decoding server <components/qec/decoding_server>` and
  :doc:`playback emulator <components/qec/playback_emulator>`
* :doc:`Experiments and noise modeling <components/qec/numerical_experiments>`
* :doc:`Noise learning <components/qec/noise_learning>`

Indices
-------

* :ref:`genindex`
* :ref:`search`
