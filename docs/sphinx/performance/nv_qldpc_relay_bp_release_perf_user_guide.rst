.. _relay_bp_release_perf_user_guide:

Relay BP Performance Across CUDA-Q QEC Releases
===============================================

Relay BP [1]_ is a belief-propagation (BP) decoder for quantum LDPC codes. The
``nv-qldpc-decoder`` runs it on NVIDIA GPUs (``composition=1``). The decoder
has two entry points: ``decode()`` takes one shot per call, and
``decode_batch()`` takes many shots per call.

Two releases made Relay BP faster. CUDA-Q QEC 0.9.0 sped up ``decode()``, and
0.9.1 sped up ``decode_batch()``. This study measures both steps with the
released 0.8.1, 0.9.0 and 0.9.1 wheels. All three versions decode the same
shots with the same options, on one GB200 GPU and on one Rubin GPU.

From 0.8.1 to 0.9.1, ``decode()`` became **2.1-2.3x** faster on GB200 and
**2.3-2.6x** faster on Rubin. ``decode_batch()`` became **3.5-4.6x** faster
on GB200 and **4.5-5.9x** faster on Rubin. The logical error rate did not
change.

To run these measurements yourself, see the `benchmark README
<https://github.com/NVIDIA/cudaq-qec/blob/main/benchmarks/qec/relaybp_release_perf/README.md>`_.

Setup
+++++

The study decodes memory experiments of two bivariate-bicycle codes, the gross
code ``[[144,12,12]]`` and the two-gross code ``[[288,12,18]]``. The circuits
have uniform circuit-level noise of strength ``p = 0.001``, ``0.002`` and
``0.003``. A shot is one sampled run of a circuit, and the decoder gets the
detectors of the whole shot at once.

Relay BP runs BP in legs. A leg is a run of BP of up to a fixed number of
iterations with its own memory strengths (gammas). Each leg continues from the
state of the previous one. The settings are those of Relay-BP-1 in [1]_. The
first leg has 80 iterations, up to 300 legs of 60 iterations follow, and the
decoder stops at the first solution. Most shots stop within a few legs. A shot
that finds no solution runs all 80 + 300 x 60 = 18,080 iterations.

.. code-block:: python

    import cudaq_qec as qec

    # H, O, priors and the syndromes come from the circuit-level DEM of the code
    options = dict(
        error_rate_vec=priors,
        use_sparsity=True, bp_method=3, composition=1, max_iterations=60,
        gamma0=0.125, gamma_dist=[-0.24, 0.66], clip_value=200.0,
        repeatable=True, proc_float="fp32",
        O=O, output="observables",           # 0.8.1 takes O alone
        srelay_config={"pre_iter": 80, "num_sets": 300,
                       "stopping_criterion": "FirstConv"},
        opt_results={"num_iter": True})      # return the iteration count

    # The study builds a separate decoder for each of the two calls.
    serial = qec.get_decoder("nv-qldpc-decoder", H, **options)
    result = serial.decode(syndrome)             # one shot per call

    batched = qec.get_decoder("nv-qldpc-decoder", H, bp_batch_size=32768,
                              **options)
    results = batched.decode_batch(syndromes)    # 32,768 shots per call

The time is the wall clock around the ``decode()`` or ``decode_batch()`` call
in Python. One ``decode_batch()`` call gets 32,768 shots of the gross code or
8,192 shots of the two-gross code. The decoder returns observable flips.

Decodes per second is the number of shots divided by the time. Time per BP
iteration is the time divided by the iterations of all shots.

A second case measures the time per iteration alone. Every shot is the hard
syndrome ``[1, 0, 0, ...]``, which has only detector 0 set. Relay BP finds no
solution for it, so every shot runs all 18,080 iterations.

.. list-table:: Decoder and experiment parameters
   :header-rows: 1
   :widths: 32 68

   * - Parameter
     - Value
   * - GPU
     - One NVIDIA GB200 GPU and one NVIDIA Rubin GPU (``NVIDIA VR NVL72``)
   * - CUDA-Q QEC
     - 0.8.1, 0.9.0 and 0.9.1, ``cudaq-qec-cu13`` wheels from PyPI
   * - Codes
     - ``[[144,12,12]]`` (gross) and ``[[288,12,18]]`` (two-gross), memory Z
       circuits from `trmue/relay <https://github.com/trmue/relay>`_
   * - Rounds
     - 12 (gross) and 18 (two-gross) noisy rounds, plus one perfect round
   * - Noise model
     - uniform circuit-level, ``p = 0.001``, ``0.002``, ``0.003``
   * - Detector error model
     - full circuit DEM with all detectors (joint XYZ): 1728 x 67752 (gross),
       5184 x 206352 (two-gross)
   * - Shots, ``decode()``
     - 5,000 per point, after 20 warm-up calls
   * - Shots, ``decode_batch()``
     - 10 calls of 32,768 (gross) or 8,192 (two-gross), after one warm-up call
   * - Hard syndrome
     - 10 ``decode()`` calls and one ``decode_batch()`` call, priors of
       ``p = 0.003``
   * - Output
     - observable flips
   * - ``bp_batch_size``
     - equal to the shots per call
   * - ``bp_method``
     - 3
   * - ``composition``
     - 1
   * - ``gamma0``
     - 0.125
   * - ``gamma_dist``
     - ``[-0.24, 0.66]`` (gross); ``[-0.161, 0.815]`` (two-gross)
   * - ``clip_value``
     - 200.0
   * - ``max_iterations``
     - 60
   * - ``use_sparsity``
     - True
   * - ``repeatable``
     - True
   * - ``proc_float``
     - ``"fp32"``
   * - ``pre_iter``
     - 80
   * - ``num_sets``
     - 300
   * - ``stopping_criterion``
     - ``FirstConv``

Throughput at p = 0.003
+++++++++++++++++++++++

.. image:: ../../../assets/docs/relaybp_release_headline_p0.003.png
   :align: center
   :alt: Decodes per second of decode() and decode_batch() at p = 0.003 for CUDA-Q QEC 0.8.1, 0.9.0 and 0.9.1, on GB200 and Rubin

The table gives the numbers of the chart, in decodes per second.

.. list-table:: Decodes per second at ``p = 0.003``
   :header-rows: 1
   :widths: 36 10 11 11 11 21

   * - Code, call
     - GPU
     - 0.8.1
     - 0.9.0
     - 0.9.1
     - 0.9.1 over 0.8.1
   * - Gross, ``decode()``
     - GB200
     - 255
     - 568
     - 568
     - 2.2x
   * - Gross, ``decode()``
     - Rubin
     - 275
     - 666
     - 697
     - 2.5x
   * - Gross, ``decode_batch()`` of 32,768
     - GB200
     - 1,078
     - 1,146
     - 3,950
     - 3.7x
   * - Gross, ``decode_batch()`` of 32,768
     - Rubin
     - 1,140
     - 1,204
     - 5,375
     - 4.7x
   * - Two-gross, ``decode()``
     - GB200
     - 165
     - 339
     - 339
     - 2.1x
   * - Two-gross, ``decode()``
     - Rubin
     - 212
     - 471
     - 496
     - 2.3x
   * - Two-gross, ``decode_batch()`` of 8,192
     - GB200
     - 371
     - 396
     - 1,420
     - 3.8x
   * - Two-gross, ``decode_batch()`` of 8,192
     - Rubin
     - 397
     - 419
     - 1,935
     - 4.9x

What Changed in Each Release
++++++++++++++++++++++++++++

0.9.0: Optimized GPU Kernels for ``decode()``
---------------------------------------------

Release 0.9.0 optimized the GPU kernels that decode one shot (`0.9.0 release
notes <https://github.com/NVIDIA/cudaq-qec/releases/tag/0.9.0>`__). The
algorithm and the decoder options stayed the same.

On the hard syndrome on GB200, one BP iteration of ``decode()`` takes 11.1 µs
in 0.9.0 against 27.0 µs in 0.8.1 for the gross code. For the two-gross code it
takes 20.1 µs against 39.8 µs. On sampled shots on GB200, ``decode()`` returns
2.2-2.3x more decodes per second for the gross code and 2.1x more for the
two-gross code.

0.9.0: Less Host-Side Work in a ``decode_batch()`` Call
-------------------------------------------------------

``decode_batch()`` is 6-30 % faster in 0.9.0. The gain comes from the host
side of the call. On the hard syndrome the time per iteration equals that of
0.8.1 within 1 %, and both versions run the same iterations in every batch.
Each timed batch got shorter by about the same amount, whether it took 7 s or
30 s. On GB200 that amount is 1.9 s for a gross batch of 32,768 shots and
1.4 s for a two-gross batch of 8,192 shots. On Rubin it is 1.5 s and
1.1-1.2 s.

Since 0.9.0 the Python binding hands NumPy syndromes to the decoder without
converting them, and it copies large results on several threads. A fixed saving
counts most where a batch is short. The gain is 30 % at ``p = 0.001`` and 6 %
at ``p = 0.003`` for the gross code on GB200.

0.9.1: Faster ``decode_batch()``
--------------------------------

Release 0.9.1 made batched Relay BP decoding faster (`0.9.1 release notes
<https://github.com/NVIDIA/cudaq-qec/releases/tag/0.9.1>`__). ``decode()`` and
the decoder options did not change. On a GPU driver older than CUDA 12.4 the
decoder prints a warning and uses the batched Relay BP of 0.9.0.

On the hard syndrome on GB200, a BP iteration of one shot takes 1.13 µs in
0.9.1 against 4.01 µs in 0.9.0 for the gross code. For the two-gross code it
takes 3.59 µs against 13.05 µs. That is 3.5-3.6x on GB200 and 4.9-5.0x on
Rubin. On sampled shots 0.9.1 returns 3.0-3.6x more decodes per second than
0.9.0 on GB200 and 4.0-4.7x more on Rubin.

The 0.9.1 release notes give 3.5-4.9x on GB200 and 4.7-5.6x on Rubin for the
gross code. Those figures come from a different experiment with different
settings. This study measures 3.0-3.5x and 4.0-4.7x for the gross code.

A slow shot costs less in 0.9.1. A ``decode_batch()`` call returns when its
slowest shot is done. For the gross code at ``p = 0.002`` on GB200, a 0.9.0
batch of 32,768 shots takes 9.7-12.3 s, and 17.9 s when one shot runs all
18,080 iterations. In 0.9.1 a batch of the same size takes 3.1-3.8 s, and
4.3-5.0 s with such a shot.

For a given circuit and GPU, the hard syndrome gives a floor for the time per
iteration and a peak for the iterations per second. Every shot of the batch
runs all iterations, so no shot waits for a slower one. On sampled shots the
time per iteration is above that floor. How far above depends on the batch
size and on how unevenly the iterations are spread over the shots of the
batch.

The gain is larger on the newer GPU. Batched decoding in 0.9.0 runs at the
same speed on Rubin as on GB200, and in 0.9.1 it is 1.36-1.39x faster on Rubin.

Throughput at All Three Error Rates
+++++++++++++++++++++++++++++++++++

.. image:: ../../../assets/docs/relaybp_release_decodes_per_s.png
   :align: center
   :alt: Decodes per second by CUDA-Q QEC release for both codes, decode() and decode_batch(), at p = 0.001, 0.002 and 0.003, on GB200 and Rubin

The table gives the speedup in decodes per second as the range over the three
values of ``p``.

.. list-table:: Speedup in decodes per second over ``p = 0.001``, ``0.002`` and ``0.003``
   :header-rows: 1
   :widths: 22 14 10 18 18 18

   * - Call
     - Code
     - GPU
     - 0.8.1 to 0.9.0
     - 0.9.0 to 0.9.1
     - 0.8.1 to 0.9.1
   * - ``decode()``
     - Gross
     - GB200
     - 2.2-2.3x
     - 1.0x
     - 2.2-2.3x
   * - ``decode()``
     - Gross
     - Rubin
     - 2.3-2.4x
     - 1.0-1.1x
     - 2.5-2.6x
   * - ``decode()``
     - Two-gross
     - GB200
     - 2.1x
     - 1.0x
     - 2.1x
   * - ``decode()``
     - Two-gross
     - Rubin
     - 2.2-2.3x
     - 1.1x
     - 2.3-2.5x
   * - ``decode_batch()``
     - Gross
     - GB200
     - 1.1-1.3x
     - 3.0-3.5x
     - 3.5-4.6x
   * - ``decode_batch()``
     - Gross
     - Rubin
     - 1.1-1.2x
     - 4.0-4.7x
     - 4.5-5.9x
   * - ``decode_batch()``
     - Two-gross
     - GB200
     - 1.1-1.2x
     - 3.1-3.6x
     - 3.8-4.0x
   * - ``decode_batch()``
     - Two-gross
     - Rubin
     - 1.1-1.2x
     - 4.3-4.7x
     - 4.9-5.1x

Throughput falls as ``p`` grows because a shot needs more iterations. For the
gross code that is about 38 on average at ``p = 0.001`` and about 146 at
``p = 0.003``. The speedup of 0.9.1 holds at every ``p``.

Time per BP Iteration
+++++++++++++++++++++

.. image:: ../../../assets/docs/relaybp_release_us_per_iter.png
   :align: center
   :alt: Time per BP iteration by CUDA-Q QEC release for both codes, decode() and decode_batch(), on sampled shots and on the hard syndrome, on GB200 and Rubin

The table gives the time per BP iteration on the hard syndrome, in µs.

.. list-table:: Time per BP iteration on the hard syndrome, in µs
   :header-rows: 1
   :widths: 14 30 9 9 9 9 20

   * - Code
     - Call
     - GPU
     - 0.8.1
     - 0.9.0
     - 0.9.1
     - 0.9.1 over 0.8.1
   * - Gross
     - ``decode()``
     - GB200
     - 27.01
     - 11.06
     - 11.06
     - 2.4x
   * - Gross
     - ``decode()``
     - Rubin
     - 23.41
     - 9.09
     - 9.08
     - 2.6x
   * - Gross
     - ``decode_batch()`` of 32,768
     - GB200
     - 3.99
     - 4.01
     - 1.13
     - 3.5x
   * - Gross
     - ``decode_batch()`` of 32,768
     - Rubin
     - 4.10
     - 4.11
     - 0.83
     - 4.9x
   * - Two-gross
     - ``decode()``
     - GB200
     - 39.78
     - 20.08
     - 20.08
     - 2.0x
   * - Two-gross
     - ``decode()``
     - Rubin
     - 31.28
     - 13.85
     - 13.64
     - 2.3x
   * - Two-gross
     - ``decode_batch()`` of 8,192
     - GB200
     - 12.95
     - 13.05
     - 3.59
     - 3.6x
   * - Two-gross
     - ``decode_batch()`` of 8,192
     - Rubin
     - 13.05
     - 13.09
     - 2.62
     - 5.0x

For ``decode_batch()`` the time per iteration is the batch time divided by the
iterations of all its shots. So 1.13 µs per iteration at 32,768 shots means
that one pass over the whole batch takes 37 ms.

On sampled shots an iteration takes longer than on the hard syndrome: 1.04-1.45x
for ``decode()`` and 1.04-1.68x for ``decode_batch()``. The sampled time
also holds the fixed cost of each call. In a batch it also holds the stretch
where only a few shots are still running.

GB200 and Rubin
+++++++++++++++

``decode_batch()`` in 0.8.1 and 0.9.0 runs at nearly the same speed on both
GPUs. On the hard syndrome the time per iteration differs by at most 3 %, and
on sampled shots Rubin is up to 9 % faster. In 0.9.1 ``decode_batch()`` is
1.36-1.39x faster on Rubin, on sampled shots and on the hard syndrome alike.
So the step from 0.9.0 to 0.9.1 is larger on Rubin than on GB200.

``decode()`` on sampled shots is 1.08-1.23x faster on Rubin for the gross code
and 1.23-1.47x for the two-gross code.

On Rubin the sampled ``decode()`` rows of 0.9.1 are 5-13 % above those of
0.9.0. The two versions are equal on GB200 within 0.4 % and on the hard
syndrome on Rubin within 2 %, and 0.9.1 did not change ``decode()``. On Rubin
the versions ran as separate jobs on one node, next to other jobs of the study.
We read the 5-13 % as a difference in host load. It was not checked with a
rerun.

Decoding Results Across Versions
++++++++++++++++++++++++++++++++

All versions decode the same shots, which are sampled once with a fixed seed.

In ``decode_batch()``, 0.8.1 and 0.9.0 have the same iteration statistics and
the same logical errors at every point. Release 0.9.1 runs the same algorithm
with a different order of operations, so a single shot can decode differently
than in 0.9.0. Its mean iteration count stays within 0.5 % of 0.9.0.

In ``decode()``, 0.9.0 and 0.9.1 have the same iteration statistics at every
point. The mean iteration count of 0.8.1 differs from theirs by 5 % for the
gross code at ``p = 0.003`` and by less than 1 % elsewhere.

No version makes a logical error in the 5,000 ``decode()`` shots of any point.
The two-gross code has none in the 81,920 ``decode_batch()`` shots of any point
either. The gross code in ``decode_batch()`` has no error in 327,680 shots at
``p = 0.001`` and 2 errors at ``p = 0.002``, in every version. At ``p = 0.003``
it has 47, 47 and 52 errors for 0.8.1, 0.9.0 and 0.9.1. That step is not
statistically significant. A rerun of this point with 3,276,800 shots gave 543,
543 and 551 errors, and a paired test on those shots gives a p-value of 0.80.

Reproducibility
+++++++++++++++

With ``repeatable=True`` a rerun gives the same iteration count for every shot.
A second run of the same configuration on another GB200 node reproduced the
``decode_batch()`` throughput within 2 % and the ``decode()`` throughput within
9 %. The hard-syndrome time per iteration does not depend on the priors or on
the number of legs. Both changed it by less than 1 %.

``repeatable=True`` does not always make decoding slower. The option changes
the floating-point arithmetic, so a shot can take a different number of
iterations, and a ``decode_batch()`` call returns when its slowest shot is
done. Without ``repeatable``, the ``decode_batch()`` throughput of 0.8.1 and
0.9.0 on GB200 changed by -27 % to +50 %, depending on the point. That of
0.9.1 stayed within 1 %.

The timed region includes the work of the Python binding on the input and on
the returned results.

See Also
++++++++

* :ref:`Quantum Low-Density Parity-Check Decoder <qldpc_decoder>` -- the nv-qldpc-decoder overview
* :ref:`Improving Relay BP Decoding With Gamma Ensembles <ensemble_gamma_user_guide>` -- gamma ensembles for single-shot Relay BP
* :ref:`Sweeping Relay BP Stopping Criteria From a Single Run <relay_solutions_user_guide>` -- the accuracy and latency trade-off of RelayBP-N
* :ref:`C++ <nv_qldpc_decoder_api_cpp>` and :ref:`Python <nv_qldpc_decoder_api_python>` API reference

References
++++++++++

.. [1] T. Müller, T. Alexander, M. E. Beverland, M. Bühler, B. R. Johnson,
  T. Maurer and D. Vandeth, "Improved belief propagation is sufficient for
  real-time decoding of quantum memory" (2025).
  `arXiv:2506.01779 <https://arxiv.org/abs/2506.01779>`__
