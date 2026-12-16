Performance Studies
===================

In-depth performance studies of CUDA-Q QEC decoders on CPUs and NVIDIA GPUs -- measuring
decode latency, logical error rate, and the trade-offs behind decoder tuning knobs.

* :ref:`Gamma ensembles <ensemble_gamma_user_guide>` -- how ensembling Relay BP gamma
  trajectories narrows the decode-latency tail, improving the logical error rate under
  hard decode deadlines by up to **~89x** on bivariate-bicycle codes (measured on a
  single GB200 with CUDA-Q QEC 0.7.0).
* :ref:`Sweeping Relay BP Stopping Criteria <relay_solutions_user_guide>` -- how recording every
  Relay BP convergence replaces a per-``stop_nconv`` sweep of full decode runs with one
  recording run plus offline post-processing, reproducing every RelayBP-N result exactly.
* :ref:`Relay BP performance across releases <relay_bp_release_perf_user_guide>` -- how much
  faster Relay BP decoding became from CUDA-Q QEC 0.8.1 to 0.9.1 on bivariate-bicycle codes,
  ``decode()`` by **2.1-2.6x** and ``decode_batch()`` by **3.5-5.9x**, and which change in
  each release produced the gain (measured on a single GB200 and a single Rubin GPU).
* :ref:`Min-LLR OSD initialization <minllr_osd_user_guide>` -- how
  ``osd_init_method="min_llr"`` lets a 10-iteration BP+OSD decoder beat a 60-iteration
  one by up to **~100x** in logical error rate on joint-XYZ circuit-level DEMs of
  bivariate-bicycle codes, and makes correlated (joint XYZ) BP+OSD decoding more accurate
  than uncorrelated (split X/Z) decoding.
* :ref:`tcbp_jobs_user_guide` -- accuracy and serial latency compared with
  Tesseract long beam, and the trade-off between retaining shots and reducing
  logical errors when selecting by the JOBS gap.
* :ref:`nv_fusion_latency_user_guide` -- how overlapping decoding
  with syndrome acquisition bounds the final-round response latency of long-running
  surface-code experiments.
* :ref:`noise_learning_user_guide` -- learning time and rate accuracy as the
  number of shots and passes changes, and decoding with uniform, learned,
  and oracle priors on a bivariate-bicycle code.
