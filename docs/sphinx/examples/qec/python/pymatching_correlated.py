# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Correlated matching with the pymatching decoder: a detector error matrix with
# one column wider than two detectors, decoded with enable_correlations. Shown
# in the pymatching API documentation and run as a test, so it checks its own
# result.
# [Begin Documentation]
import numpy as np
import cudaq_qec as qec

# One row per detector, one column per error mechanism. Column 4 fires all four
# detectors: it is one correlated mechanism, which the decoder splits into the
# D0-D1 edge (column 0) and the D2-D3 edge (column 3).
H = np.array(
    [
        [1, 1, 0, 0, 1],  # D0
        [1, 0, 1, 0, 1],  # D1
        [0, 0, 0, 1, 1],  # D2
        [0, 0, 0, 1, 1],  # D3
    ],
    dtype=np.uint8)
# Only the D0 boundary edge (column 1) flips the observable.
O = np.array([[0, 1, 0, 0, 0]], dtype=np.uint8)
error_rates = np.array([0.001, 0.3, 0.3, 0.15, 0.1])

decoder = qec.get_decoder("pymatching",
                          H,
                          O=O,
                          error_rate_vec=error_rates,
                          output="observables",
                          enable_correlations=True)

# Every detector fires. On their own, D0 and D1 are cheaper to explain with
# their two boundary edges, which flips the observable. Matching D2-D3 makes
# the correlated mechanism likely, so the second pass explains D0 and D1 with
# the D0-D1 edge instead and the observable is not flipped.
result = decoder.decode(np.array([1, 1, 1, 1], dtype=np.uint8))
print("observable flip:", result.result)

assert result.converged
assert list(result.result) == [0.0]
