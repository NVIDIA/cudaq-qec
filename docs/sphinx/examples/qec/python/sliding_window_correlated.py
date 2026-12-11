# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Sliding window decoding with correlated matching as the inner decoder, on a
# surface-code model that keeps its correlated error mechanisms as single
# columns. Shown in the sliding window API documentation and run as a test, so
# it checks its own result.
# [Begin Documentation]
import cudaq
import cudaq_qec as qec
import numpy as np

cudaq.set_target('stim')
num_rounds = 6
code = qec.get_code('surface_code', distance=3)
noise = cudaq.NoiseModel()
noise.add_all_qubit_channel("x", cudaq.Depolarization2(0.001), 1)

# The default decompose_errors=False keeps an error that fires more than two
# detectors as one column, which is what correlated matching needs.
dem = qec.dem_from_memory_circuit(code, qec.operation.prep0, num_rounds, noise)
H = np.asarray(dem.detector_error_matrix)
O = np.asarray(dem.observables_flips_matrix)

# Pass O to the sliding window: it hands each window its own columns of O and
# the list of columns that the window cut, which the inner decoder asks for.
decoder = qec.get_decoder("sliding_window",
                          H,
                          O=O,
                          error_rate_vec=np.array(dem.error_rates),
                          window_size=4,
                          step_size=1,
                          num_syndromes_per_round=code.get_num_x_stabilizers() +
                          code.get_num_z_stabilizers(),
                          num_boundary_syndromes=code.get_num_z_stabilizers(),
                          inner_decoder_name="pymatching",
                          inner_decoder_params={"enable_correlations": True})

# Decode the syndrome of one correlated error, the first column that fires
# four detectors.
column = int(np.flatnonzero(H.sum(axis=0) == 4)[0])
syndrome = H[:, column].astype(np.uint8)
result = decoder.decode(syndrome)
errors = np.round(result.result).astype(np.uint8)
print("columns in the correction:", np.flatnonzero(errors).tolist())
print("observable flips:", ((O @ errors) % 2).tolist())

assert result.converged
assert np.array_equal((H @ errors) % 2, syndrome)
assert np.array_equal((O @ errors) % 2, O[:, column])
