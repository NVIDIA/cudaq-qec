# SPDX-FileCopyrightText: Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import cudaq
import cudaq_qec as qec
import pytest


@pytest.fixture(scope="function", autouse=True)
def setTarget():
    old_target = cudaq.get_target()
    cudaq.set_target('stim')
    yield
    cudaq.set_target(old_target)


@pytest.mark.parametrize("decoder_name", ["single_error_lut", "pymatching"])
@pytest.mark.parametrize("batched", [True, False])
@pytest.mark.parametrize("num_rounds", [5, 10])
@pytest.mark.parametrize("num_windows", [1, 2, 3])
def test_sliding_window_1(decoder_name, batched, num_rounds, num_windows):
    cudaq.set_random_seed(13)
    code = qec.get_code('surface_code', distance=5)
    p = 0.001
    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("x", cudaq.Depolarization2(p), 1)
    statePrep = qec.operation.prep0
    nShots = 1000

    dem = qec.z_dem_from_memory_circuit(code,
                                        statePrep,
                                        num_rounds,
                                        noise,
                                        decompose_errors=True)
    num_syndromes_per_round = code.get_num_z_stabilizers()
    effective_num_rounds = (dem.detector_error_matrix.shape[0] //
                            num_syndromes_per_round)

    # Inject only one error per shot. This will keep the number of mismatches
    # low, and any debug should be straightforward.
    syndromes = np.zeros((nShots, dem.detector_error_matrix.shape[0]),
                         dtype=np.uint8)
    np.random.seed(13)
    for shot in range(nShots):
        # Pick a single random error to inject
        col = np.random.randint(0, dem.detector_error_matrix.shape[1])
        syndromes[shot, :] = dem.detector_error_matrix[:, col].T

    # First compare the results of the full decoder to the sliding window
    # decoder using an inner decoder of the full window size. The results should
    # be the same. The full decoder must use the same merge_strategy as the
    # sliding window's inner decoder (below): a faithful DEM can contain
    # parallel matching edges, and the two decoders only agree if they combine
    # those edges identically.
    full_decoder = qec.get_decoder(decoder_name,
                                   dem.detector_error_matrix,
                                   merge_strategy='smallest_weight')

    sw_as_full_decoder = qec.get_decoder(
        "sliding_window",
        dem.detector_error_matrix,
        window_size=effective_num_rounds - num_windows + 1,
        step_size=1,
        num_syndromes_per_round=num_syndromes_per_round,
        straddle_start_round=False,
        straddle_end_round=True,
        error_rate_vec=np.array(dem.error_rates),
        inner_decoder_name=decoder_name,
        inner_decoder_params={
            'dummy_param': 1,
            'merge_strategy': 'smallest_weight'
        })

    if batched:
        full_results = full_decoder.decode_batch(syndromes)
        sw_results = sw_as_full_decoder.decode_batch(syndromes)
        num_mismatches = np.count_nonzero(
            np.any(full_results.result != sw_results.result, axis=1))
        assert num_mismatches == 0

    else:
        num_mismatches = 0
        for syndrome in syndromes:
            r1 = full_decoder.decode(syndrome)
            r2 = sw_as_full_decoder.decode(syndrome)
            if not np.array_equal(r1.result, r2.result):
                num_mismatches += 1
        assert num_mismatches == 0


@pytest.mark.parametrize("decoder_name", ["single_error_lut", "pymatching"])
def test_soft_syndromes_decode_like_hard_ones(decoder_name):
    # A syndrome value is P(|1>), so 0.9 must decode like 1 in every window,
    # not only the first.
    code = qec.get_code('surface_code', distance=3)
    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("x", cudaq.Depolarization2(0.001), 1)
    dem = qec.z_dem_from_memory_circuit(code,
                                        qec.operation.prep0,
                                        5,
                                        noise,
                                        decompose_errors=True)
    H = dem.detector_error_matrix
    sw = qec.get_decoder(
        "sliding_window",
        H,
        window_size=2,
        step_size=1,
        num_syndromes_per_round=code.get_num_z_stabilizers(),
        error_rate_vec=np.array(dem.error_rates),
        inner_decoder_name=decoder_name,
        inner_decoder_params={'merge_strategy': 'smallest_weight'})

    # One shot per error mechanism.
    syndromes = np.ascontiguousarray(H.T, dtype=np.float64)
    hard = sw.decode_batch(syndromes).result
    soft = sw.decode_batch(0.9 * syndromes).result
    np.testing.assert_array_equal(hard, soft)


@pytest.mark.parametrize("code_name", ['steane', 'repetition', 'surface_code'])
@pytest.mark.parametrize("num_windows", [1, 2, 3])
def test_sliding_window_boundary_layout(code_name, num_windows):
    # A full both-basis DEM has a non-uniform detector layout: the first and
    # last detector layers (the boundaries) carry only the fixed basis, so they
    # are narrower than the interior layers. The sliding window handles this via
    # num_boundary_syndromes, and must agree with a full decoder. The
    # repetition code has no X stabilizers, so it exercises the degenerate
    # uniform (boundary width == interior width) path.
    cudaq.set_random_seed(13)
    code = qec.get_code(code_name, distance=3)
    numX = code.get_num_x_stabilizers()
    numZ = code.get_num_z_stabilizers()
    interior = numX + numZ
    num_boundary = numZ  # prep0 => Z is the fixed (boundary) basis

    p = 0.001
    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("x", cudaq.Depolarization2(p), 1)

    # Choose num_rounds so the padded layout gives the requested num_windows
    # with window_size = padded_rounds - num_windows + 1, step_size = 1.
    num_rounds = 6
    dem = qec.dem_from_memory_circuit(code, qec.operation.prep0, num_rounds,
                                      noise)
    H = np.asarray(dem.detector_error_matrix)
    rows, cols = H.shape
    # Padded (uniform) layout has one extra (interior-boundary) block at each
    # boundary, i.e. num_rounds + 1 layers.
    padded_rounds = (rows + 2 * (interior - num_boundary)) // interior
    assert padded_rounds == num_rounds + 1
    window_size = padded_rounds - num_windows + 1

    # Both decoders get the error rates: the LUT breaks syndrome collisions by
    # likelihood, so a full decoder without them would resolve differently.
    full_decoder = qec.get_decoder('single_error_lut',
                                   dem.detector_error_matrix,
                                   error_rate_vec=np.array(dem.error_rates))
    sw = qec.get_decoder("sliding_window",
                         dem.detector_error_matrix,
                         window_size=window_size,
                         step_size=1,
                         num_syndromes_per_round=interior,
                         num_boundary_syndromes=num_boundary,
                         straddle_start_round=False,
                         straddle_end_round=True,
                         error_rate_vec=np.array(dem.error_rates),
                         inner_decoder_name="single_error_lut",
                         inner_decoder_params={'dummy_param': 1})

    # Inject one error mechanism per shot (a DEM column) in the unpadded
    # boundary layout, and confirm the observable prediction matches the full
    # decoder.
    np.random.seed(13)
    nShots = 300
    O = np.asarray(dem.observables_flips_matrix)
    num_mismatches = 0
    for _ in range(nShots):
        col = np.random.randint(0, cols)
        syndrome = H[:, col].astype(np.uint8)
        r_full = np.asarray(full_decoder.decode(syndrome).result) > 0.5
        r_sw = np.asarray(sw.decode(syndrome).result) > 0.5
        of_full = (O @ r_full.astype(np.uint8)) % 2
        of_sw = (O @ r_sw.astype(np.uint8)) % 2
        if not np.array_equal(of_full, of_sw):
            num_mismatches += 1
    assert num_mismatches == 0


def _both_basis_surface_code_dem(num_rounds):
    """A distance-3 surface-code model with both detector bases, so that it has
    columns wider than two detectors, and its sliding-window layout."""
    cudaq.set_random_seed(13)
    code = qec.get_code('surface_code', distance=3)
    numX = code.get_num_x_stabilizers()
    numZ = code.get_num_z_stabilizers()
    noise = cudaq.NoiseModel()
    noise.add_all_qubit_channel("x", cudaq.Depolarization2(0.001), 1)
    dem = qec.dem_from_memory_circuit(code, qec.operation.prep0, num_rounds,
                                      noise)
    H = np.asarray(dem.detector_error_matrix)
    assert H.sum(axis=0).max() > 2
    layout = dict(num_syndromes_per_round=numX + numZ,
                  num_boundary_syndromes=numZ,
                  straddle_start_round=False,
                  straddle_end_round=True,
                  error_rate_vec=np.array(dem.error_rates),
                  inner_decoder_name="pymatching",
                  inner_decoder_params={'enable_correlations': True})
    num_layers = (H.shape[0] + 2 * numX) // (numX + numZ)
    return dem, layout, num_layers


def test_sliding_window_correlated_pymatching_needs_outer_observables():
    # Correlated matching checks how it splits a wide column against the
    # observables. A window can only pass on observables that the sliding
    # window itself was given.
    dem, layout, _ = _both_basis_surface_code_dem(6)
    with pytest.raises(ValueError, match="observable"):
        qec.get_decoder("sliding_window",
                        dem.detector_error_matrix,
                        window_size=4,
                        step_size=1,
                        **layout)


@pytest.mark.parametrize("num_windows", [1, 2, 3, 4])
def test_sliding_window_correlated_pymatching_matches_full_decoder(num_windows):
    # Each window's inner decoder is told which columns the window cut and
    # which observables its columns flip, so correlated matching can decode a
    # window. Inject every fault of the model on its own: the windows must
    # explain each syndrome exactly and predict the same observable flips as
    # one correlated decoder over the whole model.
    dem, layout, num_layers = _both_basis_surface_code_dem(6)
    H = np.asarray(dem.detector_error_matrix)
    O = np.asarray(dem.observables_flips_matrix)

    full_decoder = qec.get_decoder('pymatching',
                                   H,
                                   O=O,
                                   error_rate_vec=layout["error_rate_vec"],
                                   enable_correlations=True)
    sw = qec.get_decoder("sliding_window",
                         H,
                         O=O,
                         window_size=num_layers - num_windows + 1,
                         step_size=1,
                         **layout)

    syndromes = H.T.astype(np.uint8)
    full_errors = np.round(full_decoder.decode_batch(syndromes).result).astype(
        np.uint8)
    sw_errors = np.round(sw.decode_batch(syndromes).result).astype(np.uint8)

    np.testing.assert_array_equal((sw_errors @ H.T) % 2, syndromes)
    np.testing.assert_array_equal((sw_errors @ O.T) % 2,
                                  (full_errors @ O.T) % 2)


def test_sliding_window_correlated_pymatching_streams_rounds():
    # Fed one detector layer at a time, the sliding window decodes each window
    # as its rounds complete and returns its result with the last layer. That
    # result must equal the one for the same shot given whole.
    dem, layout, num_layers = _both_basis_surface_code_dem(6)
    H = np.asarray(dem.detector_error_matrix)
    O = np.asarray(dem.observables_flips_matrix)
    interior = layout["num_syndromes_per_round"]
    boundary = layout["num_boundary_syndromes"]
    widths = [boundary] + [interior] * (num_layers - 2) + [boundary]
    assert sum(widths) == H.shape[0]

    def make():
        return qec.get_decoder("sliding_window",
                               H,
                               O=O,
                               window_size=4,
                               step_size=1,
                               **layout)

    whole_decoder, streaming_decoder = make(), make()
    syndromes, _ = qec.dem_sampling(H, 20, np.full(H.shape[1], 0.02), seed=5)
    for syndrome in np.asarray(syndromes, dtype=np.uint8):
        expected = whole_decoder.decode(syndrome).result
        offset = 0
        for layer, width in enumerate(widths):
            result = streaming_decoder.decode(syndrome[offset:offset + width])
            offset += width
            if layer < num_layers - 1:
                assert len(result.result) == 0
        np.testing.assert_array_equal(result.result, expected)


def test_pymatching_parallel_edges_use_observable_faults():
    # Same detector syndrome with different observable flips are distinct
    # logical fault mechanisms. After #610 these stay as separate DEM columns,
    # which are parallel edges in the matching graph. This guards the two
    # PyMatching code paths: H-only construction must reject parallel edges,
    # while the observable-aware path must merge them and still decode.
    H = np.array([[1, 1]], dtype=np.uint8)
    O = np.array([[1, 0], [0, 1]], dtype=np.uint8)
    error_rates = np.array([0.1, 0.2], dtype=np.float64)

    # ASSERT: the H-only path keeps the default 'disallow' strategy, so building
    # a graph with two columns on the same edge raises rather than silently
    # collapsing the mechanisms.
    with pytest.raises(ValueError, match="Parallel edges not permitted"):
        qec.get_decoder("pymatching", H)

    # ASSERT: explicitly requesting observables permits independent parallel
    # edge merging; O is model data and does not select the output mode.
    decoder = qec.get_decoder("pymatching",
                              H,
                              O=O,
                              error_rate_vec=error_rates,
                              output="observables",
                              merge_strategy="independent")
    result = decoder.decode_batch(np.array([[1]], dtype=np.uint8))

    assert isinstance(result, qec.BatchDecoderResult)
    assert result.result.shape[0] == 1
    assert result.result.shape[1] > 0
    assert result.converged.tolist() == [True]


def test_backs_out_committed_errors_past_next_window_first_round():
    # Error column 2 touches D1 and D3, two rounds apart. With window_size=3
    # and step_size=2, window 0 commits it, and its flip of D3 (round 3, past
    # window 1's first round 2) must be backed out of window 1's syndrome.
    dem = qec.dem_from_stim_text("error(0.05) D0\n"
                                 "error(0.05) D0 D1\n"
                                 "error(0.25) D1 D3 L0\n"
                                 "error(0.01) D2\n"
                                 "error(0.01) D2 D3\n"
                                 "error(0.001) D3\n"
                                 "error(0.25) D3 D4 L1\n"
                                 "error(0.25) D4\n")
    H = np.array(dem.detector_error_matrix)
    O = np.array(dem.observables_flips_matrix)
    rates = list(dem.error_rates)
    syndrome = [0., 1., 0., 1., 0.]
    inner_params = {"merge_strategy": "smallest_weight"}
    sw = qec.get_decoder("sliding_window",
                         H,
                         O=O,
                         error_rate_vec=rates,
                         window_size=3,
                         step_size=2,
                         num_syndromes_per_round=1,
                         straddle_end_round=True,
                         inner_decoder_name="pymatching",
                         inner_decoder_params=inner_params)
    mono = qec.get_decoder("pymatching",
                           H,
                           O=O,
                           error_rate_vec=rates,
                           **inner_params)
    sw_errors = (np.array(sw.decode(syndrome).result) > 0.5).astype(int)
    mono_errors = (np.array(mono.decode(syndrome).result) > 0.5).astype(int)
    np.testing.assert_array_equal(O @ sw_errors % 2, O @ mono_errors % 2)
    np.testing.assert_array_equal(O @ sw_errors % 2, [1, 0])
