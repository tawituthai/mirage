import numpy as np
import pytest
from Basilisk.utilities import orbitalMotion

from algorithms.frames import hill_dcm

TOL = 1e-12  # for matrices, no units
TOL_POS = 1e-6  # for positions, m
TOL_VEL = 1e-9  # for velocities, m/s

R1_N = np.array([7e6, 0, 0])  # point 1, m
R2_N = np.array([0, 7e6, 0])  # point 2, m


def test_point_1_is_identity():
    # Expect [HN] to be Identity matrix because Hill axes line up exactly with
    # the inertial axes

    V1_N = np.array([0, 7500, 0])
    HN = hill_dcm(R1_N, V1_N)
    expected = np.identity(3)
    assert np.allclose(HN, expected, rtol=0, atol=TOL)


def test_point_2_circular_orbit():
    # Purpose: Catches rows and columns mixed up

    V2_N = np.array([-7500, 0, 0])
    HN = hill_dcm(R2_N, V2_N)

    # catches rows and columns mixed up.
    R2_H = HN @ R2_N
    R2_H_expected = np.array([7e6, 0, 0])
    assert np.allclose(R2_H, R2_H_expected, rtol=0, atol=TOL_POS)

    # catches swapped along-track and cross-track rows
    V2_H = HN @ V2_N
    V2_H_expected = np.array([0, 7500, 0])
    assert np.allclose(V2_H, V2_H_expected, rtol=0, atol=TOL_VEL)


def test_same_hill_velocity_at_both_points():
    # Catches the belief that along-track always equals the velocity direction
    V1_N = np.array([1000, 7500, 0])
    HN_1 = hill_dcm(R1_N, V1_N)
    V1_H = HN_1 @ V1_N
    expected_1 = np.array([1000, 7500, 0])
    assert np.allclose(V1_H, expected_1, rtol=0, atol=TOL_VEL)

    V2_N = np.array([-7500, 1000, 0])
    HN_2 = hill_dcm(R2_N, V2_N)
    V2_H = HN_2 @ V2_N
    expected_2 = np.array([1000, 7500, 0])
    assert np.allclose(V2_H, expected_2, rtol=0, atol=TOL_VEL)


def test_round_trip_returns_original():
    # It is a true rotation: lengths kept, can be undone
    r_N = np.array([4e6, -5e6, 3e6])  # m
    v_N = np.array([5000, 2000, -4500])  # m/s
    HN = hill_dcm(r_N, v_N)

    # Test position vector, Convert to Hill frame, then from Hill back to Inertial frame
    r_round_trip = HN.T @ (HN @ r_N)
    assert np.allclose(r_round_trip, r_N, rtol=0, atol=TOL_POS)

    # Test velocity vector, Convert to Hill frame, then from Hill back to Inertial frame
    v_round_trip = HN.T @ (HN @ v_N)
    assert np.allclose(v_round_trip, v_N, rtol=0, atol=TOL_VEL)


def test_hill_dcm_is_rotation_matrix():
    # It is a true rotation: lengths kept, can be undone
    r_N = np.array([4e6, -5e6, 3e6])  # m
    v_N = np.array([5000, 2000, -4500])  # m/s
    HN = hill_dcm(r_N, v_N)

    # Check if A @ A.T equal identity matrix
    assert np.allclose(HN @ HN.T, np.identity(3), rtol=0, atol=TOL)

    # Check if DET is 1
    assert np.allclose(np.linalg.det(HN), 1, rtol=0, atol=TOL)


def test_rejects_parallel_r_and_v():
    # Bad input is refused
    r_N = np.array([4e6, -5e6, 3e6])  # m
    v_N = np.array([4000, -5000, 3000])  # m/s

    with pytest.raises(ValueError, match="parallel"):
        hill_dcm(r_N, v_N)


def test_hill_dcm_matches_basilisk():
    # Output from our function must match Basilisk

    rng = np.random.default_rng(seed=1)
    for _ in range(1000):
        r_N = 7e6 * rng.normal(size=3)
        v_N = 7500 * rng.normal(size=3)
        expected = orbitalMotion.hillFrame(r_N, v_N)
        assert np.allclose(hill_dcm(r_N, v_N), expected, rtol=0, atol=TOL)


def test_rejects_wrong_shape():
    # Bad input is refused, expected shape (3,)

    # One bad input at a time, so each half of the check is tested
    good_r_N = np.array([4e6, -5e6, 3e6])  # m
    good_v_N = np.array([5000, 2000, -4500])  # m/s

    with pytest.raises(ValueError, match="Bad shape"):
        hill_dcm(good_r_N.reshape(1, 3), good_v_N)

    with pytest.raises(ValueError, match="Bad shape"):
        hill_dcm(good_r_N, good_v_N.reshape(1, 3))
