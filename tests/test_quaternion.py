import numpy as np
import pytest

from algorithms.quaternion import ep_compose, normalize

S = 1 / np.sqrt(2)  # cos(45 degree) = sin(45 degree)
TOL = 1e-12  # allowed rounding error


def test_no_rotation_first():
    beta_BN = np.array([1.0, 0.0, 0.0, 0.0])  # no rotation
    beta_FB = np.array([S, S, 0.0, 0.0])  # +90 degree about axis 1
    expected = np.array([S, S, 0.0, 0.0])
    assert np.allclose(ep_compose(beta_BN, beta_FB), expected, rtol=0, atol=TOL)


def test_same_axis():
    beta_BN = np.array([S, 0, 0, S])  # +90 deg about axis 3
    beta_FB = np.array([S, 0, 0, S])  # +90 deg about axis 3
    expected = np.array([0, 0, 0, 1])
    assert np.allclose(ep_compose(beta_BN, beta_FB), expected, rtol=0, atol=TOL)


def test_order_matters():
    beta_BN = np.array([S, 0, 0, S])  # +90 deg about axis 3
    beta_FB = np.array([S, S, 0, 0])  # +90 deg about axis 1
    expected = np.array([0.5, 0.5, 0.5, 0.5])
    assert np.allclose(ep_compose(beta_BN, beta_FB), expected, rtol=0, atol=TOL)


def test_normalize_rejects_zero():
    with pytest.raises(ValueError):
        normalize(np.array([0.0, 0.0, 0.0, 0.0]))


def test_normalize_scales_to_unit():
    test_quaternion = np.array([2, 0, 0, 0])
    expected = np.array([1, 0, 0, 0])
    assert np.allclose(normalize(test_quaternion), expected, rtol=0, atol=TOL)


def test_normalize_all_equal():
    test_quaternion = np.array([1, 1, 1, 1])
    expected = np.array([0.5, 0.5, 0.5, 0.5])
    assert np.allclose(normalize(test_quaternion), expected, rtol=0, atol=TOL)


def test_normalize_rejects_nan():
    test_quaternion = np.array([np.nan, 0, 0, 0])
    with pytest.raises(ValueError):
        normalize(test_quaternion)
