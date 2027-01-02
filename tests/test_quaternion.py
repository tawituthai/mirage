import numpy as np
import pytest
from Basilisk.utilities import RigidBodyKinematics as rbk

from algorithms.quaternion import ep_compose, ep_to_mrp, mrp_to_ep, normalize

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


def test_compose_matches_basilisk():
    rng = np.random.default_rng(seed=1)
    for _ in range(1000):
        beta_BN = normalize(rng.normal(size=4))
        beta_FB = normalize(rng.normal(size=4))
        expected = rbk.addEP(beta_BN, beta_FB)  # first rotation first
        assert np.allclose(ep_compose(beta_BN, beta_FB), expected, rtol=0, atol=TOL)


def test_mrp_90_deg():
    test_quaternion = np.array([S, 0, 0, S])
    expected = np.array([0, 0, np.tan(np.pi / 8)])
    assert np.allclose(ep_to_mrp(test_quaternion), expected, rtol=0, atol=TOL)


def test_mrp_identity():
    test_quaternion = np.array([1, 0, 0, 0])
    expected = np.zeros(3)
    assert np.allclose(ep_to_mrp(test_quaternion), expected, rtol=0, atol=TOL)

    test_quaternion = np.array([-1, 0, 0, 0])
    assert np.allclose(ep_to_mrp(test_quaternion), expected, rtol=0, atol=TOL)


def test_mrp_270_deg():
    test_quaternion = np.array([-S, 0, 0, S])
    expected = np.array([0, 0, -np.tan(np.pi / 8)])
    assert np.allclose(ep_to_mrp(test_quaternion), expected, rtol=0, atol=TOL)


def test_mrp_matches_basilisk():
    rng = np.random.default_rng(seed=1)
    for _ in range(1000):
        # Create random quaternion, beta
        beta = normalize(rng.normal(size=4))
        # Convert the quaternion to MRP, sigma
        sigma = ep_to_mrp(beta)

        # Check 1: always the short way round (length at most 1)
        assert np.linalg.norm(sigma) <= 1 + TOL

        # Check 2: ep_to_mrp keeps the same attitude (same DCM)
        assert np.allclose(rbk.EP2C(beta), rbk.MRP2C(sigma), rtol=0, atol=TOL)

        # Check 3: round trip, mrp_to_ep brings back the same attitude
        assert np.allclose(rbk.EP2C(beta), rbk.EP2C(mrp_to_ep(sigma)), rtol=0, atol=TOL)
