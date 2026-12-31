import numpy as np
from Basilisk.utilities import RigidBodyKinematics as rbk

def test_ep_to_dcm_z_rotation():
    th = np.deg2rad(30.0)
    beta = [np.cos(th/2), 0.0, 0.0, np.sin(th/2)]   # scalar-first, B relative to N
    C_BN = np.array(rbk.EP2C(beta))                 # v_B = [BN] v_N
    expected = np.array([[ np.cos(th), np.sin(th), 0],
                         [-np.sin(th), np.cos(th), 0],
                         [0, 0, 1]])
    assert np.allclose(C_BN, expected, atol=1e-12)