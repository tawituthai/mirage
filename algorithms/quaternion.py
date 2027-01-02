import numpy as np


def ep_compose(beta_BN, beta_FB):
    """
    Combine two rotations, N to B then B to F, into one -- N to F.

    Quaternions are scalar first, unit length, no units.
    Source: Schaub & Junkins, Eq. 3.97.
    """
    p0, p1, p2, p3 = beta_BN  # First rotation
    q0, q1, q2, q3 = beta_FB  # second rotation

    b0 = p0 * q0 - p1 * q1 - p2 * q2 - p3 * q3
    b1 = p0 * q1 + p1 * q0 + p2 * q3 - p3 * q2
    b2 = p0 * q2 - p1 * q3 + p2 * q0 + p3 * q1
    b3 = p0 * q3 + p1 * q2 - p2 * q1 + p3 * q0

    return np.array([b0, b1, b2, b3])


def normalize(q):
    """
    Scale a quaternion to unit length.

    Input: 4 numbers, scalar first, no units, any non-zero length.
    Output: the same rotation, with length 1.
    Raises ValueError if the length is nearly zero, nan or infinite.
    Source: Schaub & Junkins, Eq. 3.91 (unit-length constraint).
    """

    n = np.linalg.norm(q)
    if not np.isfinite(n) or (n < 1e-12):
        raise ValueError("Normalize quaternion of size nearly zero, or not an number")

    return q / n


def ep_to_mrp(beta_BN):
    """
    Convert a unit Quaternion to Modified Rodrigues Parameters (MRP)

    Input: unit quaternion, scalar first
    Output: 3 numbers, always with length <= 1. The same rotation as the
            input (e.g. beta_BN in, sigma_BN out), no units
    Assumes: input is unit length; does not check it
    Source: Schaub Eq. 3.134; sign flip select the short set, Eq. 3.139
    """

    if beta_BN[0] < 0:
        beta_BN = -beta_BN
    sigma_BN = beta_BN[1:] / (1 + beta_BN[0])
    return sigma_BN


def mrp_to_ep(sigma_BN):
    """
    Convert input MRP to unit Quaternion

    Input: any MRP
    Output: unit quaternion, scalar first. The same rotation as the
            input (e.g. sigma_BN in, beta_BN out), no units
    Assumes: Input is 3 element MRP; does not check it
    Source: Schaub Eq. 3.135
    """
    sigma2 = sigma_BN @ sigma_BN
    beta_0 = (1 - sigma2) / (1 + sigma2)
    beta_i = (2 * sigma_BN) / (1 + sigma2)
    return np.concatenate(([beta_0], beta_i))
