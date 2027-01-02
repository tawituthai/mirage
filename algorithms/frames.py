import numpy as np


def hill_dcm(r_N, v_N):
    """
    Build the matrix [HN] that turns inertial components into Hill
    components: v_H = [HN] v_N.

    Input: r_N position from Earth's centre (m), v_N velocity (m/s),
           both 3-element arrays (3,) in Inertial frame
    Output: 3x3 matrix, no units. Rows: radial, along-track, cross-track
    Raises: ValueError for wrong shape, parallel, zero or Nan inputs
    Source: Schaub & Junkins, §13.3 (matrix [ON]) and Eq. 3.17
    """
    if np.shape(r_N) != (3,) or np.shape(v_N) != (3,):
        raise ValueError("Bad shape: r_N and v_N must each have shape (3,)")

    h_N = np.cross(r_N, v_N)
    h_mag = np.linalg.norm(h_N)

    if not np.isfinite(h_mag) or (
        h_mag <= 1e-12 * np.linalg.norm(r_N) * np.linalg.norm(v_N)
    ):
        raise ValueError("r_N and v_N are parallel, zero or Nan")

    radial_term = r_N / np.linalg.norm(r_N)
    crosstrack_term = h_N / h_mag
    alongtrack_term = np.cross(crosstrack_term, radial_term)

    return np.array([radial_term, alongtrack_term, crosstrack_term])
