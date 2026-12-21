import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for mekf_vs_ekf/config

import numpy as np
import matplotlib.pyplot as plt

from config import mu, r_LEO, R_planet

# Tilted-dipole field model (stage 1 of the magnetometer; full IGRF is stage 2, see
# ATTITUDE_ESTIMATION_NOTES.md) verified against:
# Crassidis, J. L., and Markley, F. L. "Fundamentals of Spacecraft Attitude
# Determination and Control." Appendix D.1.1 ("Dipole Model"), eqs. D.3-D.9.

# 2005 DGRF Gauss coefficients (nT) -- low-degree IGRF terms that define the dipole
G01 = -29554.63
G11 = -1669.05
H11 = 5077.99

def dipole_moment_inertial():
    """
    Earth's tilted-dipole moment vector (eq. D.4), treated as fixed in the inertial
    frame.

    Strictly, m's components come from an Earth-fixed (ECEF) geomagnetic survey, so m
    rotates with Earth and would need an ECEF->ECI rotation (via sidereal time) at
    every instant to combine with a position vector r_N already in inertial frame.
    That rotation is skipped here: eq. D.7 notes a near-Earth orbit's angular rate is
    about 15x Earth's rotation rate, so m's ECEF orientation at t=0 is frozen and used
    as-is for the whole sim -- the same short-sim-duration approximation already used
    for the sun ephemeris in sun_sensor_model.py.

    Returns:
        (3,) np.array -- dipole moment vector, inertial frame, units nT*km^3 (a^3
                          folded in so it combines directly with r_N in km, per eq. D.5)
    """
    H0 = np.sqrt(G01**2 + G11**2 + H11**2)
    theta_m = np.arccos(G01 / H0)       # tilt from the rotation axis
    alpha_m = np.arctan2(H11, G11)      # longitude of the dipole's meridian

    m_hat = np.array([
        np.sin(theta_m) * np.cos(alpha_m),
        np.sin(theta_m) * np.sin(alpha_m),
        np.cos(theta_m)
    ])
    return R_planet**3 * H0 * m_hat

def magnetic_field_inertial(r_N, m_N):
    """
    Earth's magnetic field at position r_N, tilted-dipole model (eq. D.5).

    Arguments:
        r_N : (3,) array -- spacecraft position, inertial frame, km
        m_N : (3,) array -- dipole moment vector, inertial frame (see dipole_moment_inertial)

    Returns:
        (3,) np.array -- magnetic field vector, inertial frame, nT
    """
    r = np.linalg.norm(r_N)
    r_hat = r_N / r
    return (3 * np.dot(m_N, r_hat) * r_hat - m_N) / r**3

def magnetometer_measurement(r_N, m_N, BN, noise_std_rad=0.0):
    """
    Mock magnetometer: v_B = BN @ v_N, where v_N is the unit field direction at the
    spacecraft's position. Same measurement-model convention as
    sun_sensor_measurement() in sun_sensor_model.py.

    Arguments:
        r_N           : (3,) array -- spacecraft position, inertial frame, km
        m_N           : (3,) array -- dipole moment vector, inertial frame
        BN            : (3,3) array -- true attitude DCM (body wrt inertial)
        noise_std_rad : float -- std dev of small-angle sensor noise (rad)

    Returns:
        v_N      : (3,) array -- true field direction, inertial frame (unit vector)
        v_B_true : (3,) array -- noiseless sensor reading
        v_B_meas : (3,) array -- noisy sensor reading (unit vector)
    """
    B_N = magnetic_field_inertial(r_N, m_N)
    v_N = B_N / np.linalg.norm(B_N)
    v_B_true = BN @ v_N

    if noise_std_rad > 0.0:
        noise = np.random.normal(0.0, noise_std_rad, size=3)
        v_B_meas = v_B_true + np.cross(noise, v_B_true)
        v_B_meas = v_B_meas / np.linalg.norm(v_B_meas)
    else:
        v_B_meas = v_B_true.copy()

    return v_N, v_B_true, v_B_meas

if __name__ == "__main__":
    # Same synthetic circular-orbit geometry as mekf_earth_sensor_test.py (Rodrigues
    # rotation of an initial position vector about a tilted orbit-normal k), reusing
    # mu/r_LEO from config.py for the physical orbital rate.
    i_r0 = np.array([0.0, 1.0, 0.0])
    k = np.array([0.3, 0.0, 0.95])
    k = k / np.linalg.norm(k)
    theta_dot = np.sqrt(mu / r_LEO**3)

    dt = 10.0
    period = 2 * np.pi / theta_dot
    t_array = np.arange(0.0, period, dt)

    BN = np.eye(3)  # mock attitude: body frame aligned with inertial frame
    noise_std_rad = np.deg2rad(1.0)  # 1 deg sensor noise (magnetometers are coarse)
    m_N = dipole_moment_inertial()

    v_N_history = []
    v_B_meas_history = []
    B_mag_history = []

    for t in t_array:
        theta = theta_dot * t
        i_r = i_r0 * np.cos(theta) + np.cross(k, i_r0) * np.sin(theta)
        r_N = r_LEO * i_r

        v_N, v_B_true, v_B_meas = magnetometer_measurement(r_N, m_N, BN, noise_std_rad)
        v_N_history.append(v_N)
        v_B_meas_history.append(v_B_meas)
        B_mag_history.append(np.linalg.norm(magnetic_field_inertial(r_N, m_N)))

    v_N_history = np.array(v_N_history)
    v_B_meas_history = np.array(v_B_meas_history)
    B_mag_history = np.array(B_mag_history)

    plt.figure(figsize=(10, 8))

    plt.subplot(3, 1, 1)
    plt.plot(t_array, v_N_history)
    plt.title("Magnetic Field Direction in Inertial Frame (one orbit, dipole model)")
    plt.ylabel("v_N components")
    plt.legend(['n1', 'n2', 'n3'])
    plt.grid(True)

    plt.subplot(3, 1, 2)
    plt.plot(t_array, v_B_meas_history, '--')
    plt.title("Mock Magnetometer Output (BN = Identity)")
    plt.ylabel("v_B components")
    plt.legend(['b1 meas', 'b2 meas', 'b3 meas'])
    plt.grid(True)

    plt.subplot(3, 1, 3)
    plt.plot(t_array, B_mag_history)
    plt.title("Field Magnitude (1/r^3 falloff, varies with magnetic latitude)")
    plt.xlabel("Simulation Time (s)")
    plt.ylabel("|B| (nT)")
    plt.grid(True)

    plt.tight_layout()
    plt.show()
