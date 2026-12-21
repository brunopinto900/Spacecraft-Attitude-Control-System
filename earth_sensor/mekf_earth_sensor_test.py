"""
Wires the existing MEKF (see mekf_vs_ekf.py) to the Earth/nadir sensor only.

v_N_nadir(t) = -i_r(t), the (negative) unit position vector of the spacecraft in
orbit -- same quantity already computed in main.py's Inertial2Hill/orbitalElements2Inertial,
reproduced here with a simple synthetic circular orbit so this script stays standalone.

v_B is already provided by the Earth sensor after its own horizon-detection chain
(limb crossing / image centroid -> reconstructed nadir unit vector in body frame);
synthesized directly here (v_B = BN_true @ v_N), no noise for now.

Expected result: unlike the sun sensor (static v_N), nadir rotates with the orbit, so
the sensor's instantaneous null-space direction (the current v_N) also rotates. Near
t=0 (spacecraft held static, nadir ~ -n2 ~ -b2), the attitude-error component about b2
should persist/drift exactly like the sun-sensor case -- but as the orbit progresses and
nadir sweeps away from b2, that same component should eventually start getting corrected
too, since it's no longer in the (now different) null space. Full 3-axis observability
emerges over time from this sensor alone, which would NOT happen if the spacecraft were
commanded to nadir-point (keeping one body axis continuously aligned with nadir) -- in
that case the rotation about that axis stays permanently unobservable to this sensor.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for mekf_vs_ekf/config

import numpy as np
import matplotlib.pyplot as plt

from mekf_vs_ekf import MEKF, A_of_q, quat_mul, delta_q, error_vector
from config import mu, r_LEO

DEG = np.pi / 180.0

# Synthetic circular orbit: i_r(t) rotates about a tilted orbit-normal axis k, starting
# at i_r(0) = (0,1,0) so that v_N_nadir(0) = (0,-1,0), matching the sun sensor's convention.
# See orbit_normal_visualization.py / orbit_normal_visualization.png for a 3D picture of
# k and the nadir path it traces out over one orbit.
i_r0 = np.array([0.0, 1.0, 0.0])
# k must satisfy k . i_r0 = 0 (the orbit normal is perpendicular to the position vector,
# which always lies in the orbital plane). Zero n2 component guarantees that dot product
# is zero automatically, with no explicit projection/orthogonalization needed. The n1/n3
# split (0.3 / 0.95, arbitrary) just tilts the orbit so it isn't a flat equatorial one.
k = np.array([0.3, 0.0, 0.95])
k = k / np.linalg.norm(k)  # orbit-normal axis, chosen tilted (not aligned with n1/n2/n3)
theta_dot = np.sqrt(mu / r_LEO**3)  # rad/s, same orbital rate as the rest of the project

def nadir_vector(t):
    theta = theta_dot * t
    i_r = i_r0 * np.cos(theta) + np.cross(k, i_r0) * np.sin(theta)  # k . i_r0 = 0
    return -i_r / np.linalg.norm(i_r)

q_true = np.array([0.0, 0.0, 0.0, 1.0])  # BN = I: body starts aligned with inertial, held static

# Same initial attitude error as the sun sensor test, for a direct comparison
err_axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
err_angle = 10 * DEG
q_hat0 = quat_mul(delta_q(err_axis * err_angle), q_true)

mekf = MEKF(q_hat0, sigma0=0.5 * DEG)

dt = 5.0
orbit_period = 2 * np.pi / theta_dot
n_steps = int(orbit_period / dt)

t_history = [0.0]
dtheta_history = [error_vector(q_true, mekf.q)]

for k_step in range(1, n_steps + 1):
    t = k_step * dt

    # Propagation: spacecraft held static (w_true = 0), no gyro noise for now.
    mekf.predict(w=np.zeros(3), dt=dt, sigma_g=0.0)

    v_N = nadir_vector(t)
    v_B = A_of_q(q_true) @ v_N  # Earth sensor output after its DSP chain, no noise
    mekf.correct(v_B, v_N, sigma=1e-6)  # near-zero sigma: noise-free measurement
    # Deliberately noise-free: this test isolates the pure observability/null-space
    # mechanism, which noise would blur. Contrast magnetometer_bias_test.py, which
    # uses real noise because it needs to separate a systematic bias from the noise
    # floor -- without noise there'd be nothing to distinguish "biased" from "not".

    t_history.append(t)
    dtheta_history.append(error_vector(q_true, mekf.q))

t_history = np.array(t_history)
dtheta_history = np.degrees(np.array(dtheta_history))

plt.figure(figsize=(9, 5))
plt.plot(t_history, dtheta_history[:, 0], label='error about b1')
plt.plot(t_history, dtheta_history[:, 1], label='error about b2 (= n2, nadir-aligned at t=0)')
plt.plot(t_history, dtheta_history[:, 2], label='error about b3')
plt.axhline(0, color='k', lw=0.5)
plt.title("MEKF attitude error with Earth/nadir sensor only (no noise, static spacecraft)")
plt.xlabel("Time (s)")
plt.ylabel("Attitude error component (deg)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("Initial attitude error [deg] about b1,b2,b3:", dtheta_history[0])
print("Error shortly after t=0 [deg] about b1,b2,b3:", dtheta_history[1])
print("Final attitude error [deg] about b1,b2,b3:   ", dtheta_history[-1])
