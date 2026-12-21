"""
Wires the existing MEKF (see mekf_vs_ekf.py) to the magnetometer only, same spirit as
mekf_sun_sensor_test.py / mekf_earth_sensor_test.py, to check single-vector
observability -- but the magnetic field has no clean fixed null axis to point at
ahead of time, unlike the other two sensors:

- Sun sensor: v_N is fixed at n2 for a static spacecraft -> the null axis (b2) is
  fixed too, frozen forever.
- Earth/nadir sensor: v_N sweeps, but stays confined to the orbital plane -> the null
  axis sweeps through a 2D path, still a simple one.
- Magnetometer: the dipole axis is tilted ~11 deg off the rotation axis and (in
  general) not aligned with the orbital plane, so v_N(t) traces a genuinely 3D path on
  the sphere as the orbit progresses -- there's no single body axis that stays
  "mostly aligned with v_N" for more than an instant, so no axis should show the
  sun-sensor's kind of persistent freeze.

Test: static spacecraft (BN_true = I forever, same convention as the other two static
tests), same 10 deg initial error about (1,1,1)/sqrt(3), noise-free magnetometer
correction every step, one full orbit. Also plots v_N(t) itself to show how the field
direction (and hence the instantaneous null axis) moves.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for mekf_vs_ekf/config

import numpy as np
import matplotlib.pyplot as plt

from mekf_vs_ekf import MEKF, A_of_q, quat_mul, delta_q, error_vector
from config import mu, r_LEO
from magnetometer_model import dipole_moment_inertial, magnetic_field_inertial

DEG = np.pi / 180.0

# Same synthetic circular-orbit geometry as the other sensor tests.
i_r0 = np.array([0.0, 1.0, 0.0])
k = np.array([0.3, 0.0, 0.95])
k = k / np.linalg.norm(k)
theta_dot = np.sqrt(mu / r_LEO**3)

m_N = dipole_moment_inertial()

def field_direction(t):
    theta = theta_dot * t
    i_r = i_r0 * np.cos(theta) + np.cross(k, i_r0) * np.sin(theta)
    r_N = r_LEO * i_r
    B_N = magnetic_field_inertial(r_N, m_N)
    return B_N / np.linalg.norm(B_N)

q_true = np.array([0.0, 0.0, 0.0, 1.0])  # BN = I: body static, aligned with inertial

err_axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
err_angle = 10 * DEG
q_hat0 = quat_mul(delta_q(err_axis * err_angle), q_true)

mekf = MEKF(q_hat0, sigma0=0.5 * DEG)

dt = 5.0
orbit_period = 2 * np.pi / theta_dot
n_steps = int(orbit_period / dt)

def field_vector(t):
    theta = theta_dot * t
    i_r = i_r0 * np.cos(theta) + np.cross(k, i_r0) * np.sin(theta)
    r_N = r_LEO * i_r
    return magnetic_field_inertial(r_N, m_N)

t_history = [0.0]
dtheta_history = [error_vector(q_true, mekf.q)]
v_N_history = [field_direction(0.0)]
B_N_history = [field_vector(0.0)]

for k_step in range(1, n_steps + 1):
    t = k_step * dt

    mekf.predict(w=np.zeros(3), dt=dt, sigma_g=0.0)

    v_N = field_direction(t)
    v_B = A_of_q(q_true) @ v_N  # magnetometer output, no noise
    mekf.correct(v_B, v_N, sigma=1e-6)

    t_history.append(t)
    dtheta_history.append(error_vector(q_true, mekf.q))
    v_N_history.append(v_N)
    B_N_history.append(field_vector(t))

t_history = np.array(t_history)
dtheta_history = np.degrees(np.array(dtheta_history))
v_N_history = np.array(v_N_history)
B_N_history = np.array(B_N_history)

fig, axes = plt.subplots(3, 1, figsize=(9, 11), sharex=True)

axes[0].plot(t_history, B_N_history[:, 0], label='B_n1')
axes[0].plot(t_history, B_N_history[:, 1], label='B_n2')
axes[0].plot(t_history, B_N_history[:, 2], label='B_n3')
axes[0].set_title("Magnetic field vector B_N(t), one orbit (dipole model, nT)")
axes[0].set_ylabel("B_N components (nT)")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(t_history, v_N_history[:, 0], label='n1')
axes[1].plot(t_history, v_N_history[:, 1], label='n2')
axes[1].plot(t_history, v_N_history[:, 2], label='n3')
axes[1].set_title("Magnetic field direction v_N(t) -- no single fixed component")
axes[1].set_ylabel("v_N components")
axes[1].legend()
axes[1].grid(True)

axes[2].plot(t_history, dtheta_history[:, 0], label='error about b1')
axes[2].plot(t_history, dtheta_history[:, 1], label='error about b2')
axes[2].plot(t_history, dtheta_history[:, 2], label='error about b3')
axes[2].axhline(0, color='k', lw=0.5)
axes[2].set_title("MEKF attitude error, magnetometer only (no noise, static spacecraft)")
axes[2].set_xlabel("Time (s)")
axes[2].set_ylabel("Attitude error component (deg)")
axes[2].legend()
axes[2].grid(True)

plt.tight_layout()
plt.show()

print("Initial attitude error [deg] about b1,b2,b3:", dtheta_history[0])
print("Error shortly after t=0 [deg] about b1,b2,b3:", dtheta_history[1])
print("Final attitude error [deg] about b1,b2,b3:   ", dtheta_history[-1])

print("\nError vs. orbit percentage:")
for pct in [0, 25, 50, 75, 100]:
    idx = min(int(round(pct / 100.0 * n_steps)), n_steps)
    b1, b2, b3 = dtheta_history[idx]
    print("  %3d%%  t=%7.1fs  b1=%8.4f  b2=%8.4f  b3=%8.4f" %
          (pct, t_history[idx], b1, b2, b3))
