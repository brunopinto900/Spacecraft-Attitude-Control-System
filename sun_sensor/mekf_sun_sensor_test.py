"""
Wires the existing MEKF (see mekf_vs_ekf.py) to the sun sensor only.

v_B is already provided by the sun sensor after its own internal signal-processing
chain (mask/photodiode readings -> reconstructed unit vector in body frame, see
sun_sensor_model.sun_sensor_measurement) -- synthesized directly here, no noise for now.

Expected result: a single vector sensor only constrains rotation about the two axes
perpendicular to the measured direction. The sun starts aligned with n2 (v_N = n2,
and the spacecraft starts at BN = I, so v_B = n2 = b2 too), so the attitude-error
component along b2 is unobservable to the sun sensor alone: it should NOT be
corrected and should persist ("drift") while the b1/b3 components collapse to zero.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for mekf_vs_ekf/config

import numpy as np
import matplotlib.pyplot as plt

from mekf_vs_ekf import MEKF, A_of_q, quat_mul, delta_q, error_vector

DEG = np.pi / 180.0

v_N_sun = np.array([0.0, 1.0, 0.0])  # sun direction in inertial frame (project convention: aligned with n2)

q_true = np.array([0.0, 0.0, 0.0, 1.0])  # BN = I: body starts aligned with inertial

# Inject an initial attitude error with components along all three body axes
err_axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
err_angle = 10 * DEG
q_hat0 = quat_mul(delta_q(err_axis * err_angle), q_true)

mekf = MEKF(q_hat0, sigma0=0.5 * DEG)

dt = 1.0
meas_period = 1.0
n_steps = 60
N = int(round(meas_period / dt))

t_history = [0.0]
dtheta_history = [error_vector(q_true, mekf.q)]

for k in range(1, n_steps + 1):
    t = k * dt

    # Propagation: spacecraft held static (w_true = 0) to isolate the sun sensor's
    # observability limitation, no gyro noise for now.
    mekf.predict(w=np.zeros(3), dt=dt, sigma_g=0.0)

    if k % N == 0:
        v_B = A_of_q(q_true) @ v_N_sun  # sun sensor output after its DSP chain, no noise
        mekf.correct(v_B, v_N_sun, sigma=1e-6)  # near-zero sigma: noise-free measurement

    t_history.append(t)
    dtheta_history.append(error_vector(q_true, mekf.q))

t_history = np.array(t_history)
dtheta_history = np.degrees(np.array(dtheta_history))

plt.figure(figsize=(9, 5))
plt.plot(t_history, dtheta_history[:, 0], label='error about b1')
plt.plot(t_history, dtheta_history[:, 1], label='error about b2 (= n2, sun-aligned)')
plt.plot(t_history, dtheta_history[:, 2], label='error about b3')
plt.axhline(0, color='k', lw=0.5)
plt.title("MEKF attitude error with sun sensor only (no noise)")
plt.xlabel("Time (s)")
plt.ylabel("Attitude error component (deg)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("Final attitude error [deg] about b1,b2,b3:", dtheta_history[-1])
