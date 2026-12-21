"""
magnetometer_observability_test.py showed that, averaged over a whole orbit, no axis
is structurally privileged for the magnetometer (all 3 converge together). This script
checks the claim locally instead: at any given INSTANT, H = [v_B x] still has a null
space (rank 2, same as any single-vector sensor) -- it's just that which axis is in
the null space keeps changing. Whenever v_N(t) (and hence v_B(t), since BN = I here)
happens to nearly align with a specific body axis e_i, THAT axis should momentarily
lose its correction -- i.e. its covariance P_ii should stop shrinking (or even tick up
from process noise) right around that instant, while the other two axes (still well
observed) keep shrinking normally.

Static spacecraft, realistic (nonzero) gyro + magnetometer noise, continuous
correction (no dropout), 2 orbits, so P never fully collapses to ~0 and small local
bumps are visible. For each of the 3 axes, finds the two instants per orbit where
|v_N_i(t)| peaks (closest to the body axis e_i) and checks P_ii's local behavior
there against a window of "well-observed" P_ii values from the rest of the orbit.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for mekf_vs_ekf/config

import numpy as np
import matplotlib.pyplot as plt

from mekf_vs_ekf import MEKF, A_of_q, quat_mul, delta_q, error_vector, transition
from config import mu, r_LEO
from magnetometer_model import dipole_moment_inertial, magnetic_field_inertial

DEG = np.pi / 180.0

i_r0 = np.array([0.0, 1.0, 0.0])
k = np.array([0.3, 0.0, 0.95])
k = k / np.linalg.norm(k)
theta_dot = np.sqrt(mu / r_LEO**3)
period = 2 * np.pi / theta_dot

m_N = dipole_moment_inertial()

def field_direction(t):
    theta = theta_dot * t
    i_r = i_r0 * np.cos(theta) + np.cross(k, i_r0) * np.sin(theta)
    r_N = r_LEO * i_r
    B_N = magnetic_field_inertial(r_N, m_N)
    return B_N / np.linalg.norm(B_N)

sigma_g = 1e-3          # gyro angle random walk [rad/sqrt(s)]
sigma_mag = 0.5 * DEG    # magnetometer accuracy (coarser than star tracker/Earth sensor)

q_true = np.array([0.0, 0.0, 0.0, 1.0])  # BN = I: body static, aligned with inertial

err_axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
q_hat0 = quat_mul(delta_q(err_axis * 10 * DEG), q_true)
mekf = MEKF(q_hat0, sigma0=0.5 * DEG)

dt = 5.0
n_steps = int(2 * period / dt)
rng = np.random.default_rng(0)

t_history = [0.0]
v_N_history = [field_direction(0.0)]
Pdiag_history = [np.diag(mekf.P).copy()]

for step in range(1, n_steps + 1):
    t = step * dt
    q_true = transition(np.zeros(3), dt) @ q_true
    q_true /= np.linalg.norm(q_true)

    w_gyro = rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
    mekf.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)

    v_N = field_direction(t)
    v_B_true = A_of_q(q_true) @ v_N
    noise = rng.normal(0.0, sigma_mag, 3)
    v_B_meas = v_B_true + np.cross(noise, v_B_true)
    v_B_meas /= np.linalg.norm(v_B_meas)
    mekf.correct(v_B_meas, v_N, sigma_mag)

    t_history.append(t)
    v_N_history.append(v_N)
    Pdiag_history.append(np.diag(mekf.P).copy())

t_history = np.array(t_history)
v_N_history = np.array(v_N_history)
Pdiag_history = np.degrees(np.sqrt(Pdiag_history))  # 1-sigma, deg, per axis

# Find, for each body axis i, the local maxima of |v_N_i(t)| (alignment instants)
from scipy.signal import argrelextrema
align_times = {}
for i in range(3):
    idx = argrelextrema(np.abs(v_N_history[:, i]), np.greater, order=5)[0]
    align_times[i] = idx

fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
colors = ['tab:blue', 'tab:orange', 'tab:green']
labels = ['n1', 'n2', 'n3']
for i in range(3):
    axes[0].plot(t_history, v_N_history[:, i], color=colors[i], label=labels[i])
    for idx in align_times[i]:
        axes[0].axvline(t_history[idx], color=colors[i], lw=0.6, ls='--', alpha=0.5)
axes[0].set_title("Magnetic field direction v_N(t), alignment instants marked (dashed)")
axes[0].set_ylabel("v_N components")
axes[0].legend()
axes[0].grid(True)

for i in range(3):
    axes[1].plot(t_history, Pdiag_history[:, i], color=colors[i], label='sigma_b%d (1-sigma, deg)' % (i + 1))
    for idx in align_times[i]:
        axes[1].axvline(t_history[idx], color=colors[i], lw=0.6, ls='--', alpha=0.5)
axes[1].set_title("MEKF per-axis uncertainty sqrt(P_ii), magnetometer only, continuous correction")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("1-sigma attitude uncertainty (deg)")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

print("Alignment instants (|v_N_i| local maxima) and local sqrt(P_ii) bump vs. orbit baseline:\n")
for i in range(3):
    baseline = np.median(Pdiag_history[:, i])
    print("Axis b%d: baseline 1-sigma = %.4f deg" % (i + 1, baseline))
    for idx in align_times[i]:
        t = t_history[idx]
        v_i = v_N_history[idx, i]
        local_P = Pdiag_history[idx, i]
        print("    t=%7.1fs  v_N_%d=%+.3f  sqrt(P_%d%d)=%.4f deg  (%+.1f%% vs baseline)" %
              (t, i + 1, v_i, i + 1, i + 1, local_P, 100 * (local_P / baseline - 1)))
    print()
