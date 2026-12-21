"""
Wires the MEKF's full-attitude measurement update (see MEKF.correct_star_tracker in
mekf_vs_ekf.py) to a mock star tracker.

Unlike the sun/Earth sensors, a star tracker's measurement is H = I3 on dtheta (it
already solved a full attitude from several simultaneous star vectors internally), so
there's no null-space axis to look for. What's actually tested here:

1. All three attitude-error components should collapse together (no single axis lingers,
   unlike the single-vector sensors).
2. The LEO-specific dropout failure mode: the star tracker goes blind when sunlit Earth
   or the Sun enters its field of view (its baffle's stray-light exclusion cone, not just
   the exact boresight). Modeled here by simply not calling correct_star_tracker() during
   a dropout window -- predict() (gyro propagation) still runs every step. With actual
   (nonzero) gyro noise this time -- unlike the earlier noise-free observability tests --
   so the point of this test (uncertainty grows while blind, and snaps back down on
   reacquisition) is actually visible.

   The dropout window here is a simplified stand-in, not a model of the real geometry:
   in practice this is two separate, generally non-overlapping exclusion cones -- one
   centered on nadir (Earth-blocked, half-angle arcsin(R_Earth/orbit_radius), bigger at
   lower altitudes) and one centered on the Sun line (Sun-blinded, roughly fixed angular
   size, largely altitude-independent). They rarely coincide, which is why real missions
   can run a star tracker continuously given the right boresight mounting -- that mission-
   analysis/geometry question doesn't change the filter math, only when correct_star_
   tracker() would actually be callable.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for mekf_vs_ekf/config

import numpy as np
import matplotlib.pyplot as plt

from mekf_vs_ekf import MEKF, A_of_q, quat_mul, quat_inv, delta_q, transition, error_vector

DEG = np.pi / 180.0

rng = np.random.default_rng(0)

sigma_g = 1e-3            # gyro angle random walk [rad/sqrt(s)]
sigma_star = 20 / 3600 * DEG  # star tracker accuracy, ~20 arcsec per axis

w_true = np.array([1.0, 1.5, -2.0]) * DEG  # constant true body rate

q_true = np.array([0.0, 0.0, 0.0, 1.0])

err_axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
q_hat0 = quat_mul(delta_q(err_axis * 10 * DEG), q_true)
mekf = MEKF(q_hat0, sigma0=0.5 * DEG)

dt = 1.0
n_steps = 80
dropout_start, dropout_end = 20.0, 50.0  # s: star tracker blinded in this window

t_history = [0.0]
dtheta_history = [error_vector(q_true, mekf.q)]
trace_P_history = [np.trace(mekf.P)]
dropout_mask = [False]

for k in range(1, n_steps + 1):
    t = k * dt

    q_true = transition(w_true, dt) @ q_true
    q_true /= np.linalg.norm(q_true)

    w_gyro = w_true + rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
    mekf.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)

    in_dropout = dropout_start <= t < dropout_end
    if not in_dropout:
        dq_noise = delta_q(rng.normal(0.0, sigma_star, 3))
        q_meas = quat_mul(dq_noise, q_true)
        if q_meas[3] < 0:
            q_meas = -q_meas
        mekf.correct_star_tracker(q_meas, sigma_star)

    t_history.append(t)
    dtheta_history.append(error_vector(q_true, mekf.q))
    trace_P_history.append(np.trace(mekf.P))
    dropout_mask.append(in_dropout)

t_history = np.array(t_history)
dtheta_history = np.degrees(np.array(dtheta_history))
trace_P_history = np.degrees(np.sqrt(np.array(trace_P_history)))  # ~total std [deg]

fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

axes[0].plot(t_history, dtheta_history[:, 0], label='error about b1')
axes[0].plot(t_history, dtheta_history[:, 1], label='error about b2')
axes[0].plot(t_history, dtheta_history[:, 2], label='error about b3')
axes[0].axhline(0, color='k', lw=0.5)
axes[0].axvspan(dropout_start, dropout_end, color='red', alpha=0.15, label='star tracker blinded')
axes[0].set_title("MEKF attitude error with star tracker (full-attitude updates) + dropout")
axes[0].set_ylabel("Attitude error component (deg)")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(t_history, trace_P_history, color='tab:purple')
axes[1].axvspan(dropout_start, dropout_end, color='red', alpha=0.15)
axes[1].set_yscale('log')
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("sqrt(trace(P)) [deg]")
axes[1].set_title("Filter's own uncertainty: grows while blind, drops on reacquisition")
axes[1].grid(True)

plt.tight_layout()
plt.show()

print("Error at t=0:", dtheta_history[0])
print("Error just before dropout (t=%gs):" % dropout_start, dtheta_history[int(dropout_start/dt)])
print("Error at end of dropout (t=%gs):  " % dropout_end, dtheta_history[int(dropout_end/dt)])
print("Final error (t=%gs):              " % t_history[-1], dtheta_history[-1])

# trace(P) is the filter's own (deterministic) uncertainty claim -- a cleaner signal than
# the single-realization error above, which is just one noisy sample path.
print()
print("sqrt(trace P) [deg]: just before dropout=%.4f, at end of dropout=%.4f, final=%.4f"
      % (trace_P_history[int(dropout_start/dt) - 1], trace_P_history[int(dropout_end/dt) - 1], trace_P_history[-1]))
