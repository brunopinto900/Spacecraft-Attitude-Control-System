"""
Ephemeris/position-error failure mode (see ATTITUDE_ESTIMATION_NOTES.md and
references/trmm_kalman_filter_flight_results.md -- TRMM's along-track ephemeris
errors, which the paper describes reaching up to 80 km before a 50 km along-track
consistency check forced a new vector load). This project's own "scope assumption"
(orbit position treated as known) means the Earth/nadir sensor's v_N is normally
computed from the true position; this test asks what happens if the ONBOARD position
estimate used to build v_N is wrong, while the magnetometer itself still measures the
true field at the true location.

Mechanically: the sensor measurement v_B is unaffected by a navigation error (it's a
real measurement, taken at the true position). Only the filter's REFERENCE vector
v_N -- computed onboard from the (possibly wrong) position estimate -- is affected.
Feeding the filter a wrong v_N makes it solve for an attitude that reconciles the
wrong reference with the real measurement, absorbing the position error as if it were
an attitude error.

UNLIKE the calibration-bias test (a rotation fixed in BODY frame, hence a persistent
bias), a position offset's effect on v_N's direction depends on the local field
geometry at each point in orbit (how fast B_hat changes with position there), which
varies in both sign and magnitude as the spacecraft moves. Hypothesis (not yet
verified when this docstring was written): this should show up as increased ERROR
VARIANCE rather than a steady systematic BIAS, unlike the calibration case.

Models a fixed 50 km along-track position error (the paper's own consistency-check
threshold, [1, p. 7]) -- a position offset in the local velocity (along-track)
direction, which itself rotates with the orbit (unlike the bias test's body-fixed
rotation). Runs two MEKFs side by side (identical noise draws) plus tracks each
filter's own P diagonal, to see whether the position-error filter's reported
uncertainty also behaves differently from the bias case.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for mekf_vs_ekf/config

import numpy as np
import matplotlib.pyplot as plt

from mekf_vs_ekf import MEKF, A_of_q, quat_mul, delta_q, error_vector, transition, skew
from config import mu, r_LEO
from magnetometer_model import dipole_moment_inertial, magnetic_field_inertial

DEG = np.pi / 180.0

i_r0 = np.array([0.0, 1.0, 0.0])
k = np.array([0.3, 0.0, 0.95])
k = k / np.linalg.norm(k)
theta_dot = np.sqrt(mu / r_LEO**3)
period = 2 * np.pi / theta_dot

m_N = dipole_moment_inertial()

ALONG_TRACK_ERROR_KM = 50.0  # TRMM's own along-track consistency-check threshold [1, p.7]

def orbit_geometry(t):
    theta = theta_dot * t
    i_r = i_r0 * np.cos(theta) + np.cross(k, i_r0) * np.sin(theta)
    tangent = np.cross(k, i_r)  # along-track (velocity) direction, unit vector
    return i_r, tangent

def field_direction(r_N):
    B_N = magnetic_field_inertial(r_N, m_N)
    return B_N / np.linalg.norm(B_N)

sigma_g = 1e-3          # gyro angle random walk [rad/sqrt(s)]
sigma_mag = 0.5 * DEG    # magnetometer accuracy

q_true = np.array([0.0, 0.0, 0.0, 1.0])  # BN = I: body static, aligned with inertial

err_axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
q_hat0 = quat_mul(delta_q(err_axis * 10 * DEG), q_true)

mekf_clean = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
mekf_naverr = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
# NIS-driven R-inflation (ratio=max(1,NIS/3)), same design as the TMI/alignment-bias
# tests -- Claim 1 numerical test: does NIS actually catch THIS persistent error,
# unlike the alignment-bias case where the filter fully absorbed it into q_hat?
mekf_naverr_inflate = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)

dt = 5.0
n_steps = int(2 * period / dt)
rng = np.random.default_rng(0)

t_history = [0.0]
err_clean_history = [error_vector(q_true, mekf_clean.q)]
err_naverr_history = [error_vector(q_true, mekf_naverr.q)]
Pdiag_clean_history = [np.diag(mekf_clean.P).copy()]
Pdiag_naverr_history = [np.diag(mekf_naverr.P).copy()]
err_naverr_inflate_history = [error_vector(q_true, mekf_naverr_inflate.q)]
nis_clean_history = [0.0]
nis_naverr_history = [0.0]
inflation_history = [1.0]

for step in range(1, n_steps + 1):
    t = step * dt
    q_true = transition(np.zeros(3), dt) @ q_true
    q_true /= np.linalg.norm(q_true)

    w_gyro = rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
    mekf_clean.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_naverr.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_naverr_inflate.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)

    i_r, tangent = orbit_geometry(t)
    r_true = r_LEO * i_r
    r_est = r_true + ALONG_TRACK_ERROR_KM * tangent  # onboard nav believes it's here

    v_N_true = field_direction(r_true)   # what the field actually points at (used for the measurement)
    v_N_est = field_direction(r_est)     # what onboard nav model thinks it should be

    v_B_true = A_of_q(q_true) @ v_N_true
    meas_noise = rng.normal(0.0, sigma_mag, 3)
    v_B_meas = v_B_true + np.cross(meas_noise, v_B_true)
    v_B_meas /= np.linalg.norm(v_B_meas)

    v_B_pred_clean = A_of_q(mekf_clean.q) @ v_N_true
    innov_clean = v_B_meas - v_B_pred_clean
    H_clean = skew(v_B_pred_clean)
    S_clean = H_clean @ mekf_clean.P @ H_clean.T + sigma_mag**2 * np.eye(3)
    nis_clean = innov_clean @ np.linalg.inv(S_clean) @ innov_clean

    v_B_pred_naverr = A_of_q(mekf_naverr.q) @ v_N_est
    innov_naverr = v_B_meas - v_B_pred_naverr
    H_naverr = skew(v_B_pred_naverr)
    S_naverr = H_naverr @ mekf_naverr.P @ H_naverr.T + sigma_mag**2 * np.eye(3)
    nis_naverr = innov_naverr @ np.linalg.inv(S_naverr) @ innov_naverr

    mekf_clean.correct(v_B_meas, v_N_true, sigma_mag)   # correct reference vector
    mekf_naverr.correct(v_B_meas, v_N_est, sigma_mag)   # wrong reference vector (position error)

    # NIS-driven R-inflation: ratio=max(1,NIS/3), sigma scaled by sqrt(ratio) since R=sigma^2.
    v_B_pred_inflate = A_of_q(mekf_naverr_inflate.q) @ v_N_est
    innov_inflate = v_B_meas - v_B_pred_inflate
    H_inflate = skew(v_B_pred_inflate)
    S_inflate = H_inflate @ mekf_naverr_inflate.P @ H_inflate.T + sigma_mag**2 * np.eye(3)
    nis_inflate = innov_inflate @ np.linalg.inv(S_inflate) @ innov_inflate
    inflation_ratio = max(1.0, nis_inflate / 3.0)
    mekf_naverr_inflate.correct(v_B_meas, v_N_est, sigma_mag * np.sqrt(inflation_ratio))

    t_history.append(t)
    err_clean_history.append(error_vector(q_true, mekf_clean.q))
    err_naverr_history.append(error_vector(q_true, mekf_naverr.q))
    err_naverr_inflate_history.append(error_vector(q_true, mekf_naverr_inflate.q))
    Pdiag_clean_history.append(np.diag(mekf_clean.P).copy())
    Pdiag_naverr_history.append(np.diag(mekf_naverr.P).copy())
    nis_clean_history.append(nis_clean)
    nis_naverr_history.append(nis_naverr)
    inflation_history.append(inflation_ratio)

t_history = np.array(t_history)
err_clean_history = np.degrees(np.array(err_clean_history))
err_naverr_history = np.degrees(np.array(err_naverr_history))
Pdiag_clean_history = np.degrees(np.sqrt(np.array(Pdiag_clean_history)))
Pdiag_naverr_history = np.degrees(np.sqrt(np.array(Pdiag_naverr_history)))
err_naverr_inflate_history = np.degrees(np.array(err_naverr_inflate_history))
nis_clean_history = np.array(nis_clean_history)
nis_naverr_history = np.array(nis_naverr_history)
inflation_history = np.array(inflation_history)

diff_history = err_naverr_history - err_clean_history
diff_inflate_history = err_naverr_inflate_history - err_clean_history

fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
labels = ['error about b1', 'error about b2', 'error about b3']
for i in range(3):
    axes[0].plot(t_history, err_clean_history[:, i], label=labels[i])
axes[0].axhline(0, color='k', lw=0.5)
axes[0].set_title("MEKF attitude error, magnetometer with CORRECT position (noisy)")
axes[0].set_ylabel("Attitude error (deg)")
axes[0].legend()
axes[0].grid(True)

for i in range(3):
    axes[1].plot(t_history, err_naverr_history[:, i], label=labels[i])
axes[1].axhline(0, color='k', lw=0.5)
axes[1].set_title("MEKF attitude error, magnetometer with %g km along-track NAV ERROR (same noise)" % ALONG_TRACK_ERROR_KM)
axes[1].set_ylabel("Attitude error (deg)")
axes[1].legend()
axes[1].grid(True)

for i in range(3):
    axes[2].plot(t_history, diff_history[:, i], label=labels[i])
axes[2].axhline(0, color='k', lw=0.5)
axes[2].set_title("Difference (nav-error - clean) -- isolates the position error's effect")
axes[2].set_xlabel("Time (s)")
axes[2].set_ylabel("Error difference (deg)")
axes[2].legend()
axes[2].grid(True)

plt.tight_layout()
plt.show()

steady_idx = n_steps // 2
print("Steady-state (2nd half) attitude error vs truth [deg]:\n")
print("  Clean position:   mean b1=%.4f b2=%.4f b3=%.4f   std b1=%.4f b2=%.4f b3=%.4f" %
      (*np.mean(err_clean_history[steady_idx:], axis=0), *np.std(err_clean_history[steady_idx:], axis=0)))
print("  Nav-error (50km): mean b1=%.4f b2=%.4f b3=%.4f   std b1=%.4f b2=%.4f b3=%.4f" %
      (*np.mean(err_naverr_history[steady_idx:], axis=0), *np.std(err_naverr_history[steady_idx:], axis=0)))
print("  Difference:       mean b1=%.4f b2=%.4f b3=%.4f   std b1=%.4f b2=%.4f b3=%.4f" %
      (*np.mean(diff_history[steady_idx:], axis=0), *np.std(diff_history[steady_idx:], axis=0)))

print("\nSteady-state (2nd half) 1-sigma uncertainty sqrt(P_ii) [deg]:\n")
print("  Clean position:   mean b1=%.4f b2=%.4f b3=%.4f" %
      tuple(np.mean(Pdiag_clean_history[steady_idx:], axis=0)))
print("  Nav-error (50km): mean b1=%.4f b2=%.4f b3=%.4f" %
      tuple(np.mean(Pdiag_naverr_history[steady_idx:], axis=0)))

print("\nNIS (expect ~3.0 for a chi-squared(df=3) consistent filter), steady state"
      " (Claim 1 test -- does NIS catch this persistent error?):")
print("  Clean:     mean=%.3f" % np.mean(nis_clean_history[steady_idx:]))
print("  Nav-error: mean=%.3f" % np.mean(nis_naverr_history[steady_idx:]))

diff_norm = np.linalg.norm(np.mean(diff_history[steady_idx:], axis=0))
diff_inflate_norm = np.linalg.norm(np.mean(diff_inflate_history[steady_idx:], axis=0))
n_inflated = np.sum(inflation_history[steady_idx:] > 1.0)
print("\nDiff from clean, steady state: no fix ||diff||=%.4f | NIS-driven R-inflation ||diff||=%.4f" %
      (diff_norm, diff_inflate_norm))
print("NIS-driven R-inflation: inflated sigma on %d/%d steady-state steps (mean ratio=%.3f)" %
      (n_inflated, n_steps - steady_idx,
       np.mean(inflation_history[steady_idx:][inflation_history[steady_idx:] > 1.0]) if n_inflated > 0 else 1.0))


def run_trial(seed):
    """One Monte Carlo trial: own rng/filters, same scenario as the module-level run
    above. Returns steady-state (2nd-half) per-step NIS for the clean and nav-error
    filters."""
    q_true = np.array([0.0, 0.0, 0.0, 1.0])
    q_hat0 = quat_mul(delta_q(err_axis * 10 * DEG), q_true)
    mekf_clean = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
    mekf_naverr = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
    rng = np.random.default_rng(seed)

    nis_clean = np.zeros(n_steps + 1)
    nis_naverr = np.zeros(n_steps + 1)

    for step in range(1, n_steps + 1):
        t = step * dt
        q_true = transition(np.zeros(3), dt) @ q_true
        q_true /= np.linalg.norm(q_true)

        w_gyro = rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
        mekf_clean.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
        mekf_naverr.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)

        i_r, tangent = orbit_geometry(t)
        r_true = r_LEO * i_r
        r_est = r_true + ALONG_TRACK_ERROR_KM * tangent
        v_N_true = field_direction(r_true)
        v_N_est = field_direction(r_est)

        v_B_true = A_of_q(q_true) @ v_N_true
        meas_noise = rng.normal(0.0, sigma_mag, 3)
        v_B_meas = v_B_true + np.cross(meas_noise, v_B_true)
        v_B_meas /= np.linalg.norm(v_B_meas)

        v_B_pred_clean = A_of_q(mekf_clean.q) @ v_N_true
        innov_clean = v_B_meas - v_B_pred_clean
        H_clean = skew(v_B_pred_clean)
        S_clean = H_clean @ mekf_clean.P @ H_clean.T + sigma_mag**2 * np.eye(3)
        nis_clean[step] = innov_clean @ np.linalg.inv(S_clean) @ innov_clean

        v_B_pred_naverr = A_of_q(mekf_naverr.q) @ v_N_est
        innov_naverr = v_B_meas - v_B_pred_naverr
        H_naverr = skew(v_B_pred_naverr)
        S_naverr = H_naverr @ mekf_naverr.P @ H_naverr.T + sigma_mag**2 * np.eye(3)
        nis_naverr[step] = innov_naverr @ np.linalg.inv(S_naverr) @ innov_naverr

        mekf_clean.correct(v_B_meas, v_N_true, sigma_mag)
        mekf_naverr.correct(v_B_meas, v_N_est, sigma_mag)

    steady_idx = n_steps // 2
    return {'clean': nis_clean[steady_idx:], 'naverr': nis_naverr[steady_idx:]}
