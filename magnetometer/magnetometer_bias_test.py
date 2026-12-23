"""
Magnetometer alignment/calibration bias failure mode (see
ATTITUDE_ESTIMATION_NOTES.md and references/trmm_kalman_filter_flight_results.md --
TRMM's TAM-to-body alignment matrix bug). Unlike the other sensors' dropout failure
modes (skip correct() for a window), a bad calibration matrix doesn't make the
magnetometer unavailable -- it's used every step, just silently wrong. Modeled here as
an exact fixed rotation of v_B about an arbitrary axis, by BIAS_ANGLE -- a real
rotation (via delta_q/A_of_q), not an additive-vector-plus-renormalize approximation,
since a misalignment IS physically a small fixed rotation between the sensor frame
and the body frame it's assumed to share. BIAS_ANGLE = 0.5 deg is the actual H-matrix
alignment error magnitude quoted in the TRMM paper for the uncorrected TAM alignment
bug [1, p. 6] -- not an arbitrary pick.

Runs two MEKFs side by side, fed the identical noise realization each step so the
comparison isolates the bias's effect:
  - mekf_clean: correct() gets the true (noisy, but unbiased) v_B
  - mekf_biased: correct() gets v_B perturbed by the fixed bias offset, then
    renormalized -- same sensor, same noise, but never recalibrated

Expected result: mekf_clean's error settles near 0 deg (at the noise floor, not
exactly 0, same as every other noisy test in this project). mekf_biased's error
should settle at a nonzero steady-state offset instead. That offset will generally be
SMALLER than BIAS_ANGLE itself and will vary over the orbit, not match it 1:1 or stay
constant -- H = [v_B_hat x] nulls out whatever part of the injected rotation happens
to lie along the current measured direction, the Kalman gain further scales down
whatever part does get through, and v_B_hat's own direction keeps rotating over the
orbit (see magnetometer_observability_test.py), so the "visible" fraction of the bias
keeps changing. The filter has no way to distinguish "the body is rotated" from "the
sensor is lying," so whatever gets through becomes a believable but wrong estimate.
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

def field_direction(t):
    theta = theta_dot * t
    i_r = i_r0 * np.cos(theta) + np.cross(k, i_r0) * np.sin(theta)
    r_N = r_LEO * i_r
    B_N = magnetic_field_inertial(r_N, m_N)
    return B_N / np.linalg.norm(B_N)

sigma_g = 1e-3          # gyro angle random walk [rad/sqrt(s)]
sigma_mag = 0.5 * DEG    # magnetometer accuracy

# Fixed misalignment rotation (uncorrected calibration-matrix stand-in) -- NOT
# resampled each step, unlike sensor noise. BIAS_ANGLE is the paper's own quoted
# H-matrix alignment error for TRMM's uncorrected TAM alignment bug [1, p. 6].
# BIAS_AXIS reuses the same (1,1,1)/sqrt(3) axis convention as this project's other
# single-sensor tests' initial-error injection, for consistency.
BIAS_ANGLE = 0.5 * DEG
BIAS_AXIS = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
R_bias = A_of_q(delta_q(BIAS_AXIS * BIAS_ANGLE))

q_true = np.array([0.0, 0.0, 0.0, 1.0])  # BN = I: body static, aligned with inertial

err_axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
q_hat0 = quat_mul(delta_q(err_axis * 10 * DEG), q_true)

mekf_clean = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
mekf_biased = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
# NIS-driven R-inflation (ratio=max(1,NIS/3)), same design that won on the TMI test --
# testing it here on a persistent BIAS instead of TMI's variance-ish disturbance.
mekf_biased_inflate = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)

dt = 5.0
n_steps = int(2 * period / dt)
rng = np.random.default_rng(0)

t_history = [0.0]
err_clean_history = [error_vector(q_true, mekf_clean.q)]
err_biased_history = [error_vector(q_true, mekf_biased.q)]
nis_clean_history = [0.0]
nis_biased_history = [0.0]
err_biased_inflate_history = [error_vector(q_true, mekf_biased_inflate.q)]
inflation_history = [1.0]

for step in range(1, n_steps + 1):
    t = step * dt
    q_true = transition(np.zeros(3), dt) @ q_true
    q_true /= np.linalg.norm(q_true)

    # Same gyro noise realization fed to both filters.
    w_gyro = rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
    mekf_clean.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_biased.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_biased_inflate.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)

    v_N = field_direction(t)
    v_B_true = A_of_q(q_true) @ v_N

    # Same measurement noise realization fed to both filters.
    # Unlike mekf_earth_sensor_test.py's noise-free correct() (which isolates the pure
    # observability mechanism), real noise is used here on purpose: the whole point of
    # this test is separating a systematic BIAS from the ordinary noise floor, which
    # needs noise to even be a meaningful distinction (with sigma=0, any nonzero
    # steady-state error would trivially "prove" a bias, biased or not).
    meas_noise = rng.normal(0.0, sigma_mag, 3)
    # cross(noise, v) models noise as a small rotation (perpendicular to v, so it only
    # perturbs direction, not magnitude, to first order) -- not a generic additive vector.
    # This is the small-angle limit of Rodrigues' rotation formula: v_new = v*cos(theta)
    # + (n_hat x v)*sin(theta) + n_hat(n_hat.v)(1-cos(theta)) -> v + theta*(n_hat x v)
    # as theta -> 0 (cos->1, sin->theta, last term -> 0).
    v_B_clean = v_B_true + np.cross(meas_noise, v_B_true)
    v_B_clean /= np.linalg.norm(v_B_clean)

    v_B_biased = R_bias @ v_B_clean  # exact rotation, norm preserved -- no renormalization needed

    v_B_pred_clean = A_of_q(mekf_clean.q) @ v_N
    innov_clean = v_B_clean - v_B_pred_clean
    H_clean = skew(v_B_pred_clean)
    S_clean = H_clean @ mekf_clean.P @ H_clean.T + sigma_mag**2 * np.eye(3)
    nis_clean = innov_clean @ np.linalg.inv(S_clean) @ innov_clean

    v_B_pred_biased = A_of_q(mekf_biased.q) @ v_N
    innov_biased = v_B_biased - v_B_pred_biased
    H_biased = skew(v_B_pred_biased)
    S_biased = H_biased @ mekf_biased.P @ H_biased.T + sigma_mag**2 * np.eye(3)
    nis_biased = innov_biased @ np.linalg.inv(S_biased) @ innov_biased

    mekf_clean.correct(v_B_clean, v_N, sigma_mag)
    mekf_biased.correct(v_B_biased, v_N, sigma_mag)

    # NIS-driven R-inflation: ratio=max(1,NIS/3), sigma scaled by sqrt(ratio) since R=sigma^2.
    v_B_pred_inflate = A_of_q(mekf_biased_inflate.q) @ v_N
    innov_inflate = v_B_biased - v_B_pred_inflate
    H_inflate = skew(v_B_pred_inflate)
    S_inflate = H_inflate @ mekf_biased_inflate.P @ H_inflate.T + sigma_mag**2 * np.eye(3)
    nis_inflate = innov_inflate @ np.linalg.inv(S_inflate) @ innov_inflate
    inflation_ratio = max(1.0, nis_inflate / 3.0)
    mekf_biased_inflate.correct(v_B_biased, v_N, sigma_mag * np.sqrt(inflation_ratio))

    t_history.append(t)
    err_clean_history.append(error_vector(q_true, mekf_clean.q))
    err_biased_history.append(error_vector(q_true, mekf_biased.q))
    err_biased_inflate_history.append(error_vector(q_true, mekf_biased_inflate.q))
    nis_clean_history.append(nis_clean)
    nis_biased_history.append(nis_biased)
    inflation_history.append(inflation_ratio)

t_history = np.array(t_history)
err_clean_history = np.degrees(np.array(err_clean_history))
err_biased_history = np.degrees(np.array(err_biased_history))
err_biased_inflate_history = np.degrees(np.array(err_biased_inflate_history))
nis_clean_history = np.array(nis_clean_history)
nis_biased_history = np.array(nis_biased_history)
inflation_history = np.array(inflation_history)

diff_history = err_biased_history - err_clean_history
diff_inflate_history = err_biased_inflate_history - err_clean_history

fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
labels = ['error about b1', 'error about b2', 'error about b3']
for i in range(3):
    axes[0].plot(t_history, err_clean_history[:, i], label=labels[i])
axes[0].axhline(0, color='k', lw=0.5)
axes[0].set_title("MEKF attitude error, magnetometer with CORRECT calibration (noisy)")
axes[0].set_ylabel("Attitude error (deg)")
axes[0].legend()
axes[0].grid(True)

for i in range(3):
    axes[1].plot(t_history, err_biased_history[:, i], label=labels[i])
axes[1].axhline(0, color='k', lw=0.5)
axes[1].set_title("MEKF attitude error, magnetometer with UNCORRECTED bias (same noise)")
axes[1].set_ylabel("Attitude error (deg)")
axes[1].legend()
axes[1].grid(True)

for i in range(3):
    axes[2].plot(t_history, diff_history[:, i], label=labels[i])
axes[2].axhline(0, color='k', lw=0.5)
axes[2].set_title("Difference (biased - clean) -- isolates the bias's effect from shared noise")
axes[2].set_xlabel("Time (s)")
axes[2].set_ylabel("Error difference (deg)")
axes[2].legend()
axes[2].grid(True)

plt.tight_layout()
plt.show()

# Steady-state: average over the second half of the run (past transient settling)
steady_idx = n_steps // 2
print("Steady-state mean attitude error [deg] (averaged over 2nd half of run):\n")
print("  Clean calibration:  b1=%.4f  b2=%.4f  b3=%.4f" %
      tuple(np.mean(err_clean_history[steady_idx:], axis=0)))
print("  Biased calibration: b1=%.4f  b2=%.4f  b3=%.4f" %
      tuple(np.mean(err_biased_history[steady_idx:], axis=0)))
print("  Biased + NIS-driven R-inflation: b1=%.4f  b2=%.4f  b3=%.4f" %
      tuple(np.mean(err_biased_inflate_history[steady_idx:], axis=0)))
diff_norm = np.linalg.norm(np.mean(diff_history[steady_idx:], axis=0))
diff_inflate_norm = np.linalg.norm(np.mean(diff_inflate_history[steady_idx:], axis=0))
print("\nDiff from clean, steady state: no fix ||diff||=%.4f | NIS-driven R-inflation ||diff||=%.4f" %
      (diff_norm, diff_inflate_norm))

n_inflated = np.sum(inflation_history[steady_idx:] > 1.0)
print("NIS-driven R-inflation: inflated sigma on %d/%d steady-state steps (mean ratio=%.3f)" %
      (n_inflated, n_steps - steady_idx,
       np.mean(inflation_history[steady_idx:][inflation_history[steady_idx:] > 1.0]) if n_inflated > 0 else 1.0))

print("\nNIS (d^2 = innovation.T @ S^-1 @ innovation, expect ~3.0 for a chi-squared(df=3) consistent filter),"
      " steady state (Claim 1 test -- does NIS catch this persistent bias?):")
print("  Clean:  mean=%.3f" % np.mean(nis_clean_history[steady_idx:]))
print("  Biased: mean=%.3f" % np.mean(nis_biased_history[steady_idx:]))

print("\nInjected misalignment: exact %.3f deg rotation about axis %s" %
      (np.degrees(BIAS_ANGLE), BIAS_AXIS))


def run_trial(seed):
    """One Monte Carlo trial: same scenario/model as the module-level run above, but
    self-contained (own rng, own filters) so it can be called many times with
    different seeds. Returns steady-state (2nd-half) per-step NIS for the clean and
    biased filters."""
    q_true = np.array([0.0, 0.0, 0.0, 1.0])
    q_hat0 = quat_mul(delta_q(err_axis * 10 * DEG), q_true)
    mekf_clean = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
    mekf_biased = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
    rng = np.random.default_rng(seed)

    nis_clean = np.zeros(n_steps + 1)
    nis_biased = np.zeros(n_steps + 1)

    for step in range(1, n_steps + 1):
        t = step * dt
        q_true = transition(np.zeros(3), dt) @ q_true
        q_true /= np.linalg.norm(q_true)

        w_gyro = rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
        mekf_clean.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
        mekf_biased.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)

        v_N = field_direction(t)
        v_B_true = A_of_q(q_true) @ v_N
        meas_noise = rng.normal(0.0, sigma_mag, 3)
        v_B_clean = v_B_true + np.cross(meas_noise, v_B_true)
        v_B_clean /= np.linalg.norm(v_B_clean)
        v_B_biased = R_bias @ v_B_clean

        v_B_pred_clean = A_of_q(mekf_clean.q) @ v_N
        innov_clean = v_B_clean - v_B_pred_clean
        H_clean = skew(v_B_pred_clean)
        S_clean = H_clean @ mekf_clean.P @ H_clean.T + sigma_mag**2 * np.eye(3)
        nis_clean[step] = innov_clean @ np.linalg.inv(S_clean) @ innov_clean

        v_B_pred_biased = A_of_q(mekf_biased.q) @ v_N
        innov_biased = v_B_biased - v_B_pred_biased
        H_biased = skew(v_B_pred_biased)
        S_biased = H_biased @ mekf_biased.P @ H_biased.T + sigma_mag**2 * np.eye(3)
        nis_biased[step] = innov_biased @ np.linalg.inv(S_biased) @ innov_biased

        mekf_clean.correct(v_B_clean, v_N, sigma_mag)
        mekf_biased.correct(v_B_biased, v_N, sigma_mag)

    steady_idx = n_steps // 2
    return {'clean': nis_clean[steady_idx:], 'biased': nis_biased[steady_idx:]}
