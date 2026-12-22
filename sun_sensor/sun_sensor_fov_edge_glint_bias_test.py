"""
Same FOV-edge glint spike failure mode as sun_sensor_fov_edge_glint_test.py, but now
using MEKFBias (see mekf_vs_ekf.py) instead of the plain MEKF -- i.e. the filter now
carries an estimated gyro-drift-bias state (Delta_b) alongside attitude, the same
structure TRMM's real filter uses. The plain-MEKF version of this test couldn't
reproduce the paper's reported effect ("spikes... caused the gyro bias estimate to
oscillate at roughly orbit period" [1, p. 6]) because that filter has no bias state at
all. This version exists specifically to let the glint spike's effect on the BIAS
ESTIMATE be modeled and measured directly, not just discussed conceptually.

Mechanism being tested: a single bad glint correction can't be cleanly attributed to
"attitude is wrong" vs. "bias is wrong" in the moment -- P's off-diagonal correlation
between dtheta and Delta_b (built up every propagation step, since dtheta integrates
Delta_b*dt) means the Kalman gain nudges BOTH states, not just attitude. So even a
one-off, brief spike should leave a visible dent in the bias estimate, not just the
attitude estimate -- and since the dent happens at the same relative time each run
here (one spike, not a repeating per-orbit one, to isolate the single-event effect
cleanly), we're checking for a genuine shift in Delta_b's estimate that persists after
the spike ends, not just a transient attitude blip.

A true (unknown-to-the-filter) constant gyro bias B_TRUE is injected so there's
something real for the filter to be estimating in the first place -- magnitude and
sigma_u (gyro bias rate random walk) are NOT tied to any real gyro's datasheet, same
abstraction-level caveat as every other injected magnitude in this project.

Same five-filter comparison as the plain-MEKF glint test (clean / no-FDC / Euclidean
3-sigma FDC / Mahalanobis FDC / R-inflation soft gate), same glint geometry (1.5deg
spike, axis perpendicular to v_N_sun, 10s duration) -- but now the table also reports
each variant's BIAS ESTIMATE ERROR (b - B_TRUE) at the same point, not just attitude
error.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for mekf_vs_ekf/config

import numpy as np
import matplotlib.pyplot as plt

from mekf_vs_ekf import MEKFBias, A_of_q, quat_mul, delta_q, error_vector, transition, skew
from config import mu, r_LEO

DEG = np.pi / 180.0

v_N_sun = np.array([0.0, 1.0, 0.0])  # sun direction, inertial frame, treated as static

sigma_v = 1e-3          # gyro angle random walk [rad/sqrt(s)] -- same as sigma_g elsewhere
sigma_u = 1e-6          # gyro bias rate random walk [rad/s/sqrt(s)] -- NOT a real gyro spec
sigma_sun = 0.2 * DEG

# True (unknown-to-the-filter) constant gyro bias -- NOT a real gyro's datasheet value,
# just large enough to give the filter something real to estimate within 2 orbits.
B_TRUE = np.array([0.0003, -0.0002, 0.0001])  # rad/s

theta_dot = np.sqrt(mu / r_LEO**3)
period = 2 * np.pi / theta_dot

SPIKE_START = 0.6 * period
SPIKE_DURATION = 10.0  # s

GLINT_ANGLE = 1.5 * DEG
GLINT_AXIS = np.array([1.0, 0.0, 1.0]) / np.sqrt(2)  # perpendicular to v_N_sun=(0,1,0)

def glint_disturbance(t):
    if SPIKE_START <= t < SPIKE_START + SPIKE_DURATION:
        return GLINT_ANGLE * GLINT_AXIS
    return np.zeros(3)

MAHA_THRESHOLD = 14.1563  # chi2.ppf(0.9973, df=3)

# FDC gates stay disarmed (always correct, as if passed) until the filter has settled
# from its deliberately-injected 10deg initial error -- a gate judged against a
# confident-but-still-converging P will reject that very first correction (resid from
# the initial offset exceeds a threshold sized for steady-state noise), permanently
# locking the filter out of ever correcting again (verified: without this, both hard
# gates reject ~100% of the ENTIRE run, not just the glint spike, diverging on their
# own for a reason that has nothing to do with glint). Real FDC systems likewise don't
# arm during initial acquisition -- this is the same idea, not a special-case hack.
FDC_ARM_TIME = 0.1 * period

q_true = np.array([0.0, 0.0, 0.0, 1.0])  # static spacecraft (BN = I), w_true = 0

err_axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
q_hat0 = quat_mul(delta_q(err_axis * 10 * DEG), q_true)

# sigma_b0 must be a realistic (nonzero) initial bias uncertainty -- leaving it at the
# class default of 0.0 tells the filter it's CERTAIN bias=0 despite B_TRUE != 0.
# hard FDC gates: with P[bias,bias] stuck at ~0, the Kalman gain can barely touch the
# bias estimate, so the filter can only compensate B_TRUE's effect through continuous
# attitude-only correction -- which an FDC gate, computing its threshold from that same
# (wrongly tiny) P, sees as a never-ending stream of oversized residuals and rejects
# almost everything, runaway-diverging on its own, with nothing to do with glint.
SIGMA_B0 = 0.001  # rad/s, same order as B_TRUE -- a reasonable "I don't know the bias yet" prior

mekf_clean = MEKFBias(q_hat0.copy(), sigma0=0.5 * DEG, sigma_b0=SIGMA_B0)
mekf_glint = MEKFBias(q_hat0.copy(), sigma0=0.5 * DEG, sigma_b0=SIGMA_B0)
mekf_glint_fdc = MEKFBias(q_hat0.copy(), sigma0=0.5 * DEG, sigma_b0=SIGMA_B0)
mekf_glint_fdc_maha = MEKFBias(q_hat0.copy(), sigma0=0.5 * DEG, sigma_b0=SIGMA_B0)
mekf_glint_fdc_inflate = MEKFBias(q_hat0.copy(), sigma0=0.5 * DEG, sigma_b0=SIGMA_B0)

dt = 5.0
n_steps = int(2 * period / dt)
rng = np.random.default_rng(0)

t_history = [0.0]
err_clean_history = [error_vector(q_true, mekf_clean.q)]
err_glint_history = [error_vector(q_true, mekf_glint.q)]
err_glint_fdc_history = [error_vector(q_true, mekf_glint_fdc.q)]
err_glint_fdc_maha_history = [error_vector(q_true, mekf_glint_fdc_maha.q)]
err_glint_fdc_inflate_history = [error_vector(q_true, mekf_glint_fdc_inflate.q)]
berr_clean_history = [mekf_clean.b - B_TRUE]
berr_glint_history = [mekf_glint.b - B_TRUE]
berr_glint_fdc_history = [mekf_glint_fdc.b - B_TRUE]
berr_glint_fdc_maha_history = [mekf_glint_fdc_maha.b - B_TRUE]
berr_glint_fdc_inflate_history = [mekf_glint_fdc_inflate.b - B_TRUE]
rejected_history = [False]
rejected_maha_history = [False]
inflation_history = [1.0]

for step in range(1, n_steps + 1):
    t = step * dt
    q_true = transition(np.zeros(3), dt) @ q_true  # truth: zero true rate
    q_true /= np.linalg.norm(q_true)

    gyro_noise = rng.normal(0.0, sigma_v / np.sqrt(dt), 3)
    w_meas = B_TRUE + gyro_noise  # true rate (0) + true bias + noise

    mekf_clean.predict(w_meas, dt, sigma_v, sigma_u)
    mekf_glint.predict(w_meas, dt, sigma_v, sigma_u)
    mekf_glint_fdc.predict(w_meas, dt, sigma_v, sigma_u)
    mekf_glint_fdc_maha.predict(w_meas, dt, sigma_v, sigma_u)
    mekf_glint_fdc_inflate.predict(w_meas, dt, sigma_v, sigma_u)

    v_B_true = A_of_q(q_true) @ v_N_sun

    noise = rng.normal(0.0, sigma_sun, 3)
    v_B_clean = v_B_true + np.cross(noise, v_B_true)
    v_B_clean /= np.linalg.norm(v_B_clean)

    glint = glint_disturbance(t)
    v_B_glint = v_B_clean + np.cross(glint, v_B_clean)
    v_B_glint /= np.linalg.norm(v_B_glint)

    def H6(v_hat):
        H = np.zeros((3, 6))
        H[:, :3] = skew(v_hat)
        return H

    v_hat_fdc = A_of_q(mekf_glint_fdc.q) @ v_N_sun
    innov_fdc = v_B_glint - v_hat_fdc
    H_fdc = H6(v_hat_fdc)
    S_fdc = H_fdc @ mekf_glint_fdc.P @ H_fdc.T + sigma_sun**2 * np.eye(3)
    resid_fdc = np.linalg.norm(innov_fdc)
    threshold_fdc = 3 * np.sqrt(np.trace(S_fdc))

    v_hat_maha = A_of_q(mekf_glint_fdc_maha.q) @ v_N_sun
    innov_maha = v_B_glint - v_hat_maha
    H_maha = H6(v_hat_maha)
    S_maha = H_maha @ mekf_glint_fdc_maha.P @ H_maha.T + sigma_sun**2 * np.eye(3)
    d2_maha = innov_maha @ np.linalg.inv(S_maha) @ innov_maha

    v_hat_inflate = A_of_q(mekf_glint_fdc_inflate.q) @ v_N_sun
    resid_inflate = np.linalg.norm(v_B_glint - v_hat_inflate)
    H_inflate = H6(v_hat_inflate)
    S_inflate = H_inflate @ mekf_glint_fdc_inflate.P @ H_inflate.T + sigma_sun**2 * np.eye(3)
    threshold_inflate = 2 * np.sqrt(np.trace(S_inflate))
    inflation_ratio = max(1.0, resid_inflate / threshold_inflate)

    mekf_clean.correct(v_B_clean, v_N_sun, sigma_sun)
    mekf_glint.correct(v_B_glint, v_N_sun, sigma_sun)

    gate_armed = t > FDC_ARM_TIME
    rejected = gate_armed and (resid_fdc > threshold_fdc)
    if not rejected:
        mekf_glint_fdc.correct(v_B_glint, v_N_sun, sigma_sun)

    rejected_maha = gate_armed and (d2_maha > MAHA_THRESHOLD)
    if not rejected_maha:
        mekf_glint_fdc_maha.correct(v_B_glint, v_N_sun, sigma_sun)

    inflation_ratio_applied = inflation_ratio if gate_armed else 1.0
    mekf_glint_fdc_inflate.correct(v_B_glint, v_N_sun, sigma_sun * inflation_ratio_applied)

    t_history.append(t)
    err_clean_history.append(error_vector(q_true, mekf_clean.q))
    err_glint_history.append(error_vector(q_true, mekf_glint.q))
    err_glint_fdc_history.append(error_vector(q_true, mekf_glint_fdc.q))
    err_glint_fdc_maha_history.append(error_vector(q_true, mekf_glint_fdc_maha.q))
    err_glint_fdc_inflate_history.append(error_vector(q_true, mekf_glint_fdc_inflate.q))
    berr_clean_history.append(mekf_clean.b - B_TRUE)
    berr_glint_history.append(mekf_glint.b - B_TRUE)
    berr_glint_fdc_history.append(mekf_glint_fdc.b - B_TRUE)
    berr_glint_fdc_maha_history.append(mekf_glint_fdc_maha.b - B_TRUE)
    berr_glint_fdc_inflate_history.append(mekf_glint_fdc_inflate.b - B_TRUE)
    rejected_history.append(rejected)
    rejected_maha_history.append(rejected_maha)
    inflation_history.append(inflation_ratio)

t_history = np.array(t_history)
err_clean_history = np.degrees(np.array(err_clean_history))
err_glint_history = np.degrees(np.array(err_glint_history))
err_glint_fdc_history = np.degrees(np.array(err_glint_fdc_history))
err_glint_fdc_maha_history = np.degrees(np.array(err_glint_fdc_maha_history))
err_glint_fdc_inflate_history = np.degrees(np.array(err_glint_fdc_inflate_history))
berr_clean_history = np.degrees(np.array(berr_clean_history)) * 3600  # rad/s -> deg/hr
berr_glint_history = np.degrees(np.array(berr_glint_history)) * 3600
berr_glint_fdc_history = np.degrees(np.array(berr_glint_fdc_history)) * 3600
berr_glint_fdc_maha_history = np.degrees(np.array(berr_glint_fdc_maha_history)) * 3600
berr_glint_fdc_inflate_history = np.degrees(np.array(berr_glint_fdc_inflate_history)) * 3600

diff_history = err_glint_history - err_clean_history
diff_fdc_history = err_glint_fdc_history - err_clean_history
diff_fdc_maha_history = err_glint_fdc_maha_history - err_clean_history
diff_fdc_inflate_history = err_glint_fdc_inflate_history - err_clean_history

bdiff_history = berr_glint_history - berr_clean_history
bdiff_fdc_history = berr_glint_fdc_history - berr_clean_history
bdiff_fdc_maha_history = berr_glint_fdc_maha_history - berr_clean_history
bdiff_fdc_inflate_history = berr_glint_fdc_inflate_history - berr_clean_history

rejected_history = np.array(rejected_history)
rejected_maha_history = np.array(rejected_maha_history)
inflation_history = np.array(inflation_history)

fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
labels = ['b1', 'b2 (sun-aligned)', 'b3']
for i in range(3):
    axes[0].plot(t_history, err_clean_history[:, i], label='attitude err ' + labels[i])
axes[0].axhline(0, color='k', lw=0.5)
axes[0].axvspan(SPIKE_START, SPIKE_START + SPIKE_DURATION, color='red', alpha=0.15, label='glint spike')
axes[0].set_title("Clean filter: attitude error (deg)")
axes[0].legend(fontsize=8)
axes[0].grid(True)

for i in range(3):
    axes[1].plot(t_history, berr_clean_history[:, i], label='bias err ' + labels[i] + ' (clean)')
    axes[1].plot(t_history, berr_glint_history[:, i], ls='--', label='bias err ' + labels[i] + ' (glint, no FDC)')
axes[1].axhline(0, color='k', lw=0.5)
axes[1].axvspan(SPIKE_START, SPIKE_START + SPIKE_DURATION, color='red', alpha=0.15)
axes[1].set_title("Gyro bias estimate error (deg/hr): clean vs. glint-disturbed, no FDC")
axes[1].legend(fontsize=7)
axes[1].grid(True)

for i in range(3):
    axes[2].plot(t_history, bdiff_history[:, i], label=labels[i] + ' (no FDC)')
    axes[2].plot(t_history, bdiff_fdc_history[:, i], ls=':', label=labels[i] + ' (Euclidean 3σ FDC)')
    axes[2].plot(t_history, bdiff_fdc_maha_history[:, i], ls='-.', label=labels[i] + ' (Mahalanobis FDC)')
    axes[2].plot(t_history, bdiff_fdc_inflate_history[:, i], ls=(0, (1, 1)), label=labels[i] + ' (R-inflation)')
axes[2].axhline(0, color='k', lw=0.5)
axes[2].axvspan(SPIKE_START, SPIKE_START + SPIKE_DURATION, color='red', alpha=0.15)
axes[2].set_title("Bias estimate error, diff from clean (deg/hr) -- all 4 disturbed variants")
axes[2].set_xlabel("Time (s)")
axes[2].legend(fontsize=6)
axes[2].grid(True)

plt.tight_layout()
plt.show()

spike_idx = (t_history >= SPIKE_START) & (t_history < SPIKE_START + SPIKE_DURATION)
post_idx = (t_history >= SPIKE_START + SPIKE_DURATION) & (t_history < SPIKE_START + SPIKE_DURATION + 300)
quiet_idx = ~spike_idx & (t_history > 0.1 * period)

print("Bias estimate error (deg/hr), 300s AFTER the spike ends -- does the leak persist?")
attitude = {
    'no FDC': (err_glint_history, diff_history),
    'Euclidean 3σ FDC': (err_glint_fdc_history, diff_fdc_history),
    'Mahalanobis FDC': (err_glint_fdc_maha_history, diff_fdc_maha_history),
    'R-inflation (2σ)': (err_glint_fdc_inflate_history, diff_fdc_inflate_history),
}
bias = {
    'no FDC': (berr_glint_history, bdiff_history),
    'Euclidean 3σ FDC': (berr_glint_fdc_history, bdiff_fdc_history),
    'Mahalanobis FDC': (berr_glint_fdc_maha_history, bdiff_fdc_maha_history),
    'R-inflation (2σ)': (berr_glint_fdc_inflate_history, bdiff_fdc_inflate_history),
}

print("\n=== During the spike ===")
print("Clean: attitude=(%.4f, %.4f, %.4f) deg, bias=(%.4f, %.4f, %.4f) deg/hr" %
      (*np.mean(err_clean_history[spike_idx], axis=0), *np.mean(berr_clean_history[spike_idx], axis=0)))
for name, (err_hist, _) in attitude.items():
    b_hist, _ = bias[name]
    print("%-20s attitude=(%.4f, %.4f, %.4f) deg, bias=(%.4f, %.4f, %.4f) deg/hr" %
          (name, *np.mean(err_hist[spike_idx], axis=0), *np.mean(b_hist[spike_idx], axis=0)))

print("\n=== 300s after the spike ends (checking for a persistent bias-estimate leak) ===")
print("Clean: attitude=(%.4f, %.4f, %.4f) deg, bias=(%.4f, %.4f, %.4f) deg/hr" %
      (*np.mean(err_clean_history[post_idx], axis=0), *np.mean(berr_clean_history[post_idx], axis=0)))
for name, (err_hist, _) in attitude.items():
    b_hist, _ = bias[name]
    print("%-20s attitude=(%.4f, %.4f, %.4f) deg, bias=(%.4f, %.4f, %.4f) deg/hr" %
          (name, *np.mean(err_hist[post_idx], axis=0), *np.mean(b_hist[post_idx], axis=0)))

print("\nRank by ||bias diff from clean|| 300s after the spike:")
ranked = []
for name, (_, bdiff) in bias.items():
    mean_diff = np.mean(bdiff[post_idx], axis=0)
    ranked.append((np.linalg.norm(mean_diff), name, mean_diff))
ranked.sort()
for rank, (norm, name, mean_diff) in enumerate(ranked, start=1):
    print("  #%d %-20s bias diff=(%.4f, %.4f, %.4f) deg/hr  ||diff||=%.4f" %
          (rank, name, mean_diff[0], mean_diff[1], mean_diff[2], norm))

print("\nEuclidean 3σ FDC: rejected %d/%d steps during the spike, %d/%d false rejections outside it" %
      (np.sum(rejected_history[spike_idx]), np.sum(spike_idx), np.sum(rejected_history[quiet_idx]), np.sum(quiet_idx)))
print("Mahalanobis FDC:  rejected %d/%d steps during the spike, %d/%d false rejections outside it" %
      (np.sum(rejected_maha_history[spike_idx]), np.sum(spike_idx), np.sum(rejected_maha_history[quiet_idx]), np.sum(quiet_idx)))
print("R-inflation:      inflated sigma on %d/%d steps during the spike, %d/%d steps outside it" %
      (np.sum(inflation_history[spike_idx] > 1.0), np.sum(spike_idx), np.sum(inflation_history[quiet_idx] > 1.0), np.sum(quiet_idx)))
