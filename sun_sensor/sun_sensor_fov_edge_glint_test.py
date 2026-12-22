"""
Sun sensor (DSS) FOV-edge glint/stray-light spike failure mode (see
ATTITUDE_ESTIMATION_NOTES.md and references/trmm_kalman_filter_flight_results.md
[1, p. 6-7]): near the edge of the DSS's field of view, stray light (glint off
spacecraft structure, shallow grazing incidence on the coded mask) can illuminate
detector elements the clean geometric sun angle wouldn't, corrupting the decoded
sun-angle reading right at that boundary. The paper reports these spikes caused the
gyro bias estimate to oscillate at roughly orbit period, and were mitigated by
progressively tightening the DSS residual rejection tolerance (1.5deg -> 0.5deg ->
0.2deg) -- no magnitude is given for the spike itself, only the tolerance used to
reject it, same situation as the MTB contamination case.

Modeled as a WRONG ROTATION applied to the true sun vector (v_meas = v_true +
cross(glint_angle, v_true), then renormalize), NOT as a vector added to a field
before normalizing (the MTB/TMI approach). Reasoning: the DSS's native readout is an
ANGLE (decoded from which coded-mask elements are illuminated), not a magnitude-and-
direction field to be superimposed -- so a corrupted reading is, by construction, a
wrong angle relative to the true one, i.e. a rotation. Axis chosen arbitrarily
((1,1,1)/sqrt(3), same convention as this project's other tests) since the paper
gives no geometry to anchor it to, and at this project's level of abstraction (sensor
in, unit vector out) there's no principled reason to tie it to the DSS's internal
2-axis mask geometry.

Magnitude: not from the paper (it gives none, same situation as MTB). Chosen so the
resulting angular residual between the true and glint-corrupted sun vector is
~1.5deg -- the FIRST (loosest) DSS residual tolerance the paper mentions, i.e. sized
to be right at the edge of what even the most lenient real rejection threshold would
have caught, not an arbitrarily huge spike.

Duration: brief (2 correction cycles, 10s) -- a spike, not a sustained contamination
like the MTB firing window, consistent with "stray light during a momentary grazing
geometry" rather than a multi-cycle event.

Five MEKFs, identical noise draws, same technique as the magnetometer MTB test:
  - mekf_clean:         correct() always gets the true (noisy) sun direction
  - mekf_glint:         correct() gets the glint-corrupted direction during the spike,
                        no FDC -- the bare worst case
  - mekf_glint_fdc:     Euclidean-norm 3-sigma innovation gate (same as the MTB test)
  - mekf_glint_fdc_maha: Mahalanobis distance gate, chi2.ppf(0.9973, df=3) threshold
  - mekf_glint_fdc_inflate: soft gate, 2-sigma trigger, inflates sigma instead of
                        skipping correct()

Expectation (to be verified): same qualitative shape as the MTB pulse -- a short,
large disturbance should spike the innovation well above the noise floor and be
genuinely catchable by a residual check, unlike the ephemeris-error/TMI cases.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for mekf_vs_ekf/config

import numpy as np
import matplotlib.pyplot as plt

from mekf_vs_ekf import MEKF, A_of_q, quat_mul, delta_q, error_vector, transition, skew
from config import mu, r_LEO

DEG = np.pi / 180.0

v_N_sun = np.array([0.0, 1.0, 0.0])  # sun direction, inertial frame, treated as static

sigma_g = 1e-3
sigma_sun = 0.2 * DEG

theta_dot = np.sqrt(mu / r_LEO**3)
period = 2 * np.pi / theta_dot

# Spike window: not from the paper -- a single brief glint event, NOT tied to eclipse
# (glint is a FOV-edge geometry effect, unrelated to shadow), timed arbitrarily within
# the orbit since the paper gives no specific geometry to anchor it to.
SPIKE_START = 0.6 * period
SPIKE_DURATION = 10.0  # s -- 2 correction cycles, a spike, not a sustained pulse

GLINT_ANGLE = 1.5 * DEG  # sized to match the paper's loosest DSS residual tolerance
# Axis chosen perpendicular to v_N_sun=(0,1,0) (arbitrary otherwise -- the paper gives
# no geometry to anchor it to) so the full GLINT_ANGLE transfers to the achieved
# rotation: |cross(axis, v)| = |axis||v|*sin(angle between them), which only equals
# |axis| exactly when axis is perpendicular to v. A non-perpendicular axis (tried
# (1,1,1)/sqrt(3) first) under-delivers -- verified: that choice only achieved ~1.22deg
# of the intended 1.5deg, exactly sin(54.7deg)=0.816 of it, consistent with the angle
# between (1,1,1)/sqrt(3) and (0,1,0).
GLINT_AXIS = np.array([1.0, 0.0, 1.0]) / np.sqrt(2) # Perpendicular to v_N_sun = (0,1,0)

def glint_disturbance(t):
    """Wrong-rotation vector (not a field contamination) -- see docstring for why."""
    if SPIKE_START <= t < SPIKE_START + SPIKE_DURATION:
        return GLINT_ANGLE * GLINT_AXIS
    return np.zeros(3)

# 3-sigma FDC gate (Euclidean norm), Mahalanobis gate, and R-inflation soft gate --
# same construction as magnetometer_mtb_contamination_test.py, reused here unchanged.
MAHA_THRESHOLD = 14.1563  # chi2.ppf(0.9973, df=3)

q_true = np.array([0.0, 0.0, 0.0, 1.0])  # static spacecraft (BN = I)

err_axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
q_hat0 = quat_mul(delta_q(err_axis * 10 * DEG), q_true)

mekf_clean = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
mekf_glint = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
mekf_glint_fdc = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
mekf_glint_fdc_maha = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
mekf_glint_fdc_inflate = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)

dt = 5.0
n_steps = int(2 * period / dt)
rng = np.random.default_rng(0)

t_history = [0.0]
err_clean_history = [error_vector(q_true, mekf_clean.q)]
err_glint_history = [error_vector(q_true, mekf_glint.q)]
err_glint_fdc_history = [error_vector(q_true, mekf_glint_fdc.q)]
err_glint_fdc_maha_history = [error_vector(q_true, mekf_glint_fdc_maha.q)]
err_glint_fdc_inflate_history = [error_vector(q_true, mekf_glint_fdc_inflate.q)]
resid_clean_history = [0.0]
resid_glint_history = [0.0]
achieved_glint_angle_history = [0.0]
rejected_history = [False]
rejected_maha_history = [False]
inflation_history = [1.0]

for step in range(1, n_steps + 1):
    t = step * dt
    q_true = transition(np.zeros(3), dt) @ q_true
    q_true /= np.linalg.norm(q_true)

    w_gyro = rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
    mekf_clean.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_glint.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_glint_fdc.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_glint_fdc_maha.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_glint_fdc_inflate.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)

    v_B_true = A_of_q(q_true) @ v_N_sun

    noise = rng.normal(0.0, sigma_sun, 3)
    v_B_clean = v_B_true + np.cross(noise, v_B_true)
    v_B_clean /= np.linalg.norm(v_B_clean)

    glint = glint_disturbance(t)
    v_B_glint = v_B_clean + np.cross(glint, v_B_clean)
    v_B_glint /= np.linalg.norm(v_B_glint)
    cos_achieved = np.clip(np.dot(v_B_clean, v_B_glint), -1.0, 1.0)
    achieved_angle = np.degrees(np.arccos(cos_achieved))

    v_B_pred = A_of_q(mekf_clean.q) @ v_N_sun
    resid_clean = np.linalg.norm(v_B_clean - v_B_pred)
    v_B_pred_glint = A_of_q(mekf_glint.q) @ v_N_sun
    resid_glint = np.linalg.norm(v_B_glint - v_B_pred_glint)

    v_B_pred_fdc = A_of_q(mekf_glint_fdc.q) @ v_N_sun
    innov_fdc = v_B_glint - v_B_pred_fdc
    resid_fdc = np.linalg.norm(innov_fdc)
    H_fdc = skew(v_B_pred_fdc)
    S_fdc = H_fdc @ mekf_glint_fdc.P @ H_fdc.T + sigma_sun**2 * np.eye(3)
    threshold_fdc = 3 * np.sqrt(np.trace(S_fdc))

    v_B_pred_maha = A_of_q(mekf_glint_fdc_maha.q) @ v_N_sun
    innov_maha = v_B_glint - v_B_pred_maha
    H_maha = skew(v_B_pred_maha)
    S_maha = H_maha @ mekf_glint_fdc_maha.P @ H_maha.T + sigma_sun**2 * np.eye(3)
    d2_maha = innov_maha @ np.linalg.inv(S_maha) @ innov_maha

    v_B_pred_inflate = A_of_q(mekf_glint_fdc_inflate.q) @ v_N_sun
    resid_inflate = np.linalg.norm(v_B_glint - v_B_pred_inflate)
    H_inflate = skew(v_B_pred_inflate)
    S_inflate = H_inflate @ mekf_glint_fdc_inflate.P @ H_inflate.T + sigma_sun**2 * np.eye(3)
    threshold_inflate = 2 * np.sqrt(np.trace(S_inflate))
    inflation_ratio = max(1.0, resid_inflate / threshold_inflate)

    mekf_clean.correct(v_B_clean, v_N_sun, sigma_sun)
    mekf_glint.correct(v_B_glint, v_N_sun, sigma_sun)

    rejected = resid_fdc > threshold_fdc
    if not rejected:
        mekf_glint_fdc.correct(v_B_glint, v_N_sun, sigma_sun)

    rejected_maha = d2_maha > MAHA_THRESHOLD
    if not rejected_maha:
        mekf_glint_fdc_maha.correct(v_B_glint, v_N_sun, sigma_sun)

    mekf_glint_fdc_inflate.correct(v_B_glint, v_N_sun, sigma_sun * inflation_ratio)

    t_history.append(t)
    err_clean_history.append(error_vector(q_true, mekf_clean.q))
    err_glint_history.append(error_vector(q_true, mekf_glint.q))
    err_glint_fdc_history.append(error_vector(q_true, mekf_glint_fdc.q))
    err_glint_fdc_maha_history.append(error_vector(q_true, mekf_glint_fdc_maha.q))
    err_glint_fdc_inflate_history.append(error_vector(q_true, mekf_glint_fdc_inflate.q))
    resid_clean_history.append(resid_clean)
    resid_glint_history.append(resid_glint)
    achieved_glint_angle_history.append(achieved_angle)
    rejected_history.append(rejected)
    rejected_maha_history.append(rejected_maha)
    inflation_history.append(inflation_ratio)

t_history = np.array(t_history)
err_clean_history = np.degrees(np.array(err_clean_history))
err_glint_history = np.degrees(np.array(err_glint_history))
err_glint_fdc_history = np.degrees(np.array(err_glint_fdc_history))
err_glint_fdc_maha_history = np.degrees(np.array(err_glint_fdc_maha_history))
err_glint_fdc_inflate_history = np.degrees(np.array(err_glint_fdc_inflate_history))
diff_history = err_glint_history - err_clean_history
diff_fdc_history = err_glint_fdc_history - err_clean_history
diff_fdc_maha_history = err_glint_fdc_maha_history - err_clean_history
diff_fdc_inflate_history = err_glint_fdc_inflate_history - err_clean_history
resid_clean_history = np.array(resid_clean_history)
resid_glint_history = np.array(resid_glint_history)
achieved_glint_angle_history = np.array(achieved_glint_angle_history)
rejected_history = np.array(rejected_history)
rejected_maha_history = np.array(rejected_maha_history)
inflation_history = np.array(inflation_history)

fig, axes = plt.subplots(4, 1, figsize=(10, 14), sharex=True)
labels = ['error about b1', 'error about b2 (sun-aligned, unobservable)', 'error about b3']
for ax, hist, title in [
    (axes[0], err_clean_history, "MEKF attitude error, sun sensor WITHOUT glint"),
    (axes[1], err_glint_history, "MEKF attitude error, sun sensor WITH FOV-edge glint, no FDC"),
]:
    for i in range(3):
        ax.plot(t_history, hist[:, i], label=labels[i])
    ax.axhline(0, color='k', lw=0.5)
    ax.axvspan(SPIKE_START, SPIKE_START + SPIKE_DURATION, color='red', alpha=0.15, label='glint spike')
    ax.set_title(title)
    ax.set_ylabel("deg")
    ax.legend(fontsize=8)
    ax.grid(True)

for i in range(3):
    axes[2].plot(t_history, diff_history[:, i], label=labels[i] + ' (no FDC)')
    axes[2].plot(t_history, diff_fdc_history[:, i], ls=':', label=labels[i] + ' (Euclidean 3σ FDC)')
    axes[2].plot(t_history, diff_fdc_maha_history[:, i], ls='-.', label=labels[i] + ' (Mahalanobis FDC)')
    axes[2].plot(t_history, diff_fdc_inflate_history[:, i], ls=(0, (1, 1)), label=labels[i] + ' (R-inflation)')
axes[2].axhline(0, color='k', lw=0.5)
axes[2].axvspan(SPIKE_START, SPIKE_START + SPIKE_DURATION, color='red', alpha=0.15)
axes[2].set_title("Difference from clean -- all 4 disturbed variants")
axes[2].set_ylabel("deg")
axes[2].legend(fontsize=6)
axes[2].grid(True)

axes[3].plot(t_history, resid_clean_history, label='innovation norm, clean')
axes[3].plot(t_history, resid_glint_history, label='innovation norm, with glint', ls='--')
axes[3].axvspan(SPIKE_START, SPIKE_START + SPIKE_DURATION, color='red', alpha=0.15)
axes[3].set_title("Innovation (residual) norm |v_B_meas - v_B_pred|")
axes[3].set_ylabel("unitless (unit-vector residual)")
axes[3].set_xlabel("Time (s)")
axes[3].legend(fontsize=8)
axes[3].grid(True)

plt.tight_layout()
plt.show()

spike_idx = (t_history >= SPIKE_START) & (t_history < SPIKE_START + SPIKE_DURATION)
quiet_idx = ~spike_idx
quiet_idx &= (t_history > 0.1 * period)

print("Achieved glint angle during the spike (true vs. corrupted sun vector) [deg]: mean=%.4f std=%.4f" %
      (np.mean(achieved_glint_angle_history[spike_idx]), np.std(achieved_glint_angle_history[spike_idx])))

print("\nOutside the spike, mean |error| [deg] (ordinary noise floor):")
print("  Clean: b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(np.abs(err_clean_history[quiet_idx]), axis=0)))
print("  Glint: b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(np.abs(err_glint_history[quiet_idx]), axis=0)))

print("\nDuring the spike, error [deg]:")
print("  Clean:                 mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_clean_history[spike_idx], axis=0)))
print("  Glint, no FDC:         mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_glint_history[spike_idx], axis=0)))
print("  Glint, Euclidean 3σ FDC: mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_glint_fdc_history[spike_idx], axis=0)))
print("  Glint, Mahalanobis FDC:  mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_glint_fdc_maha_history[spike_idx], axis=0)))
print("  Glint, R-inflation:      mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_glint_fdc_inflate_history[spike_idx], axis=0)))

diffs = {
    'no FDC': diff_history,
    'Euclidean 3σ FDC': diff_fdc_history,
    'Mahalanobis FDC': diff_fdc_maha_history,
    'R-inflation (2σ)': diff_fdc_inflate_history,
}
print("\nDiff from clean during the spike, and rank (by ||diff|| across b1,b2,b3):")
ranked = []
for name, d in diffs.items():
    mean_diff = np.mean(d[spike_idx], axis=0)
    norm = np.linalg.norm(mean_diff)
    ranked.append((norm, name, mean_diff))
ranked.sort()
for rank, (norm, name, mean_diff) in enumerate(ranked, start=1):
    print("  #%d %-20s diff=(%.4f, %.4f, %.4f)  ||diff||=%.4f" %
          (rank, name, mean_diff[0], mean_diff[1], mean_diff[2], norm))

n_spike_steps = np.sum(spike_idx)
print("\nEuclidean 3σ FDC: rejected %d/%d steps during the spike, %d/%d false rejections outside it" %
      (np.sum(rejected_history[spike_idx]), n_spike_steps, np.sum(rejected_history[quiet_idx]), np.sum(quiet_idx)))
print("Mahalanobis FDC:  rejected %d/%d steps during the spike, %d/%d false rejections outside it" %
      (np.sum(rejected_maha_history[spike_idx]), n_spike_steps, np.sum(rejected_maha_history[quiet_idx]), np.sum(quiet_idx)))
print("R-inflation:      inflated sigma on %d/%d steps during the spike (mean ratio=%.2f), %d/%d steps outside it" %
      (np.sum(inflation_history[spike_idx] > 1.0), n_spike_steps, np.mean(inflation_history[spike_idx]),
       np.sum(inflation_history[quiet_idx] > 1.0), np.sum(quiet_idx)))
