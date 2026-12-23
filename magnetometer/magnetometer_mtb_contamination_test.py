"""
Torquer-bar (MTB) contamination failure mode (see ATTITUDE_ESTIMATION_NOTES.md and
references/trmm_kalman_filter_flight_results.md [1, p. 5]): firing the magnetic
torquers for reaction-wheel momentum desaturation couples current into the TAM
reading itself, corrupting the measurement during the firing window. TRMM's real fix
is a "contamination matrix" (B_corrected = B_raw - C*I_mtb) that subtracts the known,
predictable contribution of the commanded current -- the paper gives no magnitude,
duration, or pulse shape for the raw effect, only that recalculating this matrix
improved TAM residual statistics (implying it's a comparatively minor contributor
next to the alignment bug modeled in magnetometer_bias_test.py).

Unlike the calibration-bias (persistent) and ephemeris-error (persistent) failure
modes already tested, this one is SHORT and TIME-LOCALIZED: desaturation firings
happen on their own momentum-management schedule, not continuously, and each firing
lasts only as long as the pulse (seconds), not the whole mission. Modeled here as a
fixed-direction, fixed-magnitude contamination vector added to B_true in body frame,
active only during a short window -- not rotating (unlike the TMI disturbance, which
is a spinning instrument; an MTB firing has no such intrinsic rotation, just a
commanded current roughly constant over the pulse). Magnitude/duration are NOT from
the paper (it gives none) -- chosen to be "strong" (several times the TMI amplitude)
but brief, consistent with the paper's own framing that uncorrected MTB contamination
is a short, contained disturbance rather than a persistent one.

Five MEKFs, identical noise draws, same technique as the other magnetometer failure-
mode tests:
  - mekf_clean:          correct() always gets the true (noisy) field direction
  - mekf_mtb:            correct() gets the contaminated field direction only during the
                         pulse, no FDC -- the bare worst case
  - mekf_mtb_fdc:        same contaminated measurement, but a Euclidean-norm 3-sigma
                         innovation gate (same spirit as TRMM's own FDC check [1, p. 3])
                         skips correct() -- propagates on gyro alone -- whenever
                         |y - v_hat| > 3*sqrt(trace(S)), S = H@P@H.T + R recomputed every
                         step from the filter's own current P.
  - mekf_mtb_fdc_maha:   same contaminated measurement, but gated on the Mahalanobis
                         distance d^2 = (y-v_hat).T @ inv(S) @ (y-v_hat) instead of the
                         plain Euclidean norm -- rejects when d^2 > MAHA_THRESHOLD, the
                         chi-squared(df=3) quantile for a ~3-sigma-equivalent false-alarm
                         rate (0.27%), i.e. chi2.ppf(0.9973, df=3) ~= 14.16. Unlike the
                         Euclidean gate, this correctly accounts for S being anisotropic
                         (H's null space along v_hat means S has different spread in
                         different directions), so it shouldn't suffer the same false-
                         rejection-rate blowup.
  - mekf_mtb_fdc_inflate: soft gate, triggered at 2-sigma instead of 3 (inflating is a
                         gentler response than hard rejection, so it can afford to
                         trigger earlier without paying the same false-rejection cost) --
                         instead of skipping correct(), it still calls correct(), but
                         with sigma inflated by the ratio (resid/threshold_2sigma) when
                         that ratio exceeds 1 (unchanged otherwise). Unlike hard
                         rejection, P still gets updated every step -- avoiding the
                         feedback loop where skipping correct() keeps P (and the next
                         threshold) inflated -- at the cost of letting some of a
                         genuinely bad measurement leak through with reduced weight
                         rather than zero weight.

Expectation (to be verified): during the pulse, mekf_mtb's error should spike well
above the ordinary noise floor -- and, unlike the ephemeris-error/TMI cases, this
spike should show up as a clear outlier in the innovation (residual) norm at the time
of the pulse, since the pulse is large and brief rather than small-and-aliased or
persistent-and-absorbed. That's the structural reason an innovation/residual check
(same idea as the paper's own FDC 3-sigma test [1, p. 3]) CAN catch this failure mode,
where it could not catch the ephemeris-error or TMI ones. mekf_mtb_fdc should therefore
track mekf_clean closely throughout (rejecting the bad measurements and coasting on
gyro for the ~6 correction cycles the pulse lasts), while mekf_mtb suffers the full hit.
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

def field_vector(t):
    theta = theta_dot * t
    i_r = i_r0 * np.cos(theta) + np.cross(k, i_r0) * np.sin(theta)
    r_N = r_LEO * i_r
    return magnetic_field_inertial(r_N, m_N)  # nT, inertial, WITH magnitude

# Firing window: not from the paper -- a plausible single desaturation pulse, short
# relative to the orbit (tens of seconds) and NOT tied to any particular orbit phase
# (momentum-unloading follows its own schedule, not orbit geometry).
PULSE_START = 0.6 * period
PULSE_DURATION = 30.0  # s
DELTA_B = 2500.0  # nT -- "strong" relative to TMI's 520 nT, not from the paper

def mtb_disturbance(t):
    """Fixed-direction contamination, body frame, active only during the pulse.
    Direction is arbitrary/fixed (a real commanded current has a fixed geometry set
    by which MTB fires and its mounting), reusing this project's (1,1,1)/sqrt(3)
    convention."""
    if PULSE_START <= t < PULSE_START + PULSE_DURATION:
        return DELTA_B * np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
    return np.zeros(3)

sigma_g = 1e-3
sigma_mag = 0.5 * DEG

# 3-sigma FDC gate on the innovation norm, same spirit as TRMM's own residual-tolerance
# test [1, p. 3]. NOT a fixed 3*sigma_mag -- that ignores the filter's OWN attitude
# uncertainty (H @ P @ H.T), which on the less-observable axes (b3 here) is bigger than
# the raw sensor noise itself and swamped a naive fixed threshold with false rejections
# (verified: 1411/2081 quiet-window false rejections with a bare 3*sigma_mag bound).
# The statistically correct gate uses the actual innovation covariance S = H P H.T + R,
# recomputed every step from the filter's own current P -- exactly what a real onboard
# residual-consistency check would do, and what "3-sigma" should mean for an innovation.

# Mahalanobis gate: d^2 = innovation.T @ inv(S) @ innovation is exactly chi-squared(df=3)
# distributed if the innovation is truly zero-mean Gaussian with covariance S -- df=3
# because the innovation lives in R^3 (even though only 2 of those directions are
# observable via H; R keeps S full-rank along the 3rd). Threshold picked to match the
# same ~0.27% false-alarm rate "3-sigma" implies for a 1-D Gaussian.
MAHA_THRESHOLD = 14.1563  # chi2.ppf(0.9973, df=3)

q_true = np.array([0.0, 0.0, 0.0, 1.0])  # BN = I: body static, aligned with inertial

err_axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
q_hat0 = quat_mul(delta_q(err_axis * 10 * DEG), q_true)

mekf_clean = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
mekf_mtb = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
mekf_mtb_fdc = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
mekf_mtb_fdc_maha = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
mekf_mtb_fdc_inflate = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)

dt = 5.0
n_steps = int(2 * period / dt)
rng = np.random.default_rng(0)

t_history = [0.0]
err_clean_history = [error_vector(q_true, mekf_clean.q)]
err_mtb_history = [error_vector(q_true, mekf_mtb.q)]
err_mtb_fdc_history = [error_vector(q_true, mekf_mtb_fdc.q)]
err_mtb_fdc_maha_history = [error_vector(q_true, mekf_mtb_fdc_maha.q)]
err_mtb_fdc_inflate_history = [error_vector(q_true, mekf_mtb_fdc_inflate.q)]
resid_clean_history = [0.0]
resid_mtb_history = [0.0]
Pdiag_clean_history = [np.diag(mekf_clean.P).copy()]
Pdiag_mtb_history = [np.diag(mekf_mtb.P).copy()]
rejected_history = [False]
rejected_maha_history = [False]
inflation_history = [1.0]
nis_clean_history = [0.0]
nis_mtb_history = [0.0]
nis_maha_history = [0.0]

for step in range(1, n_steps + 1):
    t = step * dt
    q_true = transition(np.zeros(3), dt) @ q_true
    q_true /= np.linalg.norm(q_true)

    w_gyro = rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
    mekf_clean.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_mtb.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_mtb_fdc.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_mtb_fdc_maha.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_mtb_fdc_inflate.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)

    B_N = field_vector(t)
    v_N = B_N / np.linalg.norm(B_N)
    B_true_body = A_of_q(q_true) @ B_N  # body frame, WITH magnitude

    B_contam = B_true_body + mtb_disturbance(t)
    v_B_true_dir = B_true_body / np.linalg.norm(B_true_body)
    v_B_contam_dir = B_contam / np.linalg.norm(B_contam)

    # Same sensor-noise draw applied to both, so only the MTB contamination differs.
    noise = rng.normal(0.0, sigma_mag, 3)
    v_B_clean = v_B_true_dir + np.cross(noise, v_B_true_dir)
    v_B_clean /= np.linalg.norm(v_B_clean)
    v_B_mtb = v_B_contam_dir + np.cross(noise, v_B_contam_dir)
    v_B_mtb /= np.linalg.norm(v_B_mtb)

    # Innovation (residual) BEFORE correction: predicted v_B from the current estimate
    # vs. the actual measurement -- what an FDC residual check would see.
    v_B_pred = A_of_q(mekf_clean.q) @ v_N
    innov_clean = v_B_clean - v_B_pred
    resid_clean = np.linalg.norm(innov_clean)
    H_clean = skew(v_B_pred)
    S_clean = H_clean @ mekf_clean.P @ H_clean.T + sigma_mag**2 * np.eye(3)
    nis_clean = innov_clean @ np.linalg.inv(S_clean) @ innov_clean

    v_B_pred_mtb = A_of_q(mekf_mtb.q) @ v_N
    innov_mtb = v_B_mtb - v_B_pred_mtb
    resid_mtb = np.linalg.norm(innov_mtb)
    H_mtb = skew(v_B_pred_mtb)
    S_mtb = H_mtb @ mekf_mtb.P @ H_mtb.T + sigma_mag**2 * np.eye(3)
    nis_mtb = innov_mtb @ np.linalg.inv(S_mtb) @ innov_mtb
    v_B_pred_mtb_fdc = A_of_q(mekf_mtb_fdc.q) @ v_N
    innov_mtb_fdc = v_B_mtb - v_B_pred_mtb_fdc
    resid_mtb_fdc = np.linalg.norm(innov_mtb_fdc)
    H_fdc = skew(v_B_pred_mtb_fdc)
    S_fdc = H_fdc @ mekf_mtb_fdc.P @ H_fdc.T + sigma_mag**2 * np.eye(3)
    reject_threshold = 3 * np.sqrt(np.trace(S_fdc))  # dynamic, from the filter's own P

    v_B_pred_mtb_maha = A_of_q(mekf_mtb_fdc_maha.q) @ v_N
    innov_mtb_maha = v_B_mtb - v_B_pred_mtb_maha
    H_maha = skew(v_B_pred_mtb_maha)
    S_maha = H_maha @ mekf_mtb_fdc_maha.P @ H_maha.T + sigma_mag**2 * np.eye(3)
    d2_maha = innov_mtb_maha @ np.linalg.inv(S_maha) @ innov_mtb_maha

    mekf_clean.correct(v_B_clean, v_N, sigma_mag)
    mekf_mtb.correct(v_B_mtb, v_N, sigma_mag)

    rejected = resid_mtb_fdc > reject_threshold
    if not rejected:
        mekf_mtb_fdc.correct(v_B_mtb, v_N, sigma_mag)
    # else: skip correct() entirely this step -- mekf_mtb_fdc coasts on gyro alone,
    # same as the dropout failure modes in the other sensor tests.

    rejected_maha = d2_maha > MAHA_THRESHOLD
    if not rejected_maha:
        mekf_mtb_fdc_maha.correct(v_B_mtb, v_N, sigma_mag)

    # Soft gate: same trigger as the Euclidean hard gate (resid vs. that filter's own
    # threshold, recomputed for mekf_mtb_fdc_inflate's own P), but instead of skipping
    # correct(), inflate sigma by the ratio when it exceeds 1, and always correct().
    v_B_pred_inflate = A_of_q(mekf_mtb_fdc_inflate.q) @ v_N
    resid_inflate = np.linalg.norm(v_B_mtb - v_B_pred_inflate)
    H_inflate = skew(v_B_pred_inflate)
    S_inflate = H_inflate @ mekf_mtb_fdc_inflate.P @ H_inflate.T + sigma_mag**2 * np.eye(3)
    # Soft gate triggers at 2-sigma, not 3 -- since inflating is a gentler response than
    # hard rejection, it can afford to trigger earlier/more often without the same
    # false-rejection cost a hard gate would pay.
    threshold_inflate = 2 * np.sqrt(np.trace(S_inflate))
    inflation_ratio = max(1.0, resid_inflate / threshold_inflate)
    mekf_mtb_fdc_inflate.correct(v_B_mtb, v_N, sigma_mag * inflation_ratio)

    t_history.append(t)
    err_clean_history.append(error_vector(q_true, mekf_clean.q))
    err_mtb_history.append(error_vector(q_true, mekf_mtb.q))
    err_mtb_fdc_history.append(error_vector(q_true, mekf_mtb_fdc.q))
    err_mtb_fdc_maha_history.append(error_vector(q_true, mekf_mtb_fdc_maha.q))
    err_mtb_fdc_inflate_history.append(error_vector(q_true, mekf_mtb_fdc_inflate.q))
    resid_clean_history.append(resid_clean)
    resid_mtb_history.append(resid_mtb)
    Pdiag_clean_history.append(np.diag(mekf_clean.P).copy())
    Pdiag_mtb_history.append(np.diag(mekf_mtb.P).copy())
    rejected_history.append(rejected)
    rejected_maha_history.append(rejected_maha)
    inflation_history.append(inflation_ratio)
    nis_clean_history.append(nis_clean)
    nis_mtb_history.append(nis_mtb)
    nis_maha_history.append(d2_maha)

t_history = np.array(t_history)
err_clean_history = np.degrees(np.array(err_clean_history))
err_mtb_history = np.degrees(np.array(err_mtb_history))
err_mtb_fdc_history = np.degrees(np.array(err_mtb_fdc_history))
err_mtb_fdc_maha_history = np.degrees(np.array(err_mtb_fdc_maha_history))
err_mtb_fdc_inflate_history = np.degrees(np.array(err_mtb_fdc_inflate_history))
diff_history = err_mtb_history - err_clean_history
diff_fdc_history = err_mtb_fdc_history - err_clean_history
diff_fdc_maha_history = err_mtb_fdc_maha_history - err_clean_history
diff_fdc_inflate_history = err_mtb_fdc_inflate_history - err_clean_history
resid_clean_history = np.array(resid_clean_history)
resid_mtb_history = np.array(resid_mtb_history)
trace_P_clean_history = np.degrees(np.sqrt(np.sum(Pdiag_clean_history, axis=1)))
trace_P_mtb_history = np.degrees(np.sqrt(np.sum(Pdiag_mtb_history, axis=1)))
nis_clean_history = np.array(nis_clean_history)
nis_mtb_history = np.array(nis_mtb_history)
nis_maha_history = np.array(nis_maha_history)
rejected_history = np.array(rejected_history)
rejected_maha_history = np.array(rejected_maha_history)
inflation_history = np.array(inflation_history)

fig, axes = plt.subplots(5, 1, figsize=(10, 17), sharex=True)
labels = ['error about b1', 'error about b2', 'error about b3']
for ax, hist, title in [
    (axes[0], err_clean_history, "MEKF attitude error, magnetometer WITHOUT MTB contamination"),
    (axes[1], err_mtb_history, "MEKF attitude error, magnetometer WITH MTB contamination, no FDC"),
    (axes[2], diff_history, "Difference (with MTB, no FDC - clean) -- isolates the pulse's effect"),
]:
    for i in range(3):
        ax.plot(t_history, hist[:, i], label=labels[i])
    ax.axhline(0, color='k', lw=0.5)
    ax.axvspan(PULSE_START, PULSE_START + PULSE_DURATION, color='red', alpha=0.15, label='MTB firing')
    ax.set_title(title)
    ax.set_ylabel("deg")
    ax.legend(fontsize=8)
    ax.grid(True)

for i in range(3):
    axes[2].plot(t_history, diff_fdc_history[:, i], ls=':', label=labels[i] + ' (Euclidean 3σ FDC)')
    axes[2].plot(t_history, diff_fdc_maha_history[:, i], ls='-.', label=labels[i] + ' (Mahalanobis FDC)')
    axes[2].plot(t_history, diff_fdc_inflate_history[:, i], ls=(0, (1, 1)), label=labels[i] + ' (R-inflation)')
axes[2].legend(fontsize=6)

axes[3].plot(t_history, resid_clean_history, label='innovation norm, clean')
axes[3].plot(t_history, resid_mtb_history, label='innovation norm, with MTB', ls='--')
axes[3].axvspan(PULSE_START, PULSE_START + PULSE_DURATION, color='red', alpha=0.15, label='MTB firing')
axes[3].set_title("Innovation (residual) norm |v_B_meas - v_B_pred| -- what an FDC check would watch")
axes[3].set_ylabel("unitless (unit-vector residual)")
axes[3].set_xlabel("Time (s)")
axes[3].legend(fontsize=8)
axes[3].grid(True)

axes[4].plot(t_history, trace_P_clean_history, label='sqrt(trace P), clean')
axes[4].plot(t_history, trace_P_mtb_history, label='sqrt(trace P), with MTB', ls='--')
axes[4].axvspan(PULSE_START, PULSE_START + PULSE_DURATION, color='red', alpha=0.15, label='MTB firing')
axes[4].set_title("Filter's own reported uncertainty sqrt(trace P) -- does MTB change what the filter THINKS its accuracy is?")
axes[4].set_ylabel("deg")
axes[4].set_xlabel("Time (s)")
axes[4].legend(fontsize=8)
axes[4].grid(True)

plt.tight_layout()
plt.show()

pulse_idx = (t_history >= PULSE_START) & (t_history < PULSE_START + PULSE_DURATION)
quiet_idx = ~pulse_idx
# Skip the very start (initial 10 deg error still settling) when computing the quiet baseline.
quiet_idx &= (t_history > 0.1 * period)

print("Outside the firing window, mean |error| [deg] (ordinary noise floor):")
print("  Clean: b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(np.abs(err_clean_history[quiet_idx]), axis=0)))
print("  MTB:   b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(np.abs(err_mtb_history[quiet_idx]), axis=0)))

print("\nDuring the firing window, error [deg]:")
print("  Clean:                  mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_clean_history[pulse_idx], axis=0)))
print("  MTB, no FDC:            mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_mtb_history[pulse_idx], axis=0)))
print("  MTB, Euclidean 3σ FDC:  mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_mtb_fdc_history[pulse_idx], axis=0)))
print("  MTB, Mahalanobis FDC:   mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_mtb_fdc_maha_history[pulse_idx], axis=0)))
print("  MTB, R-inflation (soft gate): mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_mtb_fdc_inflate_history[pulse_idx], axis=0)))
print("  Diff (no FDC - clean):           mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(diff_history[pulse_idx], axis=0)))
print("  Diff (Euclidean 3σ FDC - clean): mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(diff_fdc_history[pulse_idx], axis=0)))
print("  Diff (Mahalanobis FDC - clean):  mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(diff_fdc_maha_history[pulse_idx], axis=0)))
print("  Diff (R-inflation - clean):      mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(diff_fdc_inflate_history[pulse_idx], axis=0)))

n_pulse_steps = np.sum(pulse_idx)
n_rejected = np.sum(rejected_history[pulse_idx])
n_false_rejections = np.sum(rejected_history[quiet_idx])
n_rejected_maha = np.sum(rejected_maha_history[pulse_idx])
n_false_rejections_maha = np.sum(rejected_maha_history[quiet_idx])
print("\nEuclidean 3σ FDC gate (dynamic, from S=H*P*H.T+R each step): rejected %d/%d steps during the pulse, "
      "%d/%d false rejections outside it" %
      (n_rejected, n_pulse_steps, n_false_rejections, np.sum(quiet_idx)))
print("Mahalanobis FDC gate (d^2 > %.4f, chi2 df=3): rejected %d/%d steps during the pulse, "
      "%d/%d false rejections outside it" %
      (MAHA_THRESHOLD, n_rejected_maha, n_pulse_steps, n_false_rejections_maha, np.sum(quiet_idx)))

n_inflated_pulse = np.sum(inflation_history[pulse_idx] > 1.0)
n_inflated_quiet = np.sum(inflation_history[quiet_idx] > 1.0)
print("R-inflation soft gate: inflated sigma on %d/%d steps during the pulse (mean ratio=%.2f), "
      "%d/%d steps outside it (mean ratio when inflated=%.2f)" %
      (n_inflated_pulse, n_pulse_steps, np.mean(inflation_history[pulse_idx]),
       n_inflated_quiet, np.sum(quiet_idx),
       np.mean(inflation_history[quiet_idx][inflation_history[quiet_idx] > 1.0]) if n_inflated_quiet > 0 else 1.0))

print("\nInnovation norm -- quiet baseline vs. during the firing pulse:")
print("  Clean: quiet mean=%.5f std=%.5f | during-pulse mean=%.5f std=%.5f" %
      (np.mean(resid_clean_history[quiet_idx]), np.std(resid_clean_history[quiet_idx]),
       np.mean(resid_clean_history[pulse_idx]), np.std(resid_clean_history[pulse_idx])))
print("  MTB:   quiet mean=%.5f std=%.5f | during-pulse mean=%.5f std=%.5f" %
      (np.mean(resid_mtb_history[quiet_idx]), np.std(resid_mtb_history[quiet_idx]),
       np.mean(resid_mtb_history[pulse_idx]), np.std(resid_mtb_history[pulse_idx])))

print("\nFilter's own reported uncertainty sqrt(trace P) [deg] -- quiet baseline vs. during the firing pulse:")
print("  Clean: quiet mean=%.4f std=%.4f | during-pulse mean=%.4f std=%.4f" %
      (np.mean(trace_P_clean_history[quiet_idx]), np.std(trace_P_clean_history[quiet_idx]),
       np.mean(trace_P_clean_history[pulse_idx]), np.std(trace_P_clean_history[pulse_idx])))
print("  MTB:   quiet mean=%.4f std=%.4f | during-pulse mean=%.4f std=%.4f" %
      (np.mean(trace_P_mtb_history[quiet_idx]), np.std(trace_P_mtb_history[quiet_idx]),
       np.mean(trace_P_mtb_history[pulse_idx]), np.std(trace_P_mtb_history[pulse_idx])))

print("\nNIS (d^2 = innovation.T @ S^-1 @ innovation, expect ~3.0 for a chi-squared(df=3) consistent filter)"
      " -- quiet baseline vs. during the firing pulse:")
print("  Clean (no disturbance, sanity check): quiet mean=%.3f | during-pulse mean=%.3f" %
      (np.mean(nis_clean_history[quiet_idx]), np.mean(nis_clean_history[pulse_idx])))
print("  MTB, no FDC (always corrects):        quiet mean=%.3f | during-pulse mean=%.3f" %
      (np.mean(nis_mtb_history[quiet_idx]), np.mean(nis_mtb_history[pulse_idx])))
print("  MTB, Mahalanobis FDC (gated, so NIS is computed pre-gate every step regardless of rejection):"
      " quiet mean=%.3f | during-pulse mean=%.3f" %
      (np.mean(nis_maha_history[quiet_idx]), np.mean(nis_maha_history[pulse_idx])))

print("\nInjected pulse: %.0f nT, duration %.0fs, start t=%.1fs (not from the paper -- see docstring)" %
      (DELTA_B, PULSE_DURATION, PULSE_START))


def run_trial(seed):
    """One Monte Carlo trial: own rng/filters, clean + mtb (no FDC) only -- the FDC
    variants aren't needed for the consistency check. Returns quiet-window and
    pulse-window per-step NIS for both filters."""
    q_true = np.array([0.0, 0.0, 0.0, 1.0])
    q_hat0 = quat_mul(delta_q(err_axis * 10 * DEG), q_true)
    mekf_clean = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
    mekf_mtb = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
    rng = np.random.default_rng(seed)

    t_hist = np.zeros(n_steps + 1)
    nis_clean = np.zeros(n_steps + 1)
    nis_mtb = np.zeros(n_steps + 1)

    for step in range(1, n_steps + 1):
        t = step * dt
        t_hist[step] = t
        q_true = transition(np.zeros(3), dt) @ q_true
        q_true /= np.linalg.norm(q_true)

        w_gyro = rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
        mekf_clean.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
        mekf_mtb.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)

        B_N = field_vector(t)
        v_N = B_N / np.linalg.norm(B_N)
        B_true_body = A_of_q(q_true) @ B_N
        B_contam = B_true_body + mtb_disturbance(t)
        v_B_true_dir = B_true_body / np.linalg.norm(B_true_body)
        v_B_contam_dir = B_contam / np.linalg.norm(B_contam)

        noise = rng.normal(0.0, sigma_mag, 3)
        v_B_clean = v_B_true_dir + np.cross(noise, v_B_true_dir)
        v_B_clean /= np.linalg.norm(v_B_clean)
        v_B_mtb = v_B_contam_dir + np.cross(noise, v_B_contam_dir)
        v_B_mtb /= np.linalg.norm(v_B_mtb)

        v_B_pred = A_of_q(mekf_clean.q) @ v_N
        innov_clean = v_B_clean - v_B_pred
        H_clean = skew(v_B_pred)
        S_clean = H_clean @ mekf_clean.P @ H_clean.T + sigma_mag**2 * np.eye(3)
        nis_clean[step] = innov_clean @ np.linalg.inv(S_clean) @ innov_clean

        v_B_pred_mtb = A_of_q(mekf_mtb.q) @ v_N
        innov_mtb = v_B_mtb - v_B_pred_mtb
        H_mtb = skew(v_B_pred_mtb)
        S_mtb = H_mtb @ mekf_mtb.P @ H_mtb.T + sigma_mag**2 * np.eye(3)
        nis_mtb[step] = innov_mtb @ np.linalg.inv(S_mtb) @ innov_mtb

        mekf_clean.correct(v_B_clean, v_N, sigma_mag)
        mekf_mtb.correct(v_B_mtb, v_N, sigma_mag)

    pulse_idx = (t_hist >= PULSE_START) & (t_hist < PULSE_START + PULSE_DURATION)
    quiet_idx = ~pulse_idx
    quiet_idx &= (t_hist > 0.1 * period)
    quiet_idx[0] = False  # drop the t=0 placeholder row

    return {
        'clean': {'quiet': nis_clean[quiet_idx], 'pulse': nis_clean[pulse_idx]},
        'mtb': {'quiet': nis_mtb[quiet_idx], 'pulse': nis_mtb[pulse_idx]},
    }
