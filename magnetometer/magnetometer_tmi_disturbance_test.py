"""
Unmodeled onboard instrument disturbance (TRMM's TMI, see ATTITUDE_ESTIMATION_NOTES.md
and references/trmm_kalman_filter_flight_results.md [1, p. 4, Fig. 2]): a conically
scanning instrument spinning at 31 rev/min generates its own rotating magnetic field
at the magnetometer, not modeled in the filter. Unlike the calibration-bias and
ephemeris-error tests (both persistent), this disturbance is (a) only active while the
instrument is powered -- here tied to Nadir Mode, since a real conical scanner spins
about an axis pointed toward nadir, which is exactly this project's b1 in Nadir Mode --
and (b) oscillates at a rate (~1.9s period) much faster than the filter's correction
cadence (dt=5s), so each correction effectively samples a near-random phase of it.

Scenario: spacecraft starts static (BN_true = I), same as the other magnetometer
tests -- all 3 axes should collapse together almost immediately (magnetometer has no
persistent null axis; see magnetometer_observability_test.py). Partway through the
run, the spacecraft is commanded to nadir-point (b1 -> nadir, same geometry as
mekf_earth_sensor_nadir_pointing_test.py) and the TMI disturbance activates.

Disturbance model: a real magnetic contamination added to the true field (in body
frame, WITH magnitude) before normalizing -- not a rotation applied to the already-
unit v_B, since this is a physical stray field adding to the ambient field in Cartesian
components. The disturbance direction itself rotates in the b2-b3 plane (perpendicular
to the spin axis b1) at the TMI's spin rate, matching how a rotating dipole's near
field actually behaves -- not just a magnitude wobble along one fixed axis (a pure
magnitude change on B_true would be invisible to the filter anyway, since v_B =
B_meas/|B_meas| only depends on direction).

Amplitude: no magnitude is quoted in the paper's text, but one can be read directly off
Figure 2's residual plot (labeled in microT, 0.5 microT gridlines): baseline ~+-0.4-0.6
microT, with TMI active reaching peaks around 1.5 microT -- an increase on the order of
a few hundred nT to ~1 microT. DELTA_B below (520 nT) was chosen independently via a
2x sigma_mag angular-equivalent conversion before that figure was inspected, and lands
in the same order of magnitude -- a reassuring, if coincidental, cross-check.

Two MEKFs run side by side with IDENTICAL gyro and measurement noise draws, so the
comparison isolates the TMI disturbance's effect, same technique as
magnetometer_bias_test.py / magnetometer_ephemeris_error_test.py:
  - mekf_clean: correct() gets v_B from the true field only
  - mekf_tmi:   correct() gets v_B from the true field + TMI disturbance (while active)

Expectations (to be verified, not assumed): before the Nadir Mode switch, all 3 axes
should collapse together (no persistent null axis for the magnetometer). After the
switch, with gyro noise still present, BOTH filters should show nonzero steady-state
error on all 3 axes (ordinary noise floor) -- the question is whether mekf_tmi's error
differs from mekf_clean's by a BIAS (persistent offset, like the calibration-bias and
ephemeris-error tests) or by increased VARIANCE (scatter without a persistent offset),
given the disturbance's phase isn't locked to the filter's sampling clock.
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

theta_dot = np.sqrt(mu / r_LEO**3)
period = 2 * np.pi / theta_dot

m_N = dipole_moment_inertial()

NADIR_MODE_START = 0.3 * period  # when the spacecraft is commanded to nadir-point (and TMI activates)

# Orbit-normal k and position-at-switch i_r0, chosen so nadir_pointing_dcm(NADIR_MODE_START)
# is EXACTLY identity -- i.e. nadir momentarily coincides with the body's current (static)
# attitude at the switch instant, giving a continuous (rate-jump-only, not attitude-jump)
# transition. A real spacecraft can start rotating instantly (a thruster/wheel torque is a
# rate change) but can't teleport its attitude; an attitude JUMP would badly break the
# small-angle EKF's error tracking, so the geometry is set up to avoid one by construction.
k = np.array([0.0, 0.0, -1.0])
i_r0_at_switch = np.array([-1.0, 0.0, 0.0])  # i_r(NADIR_MODE_START); nadir(T1) = -i_r0 = (1,0,0) = body x-axis

def i_r_vec(t):
    theta = theta_dot * (t - NADIR_MODE_START)
    return i_r0_at_switch * np.cos(theta) + np.cross(k, i_r0_at_switch) * np.sin(theta)

def field_vector(t):
    r_N = r_LEO * i_r_vec(t)
    return magnetic_field_inertial(r_N, m_N)  # nT, inertial, WITH magnitude

def nadir_pointing_dcm(t):
    """Same frame as mekf_earth_sensor_nadir_pointing_test.py: b1=nadir, b2=along-track,
    b3=-orbit normal."""
    i_r = i_r_vec(t)
    b1 = -i_r
    b2 = np.cross(k, i_r)
    b3 = -k
    return np.vstack([b1, b2, b3])

def dcm_to_quat(C):
    tr = np.trace(C)
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        q4 = 0.25 * S
        qx = (C[1, 2] - C[2, 1]) / S; qy = (C[2, 0] - C[0, 2]) / S; qz = (C[0, 1] - C[1, 0]) / S
    elif C[0, 0] > C[1, 1] and C[0, 0] > C[2, 2]:
        S = np.sqrt(1.0 + C[0, 0] - C[1, 1] - C[2, 2]) * 2
        q4 = (C[1, 2] - C[2, 1]) / S; qx = 0.25 * S
        qy = (C[0, 1] + C[1, 0]) / S; qz = (C[0, 2] + C[2, 0]) / S
    elif C[1, 1] > C[2, 2]:
        S = np.sqrt(1.0 + C[1, 1] - C[0, 0] - C[2, 2]) * 2
        q4 = (C[2, 0] - C[0, 2]) / S; qx = (C[0, 1] + C[1, 0]) / S
        qy = 0.25 * S; qz = (C[1, 2] + C[2, 1]) / S
    else:
        S = np.sqrt(1.0 + C[2, 2] - C[0, 0] - C[1, 1]) * 2
        q4 = (C[0, 1] - C[1, 0]) / S; qx = (C[0, 2] + C[2, 0]) / S
        qy = (C[1, 2] + C[2, 1]) / S; qz = 0.25 * S
    q = np.array([qx, qy, qz, q4])
    return q / np.linalg.norm(q)

def tmi_disturbance(t, delta_B, spin_rpm=31.0, active=True):
    """Rotating magnetic disturbance from a conically-scanning instrument (TMI-like),
    spinning about b1 (the nadir axis in Nadir Mode). Vector in BODY frame -- add
    directly to B_true (also body-frame, with magnitude). b1=(1,0,0), b2=(0,1,0),
    b3=(0,0,1) are just the body basis vectors, so the disturbance rotating in the
    b2-b3 plane (perpendicular to the spin axis b1) is simply:

    Design choice: a perfectly clean, deterministic sinusoid, no amplitude/phase
    jitter added -- no real data to characterize any real-world jitter against."""
    if not active:
        return np.zeros(3)
    omega = 2 * np.pi * spin_rpm / 60.0  # rad/s
    return delta_B * np.array([0.0, np.cos(omega * t), np.sin(omega * t)])

DELTA_B = 520.0  # nT, see docstring

sigma_g = 1e-3
sigma_mag = 0.5 * DEG

q_true = np.array([0.0, 0.0, 0.0, 1.0])  # static, BN=I, until the Nadir Mode switch

err_axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
q_hat0 = quat_mul(delta_q(err_axis * 10 * DEG), q_true)

mekf_clean = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
mekf_tmi = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
# Same 3 FDC variants as magnetometer_mtb_contamination_test.py / the sun sensor glint
# test, added here specifically to test the "confirmed not fixable by a gate" claim
# with actual gates instead of just reasoning from residual-vs-3sigma-band comparison.
mekf_tmi_fdc = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
mekf_tmi_fdc_maha = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
mekf_tmi_fdc_inflate = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
mekf_tmi_fdc_inflate_nis = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
MAHA_THRESHOLD = 14.1563  # chi2.ppf(0.9973, df=3), same convention as the MTB/glint tests

dt = 5.0
n_steps = int(2 * period / dt)
rng = np.random.default_rng(0)

t_history = [0.0]
err_clean_history = [error_vector(q_true, mekf_clean.q)]
err_tmi_history = [error_vector(q_true, mekf_tmi.q)]
err_tmi_fdc_history = [error_vector(q_true, mekf_tmi_fdc.q)]
err_tmi_fdc_maha_history = [error_vector(q_true, mekf_tmi_fdc_maha.q)]
err_tmi_fdc_inflate_history = [error_vector(q_true, mekf_tmi_fdc_inflate.q)]
err_tmi_fdc_inflate_nis_history = [error_vector(q_true, mekf_tmi_fdc_inflate_nis.q)]
nadir_mode_history = [False]
Pdiag_clean_history = [np.diag(mekf_clean.P).copy()]
Pdiag_tmi_history = [np.diag(mekf_tmi.P).copy()]
resid_clean_history = [0.0]
resid_tmi_history = [0.0]
nis_clean_history = [0.0]
nis_tmi_history = [0.0]
nis_maha_history = [0.0]
innov_tmi_vec_history = [np.zeros(3)]
rejected_history = [False]
rejected_maha_history = [False]
inflation_history = [1.0]
inflation_nis_history = [1.0]

for step in range(1, n_steps + 1):
    t = step * dt
    in_nadir_mode = t >= NADIR_MODE_START

    if in_nadir_mode:
        q_true = dcm_to_quat(nadir_pointing_dcm(t))
        w_true = theta_dot * np.array([0.0, 0.0, -1.0])
    else:
        q_true = transition(np.zeros(3), dt) @ q_true
        q_true /= np.linalg.norm(q_true)
        w_true = np.zeros(3)

    w_gyro = w_true + rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
    mekf_clean.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_tmi.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_tmi_fdc.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_tmi_fdc_maha.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_tmi_fdc_inflate.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_tmi_fdc_inflate_nis.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)

    B_N = field_vector(t)
    v_N = B_N / np.linalg.norm(B_N)
    B_true_body = A_of_q(q_true) @ B_N  # body frame, WITH magnitude

    B_contam = B_true_body + tmi_disturbance(t, DELTA_B, active=in_nadir_mode)
    v_B_true_dir = B_true_body / np.linalg.norm(B_true_body)
    v_B_contam_dir = B_contam / np.linalg.norm(B_contam)

    # Same sensor-noise draw applied to both, so only the TMI contamination differs.
    noise = rng.normal(0.0, sigma_mag, 3)
    v_B_clean = v_B_true_dir + np.cross(noise, v_B_true_dir)
    v_B_clean /= np.linalg.norm(v_B_clean)
    v_B_tmi = v_B_contam_dir + np.cross(noise, v_B_contam_dir)
    v_B_tmi /= np.linalg.norm(v_B_tmi)

    # Innovation (residual) BEFORE correction: predicted v_B from the current estimate
    # vs. the actual measurement -- what an FDC residual check would see.
    v_B_pred_clean = A_of_q(mekf_clean.q) @ v_N
    innov_clean = v_B_clean - v_B_pred_clean
    resid_clean = np.linalg.norm(innov_clean)
    H_clean = skew(v_B_pred_clean)
    S_clean = H_clean @ mekf_clean.P @ H_clean.T + sigma_mag**2 * np.eye(3)
    nis_clean = innov_clean @ np.linalg.inv(S_clean) @ innov_clean

    v_B_pred_tmi = A_of_q(mekf_tmi.q) @ v_N
    innov_tmi = v_B_tmi - v_B_pred_tmi
    resid_tmi = np.linalg.norm(innov_tmi)
    innov_tmi_vec = innov_tmi.copy()
    H_tmi = skew(v_B_pred_tmi)
    S_tmi = H_tmi @ mekf_tmi.P @ H_tmi.T + sigma_mag**2 * np.eye(3)
    nis_tmi = innov_tmi @ np.linalg.inv(S_tmi) @ innov_tmi

    mekf_clean.correct(v_B_clean, v_N, sigma_mag)
    mekf_tmi.correct(v_B_tmi, v_N, sigma_mag)

    # Euclidean 3-sigma hard gate, same dynamic threshold convention as the MTB/glint
    # tests: S = H*P*H.T + R recomputed from this filter's own current P every step.
    v_B_pred_fdc = A_of_q(mekf_tmi_fdc.q) @ v_N
    innov_fdc = v_B_tmi - v_B_pred_fdc
    resid_fdc = np.linalg.norm(innov_fdc)
    H_fdc = skew(v_B_pred_fdc)
    S_fdc = H_fdc @ mekf_tmi_fdc.P @ H_fdc.T + sigma_mag**2 * np.eye(3)
    reject_threshold = 3 * np.sqrt(np.trace(S_fdc))
    rejected = resid_fdc > reject_threshold
    if not rejected:
        mekf_tmi_fdc.correct(v_B_tmi, v_N, sigma_mag)

    # Mahalanobis gate, same chi-squared(df=3) threshold as the MTB/glint tests.
    v_B_pred_maha = A_of_q(mekf_tmi_fdc_maha.q) @ v_N
    innov_maha = v_B_tmi - v_B_pred_maha
    H_maha = skew(v_B_pred_maha)
    S_maha = H_maha @ mekf_tmi_fdc_maha.P @ H_maha.T + sigma_mag**2 * np.eye(3)
    nis_maha = innov_maha @ np.linalg.inv(S_maha) @ innov_maha
    rejected_maha = nis_maha > MAHA_THRESHOLD
    if not rejected_maha:
        mekf_tmi_fdc_maha.correct(v_B_tmi, v_N, sigma_mag)

    # R-inflation soft gate, 2-sigma trigger, same convention as the MTB/glint tests.
    v_B_pred_inflate = A_of_q(mekf_tmi_fdc_inflate.q) @ v_N
    resid_inflate = np.linalg.norm(v_B_tmi - v_B_pred_inflate)
    H_inflate = skew(v_B_pred_inflate)
    S_inflate = H_inflate @ mekf_tmi_fdc_inflate.P @ H_inflate.T + sigma_mag**2 * np.eye(3)
    threshold_inflate = 2 * np.sqrt(np.trace(S_inflate))
    inflation_ratio = max(1.0, resid_inflate / threshold_inflate)
    mekf_tmi_fdc_inflate.correct(v_B_tmi, v_N, sigma_mag * inflation_ratio)

    # R-inflation driven directly by NIS excess over its expected value (df=3), not by
    # the Euclidean residual -- ratio = max(1, NIS/3); R scales by ratio, so sigma
    # scales by sqrt(ratio) since R = sigma^2.
    v_B_pred_inflate_nis = A_of_q(mekf_tmi_fdc_inflate_nis.q) @ v_N
    innov_inflate_nis = v_B_tmi - v_B_pred_inflate_nis
    H_inflate_nis = skew(v_B_pred_inflate_nis)
    S_inflate_nis = H_inflate_nis @ mekf_tmi_fdc_inflate_nis.P @ H_inflate_nis.T + sigma_mag**2 * np.eye(3)
    nis_inflate_nis = innov_inflate_nis @ np.linalg.inv(S_inflate_nis) @ innov_inflate_nis
    inflation_ratio_nis = max(1.0, nis_inflate_nis / 3.0)
    mekf_tmi_fdc_inflate_nis.correct(v_B_tmi, v_N, sigma_mag * np.sqrt(inflation_ratio_nis))

    t_history.append(t)
    err_clean_history.append(error_vector(q_true, mekf_clean.q))
    err_tmi_history.append(error_vector(q_true, mekf_tmi.q))
    err_tmi_fdc_history.append(error_vector(q_true, mekf_tmi_fdc.q))
    err_tmi_fdc_maha_history.append(error_vector(q_true, mekf_tmi_fdc_maha.q))
    err_tmi_fdc_inflate_history.append(error_vector(q_true, mekf_tmi_fdc_inflate.q))
    err_tmi_fdc_inflate_nis_history.append(error_vector(q_true, mekf_tmi_fdc_inflate_nis.q))
    nadir_mode_history.append(in_nadir_mode)
    Pdiag_clean_history.append(np.diag(mekf_clean.P).copy())
    Pdiag_tmi_history.append(np.diag(mekf_tmi.P).copy())
    resid_clean_history.append(resid_clean)
    resid_tmi_history.append(resid_tmi)
    nis_clean_history.append(nis_clean)
    nis_tmi_history.append(nis_tmi)
    nis_maha_history.append(nis_maha)
    innov_tmi_vec_history.append(innov_tmi_vec)
    rejected_history.append(rejected)
    rejected_maha_history.append(rejected_maha)
    inflation_history.append(inflation_ratio)
    inflation_nis_history.append(inflation_ratio_nis)

t_history = np.array(t_history)
err_clean_history = np.degrees(np.array(err_clean_history))
err_tmi_history = np.degrees(np.array(err_tmi_history))
err_tmi_fdc_history = np.degrees(np.array(err_tmi_fdc_history))
err_tmi_fdc_maha_history = np.degrees(np.array(err_tmi_fdc_maha_history))
err_tmi_fdc_inflate_history = np.degrees(np.array(err_tmi_fdc_inflate_history))
err_tmi_fdc_inflate_nis_history = np.degrees(np.array(err_tmi_fdc_inflate_nis_history))
diff_history = err_tmi_history - err_clean_history
diff_fdc_history = err_tmi_fdc_history - err_clean_history
diff_fdc_maha_history = err_tmi_fdc_maha_history - err_clean_history
diff_fdc_inflate_history = err_tmi_fdc_inflate_history - err_clean_history
diff_fdc_inflate_nis_history = err_tmi_fdc_inflate_nis_history - err_clean_history
trace_P_clean_history = np.degrees(np.sqrt(np.sum(Pdiag_clean_history, axis=1)))
trace_P_tmi_history = np.degrees(np.sqrt(np.sum(Pdiag_tmi_history, axis=1)))
resid_clean_history = np.array(resid_clean_history)
resid_tmi_history = np.array(resid_tmi_history)
nis_clean_history = np.array(nis_clean_history)
nis_tmi_history = np.array(nis_tmi_history)
nis_maha_history = np.array(nis_maha_history)
innov_tmi_vec_history = np.array(innov_tmi_vec_history)
rejected_history = np.array(rejected_history)
rejected_maha_history = np.array(rejected_maha_history)
inflation_history = np.array(inflation_history)
inflation_nis_history = np.array(inflation_nis_history)

fig, axes = plt.subplots(5, 1, figsize=(10, 17), sharex=True)
labels = ['error about b1', 'error about b2', 'error about b3']
for ax, hist, title in [
    (axes[0], err_clean_history, "MEKF attitude error, magnetometer WITHOUT TMI disturbance"),
    (axes[1], err_tmi_history, "MEKF attitude error, magnetometer WITH TMI disturbance (same noise)"),
    (axes[2], diff_history, "Difference (with TMI - without) -- isolates the disturbance's effect"),
]:
    for i in range(3):
        ax.plot(t_history, hist[:, i], label=labels[i])
    ax.axhline(0, color='k', lw=0.5)
    ax.axvline(NADIR_MODE_START, color='red', ls='--', lw=1, label='Nadir Mode / TMI on')
    ax.set_title(title)
    ax.set_ylabel("deg")
    ax.legend(fontsize=8)
    ax.grid(True)

axes[3].plot(t_history, trace_P_clean_history, label='sqrt(trace P), clean')
axes[3].plot(t_history, trace_P_tmi_history, label='sqrt(trace P), with TMI', ls='--')
axes[3].axvline(NADIR_MODE_START, color='red', ls='--', lw=1, label='Nadir Mode / TMI on')
axes[3].set_title("Filter's own reported uncertainty sqrt(trace P) -- does TMI change what the filter THINKS its accuracy is?")
axes[3].set_ylabel("deg")
axes[3].set_xlabel("Time (s)")
axes[3].legend(fontsize=8)
axes[3].grid(True)

axes[4].plot(t_history, resid_clean_history, label='innovation norm, clean')
axes[4].plot(t_history, resid_tmi_history, label='innovation norm, with TMI', ls='--')
axes[4].axvline(NADIR_MODE_START, color='red', ls='--', lw=1, label='Nadir Mode / TMI on')
axes[4].set_title("Innovation (residual) norm |v_B_meas - v_B_pred| -- what an FDC check would watch")
axes[4].set_ylabel("unitless (unit-vector residual)")
axes[4].set_xlabel("Time (s)")
axes[4].legend(fontsize=8)
axes[4].grid(True)

plt.tight_layout()
plt.show()

nadir_mode_history = np.array(nadir_mode_history)
pre_idx = ~nadir_mode_history
post_idx = nadir_mode_history
# Skip the first bit after the switch to let the filter settle past the attitude jump.
settle_idx = t_history >= (NADIR_MODE_START + 0.3 * (period - NADIR_MODE_START))

print("Pre-Nadir-Mode (static spacecraft), mean |error| [deg]:")
print("  Clean: b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(np.abs(err_clean_history[pre_idx]), axis=0)))
print("  TMI:   b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(np.abs(err_tmi_history[pre_idx]), axis=0)))

print("\nPost-Nadir-Mode steady state (after settling), error vs truth [deg]:")
print("  Clean: mean b1=%.4f b2=%.4f b3=%.4f   std b1=%.4f b2=%.4f b3=%.4f" %
      (*np.mean(err_clean_history[settle_idx], axis=0), *np.std(err_clean_history[settle_idx], axis=0)))
print("  TMI:   mean b1=%.4f b2=%.4f b3=%.4f   std b1=%.4f b2=%.4f b3=%.4f" %
      (*np.mean(err_tmi_history[settle_idx], axis=0), *np.std(err_tmi_history[settle_idx], axis=0)))
print("  Diff:  mean b1=%.4f b2=%.4f b3=%.4f   std b1=%.4f b2=%.4f b3=%.4f" %
      (*np.mean(diff_history[settle_idx], axis=0), *np.std(diff_history[settle_idx], axis=0)))

print("\nFilter's own reported uncertainty sqrt(trace P) [deg], steady state (after settling):")
print("  Clean: mean=%.4f  std=%.4f" %
      (np.mean(trace_P_clean_history[settle_idx]), np.std(trace_P_clean_history[settle_idx])))
print("  TMI:   mean=%.4f  std=%.4f" %
      (np.mean(trace_P_tmi_history[settle_idx]), np.std(trace_P_tmi_history[settle_idx])))

print("\nInnovation norm -- pre-Nadir-Mode vs. post-switch steady state (TMI active):")
print("  Clean: pre mean=%.5f std=%.5f | post mean=%.5f std=%.5f" %
      (np.mean(resid_clean_history[pre_idx]), np.std(resid_clean_history[pre_idx]),
       np.mean(resid_clean_history[settle_idx]), np.std(resid_clean_history[settle_idx])))
print("  TMI:   pre mean=%.5f std=%.5f | post mean=%.5f std=%.5f" %
      (np.mean(resid_tmi_history[pre_idx]), np.std(resid_tmi_history[pre_idx]),
       np.mean(resid_tmi_history[settle_idx]), np.std(resid_tmi_history[settle_idx])))

print("\nNIS (d^2 = innovation.T @ S^-1 @ innovation, expect ~3.0 for a chi-squared(df=3) consistent filter)"
      " -- pre-Nadir-Mode vs. post-switch steady state (TMI active, default dt=5s, aliased/non-phase-locked):")
print("  Clean: pre mean=%.3f | post mean=%.3f" %
      (np.mean(nis_clean_history[pre_idx]), np.mean(nis_clean_history[settle_idx])))
print("  TMI:   pre mean=%.3f | post mean=%.3f" %
      (np.mean(nis_tmi_history[pre_idx]), np.mean(nis_tmi_history[settle_idx])))

print("\n--- Testing the 3 FDC variants (Euclidean 3sigma, Mahalanobis, R-inflation 2sigma) on TMI ---")
print("Same gates that worked well on MTB/glint, now tried on TMI's small-and-aliased disturbance.")
n_settle = np.sum(settle_idx)
n_rejected = np.sum(rejected_history[settle_idx])
n_rejected_maha = np.sum(rejected_maha_history[settle_idx])
n_inflated = np.sum(inflation_history[settle_idx] > 1.0)
n_inflated_nis = np.sum(inflation_nis_history[settle_idx] > 1.0)
print("Euclidean 3sigma gate: rejected %d/%d post-switch steps" % (n_rejected, n_settle))
print("Mahalanobis gate (d^2 > %.4f): rejected %d/%d post-switch steps" % (MAHA_THRESHOLD, n_rejected_maha, n_settle))
print("R-inflation, Euclidean-driven (2sigma trigger): inflated sigma on %d/%d post-switch steps (mean ratio=%.3f)" %
      (n_inflated, n_settle,
       np.mean(inflation_history[settle_idx][inflation_history[settle_idx] > 1.0]) if n_inflated > 0 else 1.0))
print("R-inflation, NIS-driven (ratio=max(1,NIS/3)): inflated sigma on %d/%d post-switch steps (mean ratio=%.3f)" %
      (n_inflated_nis, n_settle,
       np.mean(inflation_nis_history[settle_idx][inflation_nis_history[settle_idx] > 1.0]) if n_inflated_nis > 0 else 1.0))

print("\nPost-switch steady-state error vs. truth [deg] -- clean vs. TMI under each variant:")
print("  Clean:                    mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_clean_history[settle_idx], axis=0)))
print("  TMI, no FDC:              mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_tmi_history[settle_idx], axis=0)))
print("  TMI, Euclidean 3sigma FDC:mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_tmi_fdc_history[settle_idx], axis=0)))
print("  TMI, Mahalanobis FDC:     mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_tmi_fdc_maha_history[settle_idx], axis=0)))
print("  TMI, R-inflation (Euclidean): mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_tmi_fdc_inflate_history[settle_idx], axis=0)))
print("  TMI, R-inflation (NIS):   mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_tmi_fdc_inflate_nis_history[settle_idx], axis=0)))

diffs = {
    'no FDC': diff_history,
    'Euclidean 3sigma FDC': diff_fdc_history,
    'Mahalanobis FDC': diff_fdc_maha_history,
    'R-inflation (Euclidean)': diff_fdc_inflate_history,
    'R-inflation (NIS)': diff_fdc_inflate_nis_history,
}
print("\nDiff from clean, post-switch steady state, ranked by norm (best to worst):")
ranked = sorted(diffs.items(), key=lambda kv: np.linalg.norm(np.mean(kv[1][settle_idx], axis=0)))
for rank, (name, hist) in enumerate(ranked, 1):
    d = np.mean(hist[settle_idx], axis=0)
    print("  #%d %-22s diff b1=%.4f b2=%.4f b3=%.4f  ||diff||=%.4f" %
          (rank, name, d[0], d[1], d[2], np.linalg.norm(d)))

print("\n--- Innovation autocorrelation test (real filter, post-switch, no-FDC filter) ---")
print("Isolated-source result (noise_source_autocorrelation_analysis.py) found rho(lag=5s)=-0.82")
print("on the raw TMI disturbance's b2-component. Testing whether that correlation survives into")
print("the ACTUAL filter's innovation, or gets partially absorbed by the correction loop.")

def autocorr(x):
    x = x - np.mean(x)
    ac = np.correlate(x, x, mode='full')
    ac = ac[len(ac) // 2:]
    ac /= ac[0]
    return ac

innov_b2_settled = innov_tmi_vec_history[settle_idx, 1]  # b2 component, matches the disturbance's own convention
ac_innov = autocorr(innov_b2_settled)
print("Filter innovation (b2 component), post-switch, rho(lag=1..5 steps, i.e. 5-25s) =",
      np.round(ac_innov[1:6], 4))
print("(compare to the isolated source's rho(lag=5s)=-0.82 -- if this is near 0, the filter's own")
print(" correction loop is laundering the correlation out of the innovation; if it's still strongly")
print(" negative, the correlation survives all the way into the real residual, uncorrected.)")


def run_trial(seed):
    """One Monte Carlo trial: own rng/filters, clean + tmi (no FDC) only. Returns
    pre-switch and post-switch-settled per-step NIS for both filters."""
    q_true = np.array([0.0, 0.0, 0.0, 1.0])
    q_hat0 = quat_mul(delta_q(err_axis * 10 * DEG), q_true)
    mekf_clean = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
    mekf_tmi = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
    rng = np.random.default_rng(seed)

    t_hist = np.zeros(n_steps + 1)
    nis_clean = np.zeros(n_steps + 1)
    nis_tmi = np.zeros(n_steps + 1)

    for step in range(1, n_steps + 1):
        t = step * dt
        t_hist[step] = t
        in_nadir_mode = t >= NADIR_MODE_START

        if in_nadir_mode:
            q_true = dcm_to_quat(nadir_pointing_dcm(t))
            w_true = theta_dot * np.array([0.0, 0.0, -1.0])
        else:
            q_true = transition(np.zeros(3), dt) @ q_true
            q_true /= np.linalg.norm(q_true)
            w_true = np.zeros(3)

        w_gyro = w_true + rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
        mekf_clean.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
        mekf_tmi.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)

        B_N = field_vector(t)
        v_N = B_N / np.linalg.norm(B_N)
        B_true_body = A_of_q(q_true) @ B_N
        B_contam = B_true_body + tmi_disturbance(t, DELTA_B, active=in_nadir_mode)
        v_B_true_dir = B_true_body / np.linalg.norm(B_true_body)
        v_B_contam_dir = B_contam / np.linalg.norm(B_contam)

        noise = rng.normal(0.0, sigma_mag, 3)
        v_B_clean = v_B_true_dir + np.cross(noise, v_B_true_dir)
        v_B_clean /= np.linalg.norm(v_B_clean)
        v_B_tmi = v_B_contam_dir + np.cross(noise, v_B_contam_dir)
        v_B_tmi /= np.linalg.norm(v_B_tmi)

        v_B_pred_clean = A_of_q(mekf_clean.q) @ v_N
        innov_clean = v_B_clean - v_B_pred_clean
        H_clean = skew(v_B_pred_clean)
        S_clean = H_clean @ mekf_clean.P @ H_clean.T + sigma_mag**2 * np.eye(3)
        nis_clean[step] = innov_clean @ np.linalg.inv(S_clean) @ innov_clean

        v_B_pred_tmi = A_of_q(mekf_tmi.q) @ v_N
        innov_tmi = v_B_tmi - v_B_pred_tmi
        H_tmi = skew(v_B_pred_tmi)
        S_tmi = H_tmi @ mekf_tmi.P @ H_tmi.T + sigma_mag**2 * np.eye(3)
        nis_tmi[step] = innov_tmi @ np.linalg.inv(S_tmi) @ innov_tmi

        mekf_clean.correct(v_B_clean, v_N, sigma_mag)
        mekf_tmi.correct(v_B_tmi, v_N, sigma_mag)

    nadir_mode_hist = t_hist >= NADIR_MODE_START
    pre_idx = ~nadir_mode_hist
    pre_idx[0] = False
    settle_idx = t_hist >= (NADIR_MODE_START + 0.3 * (period - NADIR_MODE_START))

    return {
        'clean': {'pre': nis_clean[pre_idx], 'post': nis_clean[settle_idx]},
        'tmi': {'pre': nis_tmi[pre_idx], 'post': nis_tmi[settle_idx]},
    }
