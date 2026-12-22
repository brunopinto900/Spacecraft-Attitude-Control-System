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

from mekf_vs_ekf import MEKF, A_of_q, quat_mul, delta_q, error_vector, transition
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

dt = 5.0
n_steps = int(2 * period / dt)
rng = np.random.default_rng(0)

t_history = [0.0]
err_clean_history = [error_vector(q_true, mekf_clean.q)]
err_tmi_history = [error_vector(q_true, mekf_tmi.q)]
nadir_mode_history = [False]
Pdiag_clean_history = [np.diag(mekf_clean.P).copy()]
Pdiag_tmi_history = [np.diag(mekf_tmi.P).copy()]
resid_clean_history = [0.0]
resid_tmi_history = [0.0]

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
    resid_clean = np.linalg.norm(v_B_clean - A_of_q(mekf_clean.q) @ v_N)
    resid_tmi = np.linalg.norm(v_B_tmi - A_of_q(mekf_tmi.q) @ v_N)

    mekf_clean.correct(v_B_clean, v_N, sigma_mag)
    mekf_tmi.correct(v_B_tmi, v_N, sigma_mag)

    t_history.append(t)
    err_clean_history.append(error_vector(q_true, mekf_clean.q))
    err_tmi_history.append(error_vector(q_true, mekf_tmi.q))
    nadir_mode_history.append(in_nadir_mode)
    Pdiag_clean_history.append(np.diag(mekf_clean.P).copy())
    Pdiag_tmi_history.append(np.diag(mekf_tmi.P).copy())
    resid_clean_history.append(resid_clean)
    resid_tmi_history.append(resid_tmi)

t_history = np.array(t_history)
err_clean_history = np.degrees(np.array(err_clean_history))
err_tmi_history = np.degrees(np.array(err_tmi_history))
diff_history = err_tmi_history - err_clean_history
trace_P_clean_history = np.degrees(np.sqrt(np.sum(Pdiag_clean_history, axis=1)))
trace_P_tmi_history = np.degrees(np.sqrt(np.sum(Pdiag_tmi_history, axis=1)))
resid_clean_history = np.array(resid_clean_history)
resid_tmi_history = np.array(resid_tmi_history)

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
