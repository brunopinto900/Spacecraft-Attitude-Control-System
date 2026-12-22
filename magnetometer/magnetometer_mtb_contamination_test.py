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

Two MEKFs, identical noise draws, same technique as the other magnetometer failure-
mode tests:
  - mekf_clean: correct() always gets the true (noisy) field direction
  - mekf_mtb:   correct() gets the contaminated field direction only during the pulse

Expectation (to be verified): during the pulse, mekf_mtb's error should spike well
above the ordinary noise floor -- and, unlike the ephemeris-error/TMI cases, this
spike should show up as a clear outlier in the innovation (residual) norm at the time
of the pulse, since the pulse is large and brief rather than small-and-aliased or
persistent-and-absorbed. That's the structural reason an innovation/residual check
(same idea as the paper's own FDC 3-sigma test [1, p. 3]) CAN catch this failure mode,
where it could not catch the ephemeris-error or TMI ones.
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

q_true = np.array([0.0, 0.0, 0.0, 1.0])  # BN = I: body static, aligned with inertial

err_axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
q_hat0 = quat_mul(delta_q(err_axis * 10 * DEG), q_true)

mekf_clean = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)
mekf_mtb = MEKF(q_hat0.copy(), sigma0=0.5 * DEG)

dt = 5.0
n_steps = int(2 * period / dt)
rng = np.random.default_rng(0)

t_history = [0.0]
err_clean_history = [error_vector(q_true, mekf_clean.q)]
err_mtb_history = [error_vector(q_true, mekf_mtb.q)]
resid_clean_history = [0.0]
resid_mtb_history = [0.0]
Pdiag_clean_history = [np.diag(mekf_clean.P).copy()]
Pdiag_mtb_history = [np.diag(mekf_mtb.P).copy()]

for step in range(1, n_steps + 1):
    t = step * dt
    q_true = transition(np.zeros(3), dt) @ q_true
    q_true /= np.linalg.norm(q_true)

    w_gyro = rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
    mekf_clean.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)
    mekf_mtb.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)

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
    resid_clean = np.linalg.norm(v_B_clean - v_B_pred)
    v_B_pred_mtb = A_of_q(mekf_mtb.q) @ v_N
    resid_mtb = np.linalg.norm(v_B_mtb - v_B_pred_mtb)

    mekf_clean.correct(v_B_clean, v_N, sigma_mag)
    mekf_mtb.correct(v_B_mtb, v_N, sigma_mag)

    t_history.append(t)
    err_clean_history.append(error_vector(q_true, mekf_clean.q))
    err_mtb_history.append(error_vector(q_true, mekf_mtb.q))
    resid_clean_history.append(resid_clean)
    resid_mtb_history.append(resid_mtb)
    Pdiag_clean_history.append(np.diag(mekf_clean.P).copy())
    Pdiag_mtb_history.append(np.diag(mekf_mtb.P).copy())

t_history = np.array(t_history)
err_clean_history = np.degrees(np.array(err_clean_history))
err_mtb_history = np.degrees(np.array(err_mtb_history))
diff_history = err_mtb_history - err_clean_history
resid_clean_history = np.array(resid_clean_history)
resid_mtb_history = np.array(resid_mtb_history)
trace_P_clean_history = np.degrees(np.sqrt(np.sum(Pdiag_clean_history, axis=1)))
trace_P_mtb_history = np.degrees(np.sqrt(np.sum(Pdiag_mtb_history, axis=1)))

fig, axes = plt.subplots(5, 1, figsize=(10, 17), sharex=True)
labels = ['error about b1', 'error about b2', 'error about b3']
for ax, hist, title in [
    (axes[0], err_clean_history, "MEKF attitude error, magnetometer WITHOUT MTB contamination"),
    (axes[1], err_mtb_history, "MEKF attitude error, magnetometer WITH MTB contamination (same noise)"),
    (axes[2], diff_history, "Difference (with MTB - without) -- isolates the pulse's effect"),
]:
    for i in range(3):
        ax.plot(t_history, hist[:, i], label=labels[i])
    ax.axhline(0, color='k', lw=0.5)
    ax.axvspan(PULSE_START, PULSE_START + PULSE_DURATION, color='red', alpha=0.15, label='MTB firing')
    ax.set_title(title)
    ax.set_ylabel("deg")
    ax.legend(fontsize=8)
    ax.grid(True)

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
print("  Clean: mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_clean_history[pulse_idx], axis=0)))
print("  MTB:   mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(err_mtb_history[pulse_idx], axis=0)))
print("  Diff:  mean b1=%.4f b2=%.4f b3=%.4f" % tuple(np.mean(diff_history[pulse_idx], axis=0)))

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

print("\nInjected pulse: %.0f nT, duration %.0fs, start t=%.1fs (not from the paper -- see docstring)" %
      (DELTA_B, PULSE_DURATION, PULSE_START))
