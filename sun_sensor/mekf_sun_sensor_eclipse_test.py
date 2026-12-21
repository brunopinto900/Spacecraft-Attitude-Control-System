"""
Same wiring as mekf_sun_sensor_test.py (static spacecraft, v_N_sun = n2 fixed), but now
with an eclipse: the sun sensor goes blind whenever the spacecraft is on the night side
of the orbit, modeled here as a simple 50% duty cycle (sun visible for the first half of
each orbit, eclipsed for the second half) -- a simplification, not a real shadow-geometry
model (same spirit as the star tracker dropout test).

Run over two orbits, with real (nonzero) gyro noise this time, so there's something for
reacquisition to actually fix.

Result (verified numerically): b1/b3 (observable) re-converge every single time the sun
reappears, orbit after orbit -- a repeating, bounded "sawtooth" (grows during eclipse
with no corrections, snaps back to ~0 each time daylight returns, same amplitude each
cycle). b2 (sun-aligned, in the sun sensor's permanent null space -- see
mekf_sun_sensor_test.py) never recovers, but NOT specifically because of eclipse: it is
never corrected at all, day or night, so gyro noise randomly walks it continuously and
unboundedly through both daylight and eclipse alike. Eclipse only matters for b1/b3 (it's
the only thing that interrupts their corrections); for b2 the sun being visible or not is
irrelevant, since that axis was never being corrected to begin with.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for mekf_vs_ekf/config

import numpy as np
import matplotlib.pyplot as plt

from mekf_vs_ekf import MEKF, A_of_q, quat_mul, delta_q, error_vector, transition
from config import mu, r_LEO

DEG = np.pi / 180.0

rng = np.random.default_rng(0)

v_N_sun = np.array([0.0, 1.0, 0.0])  # sun direction, inertial frame, treated as static

sigma_g = 1e-3                 # gyro angle random walk [rad/sqrt(s)]
sigma_sun = 0.2 * DEG           # sun sensor accuracy

theta_dot = np.sqrt(mu / r_LEO**3)  # same orbital rate as the rest of the project
period = 2 * np.pi / theta_dot

q_true = np.array([0.0, 0.0, 0.0, 1.0])  # static spacecraft (BN = I)

err_axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
q_hat0 = quat_mul(delta_q(err_axis * 10 * DEG), q_true)
mekf = MEKF(q_hat0, sigma0=0.5 * DEG)

dt = 5.0
n_orbits = 2
n_steps = int(n_orbits * period / dt)

t_history = [0.0]
dtheta_history = [error_vector(q_true, mekf.q)]
trace_P_history = [np.trace(mekf.P)]
eclipse_mask = [False]

for k in range(1, n_steps + 1):
    t = k * dt

    q_true = transition(np.zeros(3), dt) @ q_true  # static truth, still exact
    q_true /= np.linalg.norm(q_true)

    w_gyro = np.zeros(3) + rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
    mekf.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)

    orbit_phase = (t % period) / period
    in_eclipse = orbit_phase >= 0.5  # night side: second half of each orbit
    if not in_eclipse:
        v_B_true = A_of_q(q_true) @ v_N_sun
        noise = rng.normal(0.0, sigma_sun, 3)
        v_B_meas = v_B_true + np.cross(noise, v_B_true)
        v_B_meas /= np.linalg.norm(v_B_meas)
        mekf.correct(v_B_meas, v_N_sun, sigma_sun)

    t_history.append(t)
    dtheta_history.append(error_vector(q_true, mekf.q))
    trace_P_history.append(np.trace(mekf.P))
    eclipse_mask.append(in_eclipse)

t_history = np.array(t_history)
dtheta_history = np.degrees(np.array(dtheta_history))
trace_P_history = np.degrees(np.sqrt(np.array(trace_P_history)))

fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

axes[0].plot(t_history, dtheta_history[:, 0], label='error about b1')
axes[0].plot(t_history, dtheta_history[:, 1], label='error about b2 (sun-aligned, unobservable)')
axes[0].plot(t_history, dtheta_history[:, 2], label='error about b3')
axes[0].axhline(0, color='k', lw=0.5)
for orbit in range(n_orbits):
    axes[0].axvspan(orbit * period + period / 2, (orbit + 1) * period, color='gray', alpha=0.15,
                     label='eclipse' if orbit == 0 else None)
axes[0].set_title("Sun sensor with eclipse dropout, 2 orbits (static spacecraft)")
axes[0].set_ylabel("Attitude error component (deg)")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(t_history, trace_P_history, color='tab:purple')
for orbit in range(n_orbits):
    axes[1].axvspan(orbit * period + period / 2, (orbit + 1) * period, color='gray', alpha=0.15)
axes[1].set_yscale('log')
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("sqrt(trace(P)) [deg]")
axes[1].set_title("Filter uncertainty: grows each eclipse, drops each reacquisition")
axes[1].grid(True)

plt.tight_layout()
plt.show()

def sample_at(frac_of_period, orbit):
    idx = int(round((orbit * period + frac_of_period * period) / dt))
    idx = min(idx, len(t_history) - 1)
    return t_history[idx], dtheta_history[idx]

for orbit in range(n_orbits):
    for frac, label in [(0.0, "start"), (0.49, "end of daylight"), (0.99, "end of eclipse")]:
        t, d = sample_at(frac, orbit)
        print("orbit %d, %-16s t=%6.0fs  b1=%8.4f  b2=%8.4f  b3=%8.4f"
              % (orbit + 1, label, t, d[0], d[1], d[2]))
