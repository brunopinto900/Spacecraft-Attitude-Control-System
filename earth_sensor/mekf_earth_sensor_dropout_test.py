"""
Earth/horizon sensor dropout -- the actual TRMM failure mode (sun interference degrading
the Earth Sensor Assembly's limb-crossing SNR near a reboost), modeled the same way as
the other dropout tests: just skip the correction during a window, keep predict() (with
real gyro noise) running.

Runs BOTH Earth-sensor scenarios already explored (mekf_earth_sensor_test.py's static
spacecraft, and mekf_earth_sensor_nadir_pointing_test.py's commanded nadir-pointing) side
by side, same dropout window, same initial error, to contrast how the dropout affects
each:

- Static spacecraft: no axis is special (w_true=0, isotropic gyro-noise growth), so all
  three components should drift roughly similarly during the dropout.
- Nadir-pointing: b1's only path to being corrected at all is indirect, riding on b2/b3's
  corrections (seeds a correlation in P, which rotation then spreads into b1 -- see
  mekf_earth_sensor_nadir_pointing_test.py). A dropout doesn't just pause b1 like it pauses
  b2/b3 (which resume fully corrected the instant the sensor returns) -- it kills the only
  mechanism that was ever going to fix b1, since that mechanism depends entirely on b2/b3
  actively being measured. Expect b1 to be the one axis that doesn't bounce back quickly
  on reacquisition.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for mekf_vs_ekf/config

import numpy as np
import matplotlib.pyplot as plt

from mekf_vs_ekf import MEKF, A_of_q, quat_mul, delta_q, error_vector, transition
from config import mu, r_LEO

DEG = np.pi / 180.0

# Same synthetic orbit geometry as mekf_earth_sensor_test.py / _nadir_pointing_test.py
i_r0 = np.array([0.0, 1.0, 0.0])
k = np.array([0.3, 0.0, 0.95])
k = k / np.linalg.norm(k)
theta_dot = np.sqrt(mu / r_LEO**3)
period = 2 * np.pi / theta_dot

def nadir_vector(t):
    theta = theta_dot * t
    i_r = i_r0 * np.cos(theta) + np.cross(k, i_r0) * np.sin(theta)
    return -i_r / np.linalg.norm(i_r)

def nadir_pointing_dcm(t):
    theta = theta_dot * t
    i_r = i_r0 * np.cos(theta) + np.cross(k, i_r0) * np.sin(theta)
    return np.vstack([-i_r, np.cross(k, i_r), -k])  # b1=nadir, b2=along-track, b3=-orbit normal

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

sigma_g = 1e-3            # gyro angle random walk [rad/sqrt(s)]
sigma_earth = 0.1 * DEG   # Earth/horizon sensor accuracy

err_axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
dt = 5.0
n_steps = int(period / dt)
dropout_start, dropout_end = 1000.0, 2500.0

def run_scenario(nadir_pointing, seed=0):
    rng = np.random.default_rng(seed)
    if nadir_pointing:
        q_true = dcm_to_quat(nadir_pointing_dcm(0.0))
        w_B_true = theta_dot * np.array([0.0, 0.0, -1.0])
    else:
        q_true = np.array([0.0, 0.0, 0.0, 1.0])
        w_B_true = np.zeros(3)

    q_hat0 = quat_mul(delta_q(err_axis * 10 * DEG), q_true)
    mekf = MEKF(q_hat0, sigma0=0.5 * DEG)

    t_hist = [0.0]
    dtheta_hist = [error_vector(q_true, mekf.q)]

    for step in range(1, n_steps + 1):
        t = step * dt
        if nadir_pointing:
            q_true = dcm_to_quat(nadir_pointing_dcm(t))
        else:
            q_true = transition(np.zeros(3), dt) @ q_true
            q_true /= np.linalg.norm(q_true)

        w_gyro = w_B_true + rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
        mekf.predict(w=w_gyro, dt=dt, sigma_g=sigma_g)

        in_dropout = dropout_start <= t < dropout_end
        if not in_dropout:
            v_N = nadir_vector(t)
            v_B_true = A_of_q(q_true) @ v_N
            noise = rng.normal(0.0, sigma_earth, 3)
            v_B_meas = v_B_true + np.cross(noise, v_B_true)
            v_B_meas /= np.linalg.norm(v_B_meas)
            mekf.correct(v_B_meas, v_N, sigma_earth)

        t_hist.append(t)
        dtheta_hist.append(error_vector(q_true, mekf.q))

    return np.array(t_hist), np.degrees(np.array(dtheta_hist))

t_static, err_static = run_scenario(nadir_pointing=False)
t_nadir, err_nadir = run_scenario(nadir_pointing=True)

fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
for ax, t, err, title in [(axes[0], t_static, err_static, "Static spacecraft"),
                           (axes[1], t_nadir, err_nadir, "Commanded nadir-pointing")]:
    ax.plot(t, err[:, 0], label='error about b1')
    ax.plot(t, err[:, 1], label='error about b2')
    ax.plot(t, err[:, 2], label='error about b3')
    ax.axhline(0, color='k', lw=0.5)
    ax.axvspan(dropout_start, dropout_end, color='red', alpha=0.15, label='Earth sensor blinded')
    ax.set_title("Earth/horizon sensor dropout: %s" % title)
    ax.set_ylabel("Attitude error (deg)")
    ax.legend()
    ax.grid(True)
axes[1].set_xlabel("Time (s)")
plt.tight_layout()
plt.show()

def sample(t_hist, err, t):
    idx = min(int(round(t / dt)), len(t_hist) - 1)
    return err[idx]

for label, t_hist, err in [("Static", t_static, err_static), ("Nadir-pointing", t_nadir, err_nadir)]:
    print("\n%s spacecraft:" % label)
    for t in [dropout_start - dt, dropout_end, dropout_end + 500, t_hist[-1]]:
        b1, b2, b3 = sample(t_hist, err, t)
        print("  t=%6.0fs  b1=%8.4f  b2=%8.4f  b3=%8.4f" % (t, b1, b2, b3))
