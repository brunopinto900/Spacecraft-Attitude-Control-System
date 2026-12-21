"""
Same wiring as mekf_earth_sensor_test.py, but now the spacecraft is commanded to
nadir-point (this is literally NADIR_MODE in main.py: the reference frame's first
axis is forced to stay aligned with nadir at all times, see Nadir2Inertial).

Here the truth attitude is built directly as a perfectly-tracked nadir-pointing frame:
body axis b1 is defined to always equal the current nadir direction, so v_B = (1,0,0)
and H = [v_B x] is constant for all time -- unlike mekf_earth_sensor_test.py, the
null-space axis here never moves.

Naive expectation: b1 should persist/drift forever, same as the static sun-sensor case,
since its blind spot never rotates away. ACTUAL RESULT (verified numerically): b1 still
drains to ~0 within about 10% of one orbit. Reason: nadir-pointing requires the body to
physically rotate -- about the orbit-normal axis (b3 here), not about the stuck axis
(b1) -- and this rotation lets information leak from the observable axes into b1, but
NOT via propagation alone. Checking the filter's covariance P directly: a pure rotation
of an isotropic P leaves it exactly isotropic (verified: P stays diagonal after a
predict-only step). The b1<->b2/b3 correlation is actually seeded by the CORRECTION
step itself (the Joseph-form update mixes states through the Kalman gain even though H
never senses b1 directly); propagation then redistributes that correlation each cycle,
letting the next correction drain a bit more of it. So recovery needs correction AND
propagation alternating, not either alone -- and it is a property of running a
recursive filter with memory (P carried across time); a memoryless point solver like
TRIAD/Davenport, with only one vector sensor, would leave b1 permanently, structurally
undetermined, with no mechanism for this kind of indirect recovery.

(Also NOT the mechanism: "b1 = b2 x b3" orthonormality. Any valid attitude estimate,
right or wrong, is automatically orthonormal -- rotations are a closed group -- so that
alone carries no information about which specific rotation is correct. If it were the
mechanism, b1 would converge instantly alongside b2/b3; instead it visibly lags by many
correction cycles, which is the evidence against it.)

Convergence RATE, verified: b2/b3 (directly observable) collapse to <0.2 deg within the
very first correction (~0.5% of the orbit). b1 (indirectly observable, via P's
correlation) takes roughly 10x longer to reach the same residual level (~5-10% of the
orbit) -- direct observation is immediate, the correlation-leak path is inherently much
slower, since it needs several correct+predict cycles to seed and then redistribute the
correlation, rather than a single direct hit.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root, for mekf_vs_ekf/config

import numpy as np
import matplotlib.pyplot as plt

from mekf_vs_ekf import MEKF, A_of_q, quat_mul, delta_q, error_vector
from config import mu, r_LEO

DEG = np.pi / 180.0

# Same orbit-normal k and nadir path as mekf_earth_sensor_test.py; see
# orbit_normal_visualization.py / orbit_normal_visualization.png for a 3D picture of it.
i_r0 = np.array([0.0, 1.0, 0.0])
k = np.array([0.3, 0.0, 0.95])
k = k / np.linalg.norm(k)  # orbit-normal axis
theta_dot = np.sqrt(mu / r_LEO**3)  # rad/s

def dcm_to_quat(C):
    """DCM -> quaternion, scalar-last [qx,qy,qz,q4], matching A_of_q's convention."""
    tr = np.trace(C)
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        q4 = 0.25 * S
        qx = (C[1, 2] - C[2, 1]) / S
        qy = (C[2, 0] - C[0, 2]) / S
        qz = (C[0, 1] - C[1, 0]) / S
    elif C[0, 0] > C[1, 1] and C[0, 0] > C[2, 2]:
        S = np.sqrt(1.0 + C[0, 0] - C[1, 1] - C[2, 2]) * 2
        q4 = (C[1, 2] - C[2, 1]) / S
        qx = 0.25 * S
        qy = (C[0, 1] + C[1, 0]) / S
        qz = (C[0, 2] + C[2, 0]) / S
    elif C[1, 1] > C[2, 2]:
        S = np.sqrt(1.0 + C[1, 1] - C[0, 0] - C[2, 2]) * 2
        q4 = (C[2, 0] - C[0, 2]) / S
        qx = (C[0, 1] + C[1, 0]) / S
        qy = 0.25 * S
        qz = (C[1, 2] + C[2, 1]) / S
    else:
        S = np.sqrt(1.0 + C[2, 2] - C[0, 0] - C[1, 1]) * 2
        q4 = (C[0, 1] - C[1, 0]) / S
        qx = (C[0, 2] + C[2, 0]) / S
        qy = (C[1, 2] + C[2, 1]) / S
        qz = 0.25 * S
    q = np.array([qx, qy, qz, q4])
    return q / np.linalg.norm(q)

def nadir_pointing_dcm(t):
    """BN_true(t): row i = N-frame components of body axis i.
    b1 = nadir direction (what the Earth sensor measures), b2 = along-track, b3 = -orbit normal.
    Same frame definition as Nadir2Inertial in main.py."""
    theta = theta_dot * t
    i_r = i_r0 * np.cos(theta) + np.cross(k, i_r0) * np.sin(theta)
    b1 = -i_r                    # nadir
    b2 = np.cross(k, i_r)        # along-track
    b3 = -k                      # -orbit normal
    return np.vstack([b1, b2, b3])

def nadir_vector(t):
    theta = theta_dot * t
    i_r = i_r0 * np.cos(theta) + np.cross(k, i_r0) * np.sin(theta)
    return -i_r / np.linalg.norm(i_r)

# Sanity check: dcm_to_quat really inverts A_of_q
_C_test = nadir_pointing_dcm(123.0)
_q_test = dcm_to_quat(_C_test)
assert np.allclose(A_of_q(_q_test), _C_test, atol=1e-9)

q_true0 = dcm_to_quat(nadir_pointing_dcm(0.0))

# Same initial attitude error as the other two sensor tests
err_axis = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
err_angle = 10 * DEG
q_hat0 = quat_mul(delta_q(err_axis * err_angle), q_true0)

mekf = MEKF(q_hat0, sigma0=0.5 * DEG)

# Body rate of a perfectly-tracked nadir-pointing frame: a steady rotation about the
# (inertially-fixed) orbit-normal k, which -- since b3 = -k always -- is constant in
# body axes: w_B = theta_dot * (BN_true @ k) = theta_dot * (0, 0, -1).
w_B_true = theta_dot * np.array([0.0, 0.0, -1.0])

dt = 5.0
orbit_period = 2 * np.pi / theta_dot
n_steps = int(orbit_period / dt)

t_history = [0.0]
dtheta_history = [error_vector(q_true0, mekf.q)]

for k_step in range(1, n_steps + 1):
    t = k_step * dt
    q_true = dcm_to_quat(nadir_pointing_dcm(t))

    # Propagation: no gyro noise for now, filter is given the true (constant, in body
    # axes) angular rate of the commanded nadir-pointing motion.
    mekf.predict(w=w_B_true, dt=dt, sigma_g=0.0)

    v_N = nadir_vector(t)
    v_B = A_of_q(q_true) @ v_N  # Earth sensor output after its DSP chain, no noise
    mekf.correct(v_B, v_N, sigma=1e-6)  # near-zero sigma: noise-free measurement

    t_history.append(t)
    dtheta_history.append(error_vector(q_true, mekf.q))

t_history = np.array(t_history)
dtheta_history = np.degrees(np.array(dtheta_history))

plt.figure(figsize=(9, 5))
plt.plot(t_history, dtheta_history[:, 0], label='error about b1 (nadir-pointing axis)')
plt.plot(t_history, dtheta_history[:, 1], label='error about b2')
plt.plot(t_history, dtheta_history[:, 2], label='error about b3')
plt.axhline(0, color='k', lw=0.5)
plt.title("MEKF attitude error, Earth/nadir sensor only, spacecraft commanded to nadir-point")
plt.xlabel("Time (s)")
plt.ylabel("Attitude error component (deg)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("Initial attitude error [deg] about b1,b2,b3:", dtheta_history[0])
print("Error shortly after t=0 [deg] about b1,b2,b3:", dtheta_history[1])
print("Final attitude error [deg] about b1,b2,b3:   ", dtheta_history[-1])
