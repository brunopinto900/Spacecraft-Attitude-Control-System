"""Additive quaternion EKF vs MEKF on the same truth, gyro noise and measurement noise.

Conventions: q = q_BN = [qx, qy, qz, qw] (scalar last, Shuster), v_B = A(q) v_N.
MEKF error: truth = dq(dtheta) (x) q_hat, dtheta in body axes, H = [v_hat_B x], dtheta_dot = -[w x] dtheta - eta.
"""
import numpy as np

DEG = np.pi / 180.0
JITTER = 1e-8          # additive EKF only (its 4x4 P has rank 3)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def skew(v):
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])


def omega_matrix(w):
    Om = np.zeros((4, 4))
    Om[:3, :3] = -skew(w)
    Om[:3, 3] = w
    Om[3, :3] = -w
    return Om


def transition(w, dt):
    """Exact F = exp(0.5 Omega dt) for constant w."""
    n = np.linalg.norm(w)
    if n < 1e-12:
        return np.eye(4)
    return np.cos(n * dt / 2) * np.eye(4) + np.sin(n * dt / 2) / n * omega_matrix(w)


def Phi_rot(w, dt):
    """Error-state transition exp(-[w x] dt) (Rodrigues)."""
    th = np.linalg.norm(w) * dt
    if th < 1e-12:
        return np.eye(3)
    K = skew(w / np.linalg.norm(w))
    return np.eye(3) - np.sin(th) * K + (1 - np.cos(th)) * K @ K


def A_of_q(q):
    qv, q4 = q[:3], q[3]
    return (q4**2 - qv @ qv) * np.eye(3) + 2 * np.outer(qv, qv) - 2 * q4 * skew(qv)


def quat_mul(p, q):
    """Shuster product: A(p (x) q) = A(p) A(q)."""
    pv, p4, qv, q4 = p[:3], p[3], q[:3], q[3]
    return np.append(p4 * qv + q4 * pv - np.cross(pv, qv), p4 * q4 - pv @ qv)


def quat_inv(q):
    return np.append(-q[:3], q[3])


def delta_q(dtheta):
    """Unit quaternion of the rotation vector dtheta."""
    n = np.linalg.norm(dtheta)
    if n < 1e-12:
        dq = np.append(dtheta / 2, 1.0)
        return dq / np.linalg.norm(dq)
    return np.append(dtheta / n * np.sin(n / 2), np.cos(n / 2))


def xi(q):
    qv, q4 = q[:3], q[3]
    return np.vstack([q4 * np.eye(3) + skew(qv), -qv])


def angle_between_deg(q1, q2):
    return np.degrees(2 * np.arccos(np.clip(abs(q1 @ q2), 0.0, 1.0)))


def error_vector(q_true, q_hat):
    """dtheta (body axes) with truth = dq (x) q_hat."""
    dq = quat_mul(q_true, quat_inv(q_hat))
    if dq[3] < 0:
        dq = -dq
    return 2 * dq[:3]


# ----------------------------------------------------------------------------
# filters
# ----------------------------------------------------------------------------
def H_additive(q, v):
    """d(A(q) v)/dq (3x4)."""
    qv, q4 = q[:3], q[3]
    A_v = 2 * ((qv @ v) * np.eye(3) + np.outer(qv, v) - np.outer(v, qv) + q4 * skew(v))
    c_v = 2 * (q4 * v - np.cross(qv, v))
    return np.hstack([A_v, c_v.reshape(3, 1)])


class AdditiveEKF:
    def __init__(self, q0, sigma0):
        self.q = q0.copy()
        self.P = (sigma0**2 / 4) * (np.eye(4) - np.outer(q0, q0)) + JITTER * np.eye(4)

    def predict(self, w, dt, sigma_g):
        F = transition(w, dt)
        self.q = F @ self.q
        self.q /= np.linalg.norm(self.q)
        Xi = xi(self.q)
        self.P = F @ self.P @ F.T + (sigma_g**2 * dt / 4) * Xi @ Xi.T

    def correct(self, y, v_N, sigma):
        H = H_additive(self.q, v_N)
        R = sigma**2 * np.eye(3)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.q = self.q + K @ (y - A_of_q(self.q) @ v_N)
        self.q /= np.linalg.norm(self.q)
        IKH = np.eye(4) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T

    def P_theta(self):
        Xi = xi(self.q)
        P = 4 * Xi.T @ self.P @ Xi
        return (P + P.T) / 2


class MEKF:
    def __init__(self, q0, sigma0):
        self.q = q0.copy()
        self.P = sigma0**2 * np.eye(3)

    def predict(self, w, dt, sigma_g):
        self.q = transition(w, dt) @ self.q
        self.q /= np.linalg.norm(self.q)
        Phi = Phi_rot(w, dt)
        self.P = Phi @ self.P @ Phi.T + sigma_g**2 * dt * np.eye(3)

    def correct(self, y, v_N, sigma):
        v_hat = A_of_q(self.q) @ v_N
        H = skew(v_hat)
        R = sigma**2 * np.eye(3)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        dtheta = K @ (y - v_hat)
        self.q = quat_mul(delta_q(dtheta), self.q)           # inject
        self.q /= np.linalg.norm(self.q)
        IKH = np.eye(3) - K @ H                               # dtheta is now 0 (reset)
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T

    def correct_star_tracker(self, qBN_starTracker, sigma):
        """Full-attitude measurement (e.g. a star tracker), H = I3 on dtheta."""
        H = np.eye(3)
        R = sigma**2 * np.eye(3)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        dq = quat_mul(qBN_starTracker, quat_inv(self.q))   # truth(meas) = dq (x) q_hat
        if dq[3] < 0:
            dq = -dq                                       # resolve quaternion sign ambiguity
        innovation = 2 * dq[:3]                            # small-angle inverse of delta_q()

        dtheta = K @ innovation
        self.q = quat_mul(delta_q(dtheta), self.q)         # inject
        self.q /= np.linalg.norm(self.q)
        IKH = np.eye(3) - K @ H                            # dtheta is now 0 (reset)
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T

    def P_theta(self):
        return (self.P + self.P.T) / 2


class MEKFBias:
    """MEKF with gyro-drift-bias as an estimated state, x = [dtheta(3), db(3)] -- the
    standard formulation (Crassidis & Markley [2], Ch. 7; same structure TRMM's real
    filter uses, estimating attitude AND gyro drift bias jointly). The plain MEKF class
    above has no bias state at all; this exists specifically to let a disturbance's
    effect on the BIAS estimate be modeled and tested directly, not just inferred.

    Dynamics: dtheta_dot = -[w x] dtheta - db - eta_v, db_dot = eta_u (eta_v: gyro angle
    random walk, eta_u: gyro bias rate random walk). w used for propagation is the
    bias-corrected rate w_meas - b_hat, so the bias estimate directly affects how the
    attitude itself is propagated -- this is what lets a bad correction "leak" into the
    bias estimate and then bias the attitude propagation long after the bad measurement
    is gone, unlike the plain MEKF where a bad correction's effect is confined to that
    one correction's dtheta injection.

    Phi12 = -dt*I is a first-order (small w*dt) approximation of the exact integral of
    Phi_rot(w, tau) over [0, dt] -- exact in the small-angle limit, and this project's
    w*dt is always tiny (~1e-4 rad per step), so the approximation error is negligible
    here. Q is the standard closed-form discretization for a 2-state (angle,rate-bias)
    random-walk pair (Crassidis & Markley [2], Ch. 7).
    """
    def __init__(self, q0, sigma0, sigma_b0=0.0):
        self.q = q0.copy()
        self.b = np.zeros(3)
        self.P = np.zeros((6, 6))
        self.P[:3, :3] = sigma0**2 * np.eye(3)
        self.P[3:, 3:] = sigma_b0**2 * np.eye(3)

    def predict(self, w_meas, dt, sigma_v, sigma_u):
        w_hat = w_meas - self.b
        self.q = transition(w_hat, dt) @ self.q
        self.q /= np.linalg.norm(self.q)

        Phi = np.zeros((6, 6))
        Phi[:3, :3] = Phi_rot(w_hat, dt)
        Phi[:3, 3:] = -dt * np.eye(3)
        Phi[3:, 3:] = np.eye(3)

        Q = np.zeros((6, 6))
        Q[:3, :3] = (sigma_v**2 * dt + sigma_u**2 * dt**3 / 3) * np.eye(3)
        Q[:3, 3:] = Q[3:, :3] = -(sigma_u**2 * dt**2 / 2) * np.eye(3)
        Q[3:, 3:] = sigma_u**2 * dt * np.eye(3)

        self.P = Phi @ self.P @ Phi.T + Q

    def correct(self, y, v_N, sigma):
        v_hat = A_of_q(self.q) @ v_N
        H = np.zeros((3, 6))
        H[:, :3] = skew(v_hat)  # bias doesn't directly affect a vector measurement
        R = sigma**2 * np.eye(3)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ (y - v_hat)
        dtheta, db = dx[:3], dx[3:]
        self.q = quat_mul(delta_q(dtheta), self.q)
        self.q /= np.linalg.norm(self.q)
        self.b = self.b + db
        IKH = np.eye(6) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T

    def P_theta(self):
        return (self.P[:3, :3] + self.P[:3, :3].T) / 2


# ----------------------------------------------------------------------------
# checks
# ----------------------------------------------------------------------------
def check_H():
    rng = np.random.default_rng(1)
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    v = rng.normal(size=3); v /= np.linalg.norm(v)
    # additive: finite differences in q (no normalization)
    Hn = np.zeros((3, 4))
    for i in range(4):
        d = np.zeros(4); d[i] = 1e-6
        Hn[:, i] = (A_of_q(q + d) @ v - A_of_q(q - d) @ v) / 2e-6
    err_add = np.abs(H_additive(q, v) - Hn).max()
    # MEKF: finite differences in dtheta, truth = dq (x) q_hat
    Hm = np.zeros((3, 3))
    for i in range(3):
        d = np.zeros(3); d[i] = 1e-6
        Hm[:, i] = (A_of_q(quat_mul(delta_q(d), q)) @ v - A_of_q(quat_mul(delta_q(-d), q)) @ v) / 2e-6
    err_mekf = np.abs(skew(A_of_q(q) @ v) - Hm).max()
    return err_add, err_mekf


def noise_free_tests():
    segs = {
        "rotation about b2 (90 deg)": [(np.array([0, 10 * DEG, 0]), 9.0)],
        "[10,10,10] deg/s, 9 s": [(np.array([10, 10, 10]) * DEG, 9.0)],
        "x, y, z (90 deg each)": [(np.array([10 * DEG, 0, 0]), 9.0),
                                   (np.array([0, 10 * DEG, 0]), 9.0),
                                   (np.array([0, 0, 10 * DEG]), 9.0)],
    }
    w = np.array([10, 10, 10]) * DEG
    ang = np.linalg.norm(w) * 9.0
    expected = {
        "rotation about b2 (90 deg)": np.array([0, np.sin(np.pi / 4), 0, np.cos(np.pi / 4)]),
        "[10,10,10] deg/s, 9 s": np.append(w / np.linalg.norm(w) * np.sin(ang / 2), np.cos(ang / 2)),
        "x, y, z (90 deg each)": np.array([np.sqrt(0.5), 0, np.sqrt(0.5), 0]),
    }
    rows = []
    for name, segments in segs.items():
        q0 = np.array([0, 0, 0, 1.0])
        e, m = AdditiveEKF(q0, 0.5 * DEG), MEKF(q0, 0.5 * DEG)
        for w_true, duration in segments:
            for _ in range(int(round(duration / 0.01))):
                e.predict(w_true, 0.01, 0.0)
                m.predict(w_true, 0.01, 0.0)
        rows.append([name, "%.2e" % angle_between_deg(e.q, expected[name]),
                     "%.2e" % angle_between_deg(m.q, expected[name])])
    return rows


# ----------------------------------------------------------------------------
# Monte Carlo
# ----------------------------------------------------------------------------
SUN, MAG, STAR = np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0])
SEGMENTS = [(np.array([10 * DEG, 0, 0]), 9.0), (np.array([0, 10 * DEG, 0]), 9.0),
            (np.array([0, 0, 10 * DEG]), 9.0)]
CONFIGS = [("Sun only", [(SUN, 0.2 * DEG)]),
           ("Sun + magnetometer", [(SUN, 0.2 * DEG), (MAG, 1.0 * DEG)]),
           ("Sun + mag + star", [(SUN, 0.2 * DEG), (MAG, 1.0 * DEG), (STAR, 0.05 * DEG)])]


def run_compare(sensors, segments=SEGMENTS, meas_period=1.0, sigma_g=1e-3, sigma0=0.5 * DEG,
                dt=0.01, n_runs=50, seed=0, nees_start=5.0):
    rng = np.random.default_rng(seed)
    N = int(round(meas_period / dt))
    seg_end_k = np.cumsum([int(round(d / dt)) for _, d in segments])
    out = {k: [] for k in ["err_e", "err_m", "err_g", "std_e", "std_m", "nees_e", "nees_m",
                           "diff", "axis_e", "axis_m"]}
    for _ in range(n_runs):
        q_true = np.array([0, 0, 0, 1.0])
        e, m = AdditiveEKF(q_true, sigma0), MEKF(q_true, sigma0)
        q_gyro = q_true.copy()
        nees_e, nees_m, axis_e, axis_m = [], [], [], []
        k = 0
        for w_true, duration in segments:
            F_true = transition(w_true, dt)
            for _ in range(int(round(duration / dt))):
                k += 1
                q_true = F_true @ q_true
                q_true /= np.linalg.norm(q_true)
                w_gyro = w_true + rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
                e.predict(w_gyro, dt, sigma_g)
                m.predict(w_gyro, dt, sigma_g)
                q_gyro = transition(w_gyro, dt) @ q_gyro
                q_gyro /= np.linalg.norm(q_gyro)
                if k % N == 0:
                    for v_N, sigma in sensors: # Simulated sensor: the filter never sees q_true, only y.
                        # Sensor noise: add N(0, sigma^2 I3) to all 3 components, then normalize.
                        # To first order y = v + (I - v v^T) n: only the tangential part survives (noise along v is
                        # removed by the normalization), so sigma is the angle error [rad] per perpendicular axis.
                        y = A_of_q(q_true) @ v_N + rng.normal(0.0, sigma, 3) #   y = A(q_true) v_N + noise,  noise ~ N(0, sigma^2 I3)   (sigma = pointing accuracy [rad])
                        y /= np.linalg.norm(y)
                        e.correct(y, v_N, sigma)
                        m.correct(y, v_N, sigma)  # In the filter, the innovation is y - A(q_hat) v_N = [v_hat_B x] dtheta + noise, q_hat = q_true it contains only the sensor noise.
                if k % 10 == 0 and k * dt > nees_start:
                    nees_e.append(error_vector(q_true, e.q) @ np.linalg.solve(e.P_theta(), error_vector(q_true, e.q)))
                    nees_m.append(error_vector(q_true, m.q) @ np.linalg.solve(m.P_theta(), error_vector(q_true, m.q)))
                if k in seg_end_k:
                    axis_e.append(np.degrees(np.sqrt(np.diag(e.P_theta()))))
                    axis_m.append(np.degrees(np.sqrt(np.diag(m.P_theta()))))
        out["err_e"].append(angle_between_deg(e.q, q_true))
        out["err_m"].append(angle_between_deg(m.q, q_true))
        out["err_g"].append(angle_between_deg(q_gyro, q_true))
        out["std_e"].append(np.degrees(np.sqrt(np.trace(e.P_theta()))))
        out["std_m"].append(np.degrees(np.sqrt(np.trace(m.P_theta()))))
        out["nees_e"].append(np.mean(nees_e))
        out["nees_m"].append(np.mean(nees_m))
        out["diff"].append(angle_between_deg(e.q, m.q))
        out["axis_e"].append(axis_e)
        out["axis_m"].append(axis_m)
    rms = lambda x: np.sqrt(np.mean(np.square(x)))
    return {"err_e": rms(out["err_e"]), "err_m": rms(out["err_m"]), "err_g": rms(out["err_g"]),
            "std_e": np.mean(out["std_e"]), "std_m": np.mean(out["std_m"]),
            "nees_e": np.mean(out["nees_e"]), "nees_m": np.mean(out["nees_m"]),
            "diff": rms(out["diff"]),
            "axis_e": np.mean(out["axis_e"], axis=0), "axis_m": np.mean(out["axis_m"], axis=0)}


def print_table(title, headers, rows):
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    line = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    fmt = lambda r: "| " + " | ".join(str(x).ljust(w) for x, w in zip(r, widths)) + " |"
    print("\n" + title)
    print(line); print(fmt(headers)); print(line)
    for r in rows:
        print(fmt(r))
    print(line)


if __name__ == "__main__":
    err_add, err_mekf = check_H()
    print("H finite-difference check (max abs error): additive %.1e, MEKF %.1e" % (err_add, err_mekf))
    assert err_add < 1e-6 and err_mekf < 1e-6

    print_table("1. Noise-free propagation: attitude error vs exact [deg]",
                ["case", "additive EKF", "MEKF"], noise_free_tests())

    results = {}
    for name, sensors in CONFIGS:
        results[name] = run_compare(sensors)

    print_table("2. Monte Carlo (50 runs, same truth and noise for both filters), final values",
                ["sensors", "RMS err EKF [deg]", "RMS err MEKF [deg]", "gyro only [deg]",
                 "sqrt(trP) EKF [deg]", "sqrt(trP) MEKF [deg]", "|q_EKF - q_MEKF| [deg]"],
                [[n, "%.3f" % r["err_e"], "%.3f" % r["err_m"], "%.3f" % r["err_g"],
                  "%.3f" % r["std_e"], "%.3f" % r["std_m"], "%.4f" % r["diff"]]
                 for n, r in results.items()])

    print_table("3. Consistency: mean NEES for t > 5 s (should be about 3)",
                ["sensors", "NEES EKF", "NEES MEKF"],
                [[n, "%.2f" % r["nees_e"], "%.2f" % r["nees_m"]] for n, r in results.items()])

    for n in ("Sun only", "Sun + mag + star"):
        r = results[n]
        rows = []
        for i in range(3):
            rows.append(["end of segment %d" % (i + 1)] +
                        ["%.3f" % x for x in r["axis_e"][i]] + ["%.3f" % x for x in r["axis_m"][i]])
        print_table("4. %s: std about body axes [deg]" % n,
                    ["", "EKF b1", "EKF b2", "EKF b3", "MEKF b1", "MEKF b2", "MEKF b3"], rows)