import numpy as np

# TODO / future work
# 1. Add noise (gyro and measurement) (DONE)
# 2. Measurement rate lower than the gyro rate (DONE)
# 3. Wrong q0 and large P0, to check convergence (DONE)
# 4. More measurements: run the corrections one at a time (DONE)
# NEES, innovation check, R = (σ_m²/4)(I₄ − q_meas q_measᵀ) why?, Q? there are two cases: one meas is quaternion, the other is unit vector
# Conventions: q = q_BN = [qx, qy, qz, qw] (scalar last, Shuster), v_B = A(q) v_N
# check H and F with finite differences


def skew(v):
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]])


def omega_matrix(w):
    """4x4 skew-symmetric Omega(w), q_dot = 0.5 * Omega(w) @ q."""
    Om = np.zeros((4, 4))
    Om[:3, :3] = -skew(w)
    Om[:3, 3] = w
    Om[3, :3] = -w
    return Om


def transition(w, dt):
    """Exact F = exp(0.5 * Omega * dt) for constant w."""
    n = np.linalg.norm(w)
    Om = omega_matrix(w)
    if n < 1e-12:
        return np.eye(4)
    return np.cos(n * dt / 2) * np.eye(4) + np.sin(n * dt / 2) / n * Om


def A_of_q(q):
    """Shuster A(q) = R_BN."""
    qv, q4 = q[:3], q[3]
    return (q4**2 - qv @ qv) * np.eye(3) + 2 * np.outer(qv, qv) - 2 * q4 * skew(qv)


def angle_error_deg(q1, q2):
    """Angle between two attitudes (q and -q are the same)."""
    return np.degrees(2 * np.arccos(np.clip(abs(q1 @ q2), 0.0, 1.0)))


def quat_mul(p, q):
    """Shuster product: A(p (x) q) = A(p) A(q)."""
    pv, p4, qv, q4 = p[:3], p[3], q[:3], q[3]
    return np.append(p4 * qv + q4 * pv - np.cross(pv, qv), p4 * q4 - pv @ qv)


def axis_angle_q(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.append(axis * np.sin(angle / 2), np.cos(angle / 2))


def run_case(name, segments, q_expected, dt=0.01):
    """segments: list of (omega [rad/s], duration [s]). Noise-free, true omega, same rate."""
    q_true = np.array([0.0, 0.0, 0.0, 1.0])
    q_hat = q_true.copy()
    P = 1e-6 * np.eye(4)
    Q = 1e-10 * np.eye(4)
    R = 1e-6 * np.eye(4)
    I = np.eye(4)
    max_err = 0.0
    for w, duration in segments:
        F = transition(w, dt)
        for _ in range(int(round(duration / dt))):
            q_true = F @ q_true
            q_true /= np.linalg.norm(q_true)

            q_hat = F @ q_hat
            q_hat /= np.linalg.norm(q_hat)
            P = F @ P @ F.T + Q

            q_meas = q_true.copy()
            if q_meas @ q_hat < 0:
                q_meas = -q_meas
            K = P @ np.linalg.inv(P + R)
            q_hat = q_hat + K @ (q_meas - q_hat)
            q_hat /= np.linalg.norm(q_hat)
            P = (I - K) @ P @ (I - K).T + K @ R @ K.T

            max_err = max(max_err, angle_error_deg(q_hat, q_true))
    err_exp = angle_error_deg(q_hat, q_expected)
    print(name)
    print("  final q_hat :", np.round(q_hat, 4))
    print("  expected    :", np.round(q_expected, 4))
    print("  error vs expected: %.2e deg, max error vs truth: %.2e deg, |q|=%.6f"
          % (err_exp, max_err, np.linalg.norm(q_hat)))
    assert err_exp < 1e-4 and max_err < 1e-4
    print("  PASS")


d10 = np.radians(10.0)

# Case 1: rotation about b2 only, 10 deg/s for 9 s
run_case("Case 1: [0, 10, 0] deg/s for 9 s",
         [(np.array([0, d10, 0]), 9.0)],
         axis_angle_q([0, 1, 0], np.radians(90)))

# Case 2: all axes at once -> one rotation about [1,1,1]/sqrt(3) by |w| * t
run_case("Case 2: [10, 10, 10] deg/s for 9 s",
         [(np.array([d10, d10, d10]), 9.0)],
         axis_angle_q([1, 1, 1], np.linalg.norm([d10] * 3) * 9.0))

# Case 3: x, then y, then z, 90 deg each -> q_z (x) q_y (x) q_x
qx = axis_angle_q([1, 0, 0], np.radians(90))
qy = axis_angle_q([0, 1, 0], np.radians(90))
qz = axis_angle_q([0, 0, 1], np.radians(90))
run_case("Case 3: [10,0,0] then [0,10,0] then [0,0,10] deg/s, 9 s each",
         [(np.array([d10, 0, 0]), 9.0), (np.array([0, d10, 0]), 9.0), (np.array([0, 0, d10]), 9.0)],
         quat_mul(qz, quat_mul(qy, qx)))


def xi(q):
    """Xi(q) (4x3): q_dot = 0.5 * Xi(q) @ w, for scalar-last Shuster q."""
    qv, q4 = q[:3], q[3]
    return np.vstack([q4 * np.eye(3) + skew(qv), -qv])


# The quaternion covariance is 4x4 but attitude has 3 degrees of freedom, so P and R are
# rank-deficient. A small regularization keeps (P + R) well conditioned. Too small (1e-12)
# made P collapse numerically and the gain go to ~0; 1e-8 reproduces the theoretical P.
JITTER = 1e-8


def run_noisy(segments, sigma_g, sigma_m, dt=0.01, seed=0, n_runs=50):
    """Gyro noise (angle random walk sigma_g [rad/sqrt(s)]) and quaternion measurement
    noise (sigma_m [rad] per axis), same rate, no bias. Truth uses the true omega."""
    rng = np.random.default_rng(seed)
    I = np.eye(4)
    finals = []
    for run in range(n_runs):
        q_true = np.array([0.0, 0.0, 0.0, 1.0])
        q_hat = q_true.copy()
        q_gyro = q_true.copy()                       # gyro-only integration, for comparison
        P = (sigma_m**2 / 4) * (I - np.outer(q_hat, q_hat)) + JITTER * I
        e_meas, e_gyro = [], []
        for w_true, duration in segments:
            F_true = transition(w_true, dt)
            for _ in range(int(round(duration / dt))):
                # truth
                q_true = F_true @ q_true
                q_true /= np.linalg.norm(q_true)

                # gyro measurement = true rate + noise (std = sigma_g / sqrt(dt))
                w_gyro = w_true + rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
                F = transition(w_gyro, dt)

                # predict
                q_hat = F @ q_hat
                q_hat /= np.linalg.norm(q_hat)
                Xi = xi(q_hat)
                Q = (sigma_g**2 * dt / 4) * Xi @ Xi.T
                P = F @ P @ F.T + Q

                q_gyro = F @ q_gyro
                q_gyro /= np.linalg.norm(q_gyro)

                # noisy quaternion measurement: small random rotation applied to the truth
                dtheta = rng.normal(0.0, sigma_m, 3)
                dq = np.append(dtheta / 2, 1.0)
                dq /= np.linalg.norm(dq)
                q_meas = quat_mul(dq, q_true)
                if q_meas @ q_hat < 0:
                    q_meas = -q_meas
                Xm = xi(q_meas)
                R = (sigma_m**2 / 4) * Xm @ Xm.T + JITTER * I

                # update
                K = P @ np.linalg.inv(P + R)
                q_hat = q_hat + K @ (q_meas - q_hat)
                q_hat /= np.linalg.norm(q_hat)
                P = (I - K) @ P @ (I - K).T + K @ R @ K.T

                e_meas.append(angle_error_deg(q_meas, q_true))
        finals.append((angle_error_deg(q_hat, q_true), angle_error_deg(q_gyro, q_true),
                       np.sqrt(np.mean(np.square(e_meas)))))
    f = np.array(finals)
    rms = lambda x: np.sqrt(np.mean(x**2))
    print("Noisy run: sigma_g=%.1e rad/sqrt(s), sigma_m=%.2f deg per axis, %d runs"
          % (sigma_g, np.degrees(sigma_m), n_runs))
    print("  raw measurement RMS error : %.3f deg" % rms(f[:, 2]))
    print("  gyro-only final RMS error : %.3f deg" % rms(f[:, 1]))
    print("  filter final RMS error    : %.3f deg" % rms(f[:, 0]))


print()
run_noisy([(np.array([d10, 0, 0]), 9.0), (np.array([0, d10, 0]), 9.0), (np.array([0, 0, d10]), 9.0)],
          sigma_g=1e-3, sigma_m=np.radians(0.5))


def run_rate_case(segments, meas_period, sigma_g=1e-3, sigma_m=np.radians(0.5),
                  dt=0.01, seed=0, plot_file="cov_trace_rate_case.png"):
    """Gyro/prediction every dt; measurement update only every meas_period seconds.
    Plots trace(P) with a vertical line at each measurement arrival."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    N = int(round(meas_period / dt))          # update every N gyro steps
    rng = np.random.default_rng(seed)
    I = np.eye(4)
    q_true = np.array([0.0, 0.0, 0.0, 1.0])
    q_hat = q_true.copy()
    P = (sigma_m**2 / 4) * (I - np.outer(q_hat, q_hat)) + JITTER * I
    t, k = 0.0, 0
    times, trace_P, err, meas_times = [0.0], [np.trace(P)], [0.0], []
    for w_true, duration in segments:
        F_true = transition(w_true, dt)
        for _ in range(int(round(duration / dt))):
            k += 1
            t = k * dt
            q_true = F_true @ q_true
            q_true /= np.linalg.norm(q_true)

            # predict at the gyro rate
            w_gyro = w_true + rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
            F = transition(w_gyro, dt)
            q_hat = F @ q_hat
            q_hat /= np.linalg.norm(q_hat)
            Xi = xi(q_hat)
            P = F @ P @ F.T + (sigma_g**2 * dt / 4) * Xi @ Xi.T

            # update only when a measurement arrives
            if k % N == 0:
                dq = np.append(rng.normal(0.0, sigma_m, 3) / 2, 1.0)
                dq /= np.linalg.norm(dq)
                q_meas = quat_mul(dq, q_true)
                if q_meas @ q_hat < 0:
                    q_meas = -q_meas
                Xm = xi(q_meas)
                R = (sigma_m**2 / 4) * Xm @ Xm.T + JITTER * I
                trace_before = np.trace(P)
                K = P @ np.linalg.inv(P + R)
                q_hat = q_hat + K @ (q_meas - q_hat)
                q_hat /= np.linalg.norm(q_hat)
                P = (I - K) @ P @ (I - K).T + K @ R @ K.T
                meas_times.append(t)
                times.append(t); trace_P.append(trace_before)   # value just before the update
            times.append(t)
            trace_P.append(np.trace(P))
            err.append(angle_error_deg(q_hat, q_true))

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(times, trace_P, lw=1.2, label="trace(P)")
    for i, tm in enumerate(meas_times):
        ax.axvline(tm, color="tab:red", ls="--", lw=0.8, alpha=0.6,
                   label="measurement arrives" if i == 0 else None)
    ax.set_yscale("log")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("trace(P)")
    ax.set_title("Covariance trace: gyro every %.2f s, measurement every %.2f s" % (dt, meas_period))
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_file, dpi=150)
    print("Rate case: gyro %.0f Hz, measurement every %.2f s (%d updates), final error %.3f deg"
          % (1 / dt, meas_period, len(meas_times), err[-1]))
    print("  saved", plot_file)


print()
run_rate_case([(np.array([d10, 0, 0]), 9.0), (np.array([0, d10, 0]), 9.0), (np.array([0, 0, d10]), 9.0)],
              meas_period=1.0)


def H_vector(q, v):
    """H = d(A(q) v)/dq (3x4) = [A_v, c_v], scalar-last Shuster q."""
    qv, q4 = q[:3], q[3]
    A_v = 2 * ((qv @ v) * np.eye(3) + np.outer(qv, v) - np.outer(v, qv) + q4 * skew(v))
    c_v = 2 * (q4 * v - np.cross(qv, v))
    return np.hstack([A_v, c_v.reshape(3, 1)])


def correct_vector(q, P, y, v_N, sigma):
    """One vector measurement y (body axes) of the known reference direction v_N."""
    H = H_vector(q, v_N)
    R = sigma**2 * np.eye(3)
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    q = q + K @ (y - A_of_q(q) @ v_N)
    q = q / np.linalg.norm(q)
    I4 = np.eye(4)
    P = (I4 - K @ H) @ P @ (I4 - K @ H).T + K @ R @ K.T
    return q, P


# Check H against finite differences (do not normalize the perturbed q)
_rng = np.random.default_rng(0)
_q = _rng.normal(size=4); _q /= np.linalg.norm(_q)
_v = np.array([0.3, -0.5, 0.8]); _v /= np.linalg.norm(_v)
_Hn = np.zeros((3, 4))
for _i in range(4):
    _d = np.zeros(4); _d[_i] = 1e-6
    _Hn[:, _i] = (A_of_q(_q + _d) @ _v - A_of_q(_q - _d) @ _v) / 2e-6
assert np.allclose(H_vector(_q, _v), _Hn, atol=1e-6)
print()
print("H_vector matches finite differences")


def covariance_summary(q, P):
    """Single-number summaries of the final covariance, on the 3x3 attitude covariance
    P_theta = 4 Xi^T P Xi (rad^2). The 4x4 quaternion P is rank 3, so its det would be ~0.
    F = P_theta^-1 is the information matrix."""
    Xi = xi(q)
    P_theta = 4 * Xi.T @ P @ Xi
    P_theta = (P_theta + P_theta.T) / 2
    lam_P = np.linalg.eigvalsh(P_theta)
    return {
        "trace(P) std [deg]": np.degrees(np.sqrt(lam_P.sum())),             # A-optimal: total variance
        "det(P) std [deg]": np.degrees(np.prod(lam_P) ** (1 / 6)),          # D-optimal: ellipsoid volume (geometric-mean std)
        "worst-axis std [deg]": np.degrees(np.sqrt(lam_P.max())),           # E-optimal: weakest direction
        "lambda_min(F) [1/rad^2]": 1.0 / lam_P.max(),                       # E-optimal, information form
    }


def axis_std_deg(q, P):
    """Std [deg] of the small attitude error about the 3 body axes and about the 3 inertial axes."""
    Xi = xi(q)
    P_body = 4 * Xi.T @ P @ Xi                       # rad^2, body axes
    A = A_of_q(q)
    P_inertial = A.T @ P_body @ A                    # same error, inertial axes (dtheta_B = A dtheta_N)
    return (np.degrees(np.sqrt(np.clip(np.diag(P_body), 0, None))),
            np.degrees(np.sqrt(np.clip(np.diag(P_inertial), 0, None))))


def run_vector_case(segments, sensors, meas_period=1.0, sigma_g=1e-3, dt=0.01,
                    n_runs=50, seed=0, log_every=5):
    """sensors: list of (reference vector in N, sigma [rad per axis]). At each measurement
    time, predict once (every gyro step) and then correct once per sensor, one at a time.

    Returns: final RMS error of the filter [deg], of gyro-only integration [deg],
    information summaries of the final covariance (see covariance_summary), and a history
    dict with the std [deg] about the body and inertial axes versus time (averaged over runs)
    and its values at the end of each segment."""
    rng = np.random.default_rng(seed)
    I = np.eye(4)
    N = int(round(meas_period / dt))
    seg_steps = [int(round(d / dt)) for _, d in segments]
    seg_end_k = np.cumsum(seg_steps)
    final_f, final_g, summaries = [], [], []
    t_log, body_runs, inert_runs, seg_end_body = None, [], [], []
    for _ in range(n_runs):
        q_true = np.array([0.0, 0.0, 0.0, 1.0])
        q_hat = q_true.copy()
        q_gyro = q_true.copy()
        P = (np.radians(0.5)**2 / 4) * (I - np.outer(q_hat, q_hat)) + JITTER * I
        k = 0
        times, body_log, inert_log, seg_log = [], [], [], []
        for w_true, duration in segments:
            F_true = transition(w_true, dt)
            for _ in range(int(round(duration / dt))):
                k += 1
                q_true = F_true @ q_true
                q_true /= np.linalg.norm(q_true)

                w_gyro = w_true + rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
                F = transition(w_gyro, dt)
                q_hat = F @ q_hat
                q_hat /= np.linalg.norm(q_hat)
                Xi = xi(q_hat)
                P = F @ P @ F.T + (sigma_g**2 * dt / 4) * Xi @ Xi.T
                q_gyro = F @ q_gyro
                q_gyro /= np.linalg.norm(q_gyro)

                if k % N == 0:                                   # MEAS_ACQUIRED
                    for v_N, sigma in sensors:                   # one at a time, no predict between
                        y = A_of_q(q_true) @ v_N + rng.normal(0.0, sigma, 3)
                        y /= np.linalg.norm(y)
                        q_hat, P = correct_vector(q_hat, P, y, v_N, sigma)

                if k % log_every == 0:
                    std_b, std_i = axis_std_deg(q_hat, P)
                    times.append(k * dt); body_log.append(std_b); inert_log.append(std_i)
                if k in seg_end_k:
                    seg_log.append(axis_std_deg(q_hat, P)[0])
        final_f.append(angle_error_deg(q_hat, q_true))
        final_g.append(angle_error_deg(q_gyro, q_true))
        summaries.append(covariance_summary(q_hat, P))
        t_log = np.array(times)
        body_runs.append(body_log); inert_runs.append(inert_log); seg_end_body.append(seg_log)
    rms = lambda x: np.sqrt(np.mean(np.square(x)))
    mean_summary = {key: np.mean([m[key] for m in summaries]) for key in summaries[0]}
    history = {"t": t_log,
               "std_body": np.mean(body_runs, axis=0),
               "std_inertial": np.mean(inert_runs, axis=0),
               "seg_end_times": np.cumsum([d for _, d in segments]),
               "seg_end_std_body": np.mean(seg_end_body, axis=0)}
    return rms(final_f), rms(final_g), mean_summary, history


SUN = np.array([1.0, 0.0, 0.0])    # n1
MAG = np.array([0.0, 0.0, 1.0])    # n3
STAR = np.array([0.0, 1.0, 0.0])   # n2
segs = [(np.array([d10, 0, 0]), 9.0), (np.array([0, d10, 0]), 9.0), (np.array([0, 0, d10]), 9.0)]
sun_s, mag_s, star_s = np.radians(0.2), np.radians(1.0), np.radians(0.05)

print("Vector measurements, one correction per sensor, every 1 s, sigma_g=1e-3 rad/sqrt(s), 50 runs")
configs = [("Sun only", [(SUN, sun_s)]),
           ("Sun + magnetometer", [(SUN, sun_s), (MAG, mag_s)]),
           ("Sun + mag + star", [(SUN, sun_s), (MAG, mag_s), (STAR, star_s)])]
histories = {}
for name, sensors in configs:
    f, g, m, h = run_vector_case(segs, sensors)
    histories[name] = h
    print("  %-20s final RMS error: filter %.3f deg (gyro only %.3f deg)" % (name, f, g))
    print("      trace(P): total std %.3f deg | det(P): geometric-mean std %.3f deg"
          % (m["trace(P) std [deg]"], m["det(P) std [deg]"]))
    print("      worst axis std %.3f deg | lambda_min(F) = %.3g 1/rad^2"
          % (m["worst-axis std [deg]"], m["lambda_min(F) [1/rad^2]"]))
    for i, te in enumerate(h["seg_end_times"]):
        sb = h["seg_end_std_body"][i]
        print("      end of segment %d (t=%2.0f s): std about b1, b2, b3 = %.3f, %.3f, %.3f deg"
              % (i + 1, te, sb[0], sb[1], sb[2]))


def plot_axis_std(histories, filename="covariance_axes.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(histories), 2, figsize=(12, 3.3 * len(histories)),
                             sharex=True, sharey=True)
    for row, (name, h) in enumerate(histories.items()):
        for col_i, (key, labels, title) in enumerate([
                ("std_body", ["b1", "b2", "b3"], "body axes"),
                ("std_inertial", ["n1", "n2", "n3"], "inertial axes")]):
            ax = axes[row, col_i]
            for j in range(3):
                ax.plot(h["t"], h[key][:, j], label=labels[j])
            for te in h["seg_end_times"][:-1]:
                ax.axvline(te, color="gray", ls="--", lw=0.8)
            ax.set_yscale("log")
            ax.set_title("%s: std of attitude error about %s" % (name, title), fontsize=10)
            ax.legend(loc="upper right", fontsize=8)
            if col_i == 0:
                ax.set_ylabel("std [deg]")
            if row == len(histories) - 1:
                ax.set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(filename, dpi=130)
    print("saved", filename)


plot_axis_std(histories)


# ----------------------------------------------------------------------------------------
# TODO 3: wrong initial estimate q0 with small / large initial covariance P0
# Same filter, same sensors and truth. Only the initial error (err0_deg, about an axis that is
# NOT the Sun line) and the initial confidence p0_deg change.
# Consistency check: NEES = dtheta^T P_theta^-1 dtheta should average ~3 (3 DOF) if the
# filter knows how wrong it is. NEES >> 3 means overconfident.
def run_init_case(err0_deg, p0_deg, sensors, axis=(0.0, 1.0, 0.0), segments=None,
                  meas_period=1.0, sigma_g=1e-3, dt=0.01, n_runs=50, seed=0, log_every=10):
    rng = np.random.default_rng(seed)
    segments = segments or segs
    I = np.eye(4)
    N = int(round(meas_period / dt))
    err_runs, std_runs, nees_runs, final_err, t_log = [], [], [], [], None
    for _ in range(n_runs):
        q_true = np.array([0.0, 0.0, 0.0, 1.0])
        q_hat = quat_mul(axis_angle_q(np.array(axis), np.radians(err0_deg)), q_true)   # wrong q0
        P = (np.radians(p0_deg)**2 / 4) * (I - np.outer(q_hat, q_hat)) + JITTER * I
        k = 0
        times, errs, stds, neess = [], [], [], []
        for w_true, duration in segments:
            F_true = transition(w_true, dt)
            for _ in range(int(round(duration / dt))):
                k += 1
                q_true = F_true @ q_true
                q_true /= np.linalg.norm(q_true)
                w_gyro = w_true + rng.normal(0.0, sigma_g / np.sqrt(dt), 3)
                F = transition(w_gyro, dt)
                q_hat = F @ q_hat
                q_hat /= np.linalg.norm(q_hat)
                Xi = xi(q_hat)
                P = F @ P @ F.T + (sigma_g**2 * dt / 4) * Xi @ Xi.T
                if k % N == 0:
                    for v_N, sigma in sensors:
                        y = A_of_q(q_true) @ v_N + rng.normal(0.0, sigma, 3)
                        y /= np.linalg.norm(y)
                        q_hat, P = correct_vector(q_hat, P, y, v_N, sigma)
                if k % log_every == 0:
                    q_inv = np.array([-q_true[0], -q_true[1], -q_true[2], q_true[3]])
                    dq = quat_mul(q_hat, q_inv)                  # q_hat = dq (x) q_true, dtheta in body axes
                    if dq[3] < 0:
                        dq = -dq
                    dtheta = 2 * dq[:3]
                    Xi = xi(q_hat)
                    P_th = 4 * Xi.T @ P @ Xi
                    P_th = (P_th + P_th.T) / 2
                    times.append(k * dt)
                    errs.append(np.degrees(np.linalg.norm(dtheta)))
                    stds.append(np.degrees(np.sqrt(np.trace(P_th))))
                    neess.append(dtheta @ np.linalg.solve(P_th, dtheta))
        t_log = np.array(times)
        err_runs.append(errs); std_runs.append(stds); nees_runs.append(neess)
    return {"t": t_log,
            "err": np.sqrt(np.mean(np.square(err_runs), axis=0)),        # RMS true error [deg]
            "std": np.mean(std_runs, axis=0),                            # filter's own claim [deg]
            "nees": np.mean(nees_runs, axis=0)}


print()
full = [(SUN, sun_s), (MAG, mag_s), (STAR, star_s)]
init_res = {}
for e0 in (5.0, 40.0):
  print("Wrong q0 (%g deg about b2), Sun + mag + star, 50 runs" % e0)
  for name, e, p0 in [("good q0, P0 = 0.5 deg (reference)", 0.0, 0.5),
                      ("bad q0, P0 small = 0.5 deg", e0, 0.5),
                      ("bad q0, P0 large = %g deg" % (3 * e0), e0, 3 * e0)]:
    r = run_init_case(e, p0, full)
    init_res["%g deg: %s" % (e0, name)] = r
    idx = [np.searchsorted(r["t"], t) for t in (0.5, 1.5, 5.0, 27.0)]
    print("  %-36s err at 0.5/1.5/5/27 s: %6.2f %6.2f %6.2f %6.2f deg | claimed std %6.2f %6.2f %6.2f %6.2f | NEES %7.1f %7.1f %6.1f %5.1f"
          % ((name,) + tuple(r["err"][idx]) + tuple(r["std"][idx]) + tuple(r["nees"][idx])))


def plot_init(res, filename="bad_q0.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for name, r in res.items():
        ax[0].plot(r["t"], r["err"], label=name)
        ax[1].plot(r["t"], r["std"], label=name)
        ax[2].plot(r["t"], r["nees"], label=name)
    ax[0].set_title("true error (RMS over runs) [deg]")
    ax[1].set_title("what the filter claims: sqrt(trace P_theta) [deg]")
    ax[2].set_title("NEES (should be ~3)"); ax[2].axhline(3, color="k", ls="--", lw=0.8)
    for a in ax:
        a.set_yscale("log"); a.set_xlabel("time [s]")
    ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(filename, dpi=130)
    print("saved", filename)


plot_init(init_res)