"""Multiplicative EKF (MEKF): skeleton. Fill in every TODO.

Conventions: q = q_BN = [qx, qy, qz, qw] (scalar last, Shuster), v_B = A(q) v_N.
Nominal state: q_hat (4, unit). Error state: dtheta (3, body axes).
Error definition: truth = dq(dtheta) (x) q_hat, so dtheta is the correction q_hat needs.
Measurement: unit vector v_B (3) of a known reference direction v_N.
"""
import numpy as np

DEG = np.pi / 180.0


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def skew(v):
    raise NotImplementedError  # TODO


def omega_matrix(w):
    raise NotImplementedError  # TODO


def A_of_q(q):
    raise NotImplementedError  # TODO: DCM [BN]


def quat_mul(p, q):
    raise NotImplementedError  # TODO: Shuster product, newest rotation on the left


def delta_q(dtheta):
    """Unit quaternion for a small rotation vector dtheta (3)."""
    raise NotImplementedError  # TODO


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
def f(q, w, dt):
    """Nominal propagation of q_hat with the (bias-corrected) gyro rate w."""
    raise NotImplementedError  # TODO


def Phi(w, dt):
    """Error-state transition (3x3): exp(F_c dt), F_c = d(dtheta_dot)/d(dtheta)."""
    raise NotImplementedError  # TODO


def Q_noise(sigma_g, dt):
    """Process noise (3x3)."""
    raise NotImplementedError  # TODO


def h(q, v_N):
    """Predicted v_B."""
    raise NotImplementedError  # TODO


def H_jac(q, v_N):
    """dh/d(dtheta) (3x3)."""
    raise NotImplementedError  # TODO


def R_noise(sigma):
    """Measurement noise (3x3)."""
    raise NotImplementedError  # TODO


def initial_q():
    raise NotImplementedError  # TODO: q0


def initial_P(sigma0):
    raise NotImplementedError  # TODO: P0 (3x3)


# ----------------------------------------------------------------------------
# filter structure
# ----------------------------------------------------------------------------
class MEKF:
    def __init__(self, q0, P0):
        self.q = q0.copy()
        self.P = P0.copy()

    def predict(self, w, dt, sigma_g):
        # TODO: Phi = Phi(w, dt); q = f(q, w, dt); P = Phi P Phi^T + Q
        #       (the error state dtheta stays 0)
        raise NotImplementedError

    def correct(self, y, v_N, sigma):
        # TODO: innovation y - h(q), H, R, S = H P H^T + R, K = P H^T S^-1
        #       dtheta = K * innovation
        #       inject:  q = dq(dtheta) (x) q ; normalize
        #       P (Joseph form);  reset dtheta = 0
        raise NotImplementedError


# ----------------------------------------------------------------------------
# tests (noise-free, propagation only): every one should fail until you fill in the TODOs
# ----------------------------------------------------------------------------
def same_attitude(q1, q2, tol=1e-6):
    """q and -q are the same attitude."""
    return abs(abs(q1 @ q2) - 1.0) < tol


def run_segments(segments, dt=0.01):
    """segments: list of (w [rad/s], duration [s]). Returns the final q."""
    ekf = MEKF(initial_q(), initial_P(0.5 * DEG))
    for w, duration in segments:
        for _ in range(int(round(duration / dt))):
            ekf.predict(w, dt, sigma_g=0.0)
    return ekf.q


def test_rotation_about_b2():
    # 10 deg/s about b2 for 9 s = 90 deg about b2
    q = run_segments([(np.array([0.0, 10 * DEG, 0.0]), 9.0)])
    expected = np.array([0.0, np.sin(np.pi / 4), 0.0, np.cos(np.pi / 4)])
    assert same_attitude(q, expected), q


def test_all_axes_at_once():
    # [10,10,10] deg/s for 9 s = one rotation about [1,1,1]/sqrt(3) by |w| t
    w = np.array([10, 10, 10]) * DEG
    q = run_segments([(w, 9.0)])
    angle = np.linalg.norm(w) * 9.0
    e = w / np.linalg.norm(w)
    expected = np.append(e * np.sin(angle / 2), np.cos(angle / 2))
    assert same_attitude(q, expected), q


def test_sequential_x_y_z():
    # 90 deg about x, then y, then z: q = q_z (x) q_y (x) q_x = [0.7071, 0, 0.7071, 0]
    segs = [(np.array([10 * DEG, 0, 0]), 9.0),
            (np.array([0, 10 * DEG, 0]), 9.0),
            (np.array([0, 0, 10 * DEG]), 9.0)]
    q = run_segments(segs)
    expected = np.array([np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0])
    assert same_attitude(q, expected), q


if __name__ == "__main__":
    for test in (test_rotation_about_b2, test_all_axes_at_once, test_sequential_x_y_z):
        try:
            test()
            print("PASS", test.__name__)
        except NotImplementedError:
            print("TODO", test.__name__)
        except AssertionError as err:
            print("FAIL", test.__name__, err)