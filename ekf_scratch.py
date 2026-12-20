"""Additive quaternion EKF: skeleton. Fill in every TODO.

Conventions: q = q_BN = [qx, qy, qz, qw] (scalar last, Shuster), v_B = A(q) v_N.
State: q (4). Measurement: unit vector v_B (3) of a known reference direction v_N.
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

def quaternion_multiply(q1, q2):
    """Multiplies two quaternions in [x, y, z, w] format."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    ])

# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
def f(q, w, dt):
    """Propagation: q_k = f(q_{k-1}, w) using exponential map"""
    w_norm = np.linalg.norm(w)
    if(w_norm < 1e-6):
        return q
    
    u = w/w_norm
    theta = w_norm * dt
    qvector = u * np.sin(theta/2)
    qscalar = np.cos(theta/2)
    dq = np.append(qvector,qscalar)
    newq = quaternion_multiply(dq,q) 
    return newq / np.linalg.norm(newq)


def F_jac(q, w, dt):
    """Exact F = exp(0.5 * Omega * dt) for constant w."""
    n = np.linalg.norm(w)
    Om = omega_matrix(w)
    if n < 1e-12:
        return np.eye(4)
    return np.cos(n * dt / 2) * np.eye(4) + np.sin(n * dt / 2) / n * Om



def Q_noise(q, sigma_g, dt):
    """Process noise (4x4)."""
    raise NotImplementedError  # TODO


def h(q, v_N):
    """Measurement model: predicted v_B."""
    raise NotImplementedError  # TODO


def H_jac(q, v_N):
    """dh/dq (3x4)."""
    raise NotImplementedError  # TODO


def R_noise(sigma):
    """Measurement noise (3x3)."""
    raise NotImplementedError  # TODO


def initial_q():
    raise NotImplementedError  # TODO: q0


def initial_P(sigma0):
    raise NotImplementedError  # TODO: P0 (4x4)


# ----------------------------------------------------------------------------
# filter structure
# ----------------------------------------------------------------------------
class EKF:
    def __init__(self, q0, P0):
        self.q = q0.copy()
        self.P = P0.copy()

    def predict(self, w, dt, sigma_g):
        # TODO: F = F_jac(...); q = f(...); P = F P F^T + Q
        raise NotImplementedError

    def correct(self, y, v_N, sigma):
        # TODO: H, R, S = H P H^T + R, K = P H^T S^-1
        #       q = q + K (y - h(q));  normalize q;  P (Joseph form)
        raise NotImplementedError


# ----------------------------------------------------------------------------
# tests (noise-free, propagation only): every one should fail until you fill in the TODOs
# ----------------------------------------------------------------------------
def same_attitude(q1, q2, tol=1e-6):
    """q and -q are the same attitude."""
    return abs(abs(q1 @ q2) - 1.0) < tol


def run_segments(segments, dt=0.01):
    """segments: list of (w [rad/s], duration [s]). Returns the final q."""
    ekf = EKF(initial_q(), initial_P(0.5 * DEG))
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