import numpy as np
import matplotlib.pyplot as plt

# Sensor/attitude measurement model (v_B = BN @ v_N) verified against:
# Yang, Yaguang. "Spacecraft Modeling, Attitude Determination, and Control: Quaternion-Based Approach." CRC Press, 2019.

SECONDS_PER_CENTURY = 36525 * 86400

def solar_ephemeris(T):
    """
    Low-precision sun direction in the equatorial inertial frame.

    Arguments:
        T : float -- Julian centuries since the reference epoch (can be sped up)

    Returns:
        (3,) np.array -- unit vector pointing from Earth to the Sun, in inertial frame
    """
    lambda_M_deg = (280.460 + 36000.771 * T) % 360.0
    M_deg = (357.5291092 + 35999.05034 * T) % 360.0
    M_rad = np.deg2rad(M_deg)

    lambda_ecl_deg = lambda_M_deg + 1.914666471 * np.sin(M_rad) + 0.019994643 * np.sin(2 * M_rad)
    lambda_ecl_rad = np.deg2rad(lambda_ecl_deg)

    eps_deg = 23.439291 - 0.0130042 * T
    eps_rad = np.deg2rad(eps_deg)

    v_N = np.array([
        np.cos(lambda_ecl_rad),
        np.cos(eps_rad) * np.sin(lambda_ecl_rad),
        np.sin(eps_rad) * np.sin(lambda_ecl_rad)
    ])
    return v_N / np.linalg.norm(v_N)

def fake_time_to_T(t_sim, accel_factor, T0=0.0):
    """
    Maps simulation time to Julian centuries, artificially sped up so a
    full year of sun motion happens in a fraction of the real simulated time.

    Arguments:
        t_sim        : float -- simulation time (s)
        accel_factor : float -- how many "fake seconds of real sun motion" pass per simulated second
        T0           : float -- starting Julian century offset

    Returns:
        float -- Julian centuries since the reference epoch
    """
    return T0 + accel_factor * t_sim / SECONDS_PER_CENTURY

def sun_sensor_measurement(v_N, BN, noise_std_rad=0.0):
    """
    Mock sun sensor: v_B = BN @ v_N, with optional small-angle noise.

    Arguments:
        v_N           : (3,) array -- true sun direction, inertial frame
        BN            : (3,3) array -- true attitude DCM (body wrt inertial)
        noise_std_rad : float -- std dev of small-angle sensor noise (rad)

    Returns:
        v_B_true : (3,) array -- noiseless sensor reading
        v_B_meas : (3,) array -- noisy sensor reading (unit vector)
    """
    v_B_true = BN @ v_N

    if noise_std_rad > 0.0:
        noise = np.random.normal(0.0, noise_std_rad, size=3)
        v_B_meas = v_B_true + np.cross(noise, v_B_true)
        v_B_meas = v_B_meas / np.linalg.norm(v_B_meas)
    else:
        v_B_meas = v_B_true.copy()

    return v_B_true, v_B_meas

if __name__ == "__main__":
    # Fake a full year of sun motion happening in a short simulated window
    fake_year_duration_s = 2 * 3600  # one simulated "year" of sun motion in 2 hours
    accel_factor = SECONDS_PER_CENTURY / 100.0 / fake_year_duration_s

    dt = 10.0  # s
    t_array = np.arange(0.0, fake_year_duration_s, dt)

    BN = np.eye(3)  # mock attitude: body frame aligned with inertial frame
    noise_std_rad = np.deg2rad(0.5)  # 0.5 deg sensor noise

    v_N_history = []
    v_B_true_history = []
    v_B_meas_history = []
    angle_error_history = []

    for t in t_array:
        T = fake_time_to_T(t, accel_factor)
        v_N = solar_ephemeris(T)
        v_B_true, v_B_meas = sun_sensor_measurement(v_N, BN, noise_std_rad)

        v_N_history.append(v_N)
        v_B_true_history.append(v_B_true)
        v_B_meas_history.append(v_B_meas)

        cos_err = np.clip(np.dot(v_B_true, v_B_meas), -1.0, 1.0)
        angle_error_history.append(np.degrees(np.arccos(cos_err)))

    v_N_history = np.array(v_N_history)
    v_B_true_history = np.array(v_B_true_history)
    v_B_meas_history = np.array(v_B_meas_history)

    plt.figure(figsize=(10, 8))

    plt.subplot(3, 1, 1)
    plt.plot(t_array, v_N_history)
    plt.title("Sun Direction in Inertial Frame (fake-accelerated year)")
    plt.ylabel("v_N components")
    plt.legend(['n1', 'n2', 'n3'])
    plt.grid(True)

    plt.subplot(3, 1, 2)
    plt.plot(t_array, v_B_true_history, '-', label=['b1 true', 'b2 true', 'b3 true'])
    plt.gca().set_prop_cycle(None)
    plt.plot(t_array, v_B_meas_history, '--', label=['b1 meas', 'b2 meas', 'b3 meas'])
    plt.title("Mock Sun Sensor Output (BN = Identity)")
    plt.ylabel("v_B components")
    plt.legend()
    plt.grid(True)

    plt.subplot(3, 1, 3)
    plt.plot(t_array, angle_error_history)
    plt.title("Sensor Noise Angular Error")
    plt.xlabel("Simulation Time (s)")
    plt.ylabel("Angle error (deg)")
    plt.grid(True)

    plt.tight_layout()
    plt.show()
