import numpy as np

# ------------------------------
# Planet and Orbit Parameters
# ------------------------------
R_planet = 6378.137  # Radius of Earth in kilometers (km)
h = 350  # Altitude of the Low Earth Orbit (LEO) in kilometers (km)
mu = 398600.4418  # Gravitational parameter for Earth (in km^3/s^2)
r_LEO = R_planet + h  # Radius of the Low Earth Orbit (LEO) in kilometers (km)
r_GEO = 42164.0  # Radius of the Geostationary Earth Orbit (GEO) in kilometers (km), used by the relay satellite in COMMS_MODE

# ------------------------------
# Display Settings
# ------------------------------
PLOT_OFFLINE = True  # Set to True to disable interactive plotting (offline mode)
ANIM_3D = False  # Set to True to enable 3D animation
SHOW_ATTITUDE = False  # Set to True to show the satellite's attitude (orientation)

# ------------------------------
# Mission Modes
# ------------------------------
# Defining the different operational modes for the satellite:
INIT = 0  # Initialization mode (e.g., starting conditions or booting)
SUN_MODE = 1  # Sun-pointing mode (satellite faces the Sun for power or thermal reasons)
NADIR_MODE = 2  # Nadir-pointing mode (satellite faces downwards to the planet's surface)
COMMS_MODE = 3  # Communications mode (satellite is oriented to communicate with ground stations or other satellites)

# ------------------------------
# Mission Parameters
# ------------------------------
# This parameter defines the angular difference that needs to be met for communication to be possible
# between the Low Earth Orbit (LEO) satellite and the Geostationary Earth Orbit (GEO) relay satellite. The angular difference
# must be less than the specified threshold for communications to be possible.
ANG_DIFF_FOR_COMMUNICATIONS = 35  # Maximum allowable angular difference for satellite communications (in degrees)

# ------------------------------
# Satellite Parameters
# ------------------------------
# Satellite's inertia matrix (I_b) is a 3x3 matrix that describes how the satellite resists rotational motion.
# The values are given in units of kg*m^3.
# Here we assume a simple diagonal inertia matrix, representing the principal moments of inertia about each axis.
I_b = np.diag([10.0, 5.0, 7.5])  # Inertia matrix in kg*m^3 (diagonal form, for simplicity)

# ------------------------------
# Estimation (MEKF) Configuration
# ------------------------------
# Master switches -- with both False, the true and estimated attitude should match up
# to numerical precision (no noise sampled, no bias/misalignment injected).
NOISE_ENABLED = True
DISTURBANCES_ENABLED = False

# Gyro: Sensonor STIM300 datasheet. ARW = 0.15 deg/sqrt(hr) -> SIGMA_GYRO [rad/sqrt(s)]
# = ARW * (pi/180) / 60. Bias instability (0.3 deg/hr) is a different noise type
# (flicker, not pure random walk) -- used here as a practical stand-in for the
# un-published true rate-random-walk coefficient; see ATTITUDE_ESTIMATION_NOTES.md.
SIGMA_GYRO = 4.36e-5            # gyro angle random walk [rad/sqrt(s)], used for noise AND the filter's Q
SIGMA_BIAS_RW = 1.45e-6         # gyro bias rate random walk [rad/s/sqrt(s)], filter's Q (bias block)

# Vector sensor: main.py's single-vector measurement is the nadir direction, i.e. an
# Earth/horizon sensor. CubeSpace Earth Horizon Sensor accuracy spec is 1 deg at 3-sigma
# -> 1-sigma = 1/3 deg. See ATTITUDE_ESTIMATION_NOTES.md for the datasheet-reading notes.
SIGMA_SENSOR = (1.0 / 3.0) * np.pi / 180.0  # vector sensor accuracy [rad], used for noise AND the filter's R

SIGMA_ATT0 = 0.1 * np.pi / 180.0  # filter's initial attitude uncertainty [rad]
SIGMA_BIAS0 = 1e-3             # filter's initial bias uncertainty [rad/s]

TRUE_GYRO_BIAS = np.array([0.0, 0.0, 0.0])  # true constant gyro bias [rad/s] -- nonzero only if DISTURBANCES_ENABLED
