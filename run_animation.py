"""Standalone 3D animation viewer: loads a main.py CSV log and reconstructs what
animate3D.animate() needs (it isn't logged directly -- main.py only logs the MEKF
state history, not DCMs/GEO position, which are cheap to recompute from it)."""
import sys
import numpy as np

from main import MRP2DCM, orbitalElements2Inertial
from config import r_GEO, mu
from animate3D import animate
from analyze_main_results import load_log

LOG_PATH = sys.argv[1] if len(sys.argv) > 1 else "log_control_on_estimate.csv"
SAVE_PATH = sys.argv[2] if len(sys.argv) > 2 else "spacecraft_animation.gif"
# "keyframes" (default): jumps between sparse samples + dense bursts around mode
# transitions -- good for showcasing mode changes quickly. "uniform": plain
# evenly-spaced-in-time sampling, smooth playback, no jumps.
FRAME_MODE = sys.argv[3] if len(sys.argv) > 3 else "keyframes"
DT_EST = 0.1

hist = load_log(LOG_PATH)

measured_DCM_history = np.array([MRP2DCM(s) for s in hist['true_sigma']])
estimated_DCM_history = np.array([MRP2DCM(s) for s in hist['est_sigma']])
DCM_error_history = np.array([MRP2DCM(e) for e in hist['attitudeError']])

# GEO relay satellite position: deterministic circular orbit, same initial condition
# and rate as main.py's run_simulation() -- not logged, so recomputed from time.
theta_dot_GEO = np.sqrt(mu / r_GEO**3)
angles_GEO0 = np.array([0.0, 0.0, 250 * np.pi / 180.0])
inertialPosGEO_history = np.array([
    orbitalElements2Inertial(r_GEO, angles_GEO0 + np.array([0.0, 0.0, theta_dot_GEO * t]))[0]
    for t in hist['time']
])

animate(
    inertialPosLEO_history=hist['inertialPosLEO'],
    inertialPosGEO_history=inertialPosGEO_history,
    measured_DCM_history=measured_DCM_history,
    estimated_DCM_history=estimated_DCM_history,
    DCM_error_history=DCM_error_history,
    mode_history=hist['mode'],
    dt=DT_EST,
    save_path=SAVE_PATH,
    uniform_time=(FRAME_MODE == "uniform"),
)
