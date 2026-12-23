"""
Reads the CSV logs written by main.py (log_control_on_estimate.csv,
log_control_on_truth.csv) and does all the true-vs-estimated attitude/control
analysis and plotting. Kept separate from main.py so main.py's only job is to
run the simulation loop and write data.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from main import MRP2DCM, mrp_to_quat_scalarLast
from mekf_vs_ekf import angle_between_deg, quat_mul, quat_inv
from config import INIT, SUN_MODE, NADIR_MODE, COMMS_MODE

MODE_LABELS = {0: "INIT", 1: "SUN_MODE", 2: "NADIR_MODE", 3: "COMMS_MODE"}


def plot_run_diagnostics(hist, label):
    """Per-run diagnostic plots (one set per control-on-TRUTH / control-on-ESTIMATE
    run) -- restored from the block that used to live inside run_simulation()'s own
    PLOT_OFFLINE section before main.py was split into sim-loop-only + this script."""
    t = hist['time']
    attitudeError_DCM = np.array([MRP2DCM(e) for e in hist['attitudeError']])

    plt.figure(figsize=(10, 5))
    plt.subplot(2, 1, 1)
    plt.plot(t, np.linalg.norm(hist['attitudeError'], axis=1))
    plt.title("MRP Norm over Time [%s]" % label)
    plt.ylabel("||sigma||")
    plt.grid(True)
    plt.subplot(2, 1, 2)
    plt.plot(t, [np.trace(C) for C in attitudeError_DCM])
    plt.title("Trace of Error DCM over Time [%s]" % label)
    plt.xlabel("Time [s]")
    plt.ylabel("trace(R_ref^T R_meas)")
    plt.grid(True)
    plt.tight_layout()

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    pos_array = hist['inertialPosLEO']
    ax.plot(pos_array[:, 0], pos_array[:, 1], pos_array[:, 2], 'b', label='Orbit')
    ax.scatter([0], [0], [0], color='red', s=80, label='Earth')
    ax.set_xlabel('X (km)'); ax.set_ylabel('Y (km)'); ax.set_zlabel('Z (km)')
    ax.set_title('3D Orbit Visualization [%s]' % label)
    ax.legend(); ax.grid(True); ax.set_box_aspect([1, 1, 1])

    plt.figure(figsize=(10, 6))
    plt.subplot(2, 1, 1)
    plt.plot(t, hist['true_sigma'])
    plt.title("MRP Attitude sigma_BN vs Time [%s]" % label)
    plt.xlabel("Time (s)"); plt.ylabel("sigma"); plt.legend(['s1', 's2', 's3'])
    plt.subplot(2, 1, 2)
    plt.plot(t, hist['true_w'])
    plt.title("Angular Rate omega_BN vs Time [%s]" % label)
    plt.xlabel("Time (s)"); plt.ylabel("omega (rad/s)"); plt.legend(['w1', 'w2', 'w3'])
    plt.tight_layout()

    plt.figure(figsize=(10, 6))
    plt.subplot(2, 1, 1)
    plt.plot(t, hist['attitudeError'])
    plt.title("MRP sigma_BR Error vs Time [%s]" % label)
    plt.xlabel("Time (s)"); plt.ylabel("sigma"); plt.legend(['s1', 's2', 's3'])
    plt.subplot(2, 1, 2)
    plt.plot(t, hist['angularVelError'])
    plt.title("Angular Rate Error omega_BR vs Time [%s]" % label)
    plt.xlabel("Time (s)"); plt.ylabel("omega (rad/s)"); plt.legend(['w1', 'w2', 'w3'])
    plt.tight_layout()

    plt.figure()
    plt.plot(t, hist['mode'], drawstyle='steps-post')
    plt.title("Vehicle Mode History vs Time [%s]" % label)
    plt.xlabel("Time (s)"); plt.ylabel("Mode"); plt.grid(True)
    plt.yticks([INIT, SUN_MODE, NADIR_MODE, COMMS_MODE], ["INIT", "SUN_MODE", "NADIR_MODE", "COMMS_MODE"])

    plt.figure(figsize=(8, 4))
    plt.plot(t, hist['control'])
    plt.title("Control Torque over Time [%s]" % label)
    plt.xlabel("Time (s)"); plt.ylabel("Torque (N.m)"); plt.legend(['t1', 't2', 't3'])
    plt.tight_layout()

    plt.figure(figsize=(10, 6))
    plt.subplot(2, 1, 1)
    plt.plot(t, hist['true_sigma'], '-', label=['s1 true', 's2 true', 's3 true'])
    plt.gca().set_prop_cycle(None)
    plt.plot(t, hist['est_sigma'], '--', label=['s1 est', 's2 est', 's3 est'])
    plt.title("MEKF Estimated vs True MRP Attitude [%s]" % label)
    plt.xlabel("Time (s)"); plt.ylabel("sigma"); plt.legend()
    plt.subplot(2, 1, 2)
    plt.plot(t, hist['true_w'], '-', label=['w1 true', 'w2 true', 'w3 true'])
    plt.gca().set_prop_cycle(None)
    plt.plot(t, hist['est_w'], '--', label=['w1 est', 'w2 est', 'w3 est'])
    plt.title("MEKF Estimated vs True Angular Rate [%s]" % label)
    plt.xlabel("Time (s)"); plt.ylabel("omega (rad/s)"); plt.legend()
    plt.tight_layout()


def load_log(path):
    df = pd.read_csv(path)
    n = len(df)
    hist = {'time': df['time'].values, 'mode': df['mode'].values.astype(int)}
    for name in ['true_sigma', 'true_w', 'est_sigma', 'est_w', 'attitudeError',
                 'angularVelError', 'control', 'v_N', 'v_B', 'inertialPosLEO']:
        hist[name] = df[['%s_%d' % (name, i) for i in range(3)]].values
    hist['reference_DCM'] = df[['reference_DCM_%d' % i for i in range(9)]].values.reshape(n, 3, 3)
    return hist


def dcm_angle_deg(C1, C2):
    """Rotation angle (deg) between two DCMs via trace(C1 @ C2.T) = 1 + 2*cos(theta).
    Built from DCMs directly -- no quaternion sign ambiguity, no MRP shadow-set
    singularity -- so this is a second, independent coordinate-free check against
    angle_between_deg()."""
    C_rel = C1 @ C2.T
    cos_theta = np.clip((np.trace(C_rel) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


def quat_identity_error_deg(q_est, q_true):
    """Error quaternion de = q_est (x) q_true^-1. If q_est == q_true (up to the
    double-cover sign), de's vector part is ~0 and |de_w| ~1 -- i.e. de is the
    identity (0,0,0,+-1), scalar-last. Returns (angle_deg, vector_part_norm)."""
    de = quat_mul(q_est, quat_inv(q_true))
    angle_deg = np.degrees(2.0 * np.arccos(np.clip(np.abs(de[3]), 0.0, 1.0)))
    return angle_deg, np.linalg.norm(de[:3])


def main():
    hist_est = load_log("log_control_on_estimate.csv")
    hist_true = load_log("log_control_on_truth.csv")

    max_sigma_diff = np.max(np.abs(hist_est['true_sigma'] - hist_est['est_sigma']))

    q_true_hist = [mrp_to_quat_scalarLast(s) for s in hist_est['true_sigma']]
    q_est_hist = [mrp_to_quat_scalarLast(s) for s in hist_est['est_sigma']]

    angle_err_deg = np.array([angle_between_deg(t, e) for t, e in zip(q_true_hist, q_est_hist)])
    dcm_angle_err_deg = np.array([
        dcm_angle_deg(MRP2DCM(s_t), MRP2DCM(s_e))
        for s_t, s_e in zip(hist_est['true_sigma'], hist_est['est_sigma'])
    ])
    quat_err = [quat_identity_error_deg(e, t) for e, t in zip(q_est_hist, q_true_hist)]
    quat_err_angle_deg = np.array([a for a, _ in quat_err])
    quat_err_vecnorm = np.array([v for _, v in quat_err])

    print("\n--- MEKF integration validation ---")
    print("max |true_sigma - est_sigma| (raw MRP components): %.3e" % max_sigma_diff)
    print("quaternion dot-product angle error:   max %.3e deg | mean %.3e deg" %
          (np.max(angle_err_deg), np.mean(angle_err_deg)))
    print("DCM trace angle error:                max %.3e deg | mean %.3e deg" %
          (np.max(dcm_angle_err_deg), np.mean(dcm_angle_err_deg)))
    print("quat_mul(est, inv(true)) angle error: max %.3e deg | mean %.3e deg" %
          (np.max(quat_err_angle_deg), np.mean(quat_err_angle_deg)))
    print("quat_mul(est, inv(true)) vector-part norm (0 if identical attitude): max %.3e | mean %.3e" %
          (np.max(quat_err_vecnorm), np.mean(quat_err_vecnorm)))

    for label, hist in [('control on TRUTH', hist_true), ('control on ESTIMATE', hist_est)]:
        u_norm = np.linalg.norm(hist['control'], axis=1)
        print("control effort ||u|| [%s]: max %.3e | min %.3e | mean %.3e" %
              (label, np.max(u_norm), np.min(u_norm), np.mean(u_norm)))

    # Per-run diagnostics (7 figures each, restored from the original run_simulation
    # plotting block) -- one set for control-on-TRUTH, one for control-on-ESTIMATE.
    plot_run_diagnostics(hist_true, "control on TRUTH")
    plot_run_diagnostics(hist_est, "control on ESTIMATE")

    # Plot 1: attitude error norm + control torque norm, true vs estimate
    plt.figure(figsize=(10, 6))
    plt.subplot(2, 1, 1)
    plt.plot(hist_true['time'], np.linalg.norm(hist_true['attitudeError'], axis=1), label='control on TRUTH')
    plt.plot(hist_est['time'], np.linalg.norm(hist_est['attitudeError'], axis=1), '--', label='control on ESTIMATE')
    plt.title("Attitude error norm ||sigma_BR|| -- control on true vs. estimated state")
    plt.xlabel("Time (s)"); plt.ylabel("||sigma||"); plt.legend(); plt.grid(True)
    plt.subplot(2, 1, 2)
    plt.plot(hist_true['time'], np.linalg.norm(hist_true['control'], axis=1), label='control on TRUTH')
    plt.plot(hist_est['time'], np.linalg.norm(hist_est['control'], axis=1), '--', label='control on ESTIMATE')
    plt.title("Control torque norm -- control on true vs. estimated state")
    plt.xlabel("Time (s)"); plt.ylabel("||u|| (N.m)"); plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.savefig("mekf_noise_attitude_control_comparison.png", dpi=120)

    # Plot 2: physical pointing performance, trace(C_BR) using the TRUE attitude
    trace_BR_true = np.array([
        np.trace(MRP2DCM(s) @ C_ref.T)
        for s, C_ref in zip(hist_true['true_sigma'], hist_true['reference_DCM'])
    ])
    trace_BR_est = np.array([
        np.trace(MRP2DCM(s) @ C_ref.T)
        for s, C_ref in zip(hist_est['true_sigma'], hist_est['reference_DCM'])
    ])
    plt.figure(figsize=(10, 4))
    plt.plot(hist_true['time'], trace_BR_true, label='control on TRUTH')
    plt.plot(hist_est['time'], trace_BR_est, '--', label='control on ESTIMATE')
    plt.axhline(3.0, color='k', linewidth=0.8, linestyle=':', label='trace=3 (perfect alignment)')
    plt.title("trace(C_body @ C_ref^T) -- TRUE physical body-to-reference alignment")
    plt.xlabel("Time (s)"); plt.ylabel("trace(C_BR)"); plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.savefig("mekf_trace_BR_physical_alignment.png", dpi=120)

    # Plot 3: correlation check -- angle error vs control torque vs mission mode
    t = hist_est['time']
    mode_hist = hist_est['mode']
    u_norm = np.linalg.norm(hist_est['control'], axis=1)

    fig, ax1 = plt.subplots(figsize=(12, 5))
    change_idx = np.where(np.diff(mode_hist) != 0)[0] + 1
    seg_starts = np.concatenate(([0], change_idx))
    seg_ends = np.concatenate((change_idx, [len(mode_hist)]))
    for s, e in zip(seg_starts, seg_ends):
        m = mode_hist[s]
        ax1.axvspan(t[s], t[min(e, len(t) - 1)], color='grey', alpha=0.08 + 0.10 * m)
        ax1.text((t[s] + t[min(e, len(t) - 1)]) / 2, 0.95 * np.max(angle_err_deg),
                 MODE_LABELS.get(m, str(m)), ha='center', fontsize=8, color='dimgray')

    ax1.plot(t, angle_err_deg, color='C0', label='quaternion angle error (deg)')
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("angle error (deg)", color='C0')
    ax1.tick_params(axis='y', labelcolor='C0')
    ax1.grid(True)

    ax2 = ax1.twinx()
    ax2.plot(t, u_norm, color='C3', alpha=0.6, label='||control torque|| (N.m)')
    ax2.set_ylabel("||u|| (N.m)", color='C3')
    ax2.tick_params(axis='y', labelcolor='C3')

    ax1.set_title("True-vs-estimated attitude error vs. control torque and mission mode")
    fig.tight_layout()
    fig.savefig("mekf_error_vs_control_mode_correlation.png", dpi=130)

    plt.show()


if __name__ == "__main__":
    main()
