"""
Autocorrelation of the actual NOISE/DISTURBANCE SOURCES used throughout this project's
failure-mode tests -- isolated from the filter entirely, same spirit as
white_noise_plot.py (generate a signal/error in isolation, autocorrelate the error
alone), just applied to this project's own injected signals instead of a toy example.

This is deliberately NOT run through any MEKF. Autocorrelating a post-filter residual
(what an earlier, wrong attempt in this project did) mixes the source's own statistics
with however the filter's feedback loop reacted to it -- a confound. This script
answers a narrower, cleaner question: are the error SOURCES themselves white or
correlated, full stop, independent of any filter's ability to track or absorb them.

Five signals checked, each sampled on its OWN natural timescale (not the filter's
correction dt=5s, which is irrelevant here since no filter is involved):
  1. Gyro angle random walk noise (sigma_g draws) -- sanity check, should be white
     by construction (independent rng.normal() calls every sample).
  2. Magnetometer measurement noise (sigma_mag draws) -- same sanity check.
  3. TMI disturbance (magnetometer_tmi_disturbance_test.py's tmi_disturbance()) --
     a continuous, genuinely periodic signal (31 rpm spin). Expect periodic bumps in
     the autocorrelation at multiples of the spin period (~1.935s), not white.
  4. MTB contamination pulse (magnetometer_mtb_contamination_test.py's
     mtb_disturbance()) -- a single boxcar pulse, NOT periodic. Expect one wide central
     bump (width ~ the pulse duration), decaying to ~0 outside it -- structured, but
     not repeating.
  5. Sun sensor FOV-edge glint pulse (sun_sensor_fov_edge_glint_test.py's
     glint_disturbance()) -- same shape as MTB: a single boxcar pulse, one bump.

Autocorrelation convention matches white_noise_plot.py: np.correlate(..., mode='full'),
keep non-negative lags, normalize by the lag-0 value.
"""
import numpy as np
import matplotlib.pyplot as plt

DEG = np.pi / 180.0


def autocorr(x):
    x = x - np.mean(x)
    ac = np.correlate(x, x, mode='full')
    ac = ac[len(ac) // 2:]
    ac /= ac[0]
    return ac


# ----------------------------------------------------------------------------
# 1-2. Sanity checks: the actual rng-drawn noise used in these tests should be white
# by construction -- confirms the method agrees with the known-white case before
# trusting it on the deterministic disturbances below.
# ----------------------------------------------------------------------------
rng = np.random.default_rng(0)
dt_noise = 5.0
n_noise = 2000

sigma_g = 1e-3
gyro_noise = rng.normal(0.0, sigma_g / np.sqrt(dt_noise), n_noise)

sigma_mag = 0.5 * DEG
mag_noise = rng.normal(0.0, sigma_mag, n_noise)

# ----------------------------------------------------------------------------
# 3. TMI disturbance -- continuous periodic signal, sampled finely (not at the
# filter's dt=5s) to actually resolve its 31 rpm (~1.935s period) rotation.
# ----------------------------------------------------------------------------
def tmi_disturbance_b2(t, delta_B=520.0, spin_rpm=31.0):
    omega = 2 * np.pi * spin_rpm / 60.0
    return delta_B * np.cos(omega * t)

TMI_PERIOD = 60.0 / 31.0  # ~1.935s
dt_tmi = 0.02  # s -- fine enough to resolve the ~1.935s period well
t_tmi = np.arange(0.0, 50 * TMI_PERIOD, dt_tmi)
tmi_signal = tmi_disturbance_b2(t_tmi)

# ----------------------------------------------------------------------------
# 4. MTB contamination pulse -- single boxcar, not periodic.
# ----------------------------------------------------------------------------
def mtb_disturbance_mag(t, pulse_start, pulse_duration, delta_B=2500.0):
    return delta_B if (pulse_start <= t < pulse_start + pulse_duration) else 0.0

MTB_PULSE_START = 60.0
MTB_PULSE_DURATION = 30.0
dt_mtb = 0.1
t_mtb = np.arange(0.0, 150.0, dt_mtb)
mtb_signal = np.array([mtb_disturbance_mag(t, MTB_PULSE_START, MTB_PULSE_DURATION) for t in t_mtb])

# ----------------------------------------------------------------------------
# 5. Sun sensor glint pulse -- same shape as MTB, shorter duration.
# ----------------------------------------------------------------------------
GLINT_PULSE_START = 20.0
GLINT_PULSE_DURATION = 10.0
dt_glint = 0.05
t_glint = np.arange(0.0, 60.0, dt_glint)
glint_signal = np.array([mtb_disturbance_mag(t, GLINT_PULSE_START, GLINT_PULSE_DURATION, delta_B=1.5)
                          for t in t_glint])

# ----------------------------------------------------------------------------
# Plot all five autocorrelations
# ----------------------------------------------------------------------------
fig, axes = plt.subplots(5, 1, figsize=(9, 18))

ac_gyro = autocorr(gyro_noise)
axes[0].plot(ac_gyro, marker='o', ms=2, color='tab:blue')
axes[0].set_title("Gyro noise (sigma_g draws) -- sanity check, expect white (~0 beyond lag 0)")
axes[0].set_xlabel("Lag (samples, dt=%.1fs)" % dt_noise)
axes[0].set_ylabel("Autocorrelation")
axes[0].grid(True)

ac_mag = autocorr(mag_noise)
axes[1].plot(ac_mag, marker='o', ms=2, color='tab:blue')
axes[1].set_title("Magnetometer measurement noise (sigma_mag draws) -- sanity check, expect white")
axes[1].set_xlabel("Lag (samples, dt=%.1fs)" % dt_noise)
axes[1].set_ylabel("Autocorrelation")
axes[1].grid(True)

ac_tmi = autocorr(tmi_signal)
lags_tmi = np.arange(len(ac_tmi)) * dt_tmi
axes[2].plot(lags_tmi, ac_tmi, color='tab:red')
for n in range(1, 6):
    axes[2].axvline(n * TMI_PERIOD, color='gray', ls='--', lw=0.7)
axes[2].set_xlim(0, 10)
axes[2].set_title("TMI disturbance source -- expect periodic bumps at multiples of %.3fs" % TMI_PERIOD)
axes[2].set_xlabel("Lag (s)")
axes[2].set_ylabel("Autocorrelation")
axes[2].grid(True)

ac_mtb = autocorr(mtb_signal)
lags_mtb = np.arange(len(ac_mtb)) * dt_mtb
axes[3].plot(lags_mtb, ac_mtb, color='tab:orange')
axes[3].axvline(MTB_PULSE_DURATION, color='gray', ls='--', lw=0.7, label='pulse duration')
axes[3].set_title("MTB contamination pulse -- expect one wide bump (width ~ pulse duration), not periodic")
axes[3].set_xlabel("Lag (s)")
axes[3].set_ylabel("Autocorrelation")
axes[3].legend()
axes[3].grid(True)

ac_glint = autocorr(glint_signal)
lags_glint = np.arange(len(ac_glint)) * dt_glint
axes[4].plot(lags_glint, ac_glint, color='tab:green')
axes[4].axvline(GLINT_PULSE_DURATION, color='gray', ls='--', lw=0.7, label='pulse duration')
axes[4].set_title("Sun sensor glint pulse -- same shape as MTB, shorter duration")
axes[4].set_xlabel("Lag (s)")
axes[4].set_ylabel("Autocorrelation")
axes[4].legend()
axes[4].grid(True)

plt.tight_layout()
plt.show()

print("Gyro noise:  rho(lag=1..5) =", np.round(ac_gyro[1:6], 4), " (expect ~0, white)")
print("Mag noise:   rho(lag=1..5) =", np.round(ac_mag[1:6], 4), " (expect ~0, white)")

# Search a window straddling one full period (0.7T-1.3T), NOT starting from lag=1 --
# a sinusoid's autocorrelation decays slowly near lag=0 (it's itself a cosine with the
# same period), so an unbounded argmax from lag=1 just finds the trivial point right
# next to the lag-0 peak, not the real secondary peak one period away.
search_lo = int(0.7 * TMI_PERIOD / dt_tmi)
search_hi = int(1.3 * TMI_PERIOD / dt_tmi)
peak_lag_idx = np.argmax(ac_tmi[search_lo:search_hi]) + search_lo
print("\nTMI disturbance: first secondary peak at lag=%.3fs (expect ~%.3fs, one period)" %
      (peak_lag_idx * dt_tmi, TMI_PERIOD))
print("TMI rho at that peak: %.4f (near 1.0 confirms strong periodicity, NOT white)" % ac_tmi[peak_lag_idx])

half_idx = np.argmin(np.abs(ac_mtb - 0.5))
print("\nMTB pulse: autocorrelation drops to 0.5 at lag=%.2fs (pulse duration=%.0fs)" %
      (half_idx * dt_mtb, MTB_PULSE_DURATION))

half_idx_g = np.argmin(np.abs(ac_glint - 0.5))
print("Glint pulse: autocorrelation drops to 0.5 at lag=%.2fs (pulse duration=%.0fs)" %
      (half_idx_g * dt_glint, GLINT_PULSE_DURATION))


# ----------------------------------------------------------------------------
# Mean/std diagnostic -- per the design-notes discussion, a single autocorrelation
# value at lag=dt is NOT a reliable bias-vs-variance predictor (checked: TMI's source
# has rho=-0.82 at lag=5s, strongly non-zero, yet behaves as VARIANCE once filtered).
# The test that actually predicts it: sample the source at the filter's real dt, over
# the real run length, and look at the RUNNING (cumulative) mean -- same style as the
# autocorrelation-vs-lag plots above, but x-axis is elapsed samples instead of lag.
# Converges to ~0 -> variance; converges to a nonzero plateau -> bias.
# ----------------------------------------------------------------------------
from config import mu, r_LEO

dt_filter = 5.0
theta_dot = np.sqrt(mu / r_LEO**3)
period = 2 * np.pi / theta_dot
n_steps = int(2 * period / dt_filter)  # same as the actual 2-orbit MEKF test runs

def running_mean(x):
    return np.cumsum(x) / np.arange(1, len(x) + 1)

# TMI at the two dt's already discussed -- continuous disturbance, every sample "active".
t_tmi_default = np.arange(n_steps) * dt_filter
tmi_default_seq = tmi_disturbance_b2(t_tmi_default)
tmi_locked_seq = tmi_disturbance_b2(np.arange(n_steps) * TMI_PERIOD)

# MTB and glint pulses, sampled at dt_filter over the SAME pulse timing/duration used in
# their actual tests (magnetometer_mtb_contamination_test.py / sun_sensor_fov_edge_glint_test.py),
# most of the run quiet (0) with one short active window -- shows the running mean step
# up during the pulse, then get diluted back toward 0 as the quiet tail accumulates.
MTB_REAL_PULSE_START = 0.6 * period
MTB_REAL_PULSE_DURATION = 30.0
t_mtb_seq = np.arange(n_steps) * dt_filter
mtb_seq = np.array([mtb_disturbance_mag(t, MTB_REAL_PULSE_START, MTB_REAL_PULSE_DURATION)
                     for t in t_mtb_seq])

GLINT_REAL_PULSE_START = 0.6 * period
GLINT_REAL_PULSE_DURATION = 10.0
glint_seq = np.array([mtb_disturbance_mag(t, GLINT_REAL_PULSE_START, GLINT_REAL_PULSE_DURATION, delta_B=1.5)
                       for t in t_mtb_seq])

signals = {
    'TMI, default dt=5s (variance)': tmi_default_seq,
    'TMI, phase-locked dt=1.935s (bias)': tmi_locked_seq,
    'MTB pulse, dt=5s over full run': mtb_seq,
    'Glint pulse, dt=5s over full run': glint_seq,
}

fig2, axes2 = plt.subplots(len(signals), 1, figsize=(9, 14))
colors = ['tab:red', 'tab:red', 'tab:orange', 'tab:green']
for ax, (name, seq), color in zip(axes2, signals.items(), colors):
    rm = running_mean(seq)
    t_axis = np.arange(len(seq)) * dt_filter
    ax.plot(t_axis, rm, color=color)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_title("%s -- running mean (final=%.2f, std=%.2f)" % (name, np.mean(seq), np.std(seq)))
    ax.set_ylabel("Running mean")
    ax.grid(True)
axes2[-1].set_xlabel("Elapsed time (s)")
plt.tight_layout()
plt.show()

print("\nMean/std diagnostic (sampled at the filter's own dt=%.1fs, over the real %d-step run):" %
      (dt_filter, n_steps))
for name, seq in signals.items():
    print("  %-38s mean=%9.3f  std=%8.3f  mean/std=%7.4f" %
          (name, np.mean(seq), np.std(seq), np.mean(seq) / np.std(seq) if np.std(seq) > 0 else float('inf')))


# ----------------------------------------------------------------------------
# Windowed mean/std -- the whole-run mean/std above dilutes a brief pulse against a
# long quiet baseline (e.g. glint: mean=0.001, std=0.045 -- looks "variance-like" purely
# because it's zero 99.8% of the run, not because it's actually noisy). Chopping the run
# into windows and computing mean/std PER WINDOW avoids that: a pulse shows up as one
# window at full amplitude with std~0 (bias, at full strength, no dilution) surrounded by
# windows that are exactly (0, 0) -- no cross-contamination between "on" and "off". A
# continuous/periodic signal like TMI instead shows a NONZERO mean in every window,
# oscillating window-to-window depending on which phase of the cycle each window samples.
# Window size = each pulse's own active duration (MTB=30s, glint=10s); TMI uses the same
# 30s window as MTB purely so the two are directly comparable side by side.
# ----------------------------------------------------------------------------
def windowed_stats(seq, dt, window_sec):
    win_samples = max(1, int(round(window_sec / dt)))
    n_windows = len(seq) // win_samples
    chunks = seq[:n_windows * win_samples].reshape(n_windows, win_samples)
    t_centers = (np.arange(n_windows) + 0.5) * win_samples * dt
    return t_centers, chunks.mean(axis=1), chunks.std(axis=1)

window_specs = {
    'TMI, default dt=5s': (tmi_default_seq, 30.0),
    'TMI, phase-locked dt=1.935s': (tmi_locked_seq, 30.0),
    'MTB pulse (window=pulse duration)': (mtb_seq, MTB_REAL_PULSE_DURATION),
    'Glint pulse (window=pulse duration)': (glint_seq, GLINT_REAL_PULSE_DURATION),
}

fig3, axes3 = plt.subplots(len(window_specs), 1, figsize=(9, 14))
for ax, (name, (seq, win_sec)), color in zip(axes3, window_specs.items(), colors):
    t_c, win_mean, win_std = windowed_stats(seq, dt_filter, win_sec)
    ax.errorbar(t_c, win_mean, yerr=win_std, fmt='o-', color=color, ms=3, capsize=2)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_title("%s -- per-window mean +/- std (window=%.0fs)" % (name, win_sec))
    ax.set_ylabel("Window mean")
    ax.grid(True)
axes3[-1].set_xlabel("Elapsed time (s)")
plt.tight_layout()
plt.show()

print("\nWindowed mean/std diagnostic (per-window, NOT diluted against the whole run):")
for name, (seq, win_sec) in window_specs.items():
    t_c, win_mean, win_std = windowed_stats(seq, dt_filter, win_sec)
    peak = np.argmax(np.abs(win_mean))
    print("  %-38s %d windows -- most active window: mean=%9.3f std=%7.3f (t=%.0fs); "
          "all other windows mean range [%.3f, %.3f]" %
          (name, len(win_mean), win_mean[peak], win_std[peak], t_c[peak],
           np.delete(win_mean, peak).min() if len(win_mean) > 1 else 0.0,
           np.delete(win_mean, peak).max() if len(win_mean) > 1 else 0.0))


# ----------------------------------------------------------------------------
# Bias vs. variance vs. BOTH classification, per window -- a bare (mean, std) pair
# doesn't say which regime a window is in; the two numbers have to be compared to each
# other. ratio = |mean| / std within that same window:
#   ratio >= BIAS_THRESH  -> bias-dominated   (consistent offset, little scatter)
#   ratio <= VAR_THRESH   -> variance-dominated (scatter swamps any net offset)
#   otherwise             -> BOTH             (a real offset riding on real noise)
# std == 0 (a perfectly clean on/off pulse, no measurement noise mixed in) is bias by
# definition whenever the mean is nonzero.
# ----------------------------------------------------------------------------
BIAS_THRESH = 2.0
VAR_THRESH = 0.5

def classify(mean, std):
    if std == 0.0:
        return 'BIAS' if mean != 0.0 else 'NONE'
    ratio = abs(mean) / std
    if ratio >= BIAS_THRESH:
        return 'BIAS'
    elif ratio <= VAR_THRESH:
        return 'VARIANCE'
    else:
        return 'BOTH'

fig4, axes4 = plt.subplots(len(window_specs), 1, figsize=(9, 14))
class_colors = {'BIAS': 'tab:red', 'VARIANCE': 'tab:blue', 'BOTH': 'tab:purple', 'NONE': 'lightgray'}
print("\nPer-window classification (ratio = |mean|/std, BIAS>=%.1f, VARIANCE<=%.1f, else BOTH):" %
      (BIAS_THRESH, VAR_THRESH))
for ax, (name, (seq, win_sec)) in zip(axes4, window_specs.items()):
    t_c, win_mean, win_std = windowed_stats(seq, dt_filter, win_sec)
    labels = [classify(m, s) for m, s in zip(win_mean, win_std)]
    ratios = np.array([abs(m) / s if s > 0 else np.inf for m, s in zip(win_mean, win_std)])
    bar_colors = [class_colors[lb] for lb in labels]
    ax.bar(t_c, np.clip(ratios, 0, 10), width=win_sec * 0.9, color=bar_colors)
    ax.axhline(BIAS_THRESH, color='tab:red', ls='--', lw=0.7, label='BIAS_THRESH')
    ax.axhline(VAR_THRESH, color='tab:blue', ls='--', lw=0.7, label='VAR_THRESH')
    ax.set_title("%s -- |mean|/std per window (clipped at 10; red=BIAS, blue=VARIANCE, purple=BOTH)" % name)
    ax.set_ylabel("|mean| / std")
    ax.legend(fontsize=7)
    ax.grid(True)

    from collections import Counter
    counts = Counter(labels)
    counts_str = ", ".join("%s=%d" % (k, v) for k, v in counts.items())
    print("  %-38s %s" % (name, counts_str))
axes4[-1].set_xlabel("Elapsed time (s)")
plt.tight_layout()
plt.show()
