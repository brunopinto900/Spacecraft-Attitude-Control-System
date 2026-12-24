# Attitude Estimation Design Notes

Design notes for the MEKF attitude-estimation sub-project — sensor suite, model-fidelity scope, and verified single-vector-sensor observability results. Kept separate from `README.md`.

## Model Fidelity

The orbit model is an idealized two-body circular Keplerian orbit: no J2 oblateness, drag, third-body effects, solar pressure, gravity-gradient torque, etc. This is not a numerical-integration error — the propagated angle `θ(t) = θ₀ + θ̇·t` is the exact solution for a constant-rate circular orbit — it's a scope limit of the orbit model itself, and one that no finite list of added perturbation terms actually closes: there is always some unmodeled effect left over (higher-order gravity harmonics, non-uniform atmospheric density, outgassing, attitude-dependent solar pressure, ...). Chasing propagation fidelity is a losing game.

That is precisely the reason attitude/orbit **estimation** exists as its own discipline rather than "simulate it well enough": a Kalman filter's process noise `Q` is the formal acknowledgment that propagation is wrong in ways that can't be enumerated, and the filter stays correct (or honestly uncertain) by continually correcting against sensor measurements rather than trusting propagation alone. This is also what actually happened on TRMM during its reboost — sensor data, not better orbital mechanics, is what kept attitude knowledge valid through an event the nominal model didn't capture.

**Scope assumption — orbit position is treated as known.** The Earth/nadir sensor's reference vector, `v_N_nadir(t) = -r̂(t)/|r̂(t)|`, is computed directly from the propagated orbit position, so any unmodeled orbit error (see above) feeds straight into the attitude estimate, not just into the orbit. A fully rigorous system would run a separate **orbit determination (OD)** estimator (e.g. GPS-fed, or ground-station ranging/Doppler) producing `r̂(t)` with its own uncertainty, feeding that into the attitude filter. This project assumes OD error is negligible relative to attitude-sensor error — a reasonable approximation in practice (GPS-based OD is typically meter-level, which at LEO altitude is an arcsecond-level nadir-direction error, versus arcminute-to-degree-level attitude sensor noise) — but it is an assumption, not something this model actually estimates.

## Onboard Sensors

Attitude estimation (MEKF) is being developed as a sub-project, with a general-purpose onboard sensor suite:

- **Gyroscope** — redundant 3-axis rate gyros; propagates attitude between updates and feeds the MEKF's process model.
- **Sun sensor** — fine sun-vector reference (used in Sun Mode).
- **Horizon/Earth sensor** — nadir reference for nadir-pointing operation (used in Nadir Mode).
- **Star tracker** — images star patterns, matches them against a catalog, and outputs a full attitude solution each frame (not a single vector, unlike the other sensors above). LEO-specific failure mode: dropout/blinding whenever the Sun or sunlit Earth falls inside the baffle's stray-light exclusion cone (faint starlight gets swamped or the detector saturates). Modeled in `mekf_star_tracker_test.py` as a fault-injection window (just skip the correction for a stretch, propagate on gyro alone), same spirit as the TRMM sun-interference scenario below.

  Mission-analysis note (geometry only, doesn't change the filter math): this is really two separate, generally non-overlapping exclusion cones — one centered on nadir (Earth-blocked, half-angle `arcsin(R_Earth / orbit_radius)`, bigger at lower altitudes) and one centered on the Sun line (Sun-blinded, roughly fixed angular size, largely altitude-independent). Since they're centered on different directions, there's almost always sky left over outside both, which is why real missions can run a star tracker continuously provided its boresight is mounted so neither cone sweeps across it. The test's dropout window is a simplified stand-in for whatever stretch of orbit this real geometry would actually block, not a model of the geometry itself.
- **Magnetometer** — backup vector reference, used when the primary attitude reference is degraded or unavailable. Motivation: both the Earth/horizon sensor and the star tracker share the same underlying failure driver (sunlight — limb-SNR loss for one, FOV blinding for the other), so a correlated event could plausibly degrade both at once (see the open question below). The magnetometer's failure geometry (Earth's magnetic field direction) is unrelated to sunlight entirely, so it's cheap redundancy against exactly that correlated case, not against any one sensor's dropout in isolation.

  Field model plan, staged by fidelity rather than picking one: start with a tilted-dipole approximation (Earth's field as a dipole tilted ~11° from the rotation axis) to get the magnetometer wired into the MEKF and tested quickly, then upgrade to the full **IGRF** model. IGRF needs latitude/longitude/altitude and the current date (its spherical-harmonic coefficients capture the field's secular drift, published in 5-year epochs), which means adding an ECI→ECEF rotation (tracking Earth's rotation/sidereal time, which this sim doesn't model at all yet) before a geodetic lookup is even possible, then rotating IGRF's local output back into the inertial frame for `v_N`. That's real added machinery, not a trivial swap — worth doing deliberately in two stages (ship the dipole, then add fidelity) rather than all at once.

  The dipole stage uses the tilted-dipole model of [2]: dipole moment `m` built from the IGRF Gauss coefficients `g⁰₁, g¹₁, h¹₁`, field `B(r) = [3(m·r)r − ‖r‖²m] / ‖r‖⁵`. `m`'s components come from an Earth-fixed (ECEF) geomagnetic survey, so strictly `m` rotates with Earth and would need an ECEF→ECI rotation (via sidereal time) at every instant to combine with `r`, which is naturally in ECI. [2]'s approximation (eq. D.7) skips that rotation entirely: since a near-Earth orbit's angular rate is about 15x Earth's rotation rate, `m`'s orientation is fixed once in ECI (its value at t=0) and used as-is for the whole sim — no ECI/ECEF conversion machinery needed for this stage at all. This is the same short-sim-duration approximation already used for the sun ephemeris above; the full IGRF stage is where that conversion actually has to be built.

TRIAD / Davenport's q-method (see `triad_and_davenport.py`) are used only for **initialization** — computing the initial attitude estimate `q0`/`sigma0` from two vector measurements before the MEKF starts recursive estimation.

This sensor suite runs across all four mission modes (INIT/SUN/NADIR/COMMS) in the simulation, which also lets it exercise the MEKF against varied attitudes and rates rather than a single nadir-only profile. The filter's sensor-selection logic is designed to fall back to a healthy vector sensor when the primary reference degrades or drops out — a general redundancy/failover capability, not tied to any specific mission.

Real-world motivation: this failover behavior is informed by the Tropical Rainfall Measuring Mission (TRMM) spacecraft, whose Earth Sensor Assembly experienced sun-interference-driven signal degradation during an orbit-raising maneuver, prompting a switch to a backup Kalman-filter-based attitude determination mode until the primary sensor recovered [1].

[1] Andrews, S. F., Bilanow, S., "Recent Flight Results of the TRMM Kalman Filter," NASA Goddard Space Flight Center / Science Applications International Corp. (NASA NTRS 20020087949). Local copy: `references/trmm_kalman_filter_flight_results.md` (gitignored).

[2] Crassidis, J. L., and Markley, F. L., *Fundamentals of Spacecraft Attitude Determination and Control*, Appendix D.1.1 ("Dipole Model"), eqs. D.3-D.9.

## Single-Vector Sensor Observability

A single vector measurement (`H = [v̂_B×]`, rank 2) can only constrain rotation about the two axes perpendicular to the measured direction; rotation about the measured direction itself is in `H`'s null space and is not directly observed. Three sensor tests (`mekf_sun_sensor_test.py`, `mekf_earth_sensor_test.py`, `mekf_earth_sensor_nadir_pointing_test.py`) explore what happens to that unobservable axis under different motion scenarios, with the same initial attitude error injected in each:

- **Sun sensor, static spacecraft**: the measured direction never changes, so the null-space axis never changes either — that axis's error is frozen forever (confirmed: stuck at -5.78° for the whole run).
- **Earth/nadir sensor, static spacecraft**: the spacecraft doesn't rotate, but nadir sweeps through different inertial directions as the orbit progresses, so the null-space axis itself rotates. Different corrections at different times end up covering all 3 axes (confirmed: initially-frozen axis converges to ~0° by the end of one orbit). No gyro/rotation coupling involved here — `w=0` throughout, propagation is the identity, convergence comes entirely from the reference vector moving.
- **Earth/nadir sensor, commanded nadir-pointing**: one body axis is locked onto nadir forever (`v̂_B` constant), so the null-space axis *never* changes — naively, that axis should stay unobservable forever, like the sun-sensor case. It doesn't: it drains to ~0° within ~10% of one orbit anyway.

**Why the nadir-pointing case converges despite a fixed null space.** Nadir-pointing requires the body to physically rotate (about the orbit-normal axis, not about the stuck axis), and that rotation mixes the stuck axis's error with an observable one between measurements — but the mechanism is more specific than "propagation moves the error." Checking the filter's covariance `P` directly: a pure rotation of an isotropic `P` leaves it exactly isotropic (no new correlation). The cross-correlation between the stuck axis and the observable axes is actually seeded by the **correction step itself** (the Joseph-form covariance update mixes states through the Kalman gain, even though `H` never senses the stuck axis directly) — propagation then redistributes that correlation each cycle, letting each correction drain a little more of it. So the stuck axis isn't recovered by rotation alone, or by correction alone, but by the two alternating: correction seeds a correlation, propagation spreads it, repeat.

This correlation-based recovery is a property of running a *recursive filter with memory* (a covariance `P` carried and updated across time) — it is not available to a memoryless point solver like TRIAD/Davenport, which requires two simultaneous non-parallel vectors to resolve all 3 attitude DOF and has no mechanism to let one measurement's information leak into an axis it doesn't directly see. With only one vector sensor and no second reference, TRIAD/Davenport would leave that axis permanently, structurally undetermined, with no possibility of indirect recovery.

Note also: the body frame being orthonormal (`b1 = b2 × b3`) is **not** the mechanism either, despite being tempting — any valid attitude estimate, right or wrong, is automatically orthonormal (rotations are a closed group), so orthonormality carries no information about which specific rotation is correct. If it were the mechanism, the stuck axis would converge *instantly*, in the same step as the other two; instead it visibly lags by many correction cycles, which is the direct evidence against this explanation and for the covariance-correlation one.

**Convergence rate, verified.** The indirect (correlation-leak) path is also markedly slower than direct observation, not just mechanistically different. b2/b3 (directly observable) collapse to <0.2° within the very first correction (~0.5% of the orbit). b1 (only indirectly observable, via `P`'s correlation) takes roughly **10x longer** to reach the same residual level (~5-10% of the orbit). This matches the mechanism: direct observation is a single hit, while the correlation-leak path needs several correct+predict cycles to seed and then redistribute the correlation before it pays off.

**Failure-mode consequence.** This directly explains the dropout test results (`mekf_earth_sensor_dropout_test.py`): with a static spacecraft (no axis structurally privileged), a sensor dropout lets all three axes drift by roughly similar, isotropic amounts. With commanded nadir-pointing, the dropout hits b1 far harder than b2/b3 — not because b1 grows faster from the noise itself (gyro noise is isotropic), but because b1 enters the dropout with *already much larger uncertainty* (its only correction path is the slow indirect one), so the same additive noise produces a much bigger realized excursion on the axis that was already less constrained. Losing the sensor doesn't just pause b1's correction like it pauses b2/b3's — it kills the only mechanism that was ever fixing b1 to begin with, while b2/b3 simply resume fully corrected the moment the sensor returns.

With the sun sensor, Earth/horizon sensor, and star tracker together — including their individual dropout failure modes (eclipse, Earth/Sun exclusion-cone blinding, Sun-interference-driven SNR loss) — the sensor suite has enough redundancy to estimate all three attitude axes even when any single sensor is temporarily unavailable, **provided those dropouts don't overlap**.

**Magnetometer, static spacecraft (`magnetometer_observability_test.py`)**: unlike the sun sensor (null axis frozen at n2 forever) or the Earth/nadir sensor (null axis sweeps, but confined to the orbital plane), the dipole field direction `v_N(t)` traces a genuinely 3D path — the dipole axis is tilted ~11° off Earth's rotation axis and isn't generally aligned with the orbital plane, so no single body axis stays "mostly aligned with `v_N`" for more than an instant. Confirmed: with the same 10° initial error used in the other single-sensor tests, **all three axes collapse together almost immediately** (sub-degree within the first correction, ~5s; at noise floor by 25% of the orbit) — no axis shows the sun-sensor's persistent freeze, even briefly. This is geometry-dependent, not a general property of magnetometers: if the orbit normal happened to be exactly parallel to the dipole axis, `v_N` would stay confined to a plane (degenerating to the nadir-sensor case) and one axis would lag. The tilted `k` used throughout these tests avoids that degenerate case.

Also plotted: the raw field vector `B_N(t)` (not just its direction) over one orbit. Two of the three inertial components look like distorted, asymmetric sinusoids at the orbital frequency; the third shows **two humps per orbit** rather than one. That's expected dipole physics, not noise: the field's `3(m·r̂)r̂` term is quadratic in the (once-per-orbit-rotating) position unit vector, so a component aligned-ish with the dipole axis gets a frequency-doubled modulation layered on top of the simple once-per-orbit rotation.

**Local (instant-by-instant) observability, magnetometer (`magnetometer_local_alignment_test.py`)**: averaged over an orbit no axis is privileged, but at any given *instant* `H = [v̂_B×]` still has the usual rank-2 null space — it's just that which body axis sits in it keeps changing as `v_N(t)` sweeps. Tested directly: static spacecraft, realistic (nonzero) gyro + magnetometer noise, continuous correction over 2 orbits, tracking each axis's own uncertainty `sqrt(P_ii)` against how closely `v_N`'s own component along that axis approaches ±1 (i.e. how close that body axis currently is to the measured field direction). Confirmed: each axis's `sqrt(P_ii)` rises and falls in lock-step with its own `|v_N_i(t)|` — a local maximum in `|v_N_i|` (that axis momentarily near-parallel to the field, hence least sensitive to `H`) lines up with a local maximum in that axis's uncertainty, and `sqrt(P_ii)` is smallest when `|v_N_i|` crosses near zero (that axis near-orthogonal to the field, hence best observed). E.g. b1's component peaks at `v_N_1≈0.74` twice per orbit, where `sqrt(P_11)` bumps up to roughly +90% over its orbit-median baseline; b3 hits exact alignment (`v_N_3=1.0`) twice per orbit, where `sqrt(P_33)` peaks ~25-30% over baseline. So the magnetometer's instantaneous single-vector null space behaves exactly like the other single-vector sensors' — it's only the *orbit-averaged* picture that looks different, because (unlike the sun sensor's fixed null axis, or the nadir sensor's in-plane-only sweep) the magnetometer's null direction visits all three body axes over the course of an orbit instead of being confined to one axis or one plane.

**Magnetometer, uncorrected calibration bias (`magnetometer_bias_test.py`)** — a bad sensor alignment/calibration matrix doesn't make the magnetometer unavailable like the dropout failure modes above; it's used every step, just silently wrong. This mirrors a real, documented failure: TRMM's onboard flight software wrongly assumed its TAM-to-body alignment matrix was orthogonal (`transpose = inverse`), which wasn't true once ground calibration folded in real scale factors and misalignments — feeding systematically biased attitude updates into the backup Kalman filter for roughly three months (Aug-Nov 2001) until the bug was found and a corrected alignment table was uplinked on Nov. 28, 2001 [1, pp. 5-6]. After the fix, mean TAM residuals dropped to one-fifth to one-thirtieth of their pre-fix values ([1, p. 6, Table 1]), and the Kalman filter's attitude corrections during eclipse shrank sharply, especially on the Y axis ([1, p. 6-7, Fig. 6]).

Modeled here as an exact fixed rotation of `v_B` (via `delta_q`/`A_of_q`, not an additive-vector-plus-renormalize approximation — a misalignment *is* physically a small fixed rotation between the sensor frame and the body frame it's assumed to share) by `0.5°` about the same `(1,1,1)/√3` axis convention used for this project's initial-error injections — `0.5°` being the actual H-matrix alignment error magnitude quoted for TRMM's uncorrected TAM bug [1, p. 6], not an arbitrary pick. Run side-by-side against an identically-noised, correctly-calibrated MEKF (same gyro and measurement noise draws fed to both, so only the bias differs). Subtracting the two filters' errors isolates the bias's effect from their shared noise-driven wander: the difference settles into a small, nearly constant, strictly one-sided offset of about `-0.29°` on all three axes (the symmetric bias axis splits evenly once settled), clearly separated from the noise floor — confirming the filter converges to a plausible-looking but wrong steady state it has no internal way to flag, the same failure signature described in the real TRMM case. Note the steady-state offset is noticeably *smaller* than the injected `0.5°` itself: `H`'s null space discards whatever part of the rotation happens to lie along the current measured direction, and the Kalman gain further scales down whatever part does get through.

**Magnetometer, ephemeris/position error (`magnetometer_ephemeris_error_test.py`)** — tests what happens when the onboard position estimate feeding the reference vector `v_N` is wrong (the paper's own documented failure mode, including its 50 km along-track consistency-check threshold [1, p. 5] and its direct statement that "the magnetic field model is calculated for the wrong orbit position" [1, p. 8]), while the sensor itself still measures the true field at the true location. Hypothesis going in: since a position error's effect on `v_N`'s direction depends on the local field geometry (unlike the calibration-bias test's rotation, which is fixed in body frame), it should average toward zero over an orbit — showing up as increased error *variance* rather than a steady *bias*.

Verified result: the opposite. With the same noise (`σ_g=1e-3 rad/√s`, `σ_mag=0.5°`) and a 50 km along-track offset, the nav-error filter settles to a nearly flat offset of `(b1≈-0.35°, b2≈-0.06°, b3≈-0.78°)` relative to the correctly-positioned filter, with tiny scatter (std ≈0.01°) — essentially as systematic as the calibration-bias test, not noise-like at all. `sqrt(P_ii)` came out *identical* between the two filters — the position error degrades actual accuracy without the filter's own reported uncertainty ever reflecting it, since `P` only depends on the assumed noise model, not on the (unknown-to-the-filter) wrongness of its reference vector.

The hypothesis was checked directly, not just accepted or rejected by the filter result alone: the raw geometric angle between `v_N_true(t)` and `v_N_est(t)`, computed with no filter involved, genuinely *is* time-varying and flips sign on two of three axes over the orbit — matching the original "should average out" intuition for the input disturbance itself. Yet the filter's output stays one-signed throughout, and doesn't even match the raw disturbance's own orbit-average in sign or magnitude. So the filter is not simply tracking (or averaging) its instantaneous input.

**General insight.** Reasoning about an error source from its statistics/kinematics alone (is the raw disturbance zero-mean? does it look noise-like?) is reasoning about the *input* to the filter, not its *output* — the MEKF is a recursive dynamical system whose steady-state response to a time-varying forcing depends on the full history of its gain and covariance evolution, not just the forcing's instantaneous value or plain time-average. More fundamentally, what actually separates "this becomes a bias" from "this averages out" isn't whether the instantaneous disturbance direction varies — it's whether the underlying *error source itself* is random (independently redrawn each step, like sensor noise — genuinely averages toward zero) or deterministic and repeating (like a fixed wrong position offset, which recurs identically at the same orbital phase every single orbit — the filter sees the exact same distorted forcing every cycle, so whatever its dynamics lock onto, they lock onto consistently, rather than ever cancelling out). A wrong orbit position is exactly this latter kind — systematic and repeating, not random — which is why it manifests as a bias despite the raw per-instant disturbance not being constant.

Open thread, not yet verified: the likely mechanism is that the Kalman gain `K` (a function of the same rotating reference-vector geometry that produces the disturbance) is correlated with the disturbance, so the steady-state bias is a gain-*weighted* average, not a plain time-average — which would also explain the sign/magnitude mismatch against the raw orbit-average. Flagged as a hypothesis, not confirmed.

**Generalizes as a mechanism, not as a formula.** The *mechanism* here (a deterministic, orbit-repeating error source produces a bias, not variance, regardless of whether the instantaneous disturbance itself looks zero-mean) is a general, reusable insight. Its exact *magnitude and sign* for any specific case is not — the dipole tilt, orbit inclination, orbit-normal orientation, and offset direction/size all interact nonlinearly through both the field model and the filter's own gain dynamics, so a different altitude, inclination, or offset could plausibly flip signs or change magnitudes entirely. There's no expectation of a single closed-form result covering all combinations; this is a case that's only honestly knowable by running the specific scenario numerically, not by deriving it in closed form — recognizing *when* a problem is in that category (rather than forcing a clean formula onto it) is itself part of the point.

**Possible fixes (future work, not implemented).** Three options, in order of how much they actually fix the root cause vs. just mitigate its effect:

1. **Better orbit determination** — the real fix, reduces the position error at its source (e.g. GPS-based OD, meter-level accuracy), making this failure mode negligible. Matches what TRMM actually did operationally (switching to twice-daily uploads, adding a drag correction factor, improved burn modeling [1, p. 7]). Out of this project's current scope (see the OD scope assumption above) but the obvious long-term answer.
2. **Inflate the measurement covariance `R`** to reflect known ephemeris staleness — e.g. `R_effective(t) = R_sensor + (growth_rate · Δt)² · sensitivity²`, where `sensitivity = ∂v_B/∂r` and `Δt` is time since the last position update, growing `R` to reflect a position-error contribution that worsens with staleness (matching the along-track error growth behavior in the paper's Fig. 8). Important caveat: **this only attenuates the bias, it does not remove it** — the Kalman gain `K = PHᵀ(HPHᵀ+R)⁻¹` shrinks as `R` grows, so the filter trusts the biased measurement less and a smaller fraction of the bias leaks into the attitude estimate, but it never reaches exactly zero unless `R` grows large enough to effectively ignore the sensor. Cheap (no new sensors/states needed), but a mitigation, not a cure.
3. **Cross-check against an independent sensor** (sun sensor, star tracker) — a position-driven magnetometer bias and, e.g., a sun-sensor measurement don't share the same error source, so persistent disagreement between them is detectable via a standard outlier/majority-style fault check (if several independent measurements agree closely and one disagrees sharply, flag or down-weight the outlier rather than blending it in) — the same idea proposed for the calibration-bias failure mode. TRMM's own FDC did a version of this (per-sensor residual-tolerance rejection against the filter's own prediction), though with only two independent sensor types rather than a 3-way vote.
4. **Joint orbit+attitude estimation** — the most rigorous option, same philosophy as the existing gyro-bias states (`[δθ, Δb]`) extended with a third block `δr` for position error: `x = [δθ, Δb, δr]`. Needs (a) a process model for `δr` (not pure random walk — orbit error grows with a structured rate between uploads, as in the paper's Fig. 8), and (b) an extended `H` with a new column `∂v̂_B/∂δr` — the sensitivity of the predicted measurement to a small position error (the field's local gradient projected into the measurement, for the magnetometer; a simpler geometric term for the Earth sensor). With that, the filter apportions each measurement residual between "my attitude is off" and "my position is off" automatically, the same way it already apportions residuals between attitude and gyro bias. Effectively a lightweight, attitude-filter-embedded stand-in for a full separate OD estimator — real missions sometimes do exactly this rather than running two fully separate filters. The only new work needed is deriving `∂v̂_B/∂δr` per sensor, not a new architecture.

Explicitly **not** a fix here either (same reasoning as the TMI disturbance below): an innovation/residual-magnitude check. The verified result above is a bounded, constant steady-state bias — not a growing drift or a sudden spike — so there's no threshold-crossing event for a residual check to catch; the filter's residuals stay small and consistent-looking throughout, even though the estimate itself is persistently wrong.

**Related, not-yet-modeled case: along-track ephemeris error → pitch pointing error (Earth sensor).** Same mechanism as the magnetometer ephemeris-error test above, but geometrically cleaner: for a circular orbit, an along-track position error *is* a true-anomaly angle error, so the onboard nadir reference `v_N_nadir = -r̂/|r̂|` is simply rotated about the orbit-normal axis — i.e. pitch — rather than distorted by a complex 3D field gradient. It should concentrate almost entirely on one axis instead of smearing across all three the way the dipole-field case did. The error also isn't a fixed constant like the test's 50km offset: it grows continuously between ground-station uploads (onboard OD integrating forward on an imperfect drag model — closer to a secular drift from a biased dynamics term than a diffusive random walk), and gets an extra step-change at burns (post-maneuver OD hasn't caught up yet).

A genuinely interesting, non-obvious wrinkle at the **upload** event specifically (not the burn — a burn just makes the reference worse, which a gate can appropriately reject, same as MTB/glint): an upload snaps the onboard position estimate back toward truth, so the reference vector suddenly gets *better*. But the filter's attitude state has spent the whole prior interval converging to match the *old, wrong* reference. The instant the reference corrects, the filter's own state is now wrong *relative to the freshly-corrected reference* — producing a residual jump that looks, to a one-step gate, indistinguishable from a bad disturbance. A naive innovation check could therefore reject the *good* correction and leave the filter stuck trusting its own stale, accumulated bias — the same FDC mechanism meant to protect the filter from bad data can also block its recovery once good data finally shows up.

**Should this be modeled, or left as a documented mechanism?** Left as a documented mechanism, not built. The core bias behavior would just reproduce the magnetometer ephemeris-error test's finding on a different axis — not new. The upload-recovery irony *is* genuinely novel, but modeling it honestly needs real along-track-growth and upload-cadence numbers (the paper's Fig. 8 behavior, not invented ones) to be more than a toy illustration, and the only way to show the effect for real is to already have a working FDC gate on this specific failure mode — which doesn't exist here, and whose main value would be demonstrating a problem *with* FDC gates in general, a conceptual point already made qualitatively above, not something that needs its own simulation to drive home.

**Future work, if picked up:** model the along-track error as a growing secular drift (not a fixed offset) with real paper-sourced growth/upload-cadence numbers, add a working FDC gate on this specific failure mode, then specifically test the gate's behavior *at* an upload event — confirm whether it actually rejects the good correction, and if so, what fixes it (e.g. relaxing or disarming the gate for a short window right after a known upload, the same arm/disarm pattern already used to fix the FDC-lockout bug in the glint-bias test).

**Other documented magnetometer failure modes.** The paper describes a few more TAM failure sources beyond the two tested above: torquer-bar (MTB) contamination (the magnetic torquers used for momentum unloading corrupt the raw reading, requiring their own "contamination matrix" to remove, imperfectly [1, p. 5] — mathematically, `B_corrected = B_raw - C·I_mtb`, where `I_mtb` is the known commanded torquer current per MTB and `C` is a fixed matrix mapping each commanded current to its predicted contribution to each magnetic field component, i.e. how much each MTB's current couples into each of the TAM's X/Y/Z readings; the paper gives no further detail — no magnitude, duration, or pulse shape — beyond noting that recalculating this matrix improved the TAM residual *statistics* but not the actual attitude accuracy, implying MTB contamination was a comparatively minor contributor next to the alignment/orthogonality bug), an unmodeled onboard instrument generating its own rotating magnetic field (TRMM's TMI, spinning at 31 rev/min [1, p. 4, Fig. 2]), and a stale/outdated field-model epoch (the 1995 IGRF coefficients vs. a current 2000 epoch, [1, p. 6]). The epoch-staleness effect is really a special case of "the field model is wrong," conceptually the same failure category as the dipole-vs-IGRF fidelity gap already planned as future work — it'll be directly testable once the IGRF stage is built (compare attitude accuracy using a current vs. an intentionally stale epoch's coefficients). The torquer-bar and instrument-disturbance cases are both modeled (`magnetometer_mtb_contamination_test.py`, `magnetometer_tmi_disturbance_test.py` — see Verified Test Results below): torquer-bar is a short, strong, time-localized disturbance, confirmed NOT to be a persistent bias (error spikes during the pulse then decays back to the noise floor within ~60s) and confirmed detectable via an innovation/residual check (same spirit as the paper's own FDC residual-tolerance test [1, p. 3]) — unlike the ephemeris-error and TMI cases, where a residual check explicitly does NOT help; the instrument disturbance's own steady-state signature came out mixed (neither cleanly bias- nor variance-dominated at the default `dt=5s`, though phase-locking `dt` to its spin period flips it to bias-dominated, per the mini-report below).

How the paper itself actually detected the TMI disturbance is worth noting, since it's not a ground-test result: it was diagnosed from **flight residual data** [1, p. 4, Fig. 2], not a dedicated pre-launch calibration campaign. The TAM residual (measured field minus the onboard field model's prediction) showed a visibly increased oscillation amplitude in all three axes (X, Y, Z) concentrated in roughly the last 4 hours of the plotted 32-hour window, and the paper attributes this to the TMI because the timing lines up — TMI (a science instrument, not part of the ACS sensor suite) is known to have powered on before hour 28 of that same dataset, so the affected window is essentially the first ~4 hours of TMI operation. (The text extraction originally used here read "first four hours of the plot," which doesn't match the figure — rendering the actual PDF page confirmed the affected region is at the *end* of the 32-hour plot, not the start; corrected here after directly inspecting the figure rather than trusting the extracted text.) So the detection method was **correlating a known operational event (instrument power-on time, from telemetry/mission timeline) with an anomaly in residual statistics**, not a controlled test isolating the TMI's field signature in isolation — the paper doesn't claim to have directly measured or quantified its contribution, only inferred it as a plausible explanation after the fact.

No exact magnitude is stated in the text, but one can be read directly off Figure 2's axis: it's labeled in µT with 0.5 µT gridlines. Visually, the baseline oscillation (before TMI) swings roughly ±0.4-0.6 µT; once TMI is on, the oscillation visibly thickens, with one clear spike reaching about **1.5 µT** — an increase on the order of a **few hundred nT to ~1 µT** over baseline. This is an eyeballed read off a scanned plot, not a precise digitized value, but it's a real figure-derived anchor rather than a purely invented number, and it happens to land in the same order of magnitude as the `~520 nT` planned for this project's (not yet built) instrument-disturbance test — independently derived via a `2×sigma_mag` angular-equivalent conversion, before this figure was inspected — a reassuring, if coincidental, cross-check.

**Possible fixes for the TMI-style disturbance (future work, not implemented).** In rough order of how directly each removes the problem vs. just copes with it:

1. **Feedforward subtraction** — the most direct fix, and the real-world precedent: TRMM's own "contamination matrix" does exactly this for the MTB disturbance, using the commanded torquer current to predict and remove its known field contribution. Since TMI's disturbance is deterministic and phase-locked to its own telemetered rotation, the same idea applies: predict its instantaneous contribution and subtract it from the raw measurement before it ever reaches the filter. Removes the problem at the source rather than coping with it statistically — but needs the instrument's rotation phase/rate as telemetry input.
2. **Oversample and average** — sample the magnetometer faster than the TMI spin rate and average over an integer number of spin periods before each correction; a sinusoid integrates to ~0 over complete cycles, canceling the disturbance by construction. Needs no instrument-phase telemetry, unlike option 1, but needs a faster raw sample rate than the filter's correction cadence.
3. **Inflate `R`** to reflect the known extra noise floor while the instrument is active — cheap, doesn't remove the disturbance, but at least keeps the filter's `P` honest about it (currently blind to it entirely, per the `P`-comparison finding above) rather than overconfident.
4. **Cross-sensor fusion** — same redundancy argument as the other magnetometer failure modes: this noise source is uncorrelated with the other sensors' errors, so persistent disagreement is in principle detectable.

Explicitly **not** a fix here: an innovation/residual-magnitude check. That catches discrete large-residual events (TRMM's own 3σ test [1, p. 3]), not a steady, bounded noise-floor increase with no growth or spike over time — confirmed by this project's own result that the disturbance's variance doesn't grow unbounded the way the eclipse test's random walk does, so there's no threshold-crossing event for a residual check to catch.

**Bias vs. variance vs. random walk — three distinct failure signatures, not one.** Easy to conflate in casual language ("it's biased," "it drifts"), but this project's tests show they're mechanically unrelated:

- **Systematic/measurement bias** (calibration misalignment `magnetometer_bias_test.py`; ephemeris/position error `magnetometer_ephemeris_error_test.py`): the filter is fed a *consistently wrong reference* every single correction cycle. It's still correcting every step — just correcting toward a slightly wrong target — so it settles into a **bounded, constant steady-state offset** that does not grow over time. Detected empirically by running a clean and a disturbed filter on identical noise and checking their difference: `mean ≫ std` → the signal sits consistently off-zero with little scatter, i.e. a real systematic shift. Key insight from the ephemeris-error test: the disturbance's own *instantaneous* value can vary over the orbit (even flip sign) and still produce a clean bias in the filter's output, because what actually matters is whether the filter samples the *same relative pattern* at the *same relative times*, cycle after cycle (same orbital phase, same correction schedule) — repeatable, not random.
- **Variance / noise-like disturbance** (TMI instrument field, `magnetometer_tmi_disturbance_test.py`): the disturbance is fully deterministic (a clean sinusoid, not randomness) — but its period (~1.9s) has no simple relationship to the filter's correction interval (5s), so each correction catches an essentially different, uncorrelated phase of the cycle. The *sequence of values the filter actually sees* looks statistically like noise (scattered phases), even though the underlying physical process isn't random at all. Detected the same way: `std ≳ mean` in the clean-vs-disturbed difference. The real distinguishing criterion between this and the bullet above is not "deterministic vs. random" at the source — it's whether the disturbance is **phase-locked to the filter's sampling clock** (→ bias) or **aliased against it** (→ variance), regardless of what's generating it. Verified directly: re-running the same test with `dt` set to exactly one TMI spin period (phase-locked sampling, instead of the original uncorrelated `dt=5s`) flips b1's clean-vs-disturbed diff from variance-dominated (`mean=-0.06°, std=0.16°`, ratio≈0.4) to clearly bias-dominated (`mean=-1.11°, std=0.17°`, ratio≈6.4) — the same disturbance, same amplitude, behaving as a bias or as variance purely depending on its timing relationship to the correction cadence.
- **Random walk from uncorrected gyro noise** (`mekf_sun_sensor_eclipse_test.py`'s permanently-null-space axis): a third, unrelated mechanism — *genuine* random noise (`σ_g`, independently redrawn every step) integrating unchecked on an axis the current sensor can't observe. Unlike the two bullets above, this is **unbounded**: variance grows continuously with elapsed time (`∝ σ_g²·dt·n`) for as long as that axis stays uncorrected, rather than settling to any fixed value. It's not a "bias" in the systematic sense at all — it's what happens when nothing is correcting real randomness, versus the other two failure modes, where something (a correction) is always happening, just corrupted or aliased.
- **Gyro bias (`Δb` filter state)** is yet a fourth, separate thing from all three: an actual *estimated* state in this project's MEKF (`x = [δθ, Δb]`), representing a slowly-varying sensor hardware error (rate-gyro drift) that the filter is specifically designed to track and remove — not a failure mode being tested against the filter from the outside, but a built-in part of the filter's own model of reality. It's observable precisely because it has a persistent integrating signature distinguishable from one-off attitude error (see the joint orbit+attitude estimation discussion above, which leans on this same distinguishability argument for a hypothetical position-error state).

**`P` is blind to all of these, whether bias or variance.** Checked directly in two of the three tests above (not yet checked for the calibration-bias case): the filter's own reported uncertainty tracks almost identically between the clean and disturbed filter, regardless of whether the disturbance manifests as a bias or as variance in the *actual* error. **Window: both rows use each test's own steady-state window** (2nd-half-of-run for ephemeris-error, settled-post-switch for TMI — same windows as their respective results tables above, not a single instant):

| Test | Clean filter's `sqrt(P)` | Disturbed filter's `sqrt(P)` | Difference |
|---|---:|---:|---:|
| `magnetometer_ephemeris_error_test.py` (per-axis `sqrt(P_ii)`, steady state) | b1=0.768° b2=0.571° b3=1.534° | b1=0.768° b2=0.571° b3=1.534° | ~0% (identical to 3 decimal places) |
| `magnetometer_tmi_disturbance_test.py` (`sqrt(trace P)`, steady state) | 2.2812° | 2.2688° | ~0.5% (noise-level) |

The reason is structural, not coincidental: `P` is propagated and updated purely from the *assumed* noise model (`σ_g`, `σ_mag`, process noise `Q`) — it has no mechanism to detect that a measurement's *content* is wrong, only how much noise the filter expects it to carry. A systematic bias and an aliased variance both corrupt the actual error while leaving `P` completely unaware, which is exactly why these failure modes are dangerous in practice: the filter reports the same (false) confidence whether or not anything is actually wrong. This is also precisely why TRMM's own FDC needed a *separate* residual-consistency check (comparing the actual residual against its 3σ expected value [1, p. 3]) rather than relying on `P` alone to flag a problem.

**The white-noise assumption, and what actually breaks when it's violated.** A Kalman filter assumes process and measurement noise are Gaussian, additive, and **white**: zero mean, constant standard deviation, autocorrelation ≈0 at every nonzero lag, flat power spectrum. Of these four properties, the autocorrelation one is what the filter's recursive structure actually leans on — zero mean and constant std just get `Q`/`R`'s magnitude right, but "autocorrelation ≈0" is what justifies treating each new measurement as fresh, independent information rather than a repeat of the last one's error. The paper says directly that this assumption was violated in practice: "the filter's assumption of zero-mean white measurement noise was not true of either the DSS or TAM residuals" [1, p. 8]. Concretely, non-white measurement noise means `noise(t_k)` is *correlated* with `noise(t_{k-1})` (and possibly further back) — not a fresh independent draw each cycle. Physically for the DSS, this isn't a discrete "event" the way the glint spike is modeled here — it's continuous and not orbit-phase dependent, because the underlying stray-light geometry changes slowly relative to the sensor's sample rate, so consecutive samples share a slowly-drifting common error component instead of being statistically independent.

This project's own TMI phase-lock experiment (`magnetometer_tmi_disturbance_test.py`, see the mini-report above) is a hidden instance of exactly this: a periodic disturbance's autocorrelation function is itself periodic, with bumps at multiples of its period rather than dropping to ~0 at any nonzero lag. Setting `dt` to the TMI's exact spin period moved the sampling lag onto one of those bumps (correlated samples → bias), while the default `dt=5s` landed between bumps (near-zero correlation at that specific lag → variance/aliasing). Numerically, this is directly testable: computing the empirical autocorrelation of a residual time series (`Σ resid(t)·resid(t+lag)`, normalized, as a function of `lag`) would show this periodic bump structure for TMI's residuals but not for genuine white noise.

**A second, related assumption: cross-sensor noise independence.** Multi-sensor fusion (TRMM's DSS+TAM, or this project's planned magnetometer/sun-sensor/Earth-sensor/star-tracker suite) implicitly assumes each sensor's noise is independent of every other sensor's — e.g. a magnetometer's noise (fluxgate/Hall-effect electronics) has no physical channel to correlate with a DSS's noise (photodiode readout), so treating them as independent is reasonable. But it breaks down whenever a *shared physical driver* can degrade multiple sensor types through related mechanisms at the same time — sunlight is the obvious one: DSS glint is stray visible/near-IR light at a grazing FOV-edge angle, and an IR-based Earth sensor could plausibly be degraded by a related sun/thermal geometry at correlated moments too. Same unresolved concern already flagged above (`Open question — correlated dropout windows`, there about ESA/star-tracker dropout *timing*), just generalized here to correlated *noise content* and extended to a DSS/ESA pairing. Numerically testable the same way: cross-correlating two sensors' residual series (`Σ resid_A(t)·resid_B(t+lag)`) would show a nonzero peak near `lag≈0` if a real shared cause exists — not resolvable by intuition alone, and not attempted here without real flight data to test it against.

**Verifying "white vs. correlated" on the actual sources, isolated from the filter (`noise_source_autocorrelation_analysis.py`).** The autocorrelation claims above need to be checked on the disturbance/noise *source* itself, not on a post-filter quantity — autocorrelating the innovation (`y - v_hat`) mixes the source's own statistics with however the filter's feedback loop reacted to it (verified this is a real confound: the TMI phase-locked case showed near-identical innovation-autocorrelation to the clean case, even though the underlying attitude *estimate* carries a confirmed `-1.11°` bias in that regime — the filter absorbs a tracked deterministic offset into the state every cycle, so the leftover innovation stays close to white even when the estimate itself is persistently biased; this is standard Kalman filter theory — innovation whiteness is a consistency check, not proof the estimate is unbiased). So this script generates each signal in isolation and autocorrelates it directly, same pattern as `white_noise_plot.py` (signal + error generated separately, autocorrelation computed on the error alone), with no MEKF involved anywhere:

| Signal | Result |
|---|---|
| Gyro noise (`σ_g` draws) | `ρ(lag=1..5) ∈ [-0.034, 0.024]` — white, as expected by construction |
| Magnetometer noise (`σ_mag` draws) | `ρ(lag=1..5) ∈ [-0.031, 0.009]` — white, as expected |
| TMI disturbance | secondary peak at lag `1.940s` (`ρ=0.98`), matching the true `1.935s` spin period almost exactly — strongly periodic, not white at all |
| MTB contamination pulse | one wide bump, decays to `ρ=0.5` at lag `11.5s` (pulse duration `30s`) — structured, but not repeating |
| Sun sensor glint pulse | same shape, decays to `ρ=0.5` at lag `4.05s` (pulse duration `10s`) |

(Noise-check values are small, scattered-sign numbers around zero with no trend — consistent with pure sampling noise on the autocorrelation estimate itself, roughly `±1/√n ≈ ±0.022` for `n=2000` samples, not evidence of real structure.)

**Caution: a single autocorrelation value at `lag=dt` is NOT a reliable bias-vs-variance predictor, even though it seems like the obvious shortcut.** Checked directly: the TMI source's autocorrelation at `lag=5s` (the filter's own correction interval) is `ρ=-0.82` — strongly *non-zero*, which looks like it should predict a strong bias. But the actual full-simulation result for `dt=5s` was variance-dominated, not bias-dominated. Reason: `ρ` at one lag only describes the relationship between *adjacent* samples; it says nothing about whether the disturbance's *net effect averaged over the whole run* is nonzero. At `dt=5s`, consecutive samples are related by a fixed phase shift, but that fixed relationship is itself a slower aliased "beat" oscillation that cycles through positive and negative values over the length of the run, averaging toward ~0 net effect — adjacent-sample correlation and long-run-average bias are different questions. The test that actually answers "bias or variance" directly on the source, with no filter needed: sample the disturbance at the filter's real `dt` over the real run length, and compare **mean vs. std of that discrete sequence**:

```
TMI, default dt=5s:          mean=0.15,  std=367.7  → mean≈0, std large   → VARIANCE
TMI, phase-locked dt=1.935s:  mean=520.0, std=0.0    → mean=full amplitude → BIAS
```

This matches the full-MEKF findings exactly, confirming the mean/std-of-the-discretely-sampled-source test (not single-lag autocorrelation) is the right diagnostic to predict a periodic disturbance's bias-vs-variance behavior purely from the source, before ever running the filter.

The script also plots each signal's **running (cumulative) mean** vs. elapsed time — the mean/std diagnostic's visual counterpart to the autocorrelation-vs-lag plots above, converging to ~0 for the variance case and to a flat nonzero plateau for the bias case:

```
TMI, default dt=5s:          mean=-0.000, std=367.7  -> VARIANCE
TMI, phase-locked dt=1.935s: mean=520.0,  std=0.0    -> BIAS
MTB pulse, full run:         mean=6.83,   std=130.5  -> mean/std=0.05
Glint pulse, full run:       mean=0.001,  std=0.045  -> mean/std=0.03
```

**Caveat: the whole-run mean/std window is only the right test for a *sustained periodic* disturbance (TMI) — not for a brief, localized *event* (MTB/glint).** The MTB and glint pulses' whole-run ratios look small, but that's pure dilution: the mean gets averaged down by duty cycle (pulse duration ÷ total run length — `2500 × (30/10980) ≈ 6.75`, matching the measured `6.83` almost exactly). This does **not** contradict the already-established during-pulse bias result (see the MTB/glint results tables above) — it just means the whole-run window is the wrong window for a brief event. The right window for a pulse is its own active duration (exactly what the results tables already use); the whole-run window is only meaningful for a disturbance that's continuously active, like TMI.

**Fix: per-window mean/std instead of one whole-run number.** Rather than pick, by hand, "the" right window for each signal, the script also chops the run into fixed-size windows (MTB/glint: window = the pulse's own duration; TMI: the same 30s window as MTB, for direct side-by-side comparison) and reports mean/std **per window**, so no window ever mixes "on" and "off" behavior:

```
MTB pulse   (366 windows, 30s each):  one window mean=2500.0 std=0.0 -- every other window mean=0.0, std=0.0
Glint pulse (1098 windows, 10s each): one window mean=1.5    std=0.0 -- every other window mean=0.0, std=0.0
TMI, default dt=5s   (366 windows, 30s each): EVERY window nonzero, oscillating mean=[-86.7, +86.7], std~357 inside each window too
TMI, phase-locked dt=1.935s (366 windows, 30s each): EVERY window mean=520.0, std=0.0
```

This is a cleaner diagnostic than the whole-run number for two reasons. First, the pulses now show up exactly as what they are — a single full-amplitude, zero-std window surrounded by exact-zero windows — with no dilution artifact at all, because no window's statistics are computed against a baseline it doesn't belong to. Second, it reveals a sharper distinction for TMI itself: it's not "mostly zero with one spike" like a pulse, it's nonzero *in every single window*, with the sign and magnitude varying window-to-window depending which spin phase that window happens to sample (at `dt=5s`, 30s spans ~15.5 spin cycles, so each window lands at a different aliased phase). That's the real signature of why an innovation check can't catch TMI: not "it averages to zero over the run" (true, but that framing undersells it), but "it never settles into a single outlier direction window-to-window either" — there's no consistent threshold crossing to gate on, at any window size.

**Classifying bias vs. variance vs. BOTH per window.** A bare `(mean, std)` pair per window is still ambiguous on its own — `mean=86.7, std=357.3` could plausibly read as "a real residual bias riding on top of noise" or "just noise that happened to average slightly off-zero in that window," and the two numbers alone don't say which. The two numbers have to be compared to *each other*, not read in isolation: `ratio = |mean| / std` within the same window. `ratio ≥ 2.0` → `BIAS` (a consistent offset, little scatter around it); `ratio ≤ 0.5` → `VARIANCE` (scatter swamps any net offset); in between → `BOTH`, a genuinely real third category — a real residual bias sitting inside real noise, not a failure of the diagnostic. (`std = 0` with a nonzero mean, e.g. a perfectly clean pulse with no measurement noise mixed in, is `BIAS` by definition.) Classifying every window this way:

```
TMI, default dt=5s          (366 windows): VARIANCE=366           -- every window, not just the one spot-checked above
TMI, phase-locked dt=1.935s (366 windows): BIAS=366
MTB pulse   (366 windows):  NONE=365, BIAS=1                      -- the one active pulse window
Glint pulse (1098 windows): NONE=1097, BIAS=1                     -- the one active pulse window
```

None of this project's five signals actually lands in the `BOTH` bucket — each is cleanly one regime or the other once classified per window, which is itself a useful (if mildly anticlimactic) result: it means `BOTH` is a real possible outcome the classifier would flag (a disturbance with a genuine residual offset *and* comparable scatter), just not one exercised by any disturbance modeled here.

**Capstone: bias/variance and innovation-check catchability are two different, roughly orthogonal axes.** Pulling together every failure mode modeled in this project (FOV-edge glint, alignment-matrix bias, MTB contamination, TMI, ephemeris/position error) against the three FDC gate designs tested (Euclidean 3σ, Mahalanobis, R-inflation), one pattern holds across all of them: the innovation check is a **one-step, memoryless** test. Every correction cycle it asks exactly one question — is *this* step's deviation bigger than the threshold (`3√(trace S)`)? — and has no notion of what happened on prior steps or what will happen on future ones. That means it is structurally blind to whether a disturbance is the kind that accumulates into a steady offset (bias) or the kind that averages out over many cycles (variance); its only sensitivity axis is **instantaneous magnitude relative to `S` on a single step** — call it the disturbance's *per-cycle power*, not its long-run statistical shape.

This cleanly explains every result above without appeal to bias vs. variance at all:
- **MTB / glint** — caught by the gate because the per-step deviation is large (2500nT / 1.5°, both well above `S`-scaled threshold), independent of the fact that, viewed over time, each also happens to read as bias.
- **TMI** — not caught, for two compounding reasons: smaller raw amplitude to begin with (520nT, less than MTB's), and the filter is absorbing a little of the oscillation every single cycle rather than taking one big uncorrected hit, so the post-correction residual per step never exceeds the threshold. Whether the *net, uncaught* effect over many cycles ends up reading as bias or variance (the dt-dependent flip documented above) is a downstream consequence of what's left over after many such small steps — not something the gate ever evaluates.
- **Alignment-matrix bias / ephemeris error** — the sharpest counterexample to "catchability = bias-ness": both are textbook, pure bias by the classification above (`mean ≫ std`, bounded constant offset), yet the gate does nothing for either, precisely because the per-step magnitude of the wrongness is small — well within ordinary noise scatter — even though it's wrong in exactly the same direction every cycle. Being a clean bias doesn't help the gate at all if the per-step size is small; a persistent small error and a one-off huge error are at opposite ends of the *catchability* axis despite the first being "worse" on the *persistence* axis.

So a disturbance can be strongly biased and still sail straight past every gate tested (alignment, ephemeris), and a disturbance can be large enough to be caught while not being a clean bias at all (MTB, caught, but decays rather than persists). Bias/variance tells you what happens to the state estimate *if* a bad measurement leaks through uncorrected; catchability tells you whether it leaks through *at all*. Conflating the two — assuming "it's a bias, so an innovation check should flag it" — is the exact mistake the alignment-bias and ephemeris-error cases disprove directly.

**Why this project never tried to classify a disturbance from its noise source in isolation and stop there.** The autocorrelation/mean-std work above (`noise_source_autocorrelation_analysis.py`) was explicitly scoped to isolate each source from the filter, precisely to avoid the earlier mistake of confounding a source's own statistics with the filter's reaction to it (see above: autocorrelating the innovation instead of the source). But isolating the source only ever answered "what *kind* of signal is this, and why" (periodic vs. pulse, aliasing vs. phase-lock) — it was a diagnostic for understanding *mechanism*, never a substitute for the actual evidence of *consequence*. Because the MEKF is a dynamical system (a recursive predict/correct loop with its own gain, feedback, and memory via `P`), a disturbance's effect can't be read off its own statistics alone — the filter's gain, observability on that axis, and current `P` all shape how much of the source's statistics actually survive into the state estimate. That's exactly why every results table in this document reports the same two filter-level quantities regardless of which failure mode it's checking: **the bias** (diff between the disturbed and the clean filter's attitude error, run on identical noise) and **`sqrt(trace P)` in both** (the filter's own reported confidence, in both the clean and disturbed case). The source-only analysis explains *why* a disturbance looks the way it does; the diff-from-clean and `P`-comparison are what actually *prove* what it did to the estimate — and, per the `P`-blindness result already established in every test above, the second of those two numbers (`P`) turns out to carry no information about any of this at all, which is itself only visible by comparing the filter's actual behavior in both cases, never by looking at the noise source alone.

**Scope note — sensor frame vs. body frame.** In reality, a sensor outputs its measurement in its own physical sensor frame (whatever axes its internal detector/coil geometry defines), not directly in body frame — it always needs an alignment/calibration transformation (`A_bs` in the TRMM paper) to be usable by the filter. This project's sensor models skip that step and synthesize `v_B` directly from the true attitude (`v_B = BN @ v_N`), treating every sensor as if it were perfectly mounted on a body axis. That's a deliberate scope choice, not an oversight: the *effect* of an uncorrected sensor-to-body transformation is just some fixed rotation applied to `v_B` before the filter ever sees it — exactly what `magnetometer_bias_test.py` already models directly. Building out an actual sensor-frame layer (per-sensor mounting axes, a separate `A_bs` per sensor) wouldn't add any new estimation concept; it would only add simulation bookkeeping on top of a result already captured. The actual ground-calibration process that produces a real `A_bs` (precision optical/mechanical alignment references, thermal-vacuum testing, often refined further on-orbit) is real GNC/AIT engineering, but it's a hardware/ops skill, not an estimation/filtering one — outside this project's scope.

**Documented but deliberately not modeled: missed yaw update → cascade to Safehold/Sun Acquisition.** The paper's own flight anecdote (an ESA roll/pitch spike translating into yaw, the scheduled DSS-based yaw update failing, FDC Test 23 misattributing the cause to DSS-A, the *next* yaw update also failing, and two consecutive misses escalating the spacecraft to Sun Acquisition mode) is real and well-documented, but skipped here because simulating it the obvious way — inject a big rotation error on the nadir/sun vector and watch an innovation gate reject it — would just be a geometry-relabeled repeat of the MTB/glint tests already built: same `3√(trace S)` gate, same spike-and-reject mechanic, nothing new learned. What actually makes this failure mode interesting isn't disturbance size, it's system architecture this project doesn't have: (1) an **intermittent** correction schedule (yaw updates only twice per orbit, not every cycle, so a miss isn't "retry in 5s" but "no opportunity for roughly half an orbit"), (2) **fault isolation**, not just detection (FDC Test 23 triggered correctly but blamed the wrong sensor — a multi-sensor "which one is guilty" problem, which a single-sensor residual gate structurally can't answer), and (3) a **mode-escalation policy** sitting above the filter entirely (two consecutive misses → Sun Acquisition is a state-machine/FDIR decision, not a Kalman update). Good future work, if picked up: model the twice-per-orbit update schedule explicitly, add a consecutive-miss counter driving a simple safe-mode state transition, and — the genuinely new piece — a basic multi-sensor fault-isolation scheme (e.g. comparing residuals across 2+ sensors to localize the faulty one, rather than gating each sensor's residual in isolation) so the simulation can reproduce the real failure (correct detection, wrong isolation) instead of just another correct-rejection case.

**Open question — correlated dropout windows.** The Earth/horizon sensor and the star tracker share the same underlying failure driver: sunlight (limb-SNR loss near the Sun for one, FOV blinding by the Sun or sunlit Earth for the other). It's plausible their dropout windows could coincide for at least part of an orbit, leaving only the sun sensor active — which during eclipse would itself be down, and even outside eclipse only directly observes 2 of 3 axes. Whether and how much these two sensors' failures actually correlate isn't something resolved here by geometric reasoning alone; it needs a real per-orbit mission-analysis timeline (Sun angle, Earth-limb angle, eclipse timing, each sensor's actual boresight, worked out together) or input from someone with real ADCS/FDIR experience, not armchair argument. Flagged as unverified, not modeled, and the motivation for keeping the magnetometer in the sensor suite as a hedge against exactly this case.

**Documented but not modeled: Earth sensor, Sun-interference SNR degradation near Earth's limb.** TRMM's headline boost-phase event — altitude-dependent (progressively worse as altitude rose from ~350km to ~400km over several days), not orbit-phase dependent, so it's a slow, continuous worsening condition rather than an event at a specific point in the orbit. Skipped deliberately: unlike every other failure mode modeled above, this one isn't a wrong reference vector or an injected disturbance on top of a fixed noise model — it's the sensor's actual measurement noise covariance `R` growing over time, a real degradation in SNR. Modeling it honestly means studying filter *consistency* (does the filter's assumed `R` still match the sensor's real, worsening noise) rather than another bias/variance/gate comparison, which belongs with the deferred NIS/NEES Monte-Carlo project, not this framework.

**Documented but not modeled: Earth sensor, ORS quadrant-transition spikes.** A hardware quirk in the Offset Radiation Source, producing position-error spikes at 3-quadrant/4-quadrant control transitions — specific, recurring points within every orbit, present at all altitudes and only amplified (not caused) by the boost. Skipped: mechanically this is just a periodic bias pulse, the same shape as MTB or glint, just recurring several times per orbit instead of once. A gate would catch each occurrence the same way it already catches MTB — nothing new to learn by building it.

**Sun sensor (DSS), FOV-edge glint spike (`sun_sensor_fov_edge_glint_test.py`).** A real, documented DSS failure mode, distinct from the eclipse dropout already modeled: near the edge of the DSS's field of view, stray light (glint off spacecraft structure, shallow grazing incidence on the sensor's coded mask) illuminates detector elements the clean geometric sun angle wouldn't, corrupting the decoded sun-angle reading right at that boundary. The paper reports these spikes caused the gyro bias estimate to oscillate at roughly orbit period, and were mitigated by progressively tightening the DSS residual rejection tolerance (1.5° → 0.5° → 0.2°) [1, p. 6-7] — no magnitude is given for the spike itself, only the tolerance used to reject it (same situation as the MTB contamination case).

*Why modeled as a wrong rotation, not a field/vector contamination.* The MTB and TMI disturbances were added as a physical vector *before* normalization (`B_contam = B_true + disturbance`, then normalize) because the raw quantity being corrupted there — a magnetic field — genuinely has magnitude and direction, and two real fields superimpose linearly. A DSS is different: its native readout is an **angle**, decoded directly from which coded-mask elements are illuminated, not a magnitude-and-direction quantity to be summed. A corrupted reading is therefore, by construction, a *wrong angle* relative to the true one — i.e. a rotation. So glint is modeled as `v_meas = v_true + cross(glint_angle, v_true)`, then renormalize — the same small-angle-rotation convention already used for ordinary sensor noise throughout this project, not the field-superposition convention used for MTB/TMI. (This project doesn't simulate the DSS's actual photon/mask physics, same abstraction level as not simulating the magnetometer's electromagnetics — only the net effect at the vector level the filter consumes.)

*Magnitude.* Not from the paper (it gives none, same situation as MTB). Chosen so the achieved angle between the true and glint-corrupted sun vector is **exactly 1.5°** — the loosest of the paper's three residual tolerances, i.e. sized to be right at the edge of what even the most lenient real rejection threshold would have caught. Getting this right numerically took one correction: with the glint axis picked arbitrarily as `(1,1,1)/√3` (this project's usual convention), the achieved angle came out to only ~1.22°, not 1.5°, because `|cross(axis, v)| = |axis|·sin(angle between axis and v)`, and that axis isn't perpendicular to the sun direction `v_N_sun=(0,1,0)` — only the component of the rotation axis perpendicular to `v` actually displaces it. Fixed by picking the glint axis perpendicular to `v_N_sun` (`(1,0,1)/√2`), which delivers the full nominal angle exactly.

*Results.* Same five-filter comparison as the MTB test (clean / no-FDC / Euclidean 3σ FDC / Mahalanobis FDC / R-inflation soft gate, 2σ trigger), spike duration 10s (2 correction cycles — a brief spike, not a sustained pulse like the MTB firing window), static spacecraft, `σ_g=1e-3 rad/√s`, `σ_sun=0.2°`. **Window: all rows are the mean attitude error during the 10s glint spike itself** (2 correction cycles, `spike_idx` in the script):

| Rank | | b1 | b2 (sun-aligned, unobservable) | b3 | Diff from clean | ‖diff‖ |
|---|---|---:|---:|---:|---|---:|
| — | True | 0.0000° | 0.0000° | 0.0000° | — | — |
| — | Clean | 0.1673° | -10.4945° | -0.0736° | — | — |
| 1 (best) | Euclidean 3σ FDC | 0.4406° | -10.8866° | 0.1953° | 0.27°, -0.39°, 0.27° | 0.55° |
| 2 | R-inflation (2σ) | 0.6352° | -10.6215° | 0.3386° | 0.47°, -0.13°, 0.41° | 0.64° |
| 3 | No FDC | 0.8496° | -10.7063° | 0.4935° | 0.68°, -0.21°, 0.57° | 0.91° |
| 4 (worst) | Mahalanobis FDC | 0.4357° | -8.0467° | 0.2062° | 0.27°, 2.45°, 0.28° | 2.48° |

*Caveat on b2.* b2 (sun-aligned, permanently unobservable to this sensor) dominates the raw magnitude of every row (swinging roughly ±10°) — this is the already-established unbounded random-walk behavior on this sensor's permanent null axis (see `mekf_sun_sensor_eclipse_test.py`), not a glint effect. The comparison that actually isolates glint's effect is the *diff from clean* column, where the pattern is consistent and clean on all three axes, not the raw magnitudes.

*Why the paper reports gyro bias oscillating, not just attitude error* [1, p. 6]: TRMM's real filter carries a gyro-drift-bias state alongside attitude, and `P`'s off-diagonal terms correlate the two (attitude error integrates bias every propagation step). A single bad glint correction can't be cleanly attributed to "attitude is wrong" vs. "bias is wrong" in the moment, so the Kalman gain nudges *both* — not because the true bias changed, but because the estimate gets misattributed. Since glint recurs at the same orbital phase every orbit, the bias estimate gets kicked the same way each cycle and relaxes back in between — periodic kick + relaxation = oscillation at orbit period. This project's own `MEKF` (used just above) has no bias state at all (`P` is attitude-only, 3×3), so this specific leak isn't reproducible with it — but the fix is identical either way: reject the whole measurement via a residual/innovation gate so nothing, attitude or bias, gets updated from a bad reading to begin with.

**Introducing a real bias-estimating filter (`MEKFBias` in `mekf_vs_ekf.py`, `sun_sensor_fov_edge_glint_bias_test.py`).** Added a second MEKF variant with `x=[δθ, Δb]` (6-state, Crassidis & Markley [2]) specifically to stop discussing the bias-leak mechanism conceptually and actually measure it — the plain `MEKF` above has no bias state at all, so it structurally could never reproduce it. A true (unknown-to-the-filter) constant gyro bias is injected so there's something real to estimate; same five-filter comparison as the plain-MEKF glint test above, same glint geometry (1.5°, 10s).

*Two bugs caught and fixed before the result was trustworthy, both worth keeping in mind for any future bias-state work:*
1. **Inconsistent initialization.** Constructing the filters with the class default `sigma_b0=0.0` tells the filter it's *certain* the bias is exactly zero despite the true bias being nonzero. Verified consequence: the Kalman gain can barely touch a bias state `P` claims is already known perfectly, so the filter can only compensate the real bias through continuous attitude-only correction — fine for the ungated filters, but catastrophic once a hard FDC gate is added (next bug). Fixed by giving `sigma_b0` a realistic nonzero prior (`0.001 rad/s`, same order as the injected true bias).
2. **FDC gate active during initial convergence.** Every test in this project injects a large (10°) initial attitude error on purpose, relying on `correct()` running freely for the first few cycles to converge it down. With a hard gate active from step 1, that very first large residual — a byproduct of the initial offset, not a real fault — gets rejected by a gate sized for *steady-state* noise, permanently locking the filter out of ever correcting again (verified: both hard gates rejected essentially 100% of the *entire* 2-orbit run, not just the glint spike, with attitude error diverging to tens of degrees — nothing to do with glint). Fixed by disarming the FDC gates until `t > 0.1·period`, mirroring how a real FDC system doesn't arm during initial acquisition either.

*Results.* **Window: the "Attitude" columns are the mean during the 10s glint spike itself** (same window as the plain-MEKF table above); **the "Bias error" columns are the mean 300s AFTER the spike ends** (`post_idx` in the script) — a deliberately different, later window, chosen specifically to check whether the bias leak persists past the event itself rather than just during it:

| Variant | Attitude (b1,b2,b3) | Diff from clean | ‖diff‖ | Bias error (b1,b2,b3, deg/hr) | Diff from clean | ‖diff‖ |
|---|---|---|---:|---|---|---:|
| True | 0.00°, 0.00°, 0.00° | — | — | 0, 0, 0 | — | — |
| Clean (no glint) | 0.16°, -10.98°, -0.07° | — | — | -1.12, 394.94, 3.46 | — | — |
| Euclidean 3σ / Mahalanobis FDC (tied) | 0.44°, -11.09°, 0.20° | 0.27°, -0.10°, 0.27° | 0.40° | -1.14, 395.41, 3.52 | -0.02, 0.46, 0.06 | 0.47 |
| R-inflation (2σ) | 0.64°, -11.20°, 0.34° | 0.47°, -0.21°, 0.41° | 0.66° | -1.09, 394.23, 3.47 | 0.03, -0.72, 0.01 | 0.72 |
| No FDC | 0.85°, -11.90°, 0.49° | 0.69°, -0.92°, 0.56° | 1.28° | -1.02, 392.43, 3.40 | 0.10, -2.51, -0.06 | 2.51 |

Same ranking in both columns (hard gates > soft gate > no FDC), and the bias leak genuinely **persists** past the spike itself for the ungated and soft-gated cases (this is the direct, measured version of "the spike leaves a dent in the bias estimate," not just an inferred claim) — confirming the mechanism described above is real and testable, not just plausible-sounding. The two gates tie here because the sun sensor is a 2-observable-axis measurement with only `n=2` disturbed samples — not enough steps to separate Euclidean from Mahalanobis behavior the way the MTB test's longer pulse did.

*Caveat on b2 (same as above, doubled here).* b2 dominates the raw magnitude of every row (attitude swinging roughly ±10° and bias error sitting around ~390 deg/hr regardless of variant) — the already-established permanent-null-axis random walk, now doubled (attitude *and* bias both random-walk unchecked there, with bias error itself feeding into attitude error integration). The *diff from clean* columns are what isolate glint's actual effect.

Same qualitative ranking as the MTB test, and for the same structural reason — but the Mahalanobis gate's weakness is even more pronounced here. b2 (the axis exactly aligned with the fixed `v_N_sun` direction) is the DSS's **permanent** null space in this test — unlike the magnetometer, whose measured direction sweeps around the orbit so every axis gets corrected eventually, this sensor's reference direction never changes, so `H`'s null space sits on the exact same axis every single correction. `S` along that axis is at its structural minimum (only `R`, since `H·P·Hᵀ` is always zero there) for the *entire run*, not just occasionally — so the Mahalanobis `S⁻¹` weighting amplifies ordinary noise along that axis maximally and persistently, not intermittently. Measured effect: Mahalanobis's b2 diff from clean is `2.45°`, an order of magnitude worse than any other axis in any other variant tested. The large absolute b2 values across every row (`~-8°` to `~-11°`) are themselves just this sensor's already-established unbounded random-walk behavior on its permanent null axis (see `mekf_sun_sensor_eclipse_test.py`'s b2 result above) — not a glint effect; the comparison that isolates glint's effect is the *diff* column, where b1/b3 (the two genuinely observable axes) behave consistently with the MTB story and b2 mainly reflects how harshly each FDC variant mishandles noise on an axis it structurally can never correct.

## Verified Test Results (MEKF Sensor Suite)

Numbers actually produced by running each test script, not just the mechanism descriptions above. Same injected initial error in each (10° about `(1,1,1)/√3`) unless noted. Every result below is reproducible by running the named script directly — each is standalone (no `main.py` wiring needed), and prints its own numbers plus pops up its own plot(s). Scripts are grouped into per-sensor subfolders (`magnetometer/`, `earth_sensor/`, `sun_sensor/`, `star_tracker/`); run them from the repo root with the path shown — each one adds the repo root to its own `sys.path`, so it works from any working directory:

| Script | Run with |
|---|---|
| `sun_sensor/mekf_sun_sensor_test.py` | `python3 sun_sensor/mekf_sun_sensor_test.py` |
| `earth_sensor/mekf_earth_sensor_test.py` | `python3 earth_sensor/mekf_earth_sensor_test.py` |
| `earth_sensor/mekf_earth_sensor_nadir_pointing_test.py` | `python3 earth_sensor/mekf_earth_sensor_nadir_pointing_test.py` |
| `star_tracker/mekf_star_tracker_test.py` | `python3 star_tracker/mekf_star_tracker_test.py` |
| `sun_sensor/mekf_sun_sensor_eclipse_test.py` | `python3 sun_sensor/mekf_sun_sensor_eclipse_test.py` |
| `earth_sensor/mekf_earth_sensor_dropout_test.py` | `python3 earth_sensor/mekf_earth_sensor_dropout_test.py` |
| `magnetometer/magnetometer_observability_test.py` | `python3 magnetometer/magnetometer_observability_test.py` |
| `magnetometer/magnetometer_local_alignment_test.py` | `python3 magnetometer/magnetometer_local_alignment_test.py` |
| `magnetometer/magnetometer_bias_test.py` | `python3 magnetometer/magnetometer_bias_test.py` |
| `magnetometer/magnetometer_ephemeris_error_test.py` | `python3 magnetometer/magnetometer_ephemeris_error_test.py` |
| `magnetometer/magnetometer_tmi_disturbance_test.py` | `python3 magnetometer/magnetometer_tmi_disturbance_test.py` |
| `magnetometer/magnetometer_mtb_contamination_test.py` | `python3 magnetometer/magnetometer_mtb_contamination_test.py` |
| `sun_sensor/sun_sensor_fov_edge_glint_test.py` | `python3 sun_sensor/sun_sensor_fov_edge_glint_test.py` |
| `sun_sensor/sun_sensor_fov_edge_glint_bias_test.py` | `python3 sun_sensor/sun_sensor_fov_edge_glint_bias_test.py` |

Sensor-model-only demos (no MEKF, just the sensor/ephemeris model itself, referenced in Onboard Sensors above): `python3 sun_sensor/sun_sensor_model.py`, `python3 magnetometer/magnetometer_model.py`.

**`mekf_sun_sensor_test.py`** (sun sensor, static spacecraft, noise-free): b1/b3 collapse to ~0° at the first correction; b2 (sun-aligned) frozen for the entire run (`-5.766° → -5.781°`).

**`mekf_earth_sensor_test.py`** (Earth sensor, static spacecraft, noise-free): same freeze at `t≈0` (b2 stuck at `-5.759°`), but converges to `~0°` on all 3 axes by the end of one orbit, since nadir's own motion sweeps the null direction across all axes.

**`mekf_earth_sensor_nadir_pointing_test.py`** (Earth sensor, commanded nadir-pointing, noise-free): b2/b3 converge to `<0.2°` within the first correction (~0.5% of orbit); b1 (indirect, via `P` correlation) takes ~10x longer, reaching the same residual level only by ~5-10% of the orbit, fully converged (`~0.01°`) by ~10%.

**`mekf_star_tracker_test.py`** (star tracker, full-attitude `H=I₃`, with dropout t=20-50s, realistic noise `σ_g=1e-3 rad/√s`, `σ_star=20″`): all 3 axes collapse together immediately (no null space at all, unlike the vector sensors). Filter's own uncertainty `sqrt(trace P)`: `0.0096° → 0.5436°` (grows ~56x while blind) `→ 0.0096°` (collapses instantly on reacquisition).

**`mekf_sun_sensor_eclipse_test.py`** (sun sensor, static spacecraft, 2 orbits, 50% day/night duty cycle, realistic noise): b1/b3 show a repeating, bounded sawtooth — converge each daylight pass, drift during each eclipse, same amplitude every orbit (e.g. orbit 1: `0.04° → -2.93°`, orbit 2: `0.31° → -3.37°`, no accumulation orbit-to-orbit). b2 (permanent null space) undergoes an **unbounded random walk continuously**, day or night alike (`-5.77° → -10.0° → -11.67°` over 2 orbits) — eclipse is irrelevant to b2 specifically, since it's never corrected whether the sensor is active or not. Confirmed by a no-gyro-noise control run: with `σ_g=0`, b2 sits frozen (`-5.77°` the whole time, no drift at all), isolating that the random walk is purely a gyro-noise-integration artifact, not a real physical motion or an eclipse effect.

**`magnetometer_bias_test.py`** (magnetometer, static spacecraft, realistic noise `σ_g=1e-3 rad/√s`, `σ_mag=0.5°`, 2 orbits, exact `0.5°` uncorrected-calibration rotation about `(1,1,1)/√3` matching the TRMM paper's quoted H-matrix alignment error [1, p. 6]). **Window: mean attitude error over the 2nd half of the 2-orbit run** (`steady_idx = n_steps // 2` onward — a broad post-convergence steady-state average, not a single instant):

| | b1 | b2 | b3 |
|---|---:|---:|---:|
| Clean calibration | -0.50° | -0.17° | -0.78° |
| Biased calibration | -0.79° | -0.46° | -1.07° |

Both filters are fed identical gyro/measurement noise draws, so the two rows differ only by the bias. The difference between them is a nearly constant `-0.29°` on all three axes — smaller than the injected `0.5°` because `H`'s null space discards whatever part of the rotation lies along the current measured direction, and the Kalman gain scales down whatever part does get through.

**`magnetometer_ephemeris_error_test.py`** (magnetometer, static spacecraft, same noise as above, 2 orbits, 50 km along-track position error fed into `v_N` only, true position used for the actual measurement): steady-state error relative to the correctly-positioned filter settles to `(b1≈-0.35°, b2≈-0.06°, b3≈-0.78°)`, std ≈0.01° — a clean systematic bias, contrary to the initial hypothesis that a position error (unlike a body-fixed calibration bias) would average toward zero over an orbit. `sqrt(P_ii)` identical between the correctly-positioned and nav-error filters (position error isn't reflected in reported uncertainty at all). See the Single-Vector Sensor Observability section above for the full mechanism discussion.

**`mekf_earth_sensor_dropout_test.py`** (Earth sensor, dropout t=1000-2500s, realistic noise, both static and nadir-pointing spacecraft back to back): static case shows no axis structurally privileged — whichever axis currently has reduced observability (rotating null direction) picks up the most residual drift at any given moment. Nadir-pointing case shows a sharp asymmetry: at dropout end, b1 reaches `6.11°` while b2/b3 stay at `-0.17°`/`-0.09°` — not because gyro noise is non-isotropic, but because b1 enters the dropout with far more pre-existing uncertainty (its only correction path is the slow indirect one), so the same additive noise produces a much larger realized excursion there. By end of orbit, b1 is still recovering (`0.49°`) while b2/b3 are already settled (`0.09°`/`-0.04°`).

**`magnetometer_tmi_disturbance_test.py`** (magnetometer, static spacecraft until commanded to nadir-point at 30% of the orbit — where the TMI-like rotating disturbance also activates — same noise as above, 2 orbits, `ΔB=520 nT` disturbance rotating about `b1` at the TMI's real 31 rpm spin rate [1, p. 4, Fig. 2]; note `ΔB` is the coded disturbance *vector's* magnitude, smaller than the ~1 µT *residual* increase eyeballed off the paper's Fig. 2 — same order of magnitude, not an exact match, see the TMI-detection-method discussion above): pre-switch, all 3 axes collapse together immediately in both filters (no persistent null axis, matching `magnetometer_observability_test.py`). **Window: mean attitude error over the settled post-switch window** (`settle_idx` — excludes the attitude-jump-free but still-converging stretch right after the Nadir Mode switch, not a single instant):

| | b1 | b2 | b3 |
|---|---:|---:|---:|
| True | 0.0000° | 0.0000° | 0.0000° |
| Clean | -0.1486° | -0.0511° | -0.7588° |
| Disturbed (TMI) | -0.2100° | 0.0225° | -0.4207° |

Diff (TMI − clean) mean `b1=-0.06° b2=0.07° b3=0.34°`, std `b1=0.16° b2=0.07° b3=0.60°` — a mixed signature (not cleanly bias- or variance-dominated), consistent with a disturbance whose period isn't phase-locked to the 5s correction cadence. `sqrt(trace P)` steady state: clean `2.2812°` vs. with-TMI `2.2688°` — see the `P`-blindness table above. Innovation norm, same settled window: clean `mean=0.0125, std=0.0064` (3σ≈0.032) vs. with-TMI `mean=0.0192, std=0.0093` — elevated on average, but still inside the clean filter's normal 3σ band, i.e. no single-sample outlier for a residual check to catch, consistent with a variance-like (not bias-like, not spike-like) failure signature.

**NIS, pre-Nadir-Mode vs. post-switch steady state:**

```
Clean: pre mean=2.400 | post mean=2.014
TMI:   pre mean=2.400 | post mean=4.620
```

A modest but real elevation (`4.62` vs. clean's `2.01`, ≈2.3x) — far smaller than MTB's `31.5` during its pulse, but a genuine, measurable inconsistency that confirms the earlier small-persistent-mean-riding-on-large-variance picture numerically, not just by inference from the residual staying inside the 3σ band.

**Correction: an innovation/residual gate is NOT entirely unable to help here — testing it directly overturns part of the earlier claim.** The same 3 FDC variants built for MTB/glint (Euclidean 3σ, Mahalanobis, R-inflation) were added to this test and run against TMI's disturbance directly, rather than just inferring "won't help" from the residual-vs-3σ-band comparison above. Post-switch steady-state diff from clean, ranked:

```
#1 R-inflation (NIS-driven, ratio=max(1, NIS/3))  ||diff||=0.133°
#2 Euclidean 3σ FDC                                ||diff||=0.195°
#3 R-inflation (Euclidean-driven, 2σ trigger)       ||diff||=0.243°
#4 no FDC                                           ||diff||=0.351°
#5 Mahalanobis FDC                                  ||diff||=0.444°
```

The Euclidean hard gate rejects only `2/1636` post-switch steps — confirming there's almost never a genuine outlier to catch — yet those 2 rare triggers still cut the diff by ≈44% (`0.351°→0.195°`). Not literally "not fixable," just far weaker than MTB/glint's gate (which cut error by 75-85% there). The real finding is the **ranking flip**: a fourth distinct FDC design — inflating `R` in direct proportion to NIS's excess over its expected value `df=3` (`ratio = max(1, NIS/3)`, `sigma` scaled by `√ratio` since `R=sigma²`) — wins here, beating the Euclidean gate for the first time across any failure mode tested this session. It triggers on `861/1636` steps (mean ratio `2.43×`) — far more often than the Euclidean-driven soft gate (`142/1636`, ratio `1.13×`) or the hard gate's rare `2/1636` — because it doesn't wait for a rare large outlier, it reacts proportionally every single time NIS is even mildly above 3.

**Why NIS can't catch a persistent, cycle-repeating bias — verified on alignment-bias and ephemeris-error too, both came back with NIS identical to clean (`1.972` vs `1.972`, no elevation at all).** A single-vector sensor's `H` only constrains 2 of 3 attitude DOF each cycle, leaving one free direction. For a bias that repeats the same way every cycle, the filter always finds a state that reconciles this cycle's (wrong) reference/measurement within the observed 2 DOF — it converges to, and stays at, that biased value because it's a fully self-consistent explanation of everything the filter has been shown. "Consistent with my own inputs" and "correct relative to ground truth" are different claims, and NIS only ever tests the first — so once converged, there's nothing left to flag; residual sits at the ordinary noise floor by construction. NIS only stands a chance against disturbances too brief or unpredictable for the filter to fully adapt to (MTB, glint, TMI at non-locked `dt`), not against anything that repeats identically cycle to cycle.

**The general lesson: which FDC design wins depends on the disturbance's own shape, not just its presence.** MTB and glint are **rare-and-large** — a hard gate tuned to flag rare big outliers is exactly the right tool, and NIS-proportional inflation would react to barely anything (since most steps sit near the expected NIS). TMI (at a non-phase-locked `dt`) is **persistent-and-mild** — almost never big enough to be a rare outlier, but consistently, slightly inconsistent every single step — which is exactly the shape a continuously-reactive, NIS-proportional response is built for, and exactly the shape a rare-outlier gate is blind to by design. Same chi-squared/NIS machinery, two very different disturbance shapes, two different winning FDC designs — "which gate is best" isn't a fixed ranking, it's a function of the failure mode's own statistical signature.

**`magnetometer_mtb_contamination_test.py`** (magnetometer, static spacecraft, same noise as above, 2 orbits, a single 30s, 2500 nT fixed-direction contamination pulse about `(1,1,1)/√3` starting at 60% of the orbit — magnitude/duration/timing not from the paper, which gives none, only that the failure is "short, strong, and time-localized" relative to the persistent calibration-bias and ephemeris-error cases [1, p. 5]): outside the firing window, both filters sit at the ordinary noise floor (clean vs. with-MTB mean `|error|` within ~0.03-0.05° of each other on all 3 axes). **Window: mean attitude error during the 30s firing pulse itself** (`pulse_idx`, ~6 correction cycles — the disturbed steady state here, since outside the pulse both filters reconverge to the same floor):

| Rank | | b1 | b2 | b3 | Diff from clean (b1,b2,b3) | ‖diff‖ |
|---|---|---:|---:|---:|---|---:|
| — | True | 0.0000° | 0.0000° | 0.0000° | — | — |
| — | Clean | 0.2113° | -0.3372° | 0.6221° | — | — |
| 1 (best) | Disturbed (MTB), Euclidean 3σ FDC | 0.1371° | -0.3700° | -0.2352° | -0.0742°, -0.0328°, -0.8573° | 0.86° |
| 2 | Disturbed (MTB), R-inflation (soft gate, 2σ trigger) | -0.5062° | 0.0360° | 1.5454° | -0.7175°, 0.3732°, 0.9233° | 1.23° |
| 3 | Disturbed (MTB), Mahalanobis FDC | 0.0799° | -0.1857° | -1.2961° | -0.1314°, 0.1515°, -1.9182° | 1.93° |
| 4 (worst) | Disturbed (MTB), no FDC | -1.5940° | 0.8122° | 3.3032° | -1.8053°, 1.1494°, 2.6811° | 3.43° |

Diff (MTB, no FDC − clean) mean `b1=-1.81° b2=1.15° b3=2.68°`, then decays back to the noise floor within ~60s of the pulse ending (diff mean `|b1|=0.06° |b2|=0.04° |b3|=0.10°`) — confirming the pulse is NOT a persistent bias, unlike the calibration-bias/ephemeris-error cases. The innovation (residual) norm tracks this directly: quiet-baseline `mean=0.0125, std=0.0065` vs. `mean=0.0517` during the pulse — a clear outlier, confirming (unlike the ephemeris-error and TMI cases) that an innovation/residual check *can* catch this failure mode, exactly because it's large and brief rather than small-and-aliased or small-and-persistent.

**Added a third filter with an actual 3σ FDC gate** (`mekf_mtb_fdc`): skips `correct()` (coasts on gyro alone) whenever the innovation norm exceeds a 3σ bound, same idea as TRMM's own residual-tolerance test [1, p. 3]. First attempt used a *fixed* `3*σ_mag` bound and badly misfired — 1411/2081 quiet-window steps falsely rejected — because the innovation isn't just sensor noise, it also carries the filter's *own* attitude uncertainty (`H·P·Hᵀ`), which on the less-observable axes (b3, mean |error|≈1.18° outside the pulse) is bigger than `σ_mag` itself. Fixed by computing the actual innovation covariance `S = H·P·Hᵀ + R` from the filter's current `P` every step (what a real onboard check would do) and gating on `3·√(trace S)` instead — this correctly rejects all 6/6 steps during the pulse while dropping the false-rejection rate to 175/2081 (~8%, still nonzero since the 3-vector residual's norm isn't exactly Gaussian, but far more reasonable than the naive fixed bound). With the dynamic gate active, `mekf_mtb_fdc`'s error during the pulse (`b1=0.14° b2=-0.37° b3=-0.24°`) tracks the clean filter closely instead of the bare-disturbed filter's spike — diff from clean drops from `(-1.81°, 1.15°, 2.68°)` with no FDC to `(-0.07°, -0.03°, -0.86°)` with the gate, confirming the FDC check genuinely neutralizes this failure mode, unlike the ephemeris-error/TMI cases where a residual check structurally can't help.

**Caveat on the "3" in "3σ"**: it's a tuning convention, not a derived number — reused here specifically to match the paper's own FDC residual-tolerance criterion [1, p. 3], which likewise gates on 3σ of the expected residual. For a Gaussian, ±3σ covers ~99.7% of the distribution, so it's meant to flag only rare, genuinely anomalous samples. But the measured false-rejection rate here (175/2081, ~8%) is far higher than that 0.3% ideal, because the 3-vector residual's norm isn't actually Gaussian — it's closer to a chi-type distribution (nonnegative, right-skewed), so a bound built for a 1-D Gaussian doesn't transfer cleanly to a vector norm. A real onboard implementation would tune this threshold empirically against the sensor's own actual residual statistics (exactly what TRMM did operationally — see the DSS residual tolerance being progressively tightened from 1.5° to 0.5° to 0.2° [1, p. 6]) rather than trust the textbook 3σ rule blindly.

`sqrt(trace P)` tells the opposite story for the no-FDC filter: quiet `mean=1.847°` vs. during-pulse `mean=1.809°` — essentially unchanged (if anything, slightly *lower*, an artifact of the correction gain, not improved accuracy) — the filter's own reported confidence stays completely blind to the pulse even as the actual error and the innovation both spike, the same `P`-blindness pattern as the ephemeris-error and TMI cases, just with a detectable innovation this time instead of an undetectable one.

**NIS (`d² = innovation.T·S⁻¹·innovation`, expect ≈3.0 for a chi-squared(df=3)-consistent filter), quiet vs. during the pulse:**

```
Clean (no disturbance, sanity check): quiet mean=1.962 | during-pulse mean=3.611
MTB, no FDC (always corrects):        quiet mean=2.006 | during-pulse mean=31.493
MTB, Mahalanobis FDC (pre-gate, every step): quiet mean=6.567 | during-pulse mean=68.254
```

Two things this adds beyond the innovation-norm result above. First, even the clean baseline sits at `1.96`, not exactly `3.0` — a small, real Q/R-tuning imperfection (mildly underconfident filter), present even with no disturbance at all. Second, the Mahalanobis-gated filter's *quiet* NIS (`6.57`) is more than triple the clean baseline's `2.0`, even outside the pulse where nothing is actively wrong — this is the first hard numeric confirmation of the feedback-loop mechanism already hypothesized below (a false rejection skips `correct()`, `P` stays inflated, which keeps NIS chronically elevated long after the rejection itself).

**Mini report — Euclidean vs. Mahalanobis innovation checks, and why 3σ was the wrong tool for this job.**

- **What's being tested.** The innovation (the term used here in the standard Kalman-filter sense) is `y - v_hat`: the actual measurement minus what the filter currently predicts it should be. An FDC residual check asks whether this vector is "too big" to be explained by normal noise, and rejects the measurement (coasts on gyro alone) if so — the same idea as TRMM's own residual-tolerance test [1, p. 3].
- **Euclidean norm (what `magnetometer_mtb_contamination_test.py` actually does).** `|y - v_hat|` compared against `3·√(trace S)`, where `S = H·P·Hᵀ + R` is the innovation's covariance. This treats all 3 directions as equally uncertain, when they aren't — `S` is anisotropic (bigger along the less-observable axis, where `P` dominates; smaller along `v_hat` itself, where `H`'s null space kills the `P` contribution and only `R` remains). A deviation along the "loose" direction gets judged by the same yardstick as one along the "tight" direction, which is statistically sloppy.
- **Why 3σ, specifically, made it worse.** `3σ` is a 1-D Gaussian convention (±3σ ≈ 99.7% coverage), borrowed here to match the paper's own criterion. But `|y - v_hat|` is a vector *norm*, not a single Gaussian variable — for an (even isotropic) Gaussian vector, the norm follows a **chi distribution** (nonnegative, right-skewed, fatter tail than a Gaussian), so a bound calibrated for 1-D Gaussian tail behavior doesn't transfer cleanly. Measured result: 175/2081 (~8%) quiet-window false rejections, far above the 0.3% a naive 1-D Gaussian reading of "3σ" would suggest — and a chunk of that gap is a feedback effect, too: each false rejection skips `correct()`, so `P` stays inflated, which grows the *next* residual faster than it grows the threshold, snowballing into more rejections.
- **Mahalanobis distance — the natural next step.** Instead of the plain norm, weight the residual by `S⁻¹`: `d² = (y-v_hat)ᵀ·S⁻¹·(y-v_hat)`. This rescales each direction by its own expected spread *before* measuring size, so a fixed-size deviation "costs" the same in `d²` regardless of which direction it points — exactly correcting the anisotropy problem above. Mathematically, if `y - v_hat` is truly Gaussian with covariance `S`, then `d²` is **exactly chi-squared distributed with 3 degrees of freedom** — not an approximation, a direct consequence of the normalization. The threshold comes from the chi-squared quantile for a chosen false-alarm probability (matching "3σ"'s ~0.27%: `chi2.ppf(0.9973, df=3) ≈ 14.16`).
- **Implemented and tested (`mekf_mtb_fdc_maha` in `magnetometer_mtb_contamination_test.py`) — and it came out WORSE, not better.** Both gates reject all 6/6 pulse steps, but the Mahalanobis gate has a *higher* false-rejection rate outside the pulse (272/2081, ~13%, vs. 175/2081, ~8% for the Euclidean gate) and a *larger* residual error on b3 during the pulse (`-1.30°` vs. `-0.24°`). The theoretically "correct" statistic underperformed the simpler one, empirically — exactly the kind of result this project's methodology is built to catch rather than assume away. Likely cause: `S⁻¹` weights each direction by its *inverse* variance, so the direction where `S` is smallest (along `v_hat` itself, where `H`'s null space removes the `P` contribution and only `R` remains) gets amplified the most in `d²` — ordinary sensor noise in that otherwise-irrelevant direction now counts disproportionately, on top of the same feedback loop both gates share (a false rejection skips `correct()`, so `P` stays inflated, growing the next residual/threshold together). The Mahalanobis guarantee (`d²` exactly chi-squared) only holds if `S` truly matches the residual's actual covariance at every step — an assumption this feedback loop quietly breaks. Not a reason to prefer the simpler Euclidean gate in general, but a concrete demonstration that the "statistically correct" generalization isn't automatically the better one in a closed-loop system — worth validating empirically rather than assuming from the math alone.
- **Follow-up: tried the "proper" fixes (df=2 threshold, projecting out the null axis) — neither recovered Euclidean's performance.** Correcting the chi-squared comparison to df=2 (`11.83` instead of `14.16`) made false rejections *worse* (291/2081) — it only tightens the cutoff, it doesn't touch the per-axis `1/S` weighting that's amplifying noise. Projecting the innovation onto the 2 directions `H` actually spans before computing `d²` (removing the null axis from the statistic entirely) helped slightly over the naive df=2 fix (282/2081) but still underperformed Euclidean's 175/2081. Conclusion: Mahalanobis's weakness here isn't a labeling error (wrong df) — it's structural (inverse-variance weighting amplifies noise on any axis where `S` is small, whether that axis is truly uninformative or just transiently confident). Decision: keep the Euclidean gate for this sensor; not worth the added machinery (S regularization) to rescue Mahalanobis for a case it's structurally bad at.
- **Soft gate — inflate `R` instead of skipping `correct()` (`mekf_mtb_fdc_inflate`).** A standard alternative to hard rejection in adaptive/robust Kalman filtering: rather than discarding the measurement outright when it fails the gate, keep correcting every step but inflate `sigma` by `max(1, resid/threshold)` — so `P` never stalls the way it does under hard rejection (avoiding that specific feedback loop), at the cost of letting some of a genuinely bad measurement leak through at reduced weight instead of zero weight. First version triggered at the same 3σ bound as the hard gates and came out weakest of all three: `diff=(-1.33°, 0.87°, 1.87°)`, barely better than no FDC (`-1.81°, 1.15°, 2.68°`) — the inflation ratio only averaged ~1.27× during the pulse (so `R` grew ~1.6×), too mild to matter, because 3σ is a high bar for a *soft* response to even trigger at. Lowered the trigger to **2σ** (a gentler response can afford to fire earlier than a hard gate, without paying the same false-rejection cost): now triggers on all 6/6 pulse steps (mean ratio 2.17×, `R` up ~4.7×) and improves to `diff=(-0.72°, 0.37°, 0.92°)` — a real improvement over the 3σ-trigger version and over no-FDC, but still behind both hard gates (`-0.07°`/`-0.13°` on b1). The lesson holds either way: a linear-in-ratio inflation law, even triggered earlier, doesn't fully neutralize a disturbance this size the way hard rejection does — some leakage is inherent to "discount, don't discard."

## Sensor Measurement Noise — Grounding Q/R in Real Datasheets

`SIGMA_GYRO`, `SIGMA_BIAS_RW`, and `SIGMA_SENSOR` in `config.py` were originally hand-picked
orders of magnitude. This subsection grounds them in real hardware specs instead, and
records exactly what to read off a datasheet for each sensor type so the method, not just
the resulting number, is reproducible.

**Provenance.** The specific part numbers and spec values below were pulled from public
datasheets/manufacturer pages using an AI web search (Claude), not read and interpreted
by hand. The right way to get these numbers on a real program isn't reading only a datasheet
, it's measuring the specific unit (Allan variance run, magnetometer calibration
against a known field) and computing the noise statistics from that data directly;
datasheet values are nominal/typical and can differ from the as-built unit.

**Gyro — read the Allan variance plot, not a single spec line.**
A gyro datasheet's Allan deviation plot (or the two summary numbers most datasheets pull
from it) gives two different noise mechanisms, and only one of them is `SIGMA_GYRO`:

- *Angle Random Walk (ARW)*, units °/√h — the flat `τ^-1/2` region at short averaging
  time. This is the gyro's white-noise angle-error growth rate and maps directly to the
  filter's gyro measurement noise:
  `SIGMA_GYRO [rad/√s] = ARW [°/√h] × (π/180) / 60`.
- *Bias instability*, units °/h — the flat minimum (the "knee") of the Allan deviation
  curve. This is **not** the same noise type as rate random walk — it's flicker/pink
  noise, best modeled with a first-order Gauss-Markov process, not a pure random walk.
  Using it directly as `SIGMA_BIAS_RW` (which wants a `τ^+1/2`-region random-walk
  coefficient, units °/h/√h) is a unit/physics mismatch; most datasheets don't publish
  the true RRW number at all, so bias instability is often used as a practical
  stand-in anyway — worth flagging as an approximation, not a derivation, if used that way.

  Example: Sensonor STIM300 (tactical-grade MEMS IMU) — ARW = 0.15°/√h, bias
  instability = 0.3°/h.
  → `SIGMA_GYRO` = 4.36e-5 rad/√s (vs. the hand-picked 1e-3 — off by ~23x)
  → bias instability = 1.45e-6 rad/s (flagged above, not a direct `SIGMA_BIAS_RW` substitute)

**Vector sensor (magnetometer) — noise floor is usually NOT the dominant term.**
Two numbers matter, and the smaller one is often irrelevant:
- Sensor noise density, units nT/√Hz (or an RMS-noise-at-a-given-sample-rate table) —
  converts to an equivalent angle via `sigma_angle = sigma_B / |B_local|`, using the
  local geomagnetic field magnitude (~25,000-45,000 nT in LEO).
- Earth field *model* uncertainty (IGRF) — typically ~1% of field magnitude at LEO,
  i.e. a few hundred nT. This is usually larger than the sensor noise floor and is the
  real accuracy bottleneck for magnetometer-based attitude determination.

  Example: PNI RM3100 (20 nT RMS noise @ 100 cycle-count) vs. IGRF at ~30,000 nT field:
  → sensor-noise-only angle = 0.038°
  → IGRF model-uncertainty angle = 0.573° ← this is the one that should set `R`
  → (the hand-picked `SIGMA_SENSOR` = 0.5° turns out to already be close to this)

**Sun sensor / Earth (horizon) sensor — read the accuracy spec directly, 1σ vs. 3σ matters.**
These are usually given as a single "accuracy" number in degrees, but check whether it's
1σ or 3σ (EOL specs are often 3σ) before using it as `R`'s standard deviation — dividing
a 3σ spec by 3 is the difference between a well- and badly-calibrated filter.
- Sun sensors range widely by design (coarse analog vs. fine digital): Sinclair SS-411
  <1.5°, Sinclair SS441 (digital, ±70° FOV) 0.1°, Bradford Space Fine Sun Sensor 0.03°.
- Earth/horizon sensors (IR thermopile-based) cluster tighter: CubeSpace Earth Horizon
  Sensor 1° (3σ), CubeIR <1.5°, Solar MEMS HSNS <1° (3σ, EOL), research 9-sensor IR
  module 0.5° (two-axis).

**Sources:** [STIM300 datasheet](https://www.safran-group.com/sites/default/files/2022-05/safran-sensing-technologies-ts1524r26-stim300-datasheet.pdf) ·
[RM3100 user manual](https://www.pnicorp.com/wp-content/uploads/RM3100-RM2100-Sensor-Suite-User-Manual-V11.0.pdf) ·
[Geomagnetic field models for ADCS](https://arxiv.org/pdf/2506.19588) ·
[Sun sensors market overview](https://blog.satsearch.co/2020-02-12-sun-sensors-an-overview-of-systems-available-on-the-global-marketplace-for-space) ·
[NSS CubeSat Sun Sensor datasheet](https://www.cubesatshop.com/wp-content/uploads/2016/06/NSS_Cubesat_Sun_Sensor_2a-.pdf) ·
[CubeSpace Earth Horizon Sensor](https://satsearch.co/products/cubespace-gen2-cubesense-earth) ·
[CubeIR](https://www.cubespace.co.za/products/adcs-components/cube-ir/) ·
[Solar MEMS HSNS](https://satsearch.co/products/solarmems-hsns-horizon-sensor-for-nanosatellites)

## main.py Integration — True vs. Estimated, with Datasheet-Grounded Noise

Full closed-loop run with `NOISE_ENABLED=True` using the STIM300/CubeSpace-derived
`SIGMA_GYRO`/`SIGMA_SENSOR` values above (`DISTURBANCES_ENABLED=False`, no bias/misalignment).

**Architecture.** `main.py` only runs the simulation loop and writes `log_control_on_estimate.csv`
/ `log_control_on_truth.csv`; `analyze_main_results.py` reads those logs back in and owns all
plotting/analysis. Keeps the sim reproducible independent of whatever analysis is being iterated on.

**Multi-rate loop.** Estimator/physics run at `DT_EST=0.1s`; the control law only
recomputes `u` every `DT_CTRL=1.0s`, holding it constant (zero-order hold) in between
— matching a real flight computer's separate ADCS/guidance cadences instead of running
both at one rate. Motivated directly by an earlier single-rate `dt` sweep: max
true-vs-estimated angle error dropped from 3.09° (`dt=1.0`) to 0.31° (`dt=0.1`), a real
gyro-sampling/discretization effect, not noise.

![Attitude error and control torque, true vs estimated](mekf_noise_attitude_control_comparison.png)
![True physical body-to-reference alignment](mekf_trace_BR_physical_alignment.png)
![Attitude error vs control torque vs mission mode](mekf_error_vs_control_mode_correlation.png)

Mean quaternion angle error 0.18°, max 1.22° (at a normal mode-transition instant, nothing
unexplained remaining). Control effort (`||u||`) was nearly identical whether the controller
closed the loop on the true state or the MEKF estimate. Visually correlating the error plot
against control torque and mission-mode transitions (3rd plot) shows the error spikes line up
exactly with the control-torque spikes at every mode transition, decaying back down between
transitions — consistent with `predict()`'s constant-angular-velocity-over-`dt` assumption
lagging behind the actual control-induced angular acceleration until the next gyro sample
catches up.

Known limitation: `u = -K*attitudeError - ...` reacts directly to the noisy estimate every
control cycle, so some torque chatter is just the controller "correcting" sensor noise, not
real attitude error — a dead-zone or lower-bandwidth gain would reduce actuator wear for no
pointing-accuracy cost. Not fixed here.

`DISTURBANCES_ENABLED` was left off here deliberately: the isolated sensor failure-mode scripts
(magnetometer, sun sensor, earth sensor) already cover bias/disturbance behavior in more
controlled detail, and estimation and control are designed/tested independently by intent —
wiring a disturbance into the full closed-loop sim would mostly re-demonstrate the same
mechanism with more moving parts, not add new information.

## Process Noise Q — Derivation and the Monte Carlo NIS Consistency Check

**Q, with vs. without a bias state.** The plain `MEKF` class (no bias state) uses
`Q = sigma_g² · dt · I(3)` — the direct angle-random-walk term, nothing else.
`MEKFBias` (6-state, `[dtheta, bias]`) uses the fuller, coupled form, since
`dtheta_dot` includes a `-db` term (bias noise leaks into the attitude error through
that coupling):

```
Q[:3,:3] = sigma_v²·dt + sigma_u²·dt³/3   (attitude: direct ARW + bias noise picked up via double integration)
Q[:3,3:] = Q[3:,:3] = -sigma_u²·dt²/2     (cross-covariance, same eta_u, single vs. double integration)
Q[3:,3:] = sigma_u²·dt                    (bias's own direct random-walk term)
```

Same structure as the classic position/velocity pair driven by white acceleration
noise (`Q ∝ [[dt³/3, dt²/2],[dt²/2, dt]]`) — `dtheta` plays "position," `db` plays
"velocity." Standard discretization for a 2-state (angle, rate-bias) random-walk
pair: **Crassidis, J.L. & Markley, F.L., *Fundamentals of Spacecraft Attitude
Determination and Control*, Ch. 7**.

**Monte Carlo NIS consistency check (N=200 trials/test).** Ran the 4 isolated
magnetometer failure-mode tests (`monte_carlo_nis_consistency.py`, each test's own
windows: steady-state / quiet-pulse / pre-post) through 200 independent noise-seed
trials each, pooling per-step NIS within each window and comparing the pooled mean
against the chi-squared(df=3) 95% confidence bound (expected mean = 3):

| Test | Window | Mean NIS | 95% bound | Result |
|---|---|---|---|---|
| Calibration bias | clean, steady | 1.994 | [2.990, 3.010] | INCONSISTENT |
| Ephemeris/nav error | clean, steady | 1.994 | [2.990, 3.010] | INCONSISTENT |
| MTB contamination | clean, quiet | 2.002 | [2.993, 3.007] | INCONSISTENT |
| MTB contamination | clean, pulse | 1.966 | [2.863, 3.140] | INCONSISTENT |
| TMI disturbance | clean, pre | 2.520 | [2.981, 3.019] | INCONSISTENT |
| TMI disturbance | clean, post | 1.996 | [2.992, 3.008] | INCONSISTENT |

Every "clean" (correctly-modeled, no injected disturbance) filter comes out ~2.0
instead of ~3.0, flagged inconsistent across all 4 independent tests and 200 seeds
each — not sampling luck, a persistent, reproducible gap. Ruled out as a `Q`/`R`
mismatch with the injected noise: these 4 scripts use the same `sigma_g`/`sigma_mag`
values for both noise injection and the filter's `Q`/`R`, so that's not it either.

**Root cause: NIS's expected value of 3 (df=3) is the wrong comparison — it should
be 2.** `H = [v̂×]` has `H v̂ = 0` (the single-vector-sensor rank-2 null space from
earlier in this project), and the measurement noise model (`n = η×v`) is *always*
exactly perpendicular to `v̂` too — same null direction. Projecting `S = HPHᵀ+R`
onto `v̂`: `HPHᵀ` contributes nothing there (`H`'s null space), so `v̂ᵀSv̂ = σ²`, pure
`R`. The innovation's component along `v̂` is identically zero (not just small) by
construction of the noise model, so `NIS = νᵀS⁻¹ν` only ever draws on `S⁻¹`'s two
eigendirections where `H` actually has sensitivity — a genuine 2-term sum, not 3.
`R`'s isotropic `σ²·I(3)` assigns real assumed variance along `v̂` to keep `S`
invertible, but no real randomness ever fills that slot: `E[NIS] = 2`, confirmed via
a worked example (`v̂ = b2`, `H` and `S` go diagonal, middle term `ν2²/σ²` has
`ν2 ≡ 0` identically for any noise draw). The filter isn't actually underconfident —
the chi-squared(df=3) bound used in these tests' own comments was the wrong target.

**Future extension: sweep noise level/altitude, not just seed.** The N=200 runs above
all sweep the random seed under a FIXED, correctly-specified noise model (same
`sigma` injected and assumed) — a calibration-consistency test. A different, useful
axis: sweep the actual injected noise magnitude (or an altitude-dependent SNR
degradation, directly modeling the TRMM boost-phase event above) while holding the
filter's `R` fixed at its nominal value, and check whether the NIS-driven
R-inflation FDC detects and compensates for the growing mismatch automatically, vs.
a filter with no adaptive mechanism silently becoming miscalibrated as the real
noise grows. Not implemented this session.

## Persistent Sensor Bias: Why Single-Sensor NIS Is Blind, and the Redundancy Fix

**Single-sensor NIS cannot see a persistent (constant) misalignment at steady state.**
Tested directly: `magnetometer_bias_test.py`'s `BIAS_ANGLE` swept from 0.5° (the
original TRMM-quoted value) up to 20° (40x the sensor noise `sigma_mag=0.5°`) —
steady-state NIS stayed at ~2.0 regardless (2.000, 2.000, 2.000, 2.001, 2.002). The
first few steps DO spike hard (NIS=86, 33, 15, ... at a 20° bias) but decay back to
~2 within ~20 steps. Reason: with one vector sensor, the attitude estimate IS
"whatever best explains that sensor's measurement" — there is no second, independent
source of truth inside the filter to disagree with it. A constant rotation bias is
indistinguishable from "the body really is rotated that much," so the filter
converges to absorb it, and the residual returns to the ordinary noise floor not
because the bias went away but because the estimate rotated to match it. NIS catches
the transient (before convergence) but is structurally blind to the steady state,
because with one sensor the system is never overdetermined — there's always an
attitude that makes the residual small.

**Adding a second, independent, unbiased sensor makes the bias observable again.**
Tested: magnetometer (biased) + sun sensor (clean, `sigma_sun=0.2°`), both corrected
sequentially each step, same scenario. Steady-state NIS now climbs monotonically with
the bias instead of staying flat:

| Bias angle | mag NIS | sun NIS | combined |
|---|---|---|---|
| 0° (sanity) | 2.028 | 1.991 | 4.020 |
| 0.5° | 2.116 | 2.019 | 4.135 |
| 2.5° | 4.232 | 2.686 | 6.918 |
| 5.0° | 11.098 | 4.848 | 15.946 |
| 10.0° | 40.469 | 14.075 | 54.544 |
| 20.0° | 173.350 | 55.550 | 228.900 |

Why the *sun* sensor's own NIS rises too, even though it's never biased: with one
sensor, the filter's state is free to chase the magnetometer's bias with no penalty.
With two, the state has to compromise between "what the mag implies" and "what the
sun sensor implies" — pulling the estimate toward the mag's biased reading pulls it
*away* from where the sun sensor says it should be, so the sun sensor's own residual
grows too. Neither sensor's residual can be driven to zero simultaneously once they
disagree — that's the overdetermined system becoming visible as a non-vanishing
steady-state residual on both channels, not just the bad one.

**NIS-driven R-inflation (already used elsewhere in this project, e.g. the TMI test)
would mitigate but not fix this.** Per-sensor inflation reacts to the mag channel's
own elevated NIS by down-weighting it, shifting trust toward the sun sensor — correct
and targeted, since each sensor's inflation gates on its own NIS. But it's reactive,
not diagnostic: it never learns "the magnetometer is off by X°," it just
perpetually discounts it (R stays inflated forever, since the bias never goes away),
and the achievable correction is bounded by how much the other sensor actually
constrains (one vector fixes 2 of 3 axes; two independent non-parallel vectors fix
all 3, TRIAD-style, so most but not necessarily all of the error is recoverable).
Not run this session — the predicted direction is a large reduction in diff-from-
truth with NIS on the mag channel staying chronically elevated rather than returning
to ~2.

**The actual fix (what TRMM itself did): cross-calibration via the rotation-invariant
dot product, not R-inflation.** The angle between any two measured vectors is
attitude-independent: `v_B1·v_B2 = (A_BN v_N1)·(A_BN v_N2) = v_N1·v_N2` for *any*
`A_BN`, since `A_BN` is orthogonal. So the measured dot product should always match
the known inertial one, regardless of the spacecraft's actual orientation. If sensor
2 carries a fixed bias rotation `R_bias`, its measurement is `v_B2 = R_bias·(A_BN
v_N2)`, giving

```
v_B1 · v_B2 = v_N1 · (A_BNᵀ R_bias A_BN v_N2)  ≠  v_N1 · v_N2   (in general)
```

a nonzero residual `δ = arccos(v_B1·v_B2) − arccos(v_N1·v_N2)` that persists
regardless of attitude. Averaging `δ` over many samples at different attitudes (to
average out ordinary noise) isolates `R_bias` directly — the same invariant TRIAD/
QUEST already use to solve for attitude from two vectors, applied here as a
diagnostic instead. This is literally what TRMM's actual fix was: not an adaptive
filter gain, but re-deriving and uplinking the correct TAM alignment matrix once the
persistent bias was identified (see the TRMM reference doc, "Root cause found Nov.
16, 2001").

**This is the general principle underlying every multi-sensor FDC scheme in this
project** (the Euclidean/Mahalanobis innovation gates, R-inflation, and this
cross-calibration idea are all instances of it): a single sensor, taken alone, can
never be checked against anything but its own filter-internal expectation — bias and
truth both "work." The moment there are two or more independent measurements of the
same underlying quantity, disagreement between them becomes detectable, and the
response can range from soft (down-weight the outlier via inflation — effectively a
reliability-weighted average, trusting each sensor in inverse proportion to how much
it currently disagrees) to hard (reject it entirely via a gate) to corrective
(solve for and remove the bias itself, as above). Redundancy, not cleverer gating
math on one channel, is what makes persistent-bias detection possible at all.

## Failure Mode Summary

All documented/modeled failure modes in one table. "Classification" is bias/variance/both per the windowed mean/std diagnostic above; "N/A" marks system-level or `R`-mismatch cases that aren't a disturbance on `v_N`/`v_B` at all, so the classification doesn't apply.

| Failure mode | Sensor | When | Classification | Plausibility | Status / fix |
|---|---|---|---|---|---|
| FOV-edge glint spike | Sun sensor | ~2x/orbit, terminator crossing | BIAS (active window) | Real mechanism; 1.5° magnitude invented | Euclidean 3σ gate (best of 3). Diff 0.91°→0.55° |
| Torquer-bar (MTB) contamination | Magnetometer | MTB firing windows | BIAS (pulse, decays after) | Real mechanism; 30s/2500nT invented | Euclidean 3σ gate (best of 3). Diff 3.43°→0.86° |
| Unmodeled TMI instrument field | Magnetometer | Continuous, TMI powered | BOTH, dt-dependent | Real instrument/spin rate (31rpm); amplitude invented | NIS-driven R-inflation wins (diff 0.351°→0.133°); Euclidean gate helps weakly (→0.195°, only 2/1636 rejections); Mahalanobis worst |
| Alignment-matrix bias (orthogonality bug) | Magnetometer | Continuous/persistent | BIAS (clean, constant) | Actual TRMM bug, ran ~3 months | Not implemented. Real fix: ground recalibration + uplinked table |
| Ephemeris/position error (magnetic) | Magnetometer | Grows between uploads, worse after burns | BIAS (clean, flat) | Directly documented, 50km threshold | Not implemented. `sqrt(P_ii)` identical to clean — filter can't tell |
| Along-track ephemeris error → pitch | Earth sensor reference | Grows between uploads, worse after burns | BIAS (same mechanism, concentrated on pitch) | Documented OD/navigation issue | Skipped — redundant with magnetic case. Interesting wrinkle: FDC could reject the *good* correction at an upload |
| Stale field-model epoch (1995 IGRF) | Magnetometer | Secular, calendar-time | BIAS (deterministic/stale) | Documented, real | Not implemented |
| Sun-interference SNR degradation | Earth sensor | Altitude-dependent, continuous over boost | N/A (`R` growing, not a disturbance) | Headline TRMM event | Skipped — belongs to deferred NIS/NEES project |
| ORS quadrant-transition spikes | Earth sensor | Recurring, every orbit at quadrant transitions | BIAS (periodic pulse) | Real hardware quirk | Skipped — same mechanism as MTB/glint, nothing new |
| Non-white measurement noise (model mismatch) | Sun sensor | Continuous | N/A (correlated noise, not bias/variance) | Directly documented (DSS residuals) | Not implemented. Leaks into gyro-bias state as a false orbit-period oscillation |
| Missed yaw update → Safehold cascade | Sun sensor, system-level | ~2x/orbit near orbit noon, only cascades if a prior ESA spike already pushed yaw error too high | N/A (system-level cascade) | Real TRMM flight event (Aug 13, 2001) | Skipped — needs an intermittent schedule + fault isolation + mode-escalation policy, not a bigger gate |
| Filter-level FDC trip (P divergence / NIS) | All sensors, filter-internal | Any time internal consistency fails | N/A (filter health, not per-sensor) | Real TRMM safety net | Not implemented. Needs a sliding-window NIS/`trace(P)` check — deferred NIS/NEES project |

Why the same `P`-blindness but only MTB trips the innovation check: it's the disturbance's *magnitude*, not its mechanism. `ΔB=520 nT` for TMI corresponds to roughly a 1° angular perturbation (~2×`σ_mag`) — intentionally sized to land within the sensor's own normal noise scatter, so no single sample stands out even though it still shifts the aggregate statistics. `ΔB=2500 nT` for MTB is ~5× larger (~4.8° angular, ~9.5×`σ_mag`), well outside the normal 3σ band, so it pokes out as a clear single-sample outlier instead of blending into the noise floor.
