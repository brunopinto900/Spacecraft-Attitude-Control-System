# Spacecraft Attitude Control System

This repository contains a simulation of a satellite in low Earth orbit (LEO). It models the behavior of the satellite and includes functionality for computing orbital dynamics, satellite attitude, and visualizing the satellite's behavior in different operational modes.

The satellite performs four main mission modes:
- **Init Mode**: Startup/boot conditions before the first mode decision.
- **Nadir Mode**: The satellite points toward the Earth (nadir pointing).
- **Sun Mode**: The satellite points toward the Sun for solar energy collection.
- **Comms Mode**: The satellite aligns to communicate with a relay satellite in Geostationary Earth Orbit (GEO).

The satellite’s reference attitudes are provided by Direction Cosine Matrices (DCMs), and the attitudes are represented using Modified Rodrigues Parameters (MRP). The control law used for attitude stabilization is a Proportional-Derivative (PD) controller, which ensures precise tracking of the reference attitudes in all mission modes.

## Video of a 3D Simulation
[Watch the video](https://raw.githubusercontent.com/brunopinto900/Spacecraft-Attitude-Control-System/main/media/mars_satellite_medium.mp4)


## Model Fidelity

The orbit model is an idealized two-body circular Keplerian orbit: no J2 oblateness, drag, third-body effects, solar pressure, gravity-gradient torque, etc. This is not a numerical-integration error — the propagated angle `θ(t) = θ₀ + θ̇·t` is the exact solution for a constant-rate circular orbit — it's a scope limit of the orbit model itself, and one that no finite list of added perturbation terms actually closes: there is always some unmodeled effect left over (higher-order gravity harmonics, non-uniform atmospheric density, outgassing, attitude-dependent solar pressure, ...). Chasing propagation fidelity is a losing game.

That is precisely the reason attitude/orbit **estimation** exists as its own discipline rather than "simulate it well enough": a Kalman filter's process noise `Q` is the formal acknowledgment that propagation is wrong in ways that can't be enumerated, and the filter stays correct (or honestly uncertain) by continually correcting against sensor measurements rather than trusting propagation alone. This is also what actually happened on TRMM during its reboost — sensor data, not better orbital mechanics, is what kept attitude knowledge valid through an event the nominal model didn't capture.

**Scope assumption — orbit position is treated as known.** The Earth/nadir sensor's reference vector, `v_N_nadir(t) = -r̂(t)/|r̂(t)|`, is computed directly from the propagated orbit position, so any unmodeled orbit error (see above) feeds straight into the attitude estimate, not just into the orbit. A fully rigorous system would run a separate **orbit determination (OD)** estimator (e.g. GPS-fed, or ground-station ranging/Doppler) producing `r̂(t)` with its own uncertainty, feeding that into the attitude filter. This project assumes OD error is negligible relative to attitude-sensor error — a reasonable approximation in practice (GPS-based OD is typically meter-level, which at LEO altitude is an arcsecond-level nadir-direction error, versus arcminute-to-degree-level attitude sensor noise) — but it is an assumption, not something this model actually estimates.

## Features
- **Orbital Mechanics**: Calculates orbital elements and transforms them between inertial and Hill frames.
- **Satellite Attitude**: Computes and displays satellite attitude using Direction Cosine Matrices (DCM) and Modified Rodrigues Parameters (MRP).
- **Mission Modes**: Allows switching between different operational modes (e.g., Sun-pointing, Nadir-pointing, etc.).
- **Visualization**: Supports 2D/3D visualizations of the satellite’s behavior and attitude.
- **Configurable Settings**: Easily configurable parameters for mission setup and visualization preferences.

## Onboard Sensors (Attitude Estimation Sub-Project)

Attitude estimation (MEKF) is being developed as a sub-project, with a general-purpose onboard sensor suite:

- **Gyroscope** — redundant 3-axis rate gyros; propagates attitude between updates and feeds the MEKF's process model.
- **Sun sensor** — fine sun-vector reference (used in Sun Mode).
- **Horizon/Earth sensor** — nadir reference for nadir-pointing operation (used in Nadir Mode).
- **Star tracker** — images star patterns, matches them against a catalog, and outputs a full attitude solution each frame (not a single vector, unlike the other sensors above). LEO-specific failure mode: dropout/blinding whenever the Sun or sunlit Earth falls inside the baffle's stray-light exclusion cone (faint starlight gets swamped or the detector saturates). Modeled in `mekf_star_tracker_test.py` as a fault-injection window (just skip the correction for a stretch, propagate on gyro alone), same spirit as the TRMM sun-interference scenario below.

  Mission-analysis note (geometry only, doesn't change the filter math): this is really two separate, generally non-overlapping exclusion cones — one centered on nadir (Earth-blocked, half-angle `arcsin(R_Earth / orbit_radius)`, bigger at lower altitudes) and one centered on the Sun line (Sun-blinded, roughly fixed angular size, largely altitude-independent). Since they're centered on different directions, there's almost always sky left over outside both, which is why real missions can run a star tracker continuously provided its boresight is mounted so neither cone sweeps across it. The test's dropout window is a simplified stand-in for whatever stretch of orbit this real geometry would actually block, not a model of the geometry itself.
- **Magnetometer** — backup vector reference, used when the primary attitude reference is degraded or unavailable.

TRIAD / Davenport's q-method (see `triad_and_davenport.py`) are used only for **initialization** — computing the initial attitude estimate `q0`/`sigma0` from two vector measurements before the MEKF starts recursive estimation.

This sensor suite runs across all four mission modes (INIT/SUN/NADIR/COMMS) in the simulation above, which also lets it exercise the MEKF against varied attitudes and rates rather than a single nadir-only profile. The filter's sensor-selection logic is designed to fall back to a healthy vector sensor when the primary reference degrades or drops out — a general redundancy/failover capability, not tied to any specific mission.

Real-world motivation: this failover behavior is informed by the Tropical Rainfall Measuring Mission (TRMM) spacecraft, whose Earth Sensor Assembly experienced sun-interference-driven signal degradation during an orbit-raising maneuver, prompting a switch to a backup Kalman-filter-based attitude determination mode until the primary sensor recovered [1].

[1] *TRMM attitude determination during the 2001 orbit-raising maneuver* — cite the specific paper/report here.

## Single-Vector Sensor Observability

A single vector measurement (`H = [v̂_B×]`, rank 2) can only constrain rotation about the two axes perpendicular to the measured direction; rotation about the measured direction itself is in `H`'s null space and is not directly observed. Three sensor tests (`mekf_sun_sensor_test.py`, `mekf_earth_sensor_test.py`, `mekf_earth_sensor_nadir_pointing_test.py`) explore what happens to that unobservable axis under different motion scenarios, with the same initial attitude error injected in each:

- **Sun sensor, static spacecraft**: the measured direction never changes, so the null-space axis never changes either — that axis's error is frozen forever (confirmed: stuck at -5.78° for the whole run).
- **Earth/nadir sensor, static spacecraft**: the spacecraft doesn't rotate, but nadir sweeps through different inertial directions as the orbit progresses, so the null-space axis itself rotates. Different corrections at different times end up covering all 3 axes (confirmed: initially-frozen axis converges to ~0° by the end of one orbit). No gyro/rotation coupling involved here — `w=0` throughout, propagation is the identity, convergence comes entirely from the reference vector moving.
- **Earth/nadir sensor, commanded nadir-pointing**: one body axis is locked onto nadir forever (`v̂_B` constant), so the null-space axis *never* changes — naively, that axis should stay unobservable forever, like the sun-sensor case. It doesn't: it drains to ~0° within ~10% of one orbit anyway.

**Why the nadir-pointing case converges despite a fixed null space.** Nadir-pointing requires the body to physically rotate (about the orbit-normal axis, not about the stuck axis), and that rotation mixes the stuck axis's error with an observable one between measurements — but the mechanism is more specific than "propagation moves the error." Checking the filter's covariance `P` directly: a pure rotation of an isotropic `P` leaves it exactly isotropic (no new correlation). The cross-correlation between the stuck axis and the observable axes is actually seeded by the **correction step itself** (the Joseph-form covariance update mixes states through the Kalman gain, even though `H` never senses the stuck axis directly) — propagation then redistributes that correlation each cycle, letting each correction drain a little more of it. So the stuck axis isn't recovered by rotation alone, or by correction alone, but by the two alternating: correction seeds a correlation, propagation spreads it, repeat.

This correlation-based recovery is a property of running a *recursive filter with memory* (a covariance `P` carried and updated across time) — it is not available to a memoryless point solver like TRIAD/Davenport, which requires two simultaneous non-parallel vectors to resolve all 3 attitude DOF and has no mechanism to let one measurement's information leak into an axis it doesn't directly see. With only one vector sensor and no second reference, TRIAD/Davenport would leave that axis permanently, structurally undetermined, with no possibility of indirect recovery.

Note also: the body frame being orthonormal (`b1 = b2 × b3`) is **not** the mechanism either, despite being tempting — any valid attitude estimate, right or wrong, is automatically orthonormal (rotations are a closed group), so orthonormality carries no information about which specific rotation is correct. If it were the mechanism, the stuck axis would converge *instantly*, in the same step as the other two; instead it visibly lags by many correction cycles, which is the direct evidence against this explanation and for the covariance-correlation one.

## Tests
This project includes a set of tests to ensure that the code works as expected. The tests cover the following functionality:

- **Orthonormality**: Verifies that the transformation matrices are orthogonal.
- **Axes Definitions**: Validates the satellite's orientation in the Hill frame.
- **Continuity**: Ensures the continuity of the transformation matrices over time.
- **Inverse Transform**: Verifies that the inverse transformation produces correct results.
- **Angular Rate**: Ensures that the angular rate is computed correctly for the satellite’s motion.

## Running the Tests
To run the tests, write in the terminal: "pytest -v"

## Running the Script
To run the main simulation script, execute the following command in the terminal: python3 main.py

## Configure Simulation
The configuration file config.py contains key parameters for the simulation. These parameters control various aspects of the satellite's behavior, orbit, and visualizations. Here's a breakdown of each parameter:

### Planet and Orbit Parameters

- **R_planet**: Radius of the Planet (in kilometers). Default is 6378.137 km (Earth).
- **h**: Altitude of the Low Earth Orbit (LEO) in kilometers. Default is 350 km.
- **mu**: Gravitational parameter for the Planet (in km³/s²). Default is 398600.4418 km³/s² (Earth).
- **r_LEO**: The total radius of the Low Earth Orbit (LEO), which is R_planet + h. Default is 6728.137 km (Earth).
- **r_GEO**: The radius of the Geostationary Earth Orbit (GEO), which is 42164.0 km, used by the relay satellite in Comms Mode.

### Display Settings

These settings control how the simulation is visualized:

- **PLOT_OFFLINE**: If set to True, plots offline data including satellite attitude, angular velocity error, attitude and angular velocity references, and control effort. Default is False. This mode disables interactive plotting and allows plotting in offline mode, such as for generating reports or analyzing results after the simulation runs.
- **ANIM_3D**: If set to True, enables 3D animation of the satellite's behavior. Default is False.
- **SHOW_ATTITUDE**: If set to True, shows the satellite’s attitude (its orientation or pointing direction). Default is True.

#### Note: Only one visualization option can be True at any time. You should choose either ANIM_3D for 3D animation or SHOW_ATTITUDE for attitude visualization, but not both simultaneously. The visualization settings are mutually exclusive.
