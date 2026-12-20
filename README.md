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
- **Star tracker / horizon sensor** — primary nadir/attitude reference for nadir-pointing operation (used in Nadir Mode).
- **Magnetometer** — backup vector reference, used when the primary attitude reference is degraded or unavailable.

TRIAD / Davenport's q-method (see `triad_and_davenport.py`) are used only for **initialization** — computing the initial attitude estimate `q0`/`sigma0` from two vector measurements before the MEKF starts recursive estimation.

This sensor suite runs across all four mission modes (INIT/SUN/NADIR/COMMS) in the simulation above, which also lets it exercise the MEKF against varied attitudes and rates rather than a single nadir-only profile. The filter's sensor-selection logic is designed to fall back to a healthy vector sensor when the primary reference degrades or drops out — a general redundancy/failover capability, not tied to any specific mission.

Real-world motivation: this failover behavior is informed by the Tropical Rainfall Measuring Mission (TRMM) spacecraft, whose Earth Sensor Assembly experienced sun-interference-driven signal degradation during an orbit-raising maneuver, prompting a switch to a backup Kalman-filter-based attitude determination mode until the primary sensor recovered [1].

[1] *TRMM attitude determination during the 2001 orbit-raising maneuver* — cite the specific paper/report here.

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
