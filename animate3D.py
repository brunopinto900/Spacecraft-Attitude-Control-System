
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
import matplotlib          # import the module first
matplotlib.use('TkAgg')  # or 'Qt5Agg' if you have PyQt5 installed


# ============================================================
# MODE ENUM
# ============================================================
INIT = 0
SUN_MODE = 1
NADIR_MODE = 2
COMMS_MODE = 3

# ============================================================
# Utility functions
# ============================================================

def rotate_points(points, R):
    return points @ R.T

def make_cube(center, size):
    cx, cy, cz = center
    s = size / 2
    v = np.array([
        [cx-s, cy-s, cz-s],
        [cx+s, cy-s, cz-s],
        [cx+s, cy+s, cz-s],
        [cx-s, cy+s, cz-s],
        [cx-s, cy-s, cz+s],
        [cx+s, cy-s, cz+s],
        [cx+s, cy+s, cz+s],
        [cx-s, cy+s, cz+s],
    ])
    faces = [
        [v[0], v[1], v[2], v[3]],
        [v[4], v[5], v[6], v[7]],
        [v[0], v[1], v[5], v[4]],
        [v[2], v[3], v[7], v[6]],
        [v[1], v[2], v[6], v[5]],
        [v[0], v[3], v[7], v[4]],
    ]
    return v, faces

def make_panel(center, normal, width, height):
    normal = normal / np.linalg.norm(normal)
    tmp = np.array([1,0,0])
    if abs(np.dot(tmp, normal)) > 0.8:
        tmp = np.array([0,1,0])
    u = np.cross(normal, tmp); u /= np.linalg.norm(u)
    v = np.cross(normal, u); v /= np.linalg.norm(v)
    hw = width / 2
    hh = height / 2
    p1 = center + u*hw + v*hh
    p2 = center - u*hw + v*hh
    p3 = center - u*hw - v*hh
    p4 = center + u*hw - v*hh
    return [p1, p2, p3, p4]

def make_cylinder(center, axis, radius, length, n_points=20):
    axis = axis / np.linalg.norm(axis)
    tmp = np.array([0,1,0])
    if np.allclose(axis, tmp):
        tmp = np.array([0,0,1])
    u = np.cross(axis, tmp); u /= np.linalg.norm(u)
    v = np.cross(axis, u); v /= np.linalg.norm(v)
    theta = np.linspace(0, 2*np.pi, n_points)
    top = center + axis*length/2
    bottom = center - axis*length/2
    points_top = np.array([top + radius*np.cos(t)*u + radius*np.sin(t)*v for t in theta])
    points_bottom = np.array([bottom + radius*np.cos(t)*u + radius*np.sin(t)*v for t in theta])
    faces = []
    for i in range(n_points):
        j = (i+1) % n_points
        faces.append([points_bottom[i], points_bottom[j], points_top[j], points_top[i]])
    return faces

def make_sphere_surface(center, radius, n=24):
    u = np.linspace(0, 2*np.pi, n)
    v = np.linspace(0, np.pi, n)
    x = center[0] + radius*np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius*np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius*np.outer(np.ones_like(u), np.cos(v))
    return x, y, z

# ============================================================
# Main animation function
# ============================================================

def animate(inertialPosLEO_history,
            inertialPosGEO_history,
            measured_DCM_history,
            DCM_error_history,
            mode_history,
            dt=1,
            mars_radius=3390,
            mars_scale=0.25,
            sat_scale=4.0,
            gmo_scale=1.5,
            save_path=None,
            fps=10,
            uniform_time=False,
            n_frames=240,
            estimated_DCM_history=None):

    inertialPosLEO_history = np.asarray(inertialPosLEO_history, float)
    inertialPosGEO_history = np.asarray(inertialPosGEO_history, float)/2
    measured_DCM_history   = np.asarray(measured_DCM_history, float)
    if estimated_DCM_history is not None:
        estimated_DCM_history = np.asarray(estimated_DCM_history, float)
    mode_history           = np.asarray(mode_history)
    N = inertialPosLEO_history.shape[0]

    orbit_radius_mean = np.mean(np.linalg.norm(inertialPosLEO_history, axis=1))
    max_range = np.max(np.linalg.norm(inertialPosLEO_history, axis=1)) * 2.0

    # Earth (body being orbited) -- cap radius at a fraction of the orbit radius so it
    # never visually swallows the orbit or occludes the sensor boresight vectors,
    # regardless of how mars_radius/mars_scale are set.
    R = min(mars_radius * mars_scale, 0.3 * orbit_radius_mean)

    # Sun direction, fixed inertial unit vector (Earth -> Sun). Treated as fixed over
    # the animation's short timespan (spacecraft orbit period << Earth's solar orbit).
    SUN_DIR = np.array([0.0, 1.0, 0.0])
    SUN_DIR /= np.linalg.norm(SUN_DIR)
    SUN_DISTANCE = max_range * 0.8

    # Fixed inertial star-tracker boresight (arbitrary, picked away from both the sun
    # direction and the orbit plane normal so it reads as its own distinct vector).
    STAR_DIR = np.array([0.3, -0.3, 0.9])
    STAR_DIR /= np.linalg.norm(STAR_DIR)

    u = np.linspace(0, 2*np.pi, 24)
    v = np.linspace(0, np.pi, 24)
    x_m = R*np.outer(np.cos(u), np.sin(v))
    y_m = R*np.outer(np.sin(u), np.sin(v))
    z_m = R*np.outer(np.ones_like(u), np.cos(v))

    # Simple shading according to sun direction
    normals = np.array([np.array([np.cos(uu)*np.sin(vv),
                                  np.sin(uu)*np.sin(vv),
                                  np.cos(vv)])
                        for uu in u for vv in v]).reshape(len(u), len(v), 3)
    intensity = np.clip(np.tensordot(normals, SUN_DIR, axes=([2],[0])), 0, 1)
    colors = plt.cm.Blues_r(intensity)

    fig = plt.figure(figsize=(11,11))
    fig.patch.set_facecolor('black')
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('black')

    # --- Starfield backdrop: static, large fixed-radius shell, doesn't move/rotate ---
    star_radius = max_range * 1.3
    rng = np.random.default_rng(42)
    n_stars = 200
    star_phi = rng.uniform(0, 2*np.pi, n_stars)
    star_costheta = rng.uniform(-1, 1, n_stars)
    star_theta = np.arccos(star_costheta)
    stars_x = star_radius * np.sin(star_theta) * np.cos(star_phi)
    stars_y = star_radius * np.sin(star_theta) * np.sin(star_phi)
    stars_z = star_radius * np.cos(star_theta)
    star_sizes = rng.uniform(1, 6, n_stars)
    star_alphas = rng.uniform(0.3, 1.0, n_stars)
    star_colors = np.column_stack([np.ones(n_stars)]*3 + [star_alphas])
    ax.scatter(stars_x, stars_y, stars_z, s=star_sizes, c=star_colors, linewidths=0, depthshade=False)

    # A brighter "guide star" cluster near the star tracker's own boresight direction
    n_guide = 15
    guide_jitter = rng.normal(0, 0.06, (n_guide, 3))
    guide_dirs = STAR_DIR + guide_jitter
    guide_dirs /= np.linalg.norm(guide_dirs, axis=1, keepdims=True)
    guide_pts = guide_dirs * star_radius * 0.98
    ax.scatter(*guide_pts.T, s=rng.uniform(10, 22, n_guide), c='white', linewidths=0, depthshade=False)

    ax.plot_surface(x_m, y_m, z_m, facecolors=colors, linewidth=0, antialiased=False, zorder=5)

    # --- Sun: solid orange sphere + two translucent glow shells, no more yellow rays ---
    sun_center = SUN_DIR * SUN_DISTANCE
    sun_core_radius = R * 0.6
    sx, sy, sz = make_sphere_surface(sun_center, sun_core_radius, n=12)
    ax.plot_surface(sx, sy, sz, color='orange', linewidth=0, antialiased=False, zorder=6)
    for glow_scale, glow_alpha in [(1.4, 0.18), (1.9, 0.08)]:
        gx, gy, gz = make_sphere_surface(sun_center, sun_core_radius*glow_scale, n=8)
        ax.plot_surface(gx, gy, gz, color='orange', linewidth=0, antialiased=False,
                         alpha=glow_alpha, zorder=6)
    ax.text(*(sun_center + np.array([0, sun_core_radius*1.4, 0])), "SUN",
            color="orange", fontsize=11)

    # Orbits
    ax.plot(*inertialPosLEO_history.T, 'b--', linewidth=1)
    ax.plot(*inertialPosGEO_history.T, 'g--', linewidth=1)

    # Satellite scales
    cube_size_LEO = 400 * sat_scale
    cube_size_GEO = 350 * gmo_scale
    panel_width  = 1200 * sat_scale
    panel_height = 200  * sat_scale

    # LEO collections
    lmo_cube = Poly3DCollection([], facecolors='blue', edgecolors='white', zorder=20)
    panel1 = Poly3DCollection([], facecolors='cyan', alpha=0.85, edgecolors='white', zorder=10)
    panel2 = Poly3DCollection([], facecolors='cyan', alpha=0.85, edgecolors='white', zorder=10)
    lmo_antenna = Poly3DCollection([], facecolors='silver', edgecolors='white', zorder=30)
    ax.add_collection3d(lmo_cube)
    ax.add_collection3d(panel1)
    ax.add_collection3d(panel2)
    ax.add_collection3d(lmo_antenna)

    # GEO collection
    gmo_cube = Poly3DCollection([], facecolors='green', edgecolors='white', zorder=15)
    ax.add_collection3d(gmo_cube)

    # Axes and sensor boresight vectors: plain line segments updated via
    # set_segments() each frame -- quiver's remove()/recreate() cycle (arrowheads
    # rebuilt from scratch every frame) is one of mplot3d's slowest operations, and
    # with 6 of these per frame it dominated render time. No arrowheads, but the
    # color-coding/legend already carries the identity.
    # add_collection3d needs a non-empty segment to compute its initial autoscale,
    # so seed with a degenerate zero-length one instead of [].
    _seed = [[(0, 0, 0), (0, 0, 0)]]
    body_x = Line3DCollection(_seed, colors='red', linewidths=2, zorder=40)
    body_y = Line3DCollection(_seed, colors='green', linewidths=2, zorder=40)
    body_z = Line3DCollection(_seed, colors='blue', linewidths=2, zorder=40)
    # yellow/magenta, not orange/cyan -- those clash with the sun sphere and the
    # solar panels, which already use those colors for other parts of the scene
    sun_sensor_vec = Line3DCollection(_seed, colors='yellow', linewidths=2, linestyle='--', zorder=40)
    nadir_vec = Line3DCollection(_seed, colors='magenta', linewidths=2, linestyle='--', zorder=40)
    star_tracker_vec = Line3DCollection(_seed, colors='white', linewidths=2, linestyle='--', zorder=40)
    for coll in (body_x, body_y, body_z, sun_sensor_vec, nadir_vec, star_tracker_vec):
        ax.add_collection3d(coll)

    # Estimated-attitude axes: same colors as the true (solid) axes, but dashed and
    # faded -- the visual gap between a solid and its matching faded/dashed axis IS
    # the estimation error, read directly off the 3D view instead of a number panel.
    have_estimate = estimated_DCM_history is not None
    if have_estimate:
        est_x = Line3DCollection(_seed, colors='red', linewidths=1.5, linestyle=':', alpha=0.5, zorder=39)
        est_y = Line3DCollection(_seed, colors='green', linewidths=1.5, linestyle=':', alpha=0.5, zorder=39)
        est_z = Line3DCollection(_seed, colors='blue', linewidths=1.5, linestyle=':', alpha=0.5, zorder=39)
        for coll in (est_x, est_y, est_z):
            ax.add_collection3d(coll)

    # Communication line
    comm_line = Line3DCollection(_seed, colors='white', linewidths=2, linestyle='--', zorder=35)
    ax.add_collection3d(comm_line)

    # Mode text
    mode_text = ax.text2D(0.05, 0.95, "", transform=ax.transAxes, fontsize=14, color='white')

    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([-max_range, max_range])
    ax.set_xlabel("X (km)", color='white')
    ax.set_ylabel("Y (km)", color='white')
    ax.set_zlabel("Z (km)", color='white')
    ax.set_title("LEO Orbit Animation", color='white')
    ax.tick_params(colors='white')
    ax.grid(False)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor((0, 0, 0, 0))
        pane.set_edgecolor((0, 0, 0, 0))

    legend_handles = [
        Line2D([0], [0], color='yellow', lw=2, label='Sun sensor'),
        Line2D([0], [0], color='magenta', lw=2, label='Earth/nadir sensor'),
        Line2D([0], [0], color='white', lw=2, label='Star tracker'),
        Line2D([0], [0], color='red', lw=2, label='b1'),
        Line2D([0], [0], color='green', lw=2, label='b2'),
        Line2D([0], [0], color='blue', lw=2, label='b3'),
    ]
    if have_estimate:
        legend_handles.append(Line2D([0], [0], color='gray', lw=1.5, ls=':', alpha=0.7,
                                      label='estimated axes (faded/dashed)'))
    legend = ax.legend(handles=legend_handles, loc='upper right', fontsize=8,
                        facecolor='black', labelcolor='white', framealpha=0.5)

    # Precompute antenna in body frame
    # Length and radius of antenna
    antenna_length = cube_size_LEO * 1.0
    antenna_radius = cube_size_LEO * 0.08

    # Offset along +X axis so antenna sits at satellite top
    offset = np.array([-1*(cube_size_LEO/2 + antenna_length/2), 0, 0])

    # Create antenna in body frame, centered at the offset
    antenna_faces_b = make_cylinder(offset, np.array([-1,0,0]), radius=antenna_radius, length=antenna_length)

    # Mode mapping
    mode_names = {INIT:"INIT_MODE", SUN_MODE:"SUN_MODE", NADIR_MODE:"NADIR_MODE", COMMS_MODE:"COMMS_MODE"}

    skip = 1 # update every 5 frames

    bx_text = ax.text(0,0,0,"", color='red')
    by_text = ax.text(0,0,0,"", color='green')
    bz_text = ax.text(0,0,0,"", color='blue')

    def get_key_frames(mode_history, DCM_error_history,
                   N_anim_max=60,
                   time_skip=20,
                   extra_mode_frames=50,
                   extra_rot_frames=1,
                   tolerance=0.01):
        """
        Key-frame selection combining:
        • sparse fast samples
        • extra frames around mode transitions
        • extra frames where DCM error indicates attitude rotation
        """

        N_total = len(mode_history)

        # --- 1) Evenly spaced fast frames ---
        evenly_spaced = np.linspace(0, N_total-1, N_anim_max, dtype=int).tolist()

        # --- 2) Mode-change frames + buffer ---
        mode_change_frames = [0]
        for i in range(1, N_total):
            if mode_history[i] != mode_history[i-1] and mode_history[i] != INIT:
                mode_change_frames.append(i)
                # include more frames around mode change
                for k in range(-extra_mode_frames, extra_mode_frames+1):
                    f = i + k
                    if 0 <= f < N_total:
                        mode_change_frames.append(f)

        # --- 3) Frames where DCM error indicates rotation ---
        DCM_trace = np.array([np.trace(D) for D in DCM_error_history])
        rotation_indices = np.where(np.abs(DCM_trace - 3) > tolerance)[0]

        rot_frames = []
        for f in rotation_indices:
            for k in range(-extra_rot_frames, extra_rot_frames+1):
                ff = f + k
                if 0 <= ff < N_total:
                    rot_frames.append(ff)

        # --- Combine everything ---
        key_frames = sorted(set(evenly_spaced + mode_change_frames + rot_frames))

        # --- Optional thinning (but keep important frames untouched) ---
        thinned = []
        for idx, f in enumerate(key_frames):
            if (idx % time_skip == 0) or (f in mode_change_frames) or (f in rot_frames):
                thinned.append(f)

        thinned = sorted(set(thinned))

        # Hard cap: with a noisy real attitude estimate, |trace-3| > tolerance can
        # trip on ordinary sensor jitter at nearly every step, and once a frame
        # qualifies as a "rotation" frame it bypasses the time_skip thinning above
        # entirely -- so without a cap this can blow up to tens of thousands of
        # frames (observed: 26444 on a real log, vs. the intended N_anim_max=60).
        max_frames = 4 * N_anim_max
        if len(thinned) > max_frames:
            idx = np.linspace(0, len(thinned)-1, max_frames, dtype=int)
            thinned = sorted(set(np.array(thinned)[idx].tolist()))

        return thinned

    # ============================================================
    # Update function
    # ============================================================
    def update(i):
        if i % skip != 0:
            return []

        LEO = inertialPosLEO_history[i]
        GEO = inertialPosGEO_history[i]
        DCM = measured_DCM_history[i]
        LEO_unit = LEO / np.linalg.norm(LEO)

        # --- LEO Cube ---
        cube_vertices, cube_faces = make_cube(np.zeros(3), cube_size_LEO)
        rv = rotate_points(cube_vertices, DCM) + LEO
        faces_rot = []
        for face in cube_faces:
            idx = [np.where((cube_vertices==fv).all(axis=1))[0][0] for fv in face]
            faces_rot.append(rv[idx])
        lmo_cube.set_verts(faces_rot)

        # --- Panels ---
        half_c = cube_size_LEO / 2
        panel_offset = half_c * 1.2
        panel1_center_b = np.array([0, +panel_offset, 0])
        panel2_center_b = np.array([0, -panel_offset, 0])
        panel_normal_b = np.array([0,0,1])
        p1b = make_panel(panel1_center_b, panel_normal_b, panel_width, panel_height)
        p2b = make_panel(panel2_center_b, panel_normal_b, panel_width, panel_height)
        p1i = rotate_points(np.array(p1b), DCM) + LEO
        p2i = rotate_points(np.array(p2b), DCM) + LEO
        panel1.set_verts([p1i])
        panel2.set_verts([p2i])

        # --- Cylindrical antenna ---
        antenna_faces_i  = [rotate_points(np.array(f), DCM) + LEO for f in antenna_faces_b]
        lmo_antenna.set_verts(antenna_faces_i)

        # --- GEO Cube ---
        gmo_vertices, gmo_faces = make_cube(GEO, cube_size_GEO)
        gmo_cube.set_verts(gmo_faces)

        # --- Axes arrows ---
        axis_len = 1200 * sat_scale
        tip_x = LEO + axis_len*DCM[:,0]
        tip_y = LEO + axis_len*DCM[:,1]
        tip_z = LEO + axis_len*DCM[:,2]

        body_x.set_segments([[LEO, tip_x]])
        body_y.set_segments([[LEO, tip_y]])
        body_z.set_segments([[LEO, tip_z]])

        if have_estimate:
            DCM_est = estimated_DCM_history[i]
            est_x.set_segments([[LEO, LEO + axis_len*DCM_est[:,0]]])
            est_y.set_segments([[LEO, LEO + axis_len*DCM_est[:,1]]])
            est_z.set_segments([[LEO, LEO + axis_len*DCM_est[:,2]]])

        bx_text.set_position((tip_x[0], tip_x[1]))
        bx_text.set_3d_properties(tip_x[2])
        bx_text.set_text("b1")

        by_text.set_position((tip_y[0], tip_y[1]))
        by_text.set_3d_properties(tip_y[2])
        by_text.set_text("b2")

        bz_text.set_position((tip_z[0], tip_z[1]))
        bz_text.set_3d_properties(tip_z[2])
        bz_text.set_text("b3")

        # --- Sensor boresight vectors: full length, spacecraft to actual target,
        # dashed + pulsing (same visual language as the COMMS_MODE link below) ---
        pulse = 0.35 + 0.65 * abs(np.sin(i * 0.25))

        # Eclipse check: spacecraft on the night side (away from the sun) -- simple
        # "other side of Earth" test, not a full cylindrical-shadow model.
        eclipsed = np.dot(LEO_unit, SUN_DIR) < 0
        if eclipsed:
            sun_sensor_vec.set_segments([])
        else:
            sun_sensor_vec.set_segments([[LEO, sun_center]])
            sun_sensor_vec.set_alpha(pulse)

        nadir_vec.set_segments([[LEO, np.zeros(3)]])
        nadir_vec.set_alpha(pulse)

        star_tracker_vec.set_segments([[LEO, STAR_DIR*star_radius]])
        star_tracker_vec.set_alpha(pulse)

        # --- COMMS_MODE blinking ---
        if mode_history[i] == COMMS_MODE:
            comm_line.set_segments([[LEO, GEO]])
            comm_line.set_alpha(pulse)
        else:
            comm_line.set_segments([])

        # --- Mode text ---
        elapsed_time = i*dt
        mode_text.set_text(f"MODE: {mode_names.get(mode_history[i],'UNKNOWN')} | TIME: {elapsed_time:.1f}s")

        return []

    if uniform_time:
        # Plain evenly-spaced-in-time sampling -- no mode-transition/rotation buffer
        # frames, so real time flows smoothly with no jumps. The key-frame selector
        # above is for showcasing mode transitions quickly; this is for a clean demo.
        key_frames = np.linspace(0, N-1, n_frames, dtype=int).tolist()
    else:
        key_frames = get_key_frames(mode_history, DCM_error_history, N_anim_max=n_frames)
    ani = FuncAnimation(fig, update, frames=key_frames, interval=100, blit=False)

    if save_path:
        # No ffmpeg available in this environment -- PillowWriter (GIF) ships with
        # matplotlib/Pillow, no external binary needed. The slow per-frame render
        # cost is paid once here, during encoding, not in a live interactive loop.
        from matplotlib.animation import PillowWriter
        print("Rendering %d frames to %s (this is the slow part, one-time cost)..." %
              (len(key_frames), save_path))
        ani.save(save_path, writer=PillowWriter(fps=fps))
        print("Saved %s" % save_path)
    else:
        plt.show()
    return ani
