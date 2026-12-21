import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mekf_earth_sensor_test import nadir_vector, k, theta_dot

fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(111, projection='3d')

# Unit sphere, lightly shaded
u, v = np.mgrid[0:2*np.pi:40j, 0:np.pi:20j]
xs = np.cos(u) * np.sin(v)
ys = np.sin(u) * np.sin(v)
zs = np.cos(v)
ax.plot_surface(xs, ys, zs, color='lightgray', alpha=0.15, linewidth=0)

# Inertial axes n1, n2, n3
for vec, label in [((1,0,0), 'n1'), ((0,1,0), 'n2'), ((0,0,1), 'n3')]:
    ax.quiver(0, 0, 0, *vec, color='k', linewidth=1.2, arrow_length_ratio=0.08)
    ax.text(*[1.15 * c for c in vec], label, fontsize=11)

# Orbit normal k
ax.quiver(0, 0, 0, *k, color='red', linewidth=2.5, arrow_length_ratio=0.1)
ax.text(*[1.15 * c for c in k], 'k (orbit normal)', color='red', fontsize=11)

# Nadir vector's path over one full orbit -- a great circle perpendicular to k
period = 2 * np.pi / theta_dot
t_path = np.linspace(0, period, 200)
path = np.array([nadir_vector(t) for t in t_path])
ax.plot(path[:, 0], path[:, 1], path[:, 2], color='tab:blue', linewidth=2, label='nadir(t) path')

# Mark a few orbit fractions
for frac in [0.0, 0.25, 0.5, 0.75]:
    v = nadir_vector(frac * period)
    ax.scatter(*v, color='tab:orange', s=40)
    ax.text(*[1.08 * c for c in v], f'{int(frac*100)}%', fontsize=9, color='tab:orange')

ax.set_xlim([-1.3, 1.3]); ax.set_ylim([-1.3, 1.3]); ax.set_zlim([-1.3, 1.3])
ax.set_box_aspect([1, 1, 1])
ax.set_title("Orbit normal k and the nadir vector's path (perpendicular to k)")
ax.legend(loc='upper left')
plt.tight_layout()
plt.savefig("orbit_normal_visualization.png", dpi=140)
print("saved orbit_normal_visualization.png")
