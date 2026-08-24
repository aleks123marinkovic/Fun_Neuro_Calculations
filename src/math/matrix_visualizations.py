"""
Interactive 3D visualization of singular values and the condition number.

A 3x3 matrix maps the unit sphere to an ellipsoid whose three semi-axis
lengths are exactly its singular values (sigma_1, sigma_2, sigma_3). The
condition number kappa = sigma_max / sigma_min is the aspect ratio of that
ellipsoid:

    kappa near 1   -> nearly a sphere            -> well conditioned
    kappa large    -> flattened pancake / needle -> ill conditioned

The collapsed (shortest) axis is the near-singular direction: the one along
which small perturbations in the data get amplified into large swings in the
least-squares solution. Drag the three sliders to change the singular values
and watch the ellipsoid and condition number update in real time.

Run:       python singular_value_visualizer.py
Requires:  numpy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# ---- unit sphere mesh (built once, reused every frame) ----
_N = 40
_u = np.linspace(0, 2 * np.pi, _N)
_v = np.linspace(0, np.pi, _N)
SX = np.outer(np.cos(_u), np.sin(_v))
SY = np.outer(np.sin(_u), np.sin(_v))
SZ = np.outer(np.ones_like(_u), np.cos(_v))

AX_LIM = 3.0                 # fixed frame so the morphing is easy to see
S_MIN, S_MAX = 0.05, 3.0     # slider range (max kappa ~ 60)
S_INIT = (3.0, 1.5, 0.6)

# ---- figure / layout ----
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection="3d")
fig.subplots_adjust(left=0.05, right=0.95, bottom=0.28, top=0.92)


def draw(s1, s2, s3):
    ax.clear()
    sigmas = np.array([s1, s2, s3])

    # ellipsoid = unit sphere scaled by the singular values along each axis
    ax.plot_surface(SX * s1, SY * s2, SZ * s3,
                    alpha=0.35, color="#4C72B0", linewidth=0, antialiased=True)

    # faint reference unit sphere
    ax.plot_wireframe(SX, SY, SZ, color="gray", alpha=0.15,
                      rstride=4, cstride=4, linewidth=0.5)

    # semi-axis vectors: red = largest, blue = smallest, green = middle
    order = np.argsort(sigmas)                      # ascending
    colors = {order[2]: "#C44E52", order[0]: "#4C72B0"}
    for i in range(3):
        d = np.eye(3)[i] * sigmas[i]
        ax.plot([0, d[0]], [0, d[1]], [0, d[2]],
                color=colors.get(i, "#55A868"), linewidth=3)

    kappa = sigmas.max() / sigmas.min()
    if kappa < 5:
        state, col = "well conditioned", "#2E7D32"
    elif kappa < 30:
        state, col = "moderately conditioned", "#F9A825"
    else:
        state, col = "ill conditioned", "#C62828"

    ax.set_title(
        f"sigma = ({s1:.2f}, {s2:.2f}, {s3:.2f})     kappa = {kappa:.1f}\n{state}",
        fontsize=13, color=col,
    )
    ax.set_xlim(-AX_LIM, AX_LIM)
    ax.set_ylim(-AX_LIM, AX_LIM)
    ax.set_zlim(-AX_LIM, AX_LIM)
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    fig.canvas.draw_idle()


# ---- sliders ----
slider_axes = [fig.add_axes([0.15, y, 0.7, 0.03]) for y in (0.16, 0.10, 0.04)]
sliders = [
    Slider(slider_axes[0], "sigma_1", S_MIN, S_MAX, valinit=S_INIT[0]),
    Slider(slider_axes[1], "sigma_2", S_MIN, S_MAX, valinit=S_INIT[1]),
    Slider(slider_axes[2], "sigma_3", S_MIN, S_MAX, valinit=S_INIT[2]),
]


def on_change(_):
    draw(sliders[0].val, sliders[1].val, sliders[2].val)


for s in sliders:
    s.on_changed(on_change)

draw(*S_INIT)
plt.show()