"""
3D pictures (report and slides) and an animation (slides) of geostrophic adjustment.

Uses the solver in rsw_spectral.py (same folder). Produces
    rsw3d_sequence.png   three 3D snapshots: release, wave radiation, balanced vortex
    rsw3d_vortex.png     the final balanced vortex with arrows showing the rotation
    rsw_adjustment.gif   animation of the surface from t = 0 to t = 30

Run:  python3 rsw_3d.py      (about 30 seconds)
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib import animation

from rsw_spectral import RSW, OUT, azimuthal_velocity

INK, INK2 = "#0b0b0b", "#52514e"
A, SIGMA, DT, T = 0.1, 1.0, 0.05, 30.0
CROP, STRIDE = 10.0, 2
NORM = TwoSlopeNorm(vmin=-0.02, vcenter=0.0, vmax=0.1)
CMAP = "RdBu_r"

plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK})


def simulate():
    m = RSW(L=40.0, N=256)
    eta0 = A * np.exp(-(m.X ** 2 + m.Y ** 2) / (2 * SIGMA ** 2))
    S = m.to_spec(eta0, 0 * eta0, 0 * eta0)
    keep = (np.abs(m.X[0]) <= CROP)
    ix = np.where(keep)[0][::STRIDE]
    frames, times = [eta0[np.ix_(ix, ix)]], [0.0]
    every = int(round(0.5 / DT))
    acc = [np.zeros_like(eta0) for _ in range(3)]
    n_acc = [0]

    def cb(t, S_):
        eta, u, v = m.to_phys(S_)
        if abs(t / 0.5 - round(t / 0.5)) < 1e-9:
            frames.append(eta[np.ix_(ix, ix)]); times.append(t)
        if t > T - 2 * np.pi - 1e-9:
            for i, fld in enumerate((eta, u, v)):
                acc[i] += fld
            n_acc[0] += 1

    m.run(S, DT, T, every=1, callback=cb)
    bal = [a_ / n_acc[0] for a_ in acc]
    Xc, Yc = m.X[np.ix_(ix, ix)], m.Y[np.ix_(ix, ix)]
    return m, Xc, Yc, np.array(frames), np.array(times), bal, ix


def style_axes(ax, title, crop=None, zlim=(-0.02, 0.1), zticks=(0, 0.05, 0.1)):
    crop = CROP if crop is None else crop
    ax.set_xlim(-crop, crop); ax.set_ylim(-crop, crop); ax.set_zlim(*zlim)
    tk = [-10, -5, 0, 5, 10] if crop >= 10 else [-4, -2, 0, 2, 4]
    ax.set_xticks(tk); ax.set_yticks(tk)
    ax.set_xlabel(r"$x/L_d$", labelpad=-6); ax.set_ylabel(r"$y/L_d$", labelpad=-6)
    ax.set_zlabel(r"$\eta/H$", labelpad=-4)
    ax.tick_params(labelsize=8, pad=-2)
    ax.set_zticks(list(zticks))
    ax.view_init(elev=28, azim=-60)
    ax.set_box_aspect((1, 1, 0.6))
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor("white"); pane.set_edgecolor("#d9d8d4")
    ax.set_title(title, fontsize=11, pad=0)


def surface(ax, X, Y, Z):
    return ax.plot_surface(X, Y, Z, cmap=CMAP, norm=NORM, rstride=1, cstride=1,
                           linewidth=0, antialiased=True, shade=True)


if __name__ == "__main__":
    m, X, Y, frames, times, (eb, ub, vb), ix = simulate()
    print(f"simulated {len(frames)} frames", flush=True)

    # 1. Sequence of three snapshots
    pick = [0.0, 6.0, 30.0]
    titles = ["$t=0$: bump released", "$t=6$: waves radiate outward", "$t=30$: balanced vortex remains"]
    fig = plt.figure(figsize=(13, 4.4))
    for i, (tp, ti) in enumerate(zip(pick, titles)):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        j = int(np.argmin(np.abs(times - tp)))
        surface(ax, X, Y, frames[j]); style_axes(ax, ti)
    cax = fig.add_axes([0.93, 0.25, 0.01, 0.5])
    sm = plt.cm.ScalarMappable(norm=NORM, cmap=CMAP)
    cb = fig.colorbar(sm, cax=cax); cb.set_label(r"$\eta/H$"); cb.outline.set_visible(False)
    fig.subplots_adjust(left=0.0, right=0.92, wspace=0.0)
    fig.savefig(os.path.join(OUT, "rsw3d_sequence.png"), dpi=220, bbox_inches="tight")
    plt.close(fig); print("   -> saved rsw3d_sequence.png", flush=True)

    # 2. Final balanced vortex with rotation arrows
    fig = plt.figure(figsize=(7, 5.2))
    ax = fig.add_subplot(projection="3d")
    jx = np.where(np.abs(m.X[0]) <= 5.0)[0]
    Xv, Yv, Zb = m.X[np.ix_(jx, jx)], m.Y[np.ix_(jx, jx)], eb[np.ix_(jx, jx)]
    surface(ax, Xv, Yv, Zb)
    style_axes(ax, "Balanced vortex after adjustment (clockwise flow)", crop=5.0,
               zlim=(0, 0.05), zticks=(0, 0.025, 0.05))
    # flow drawn by hand: streamlines are circles; height from the radial profile,
    # direction from the sign of the measured azimuthal velocity
    from rsw_spectral import radial_profile
    rr, prof = radial_profile(m, eb, 6, 60)
    _, vprof = radial_profile(m, azimuthal_velocity(m, ub, vb), 6, 60)
    for R in (1.3, 2.6):
        zR = np.interp(R, rr, prof) + 0.0015
        sgn = np.sign(np.interp(R, rr, vprof))          # negative = clockwise
        tt = np.linspace(0, 2 * np.pi, 200)
        ax.plot(R * np.cos(tt), R * np.sin(tt), zR, color=INK, lw=1.6, zorder=10)
        for th0 in np.linspace(0, 2 * np.pi, 6, endpoint=False):
            p0 = R * np.array([np.cos(th0), np.sin(th0)])
            d = sgn * np.array([-np.sin(th0), np.cos(th0)])
            tip = p0 + 0.35 * d
            for ang in (2.6, -2.6):
                c_, s_ = np.cos(ang), np.sin(ang)
                back = tip + 0.45 * np.array([c_ * d[0] - s_ * d[1], s_ * d[0] + c_ * d[1]])
                ax.plot([tip[0], back[0]], [tip[1], back[1]], [zR, zR], color=INK, lw=2.2, zorder=11)
    cax = fig.add_axes([0.9, 0.28, 0.015, 0.45])
    cb = fig.colorbar(sm, cax=cax); cb.set_label(r"$\eta/H$"); cb.outline.set_visible(False)
    fig.savefig(os.path.join(OUT, "rsw3d_vortex.png"), dpi=220, bbox_inches="tight")
    plt.close(fig); print("   -> saved rsw3d_vortex.png", flush=True)

    # 3. Animation
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(projection="3d")

    def draw(k):
        ax.clear()
        surface(ax, X, Y, frames[k])
        style_axes(ax, f"Geostrophic adjustment,  $t = {times[k]:.1f}$  (units of $1/f$)")
        return []

    ani = animation.FuncAnimation(fig, draw, frames=len(frames), blit=False)
    ani.save(os.path.join(OUT, "rsw_adjustment.gif"), writer=animation.PillowWriter(fps=8), dpi=130)
    plt.close(fig); print("   -> saved rsw_adjustment.gif", flush=True)
