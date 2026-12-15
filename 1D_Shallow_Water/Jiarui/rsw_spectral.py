"""
2D rotating shallow water (Section 2, two-dimensional case):
geostrophic adjustment with a Fourier pseudo-spectral method.

Equations (flat bottom, f-plane, doubly periodic domain [-L/2, L/2)^2):
    eta_t + div((H + eta) u)      = 0
    u_t + u u_x + v u_y - f v     = -g eta_x
    v_t + u v_x + v v_y + f u     = -g eta_y

Nondimensional units: g = H = f = 1, so the gravity-wave speed c = sqrt(gH) = 1,
the inertial period is 2*pi/f, and the Rossby deformation radius L_d = c/f = 1.

Method
    Space: Fourier pseudo-spectral (FFT derivatives, products in physical space),
           2/3-rule dealiasing.
    Time : classical RK4.

Studies
    1. Verification: an exact linear solution (a single tilted Fourier mode that
       adjusts to a geostrophic part plus an inertia-gravity wave), and RK4 order.
    2. Geostrophic adjustment of a Gaussian bump: the balanced vortex left behind is
       compared with the linear potential-vorticity (PV) inversion prediction,
       and the fraction of energy kept by the vortex is measured.

Outputs (saved next to this script, PDF and PNG):
    fig4_verification  (Figure: verification)
    fig5_adjustment    (Figure: wave ring, height and velocity profiles)
    fig6_energy        (Figure: energy kept by the vortex)
    results_rsw.json   (all numbers quoted in the report)

Run:  python3 rsw_spectral.py          (about 40 seconds)
"""

import json
import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

OUT = os.path.dirname(os.path.abspath(__file__))
G = H = F = 1.0

C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.5, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    print(f"   -> saved figure {os.path.join(OUT, name)}.pdf / .png", flush=True)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Spectral solver
# ----------------------------------------------------------------------------
class RSW:
    def __init__(self, L=40.0, N=256, linear=False):
        self.L, self.N, self.linear = L, N, linear
        self.dx = L / N
        x = -L / 2 + self.dx * np.arange(N)
        self.X, self.Y = np.meshgrid(x, x)                  # X varies along axis 1
        kx = 2 * np.pi * np.fft.rfftfreq(N, d=self.dx)      # real-FFT axis (x)
        ky = 2 * np.pi * np.fft.fftfreq(N, d=self.dx)
        self.KX, self.KY = np.meshgrid(kx, ky)
        kmax = np.pi / self.dx
        self.mask = ((np.abs(self.KX) < 2 / 3 * kmax) & (np.abs(self.KY) < 2 / 3 * kmax)).astype(float)
        self.ikx, self.iky = 1j * self.KX, 1j * self.KY

    def fft(self, a):
        return np.fft.rfft2(a)

    def ifft(self, a):
        return np.fft.irfft2(a, s=(self.N, self.N))

    def rhs(self, S):
        eh, uh, vh = S
        ikx, iky, ifft = self.ikx, self.iky, self.ifft
        if self.linear:
            de = -H * (ikx * uh + iky * vh)
            du = F * vh - G * ikx * eh
            dv = -F * uh - G * iky * eh
        else:
            eta, u, v = ifft(eh), ifft(uh), ifft(vh)
            ux, uy = ifft(ikx * uh), ifft(iky * uh)
            vx, vy = ifft(ikx * vh), ifft(iky * vh)
            de = -H * (ikx * uh + iky * vh) - ikx * self.fft(eta * u) - iky * self.fft(eta * v)
            du = -self.fft(u * ux + v * uy) + F * vh - G * ikx * eh
            dv = -self.fft(u * vx + v * vy) - F * uh - G * iky * eh
        m = self.mask
        return np.array([m * de, m * du, m * dv])

    def step(self, S, dt):
        k1 = self.rhs(S)
        k2 = self.rhs(S + 0.5 * dt * k1)
        k3 = self.rhs(S + 0.5 * dt * k2)
        k4 = self.rhs(S + dt * k3)
        return S + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def to_spec(self, eta, u, v):
        return self.mask * np.array([self.fft(eta), self.fft(u), self.fft(v)])

    def to_phys(self, S):
        return [self.ifft(s) for s in S]

    def energy(self, eta, u, v, region=None):
        dens = 0.5 * ((H + eta) * (u ** 2 + v ** 2) + G * eta ** 2)
        if region is not None:
            dens = dens * region
        return dens.sum() * self.dx ** 2

    def mass(self, eta):
        return eta.sum() * self.dx ** 2

    def run(self, S, dt, T, every=None, callback=None):
        n = int(round(T / dt))
        for k in range(1, n + 1):
            S = self.step(S, dt)
            if callback is not None and k % every == 0:
                callback(k * dt, S)
        return S


def radial_profile(model, field, rmax, nbins):
    r = np.hypot(model.X, model.Y)
    edges = np.linspace(0, rmax, nbins + 1)
    idx = np.digitize(r.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < nbins)
    s = np.bincount(idx[ok], weights=field.ravel()[ok], minlength=nbins)
    c = np.bincount(idx[ok], minlength=nbins)
    return 0.5 * (edges[1:] + edges[:-1]), s / np.maximum(c, 1)


def azimuthal_velocity(model, u, v):
    r = np.hypot(model.X, model.Y) + 1e-12
    return (model.X * v - model.Y * u) / r


# ----------------------------------------------------------------------------
# Study 1: exact linear solution and time-step convergence
# ----------------------------------------------------------------------------
def study_linear():
    m = RSW(L=40.0, N=128, linear=True)
    k = 2 * np.pi * np.array([6, 4]) / m.L
    K2 = k @ k
    om = np.sqrt(F ** 2 + G * H * K2)
    eps, T = 1.0, 20.0
    phase = k[0] * m.X + k[1] * m.Y
    exact = lambda t: eps * np.cos(phase) * (F ** 2 / om ** 2 + G * H * K2 / om ** 2 * np.cos(om * t))

    rows, series = [], None
    for dt in [0.1, 0.05, 0.025, 0.0125]:
        S = m.to_spec(eps * np.cos(phase), 0 * phase, 0 * phase)
        probe = []
        if dt == 0.05:
            j0 = (m.N // 2, m.N // 2)  # the origin
            cb = lambda t, S_: probe.append((t, m.ifft(S_[0])[j0]))
            S = m.run(S, dt, T, every=2, callback=cb)
            series = np.array([(0.0, eps)] + probe)
        else:
            S = m.run(S, dt, T)
        err = np.max(np.abs(m.ifft(S[0]) - exact(T)))
        rows.append(dict(dt=dt, max_err=float(err)))
        print(f"[lin] dt={dt:<7} max|eta - exact| = {err:.3e}", flush=True)
    for i in range(1, len(rows)):
        rows[i]["order"] = float(np.log2(rows[i - 1]["max_err"] / rows[i]["max_err"]))

    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    tt = np.linspace(0, T, 800)
    ex0 = eps * (F ** 2 / om ** 2 + G * H * K2 / om ** 2 * np.cos(om * tt))
    ax[0].plot(tt, ex0, color=INK, lw=1.0, ls="--", label="exact", zorder=3)
    ax[0].plot(series[:, 0], series[:, 1], "o", ms=2.5, color=C1, label=r"spectral, $\Delta t=0.05$")
    ax[0].axhline(F ** 2 / om ** 2, color=INK2, lw=0.8, ls=":", label=r"geostrophic part $f^2/\omega^2$")
    ax[0].set_ylim(-0.3, 1.75)
    ax[0].set_xlabel("$t$"); ax[0].set_ylabel(r"$\eta(0,0,t)/\varepsilon$")
    ax[0].set_title("(a) Linear adjustment of one Fourier mode", loc="left")
    ax[0].legend(loc="upper right", ncol=2, fontsize=7, columnspacing=1.0, handlelength=1.6)
    dts = np.array([r["dt"] for r in rows]); er = np.array([r["max_err"] for r in rows])
    ax[1].loglog(dts, er, "o-", color=C1, ms=5, label="max error at $t=20$")
    ax[1].loglog(dts, 0.4 * er[0] * (dts / dts[0]) ** 4, color=INK2, ls=":", lw=1.2, label="reference slope 4")
    ax[1].set_xticks(dts); ax[1].set_xticklabels([f"{d:g}" for d in dts])
    ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].set_xlabel(r"$\Delta t$"); ax[1].set_ylabel("error")
    ax[1].set_title("(b) RK4 convergence", loc="left")
    ax[1].legend(loc="upper left")
    fig.tight_layout(); save(fig, "fig4_verification")
    return dict(k=k.tolist(), omega=float(om), geostrophic_fraction=float(F ** 2 / om ** 2), rows=rows)


# ----------------------------------------------------------------------------
# Study 2 & 3: geostrophic adjustment of a Gaussian bump
# ----------------------------------------------------------------------------
def linear_balanced_state(m, eta0):
    """Linear PV conservation: (lap - 1/Ld^2) eta_inf = -eta0/Ld^2, plus geostrophy."""
    Ld2 = G * H / F ** 2
    K2 = m.KX ** 2 + m.KY ** 2
    eh = m.fft(eta0) / (1.0 + Ld2 * K2)
    eta_inf = m.ifft(eh)
    ug = m.ifft(-(G / F) * m.iky * eh)
    vg = m.ifft((G / F) * m.ikx * eh)
    return eta_inf, ug, vg


def adjust(a, sigma=1.0, L=40.0, N=256, dt=0.05, T=34.0, keep_snaps=False):
    m = RSW(L=L, N=N)
    r2 = m.X ** 2 + m.Y ** 2
    eta0 = a * np.exp(-r2 / (2 * sigma ** 2))
    S = m.to_spec(eta0, 0 * eta0, 0 * eta0)
    E0, M0 = m.energy(eta0, 0 * eta0, 0 * eta0), m.mass(eta0)
    Tavg = 2 * np.pi / F                       # average over the last inertial period
    acc = [np.zeros_like(eta0) for _ in range(3)]
    count = [0]
    snaps, hist = {}, []
    inner = (np.sqrt(r2) < 6.0).astype(float)

    def cb(t, S_):
        eta, u, v = m.to_phys(S_)
        hist.append((t, m.energy(eta, u, v), m.energy(eta, u, v, inner)))
        if keep_snaps:
            for ts in (4.0, 8.0, 16.0):
                if abs(t - ts) < dt / 2:
                    snaps[ts] = eta.copy()
        if t > T - Tavg - 1e-9:
            for i, fld in enumerate((eta, u, v)):
                acc[i] += fld
            count[0] += 1

    t0 = time.time()
    S = m.run(S, dt, T, every=1, callback=cb)
    eta, u, v = m.to_phys(S)
    E1, M1 = m.energy(eta, u, v), m.mass(eta)
    etab, ub, vb = (A / count[0] for A in acc)

    eta_inf, ug, vg = linear_balanced_state(m, eta0)
    disk = np.sqrt(r2) < 6.0
    rel_err = float(np.sqrt(np.sum((etab - eta_inf)[disk] ** 2) / np.sum(eta_inf[disk] ** 2)))
    lin_energy = lambda e, uu, vv: 0.5 * np.sum(H * (uu ** 2 + vv ** 2) + G * e ** 2) * m.dx ** 2
    E_bal_theory = lin_energy(eta_inf, ug, vg)
    E_bal_num = m.energy(etab, ub, vb, inner)
    res = dict(
        a=a, wall_s=round(time.time() - t0, 1),
        rel_err_vs_linear=rel_err,
        center_eta_num=float(etab[m.N // 2, m.N // 2] / a),
        center_eta_theory=float(eta_inf[m.N // 2, m.N // 2] / a),
        energy_fraction_theory=float(E_bal_theory / E0),
        energy_fraction_num=float(E_bal_num / E0),
        mass_drift=float(abs(M1 - M0) / abs(M0)),
        energy_drift=float(abs(E1 - E0) / E0),
        max_vtheta_num=float(np.max(np.abs(azimuthal_velocity(m, ub, vb))) / abs(a)),
    )
    print(f"[adj] a={a:+.2f}: rel.err vs linear = {rel_err:.3e}, energy kept = {res['energy_fraction_num']:.3f} "
          f"(linear theory {res['energy_fraction_theory']:.3f}), energy drift = {res['energy_drift']:.1e} "
          f"({res['wall_s']}s)", flush=True)
    return m, res, dict(eta0=eta0, etab=etab, ub=ub, vb=vb, eta_inf=eta_inf, ug=ug, vg=vg,
                        snaps=snaps, hist=np.array(hist), E0=E0)


def study_adjustment():
    results = []
    m, res, D = adjust(0.1, keep_snaps=True)
    results.append(res)

    # Figure 2: snapshot of radiated waves + radial profiles
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    lim = 0.08 * 0.1
    im = ax[0].imshow(D["snaps"][8.0], origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim,
                      extent=[-m.L / 2, m.L / 2, -m.L / 2, m.L / 2])
    ax[0].set_xlim(-15, 15); ax[0].set_ylim(-15, 15); ax[0].grid(False)
    ax[0].set_xlabel("$x/L_d$"); ax[0].set_ylabel("$y/L_d$")
    ax[0].set_title(r"(a) $\eta$ at $t=8$ (clipped)", loc="left")
    cb = fig.colorbar(im, ax=ax[0], pad=0.02, shrink=0.9); cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7)
    rb, p0 = radial_profile(m, D["eta0"], 6, 40)
    _, pn = radial_profile(m, D["etab"], 6, 40)
    _, pt = radial_profile(m, D["eta_inf"], 6, 40)
    ax[1].plot(rb, p0 / 0.1, color=INK2, lw=1.0, label="initial")
    ax[1].plot(rb, pn / 0.1, color=C1, label="numerical (balanced)")
    ax[1].plot(rb, pt / 0.1, color=INK, ls="--", lw=1.0, label="linear PV theory")
    ax[1].set_xlabel("$r/L_d$"); ax[1].set_ylabel(r"$\eta/a$")
    ax[1].set_title("(b) Surface height", loc="left")
    _, vn = radial_profile(m, azimuthal_velocity(m, D["ub"], D["vb"]), 6, 40)
    _, vt = radial_profile(m, azimuthal_velocity(m, D["ug"], D["vg"]), 6, 40)
    ax[2].plot(rb, vn / 0.1, color=C1, label="numerical (balanced)")
    ax[2].plot(rb, vt / 0.1, color=INK, ls="--", lw=1.0, label="geostrophic theory")
    ax[2].axhline(0, color=INK2, lw=0.6)
    ax[2].set_xlabel("$r/L_d$"); ax[2].set_ylabel(r"$v_\theta/(a\,c)$")
    ax[2].set_title("(c) Azimuthal velocity", loc="left")
    handles, labels = ax[1].get_legend_handles_labels()
    labels = ["initial", "numerical (time-averaged balanced state)", "linear PV theory"]
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.6, -0.01))
    save(fig, "fig5_adjustment")

    # Figure 3: energy in the inner region vs time
    h = D["hist"]
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    ax.plot(h[:, 0], h[:, 1] / D["E0"], color=INK2, lw=1.0, label="total energy")
    ax.plot(h[:, 0], h[:, 2] / D["E0"], color=C1, label=r"energy within $r<6L_d$")
    ax.axhline(res["energy_fraction_theory"], color=INK, ls="--", lw=1.0, label="balanced vortex (theory)")
    ax.set_ylim(0, 1.1); ax.set_xlabel("$t$ (units of $1/f$)"); ax.set_ylabel("$E/E_0$")
    ax.legend(loc="lower left")
    fig.tight_layout(); save(fig, "fig6_energy")

    return results


if __name__ == "__main__":
    print(f"Output folder: {OUT}", flush=True)
    out = {"linear_test": study_linear(), "adjustment": study_adjustment()}
    with open(os.path.join(OUT, "results_rsw.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"done. Figures and results_rsw.json are in {OUT}")
