"""Analyze the 2D runs from run_2d.py: is the front shape unstable?

Front: leading edge R(theta), the outermost radius along each ray from the
infection origin where rho_i > THR (same definition as radial_scan.py).

Diagnostics, per parameter point:
* <R>(t) in 2D vs the radially symmetric run (sanity check of the 2D code).
* Grid artifact: the cos(4 theta) mode of R in the noise-free control run.
* Noise-driven deformation: dR = R_noise - R_control. Both runs share the grid,
  so subtracting removes grid artifacts and leaves only the response to the
  noise in rho_h. If the front is unstable, std_theta(dR) grows in time and
  its Fourier spectrum develops a peak at the most unstable mode; if stable,
  it stays at (or decays to) the level set by the noise.

Run from this folder after run_2d.py:  python analyze_2d.py
"""
import os
import numpy as np
from scipy.ndimage import map_coordinates
import matplotlib; matplotlib.use("Agg")
from matplotlib import pyplot as plt

THR = 1e-3
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
POINTS = ["v1_krel0.1", "v1_krel10", "v5_krel0.01", "v5_krel0.03"]
THETA = np.linspace(0, np.pi / 2, 181)
MODES = np.arange(2, 62, 2)          # even modes allowed by the mirror walls
RADIAL_R = {"v1": 8000, "v5": 2000}  # radial_scan.py domain sizes (dr = 5 um)


def load(name):
    f = os.path.join(FIG, f"run2d_{name}.npz")
    return dict(np.load(f)) if os.path.exists(f) else None


def front(field, dx, L):
    """R(theta) where field crosses THR, using log-linear interpolation along rays."""
    logf = np.log10(np.clip(field, 1e-30, None))
    r = np.arange(0, 0.98 * L, dx / 4)
    X = np.outer(np.cos(THETA), r) / dx - 0.5      # grid index coordinates
    Y = np.outer(np.sin(THETA), r) / dx - 0.5
    prof = map_coordinates(logf, [X.ravel(), Y.ravel()], order=1, mode="nearest").reshape(X.shape)
    lt = np.log10(THR)
    R = np.zeros(len(THETA))
    for k, p in enumerate(prof):
        above = np.where(p > lt)[0]
        if len(above) == 0:
            continue
        j = above[-1]
        if j + 1 < len(r):                           # interpolate the crossing
            R[k] = r[j] + (p[j] - lt) / (p[j] - p[j + 1]) * (r[j + 1] - r[j])
        else:
            R[k] = r[j]
    return R


def modes(dR):
    """Cosine-series amplitudes of dR(theta) on [0, pi/2] for even n."""
    return np.array([2 * np.trapezoid(dR * np.cos(n * THETA), THETA) / (np.pi / 2) for n in MODES])


def fronts(run):
    return np.array([front(f, float(run["dx"]), float(run["L"])) for f in run["rho_i"]])


def radial_front(model, k):
    f = os.path.join(FIG, "radial_scan.npz")
    if not os.path.exists(f):
        return None, None
    z = np.load(f)
    d, t = z[f"{model}_krel{k}"], z["times"]
    r = (np.arange(d.shape[-1]) + 0.5) * 5
    Rf = np.array([r[np.where(fi > THR)[0][-1]] if (fi > THR).any() else 0 for fi in d[:, 1]])
    return t, Rf


if __name__ == "__main__":
    summary = []
    fig_img, ax_img = plt.subplots(2, 4, figsize=(17, 8.5))
    fig_s, ax_s = plt.subplots(1, 3, figsize=(17, 4.6))
    fig_m, ax_m = plt.subplots(1, 4, figsize=(18, 4.2))

    for col, pt in enumerate(POINTS):
        noi, con = load(pt + "_noise"), load(pt + "_control")
        if noi is None or con is None:
            print(f"{pt}: missing output, skipped"); continue
        model, k = str(noi["model"]), float(noi["k_release"])
        t = noi["times"] / 60
        Rn, Rc = fronts(noi), fronts(con)
        Rbar = Rn.mean(axis=1)
        dR = Rn - Rc
        sig = dR.std(axis=1)
        a4_grid = np.array([abs(modes(Rc[j] - Rc[j].mean())[1]) for j in range(len(t))])   # n = 4
        spec = np.array([np.abs(modes(dR[j] - dR[j].mean())) for j in range(len(t))])

        # --- final-time image (noise run), mirrored to the full domain, with front
        L, dx = float(noi["L"]), float(noi["dx"])
        for row, (fld, lab) in enumerate([(noi["rho_i"][-1], r"$\rho_i$"), (noi["damaged"][-1], "infected+dead")]):
            full = np.block([[fld[::-1, ::-1], fld[::-1, :]], [fld[:, ::-1], fld]])
            ax = ax_img[row, col]
            im = ax.imshow(full.T, origin="lower", extent=[-L, L, -L, L], cmap="viridis")
            for sx, sy in [(1, 1), (-1, 1), (1, -1), (-1, -1)]:
                ax.plot(sx * Rn[-1] * np.cos(THETA), sy * Rn[-1] * np.sin(THETA), "r-", lw=0.8)
            ax.set_title(f"{pt}, t = {t[-1]:.0f} h: {lab}", fontsize=9)
            ax.set_xlabel("x (µm)"); fig_img.colorbar(im, ax=ax, shrink=0.8)

        # --- time series
        ok = Rbar > 3 * dx
        ax_s[0].plot(t, Rbar, label=f"{pt} (2D)")
        tr, Rr = radial_front(model, k if k != int(k) else int(k))
        if tr is not None:
            ax_s[0].plot(tr / 60, Rr, "k:", lw=1)
        ax_s[1].semilogy(t[ok], sig[ok] / dx, label=pt)
        ax_s[2].semilogy(t[ok], a4_grid[ok] / dx, label=pt)

        # --- spectra of the noise-driven deformation at a few times
        for j in np.unique(np.linspace(np.argmax(ok), len(t) - 1, 4).astype(int)):
            ax_m[col].semilogy(MODES, spec[j] / dx + 1e-12, "o-", ms=3, label=f"t = {t[j]:.0f} h")
        ax_m[col].set(title=pt, xlabel="angular mode n (full domain)", ylabel="|a_n| / dx")
        ax_m[col].legend(fontsize=8)

        j24, j48 = np.searchsorted(t, 24), np.searchsorted(t, 48)
        jr = lambda tt: np.searchsorted(tr / 60, tt) if tr is not None else None
        summary.append((pt, Rbar[j24], Rbar[-1],
                        Rr[jr(24)] if tr is not None else np.nan, Rr[-1] if tr is not None else np.nan,
                        sig[j24] / dx, sig[j48] / dx, sig[-1] / dx,
                        a4_grid[-1] / dx, MODES[np.argmax(spec[-1])]))

    ax_s[0].set(title="mean front radius (dotted: radial 1D run)", xlabel="t (h)", ylabel="<R> (µm)")
    ax_s[1].set(title="noise-driven deformation std(R_noise - R_control)", xlabel="t (h)", ylabel="in units of dx")
    ax_s[2].set(title="grid artifact: |cos 4θ mode| of control front", xlabel="t (h)", ylabel="in units of dx")
    for a in ax_s: a.legend(fontsize=8)
    for f, name in [(fig_img, "2d_final_snapshots.png"), (fig_s, "2d_front_timeseries.png"), (fig_m, "2d_mode_spectra.png")]:
        f.tight_layout(); f.savefig(os.path.join(FIG, name), dpi=110)

    print(f"{'point':13}{'<R>24h':>8}{'<R>72h':>8}{'1D 24h':>8}{'1D 72h':>8}"
          f"{'sd/dx 24h':>11}{'48h':>7}{'72h':>7}{'grid a4/dx':>11}{'peak n':>8}")
    for s in summary:
        print(f"{s[0]:13}{s[1]:8.0f}{s[2]:8.0f}{s[3]:8.0f}{s[4]:8.0f}{s[5]:11.3f}{s[6]:7.3f}{s[7]:7.3f}{s[8]:11.3f}{s[9]:8d}")

    # resolution check: deformation of the dx = 5 run (no control; compare level only)
    hi = load("v5_krel0.03_noise_dx5")
    if hi is not None:
        Rh = fronts(hi)
        print(f"\nv5_krel0.03 at dx=5: <R>72h = {Rh[-1].mean():.0f} um, std(R)/dx = {Rh[-1].std() / 5:.3f}"
              f"  (raw std incl. grid effects; compare dx=10 noise run std(R)/dx ="
              f" {fronts(load('v5_krel0.03_noise'))[-1].std() / 10:.3f})")
