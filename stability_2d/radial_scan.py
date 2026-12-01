"""Radially symmetric runs over k_release for v1 and v5, to choose parameter
points for the 2D stability check. Saves kymographs and front-position plots.

Run from this folder:  python radial_scan.py
"""
import itertools, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pde
import matplotlib; matplotlib.use("Agg")
from matplotlib import pyplot as plt
from models import make_pde

T, DT, SAVE_EVERY = 4320, 1e-3, 10        # min
DR = 5                                     # um
R = {"v1": 8000, "v5": 2000}               # um; v1 front is fast (~90 um/h), needs a bigger domain
SCAN = {"v1": [0, 0.1, 1, 10, 100],
        "v5": [0, 0.01, 0.03, 0.06, 0.12]}
LEADING_EDGE = 1e-3                        # rho_i level used to track the leading edge
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def run(args):
    model, k_release = args
    eq, p = make_pde(model, k_release=k_release)
    grid = pde.PolarSymGrid(radius=[0, R[model]], shape=R[model] // DR)
    h = pde.ScalarField(grid, 1.0)
    i, l, I = (pde.ScalarField(grid, 0.0) for _ in range(3))
    V = pde.ScalarField(grid, 0.0); V.data[0:2] = 3      # same seed as Rico's scripts
    st = pde.MemoryStorage()
    eq.solve(pde.FieldCollection([h, i, l, V, I]), t_range=T, dt=DT,
             solver="explicit", tracker=[st.tracker(SAVE_EVERY)])
    data = np.array(st.data)                              # (t, field, r)
    return model, k_release, np.array(st.times), grid.axes_coords[0], data


def front_radius(r, f, thr):
    """Outermost radius where field f exceeds thr (0 if none)."""
    idx = np.where(f > thr)[0]
    return r[idx[-1]] if len(idx) else 0.0


if __name__ == "__main__":
    pde.config["backend.numba.multithreading"] = "never"
    jobs = [(m, k) for m, ks in SCAN.items() for k in ks]
    with ProcessPoolExecutor() as ex:
        results = list(ex.map(run, jobs))
    np.savez_compressed(os.path.join(OUT, "radial_scan.npz"),
                        **{f"{m}_krel{k}": d for m, k, t, r, d in results},
                        times=results[0][2])

    for model in SCAN:
        res = [x for x in results if x[0] == model]
        fig, axes = plt.subplots(3, len(res), figsize=(3.2 * len(res), 8), sharex=True, sharey=True)
        for col, (_, k, t, r, d) in enumerate(res):
            damaged = 1 - d[:, 0] - d[:, 2]               # infected + dead
            for row, (f, name) in enumerate([(d[:, 1], "infected ρ_i"), (d[:, 2], "lockdown ρ_l"), (damaged, "infected+dead")]):
                ax = axes[row, col]
                im = ax.pcolormesh(t / 60, r, f.T, shading="auto", cmap="viridis", vmin=0, vmax=max(f.max(), 1e-12))
                fig.colorbar(im, ax=ax)
                if row == 0: ax.set_title(f"{model}, k_release={k}")
                if col == 0: ax.set_ylabel(f"{name}\nr (µm)")
                if row == 2: ax.set_xlabel("t (h)")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f"kymographs_{model}.png"), dpi=110); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    print(f"{'model':6}{'k_release':>10}{'front@24h':>11}{'front@72h':>11}{'v 12-24h':>14}{'speed 48-72h (um/h)':>22}{'max rho_i':>11}{'max rho_l':>11}")
    for ax, model in zip(axes, SCAN):
        for _, k, t, r, d in [x for x in results if x[0] == model]:
            rf = np.array([front_radius(r, fi, LEADING_EDGE) for fi in d[:, 1]])
            ax.plot(t / 60, rf, label=f"k_release={k}")
            j24, j48 = np.searchsorted(t, 1440), np.searchsorted(t, 2880)
            spd = (rf[-1] - rf[j48]) / ((t[-1] - t[j48]) / 60)
            spd24 = (rf[j24] - rf[np.searchsorted(t, 720)]) / 12
            print(f"{model:6}{k:>10}{rf[j24]:>11.0f}{rf[-1]:>11.0f}{spd24:>14.1f}{spd:>22.1f}{d[:, 1].max():>11.3f}{d[:, 2].max():>11.3f}")
        ax.set(title=f"{model}: leading edge (rho_i > {LEADING_EDGE})", xlabel="t (h)", ylabel="r (µm)")
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "front_radius.png"), dpi=110)
