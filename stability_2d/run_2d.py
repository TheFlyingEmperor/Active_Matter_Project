"""2D (Cartesian) runs to test whether the infection front is unstable once the
radial-symmetry assumption is lifted.

Setup
-----
* One quadrant [0, L] x [0, L] with no-flux (Neumann) walls. The walls act as
  mirrors, so this is equivalent to the full domain with mirror symmetry about
  the x and y axes; angular modes cos(n*theta) with even n are allowed.
* Infection seeded at the corner (= center of the full domain) as a smooth
  Gaussian virus patch, so the seed itself has no grid-scale corners.
* Asymmetry: healthy-cell density rho_h = 1 - NOISE * U[0,1], independently in
  every grid cell. A matching run with NOISE = 0 is the control: any shape
  change it shows is a grid artifact (expect a 4-fold, axis-aligned pattern).

Usage
-----
    python run_2d.py            # run all cases in parallel (see CASES)
    python run_2d.py smoke      # quick low-resolution test of every case
Output: figures/run2d_<name>.npz (gitignored) with snapshots of rho_i, rho_l
and infected+dead, plus the grid spacing.
"""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pde
from models import make_pde

T = 4320            # min (3 days)
SAVE_EVERY = 120    # min
NOISE = 0.02
SEED_SIGMA = {"v1": 40.0, "v5": 20.0}   # um, width of the initial virus patch
SEED_PEAK = 3.0                          # same peak value as Rico's radial seed

# name: (model, k_release, dx [um], L [um], noise)
POINTS = {
    "v1_krel0.1":  ("v1", 0.1,  20, 8500),
    "v1_krel10":   ("v1", 10,   20, 8500),
    "v5_krel0.01": ("v5", 0.01, 10, 1500),
    "v5_krel0.03": ("v5", 0.03, 10, 1000),
}
CASES = {}
for name, (m, k, dx, L) in POINTS.items():
    CASES[name + "_noise"] = (m, k, dx, L, NOISE)
    CASES[name + "_control"] = (m, k, dx, L, 0.0)
CASES["v5_krel0.03_noise_dx5"] = ("v5", 0.03, 5, 600, NOISE)   # resolution check

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def run(name, model, k_release, dx, L, noise, t_end=T, rng_seed=0):
    eq, p = make_pde(model, k_release=k_release)
    n = int(round(L / dx))
    grid = pde.CartesianGrid([[0, L], [0, L]], [n, n])
    x, y = grid.cell_coords[..., 0], grid.cell_coords[..., 1]

    rng = np.random.default_rng(rng_seed)
    h = pde.ScalarField(grid, 1.0 - noise * rng.random((n, n)))
    i, l, I = (pde.ScalarField(grid, 0.0) for _ in range(3))
    s = SEED_SIGMA[model]
    V = pde.ScalarField(grid, SEED_PEAK * np.exp(-(x**2 + y**2) / (2 * s**2)))

    # explicit Euler: stay well inside the diffusive stability limit dx^2/(4 D)
    dt = 0.4 * dx**2 / (4 * max(p["Dv"], p["Di"]))
    st = pde.MemoryStorage()
    t0 = time.time()
    eq.solve(pde.FieldCollection([h, i, l, V, I]), t_range=t_end, dt=dt,
             solver="euler", tracker=[st.tracker(SAVE_EVERY)])
    d = np.array(st.data, dtype=np.float32)              # (t, field, x, y)
    np.savez_compressed(os.path.join(OUT, f"run2d_{name}.npz"),
                        times=np.array(st.times), dx=dx, L=L, model=model,
                        k_release=k_release, noise=noise,
                        rho_i=d[:, 1], rho_l=d[:, 2], damaged=1 - d[:, 0] - d[:, 2])
    return f"{name}: {n}x{n} grid, dt={dt:.2e} min, {(time.time() - t0) / 60:.1f} min wall"


def _job(args):
    return run(*args)


if __name__ == "__main__":
    pde.config["backend.numba.multithreading"] = "never"
    smoke = len(sys.argv) > 1 and sys.argv[1] == "smoke"
    jobs = []
    for name, (m, k, dx, L, noise) in CASES.items():
        if smoke:   # coarse, short, small domain: just checks everything runs
            jobs.append(("smoke_" + name, m, k, 4 * dx, L / 4, noise, 240))
        else:
            jobs.append((name, m, k, dx, L, noise))
    with ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count() - 1)) as ex:
        for msg in ex.map(_job, jobs):
            print(msg, flush=True)
