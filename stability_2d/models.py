"""Shared equation definitions for the 2D front-stability check.

Equations are copied from Rico's scripts so radial (1D) and Cartesian (2D)
runs use exactly the same model:
  v1 -> basic_sims/model_v1.py          (linear infection: pulled front)
  v5 -> paramsweep_sim/param_sweep_v5.py (product of Hill functions: pushed front)
Units: microns, minutes.
"""
import pde

V1_PARAMS = dict(Dv=100, Di=1000, k_infect=0.012, k_alarm=0.1, k_reset=0.01,
                 k_death=7e-4, k_replication=0.043, k_enter=0.012,
                 k_uptake=0.01, k_release=0.1)

V5_PARAMS = dict(Dv=120, Di=3000, V_bind=1/3.3, k_alarm=1/30, k_reset=0.001,
                 k_death=7e-4, k_replication=0.04, k_enter=0.3, k_uptake=2,
                 k_release=60/500, k_infect=1/15, I0=2.5e-3, V_inf=5e-3)

INFECTION = {
    "v1": "k_infect*V*h",
    "v5": "k_infect*(V/(V+V_bind))*(V/(V_inf+V))*h",
}
ALARM = {
    "v1": "k_alarm*I*h",
    "v5": "k_alarm*(I/(I0+I))*h",
}
DEFAULTS = {"v1": V1_PARAMS, "v5": V5_PARAMS}


def make_pde(model, **overrides):
    """Return (pde.PDE, params) for model 'v1' or 'v5' with parameter overrides."""
    p = dict(DEFAULTS[model]); p.update(overrides)
    inf, alarm = INFECTION[model], ALARM[model]
    eq = pde.PDE({
        "h": f"-{inf} - {alarm} + k_reset*l",          # healthy
        "i": f"{inf} - k_death*i",                      # infected
        "l": f"{alarm} - k_reset*l",                    # lockdown (ISG-expressing)
        "V": "Dv*laplace(V) + k_replication*i - k_enter*V",
        "I": "Di*laplace(I) + k_release*i - k_uptake*I",
    }, consts=p, bc="neumann")
    return eq, p
