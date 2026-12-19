"""CO-oxidation Ea3 profile with the censored (Tobit) likelihood, paper Fig. 4a dashed curves.

The authors' protocol (pipeline/profile_coox.py): data results/coox_profile_data_v3.json, whose
readings below zero were reported as zero and are flagged "clipped"; prefactors at k_B T/h;
Ea3 on the 15-point grid in [0.55, 0.95] eV; Ea2 profiled out. Objectives

    squared  = sum_i r_i^2                       r_i = (pred_i - y_i) / sigma_i
    censored = sum_{not clipped} r_i^2 - 2 sum_{clipped} log Phi(-pred_i / sigma_i)

Model: the campaign's discopt-mkm reactors (CampaignExperiment blocks: JaxPFR outlets and
DifferentialReactor IR bands). Refits: discopt estimate_parameters(method="trf") with Ea3 fixed,
started from the best point of the authors' coarse Ea2 grid (0.85-1.12 eV in 0.01 eV steps). A clipped reading enters as
the residual sqrt(-2 log Phi(-pred/sigma)) against 0 (sigma 1), so the sum of squares is the censored
objective; the authors use the same device in fit_e1_e8.py. (A one-variable discopt Model with the
objective as dm.custom stopped in pounce with Error_In_Step_Computation.) Each refit is checked
against a 21-point scan of Ea2 within +-0.03 eV. The squared objective is recomputed the same way
as a check on the setup, against profile_L3 and profile_L4. Crossings are then refined with
0.001 eV refits, as the authors do (pipeline/refine_coox_crossings.py).

Run through ``python pipeline/run.py profile_censored`` (about 20 minutes), which writes
results/profile_censored.json.
"""
from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import log_ndtr

jax.config.update("jax_enable_x64", True)

import discopt.modeling as dm  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from discopt.estimate import Experiment, ExperimentModel  # noqa: E402
import run as P  # noqa: E402  (pblocks: the profile protocol's data blocks)
from tcat_campaign_identifiability_discopt import data  # noqa: E402
from tcat_campaign_identifiability_discopt.coox import CampaignExperiment  # noqa: E402

PD = data.load("results/coox_profile_data_v3.json")
GRID = [float(g) for g in data.load("results/coox_profile_v3.json")["grid_Ea3"]]
BRACKET = np.arange(0.85, 1.12, 0.01)   # the authors' coarse Ea2 grid (profile_coox.py)
THR = 3.84


def objective(level):
    """(f_squared, f_censored): JAX functions of x = [Ea2, Ea3]."""
    ex = CampaignExperiment(blocks=P.pblocks(level), fit=("Ea2", "Ea3"))
    y, s, c = [], [], []
    for kind, lab, T, X in P.pblocks(level):
        y.append(np.asarray(PD[lab]["y_meas"], float).ravel())
        s.append(np.asarray(PD[lab]["sigma"], float).ravel())
        c.append(np.asarray(PD[lab]["clipped"], bool).ravel())
    y, s, c = (jnp.asarray(np.concatenate(v)) for v in (y, s, c))
    n_clip = int(np.sum(np.asarray(c)))

    def pred(x):
        return jnp.concatenate([fn(x) for fn in ex.fns])

    def f_sq(x):
        r = (pred(x) - y) / s
        return jnp.sum(r ** 2)

    def f_cens(x):
        p = pred(x)
        r = (p - y) / s
        return jnp.sum(jnp.where(c, 0.0, r ** 2)) - 2.0 * jnp.sum(jnp.where(c, log_ndtr(-p / s), 0.0))
    return f_sq, f_cens, n_clip


@dataclass
class CensoredExperiment(Experiment):
    """Readings of one profile level as a discopt Experiment. With censored=True each clipped
    reading's response is sqrt(-2 log Phi(-pred/sigma)) against an observation of 0 with sigma 1,
    so the weighted sum of squares is the censored objective (the authors' fit_e1_e8.py device)."""
    level: str = "L4"
    censored: bool = True
    fns: list = field(default_factory=list)

    def __post_init__(self):
        ex = CampaignExperiment(blocks=P.pblocks(self.level), fit=("Ea2", "Ea3"))
        self.fns = ex.fns
        names = [n for nn in ex.names for n in nn]
        y, s, c = [], [], []
        for kind, lab, T, X in P.pblocks(self.level):
            y.append(np.asarray(PD[lab]["y_meas"], float).ravel())
            s.append(np.asarray(PD[lab]["sigma"], float).ravel())
            c.append(np.asarray(PD[lab]["clipped"], bool).ravel())
        y, s, c = (np.concatenate(v) for v in (y, s, c))
        cc = c if self.censored else np.zeros_like(c)
        self.names, self.clip, self.s = names, jnp.asarray(cc), jnp.asarray(s)
        self.obs = {n: (0.0 if k else float(v)) for n, v, k in zip(names, y, cc)}
        self.sig = {n: (1.0 if k else float(v)) for n, v, k in zip(names, s, cc)}

    def response(self, x):
        p = jnp.concatenate([fn(x) for fn in self.fns])
        t = jnp.sqrt(-2.0 * log_ndtr(-p / self.s))
        return jnp.where(self.clip, t, p)

    def create_model(self, **kwargs):
        m = dm.Model(f"censored_{self.level}")
        params = {"Ea2": m.continuous("Ea2", lb=0.85, ub=1.12), "Ea3": m.continuous("Ea3", lb=0.5, ub=1.0)}
        node = dm.custom(lambda a, b: self.response(jnp.stack([jnp.asarray(a, float), jnp.asarray(b, float)])),
                         name="resp")(params["Ea2"], params["Ea3"])
        return ExperimentModel(model=m, unknown_parameters=params, design_inputs={},
                               responses={n: node[i] for i, n in enumerate(self.names)},
                               measurement_error=dict(self.sig))


def refit(ex, f, ea3, start):
    """Ea2 refit at fixed Ea3 with discopt estimate_parameters (trust-region least squares)."""
    from discopt.estimate import estimate_parameters
    r = estimate_parameters(ex, ex.obs, initial_guess={"Ea2": start, "Ea3": ea3}, fixed_parameters={"Ea3": ea3},
                            method="trf", solver_options=dict(ftol=1e-12, xtol=1e-12, gtol=1e-10))
    x = float(r.parameters["Ea2"])
    v = float(f(jnp.asarray([x, ea3])))
    lo, hi = max(0.85, start - 0.03), min(1.12, start + 0.03)
    scan = np.linspace(lo, hi, 21)
    vs = np.asarray([float(f(jnp.asarray([a, ea3]))) for a in scan])
    return dict(Ea3=ea3, Ea2=x, obj=v, estimator_obj=float(r.objective), status=str(r.solve_result.status),
                scan_min=float(vs.min()), scan_beats_fit=bool(vs.min() < v - 1e-6))


def start(f, ea3):
    """Best point of the authors' coarse Ea2 grid at this Ea3."""
    v = [float(f(jnp.asarray([a, ea3]))) for a in BRACKET]
    return float(BRACKET[int(np.argmin(v))])


def crossing_hi(xs, d):
    i0 = int(np.argmin(d))
    for k in range(i0, len(xs) - 1):
        if d[k + 1] > THR >= d[k]:
            return xs[k] + (THR - d[k]) / (d[k + 1] - d[k]) * (xs[k + 1] - xs[k])
    return None


def main():
    t0 = time.time()
    out = {}
    for level in ("L3", "L4"):
        f_sq, f_cens, n_clip = objective(level)
        f_sq, f_cens = jax.jit(f_sq), jax.jit(f_cens)
        rec = {"n_clipped": n_clip}
        for kind, f in (("squared", f_sq), ("censored", f_cens)):
            ex = CensoredExperiment(level=level, censored=(kind == "censored"))
            pts = [refit(ex, f, g, start(f, g)) for g in GRID]
            rec[kind] = pts
            print(level, kind, [round(p["obj"], 3) for p in pts], round(time.time() - t0), flush=True)
            if level == "L4":
                obj = np.asarray([p["obj"] for p in pts])
                hi_grid = crossing_hi(GRID, obj - obj.min())
                fine = np.round(np.arange(round(hi_grid, 3) - 0.008, round(hi_grid, 3) + 0.009, 0.001), 3)
                fp = [refit(ex, f, float(g), start(f, float(g))) for g in fine]
                xs = np.r_[GRID, fine]
                vs = np.r_[obj, [p["obj"] for p in fp]]
                k = np.argsort(xs)
                rec[kind + "_fine"] = fp
                rec[kind + "_ci_hi_grid"] = hi_grid
                rec[kind + "_ci_hi_fine"] = crossing_hi(list(xs[k]), vs[k] - vs.min())
                print(level, kind, "upper", hi_grid, rec[kind + "_ci_hi_fine"], flush=True)
        out[level] = rec
    return out
