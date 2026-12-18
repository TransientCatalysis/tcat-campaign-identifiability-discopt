"""Reverse water-gas shift on Rh(211): mechanism, reactor and the Table 6 Experiment.

Seven steps on two site types (*h for hydrogen, *s for everything else), declared with
discopt-mkm. Species enthalpies and entropies are solved from the authors' reconciled step
energies and entropies (frozen/rwgs_thermo_correction_v2.json), with CO2(g), H2(g), H2O(g),
*h and *s as references, so each step's K_eq = exp(-(dE - T dS)/kB T).

The reactor is discopt-mkm's molar-flow PFR from the paper's pure CO2/H2 feed at 10 bar.
One convention is converted: the paper writes mass action on fractions of the WHOLE site
inventory, each site type holding CAP = 0.5 of it; discopt-mkm uses fractions of each site
type. A step with n surface reactants takes ln A + n ln CAP (every step keeps its surface
count, so K_eq is unchanged).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

import discopt.mkm as mk
from discopt.estimate import Experiment, ExperimentModel

from . import data
from .coox import fwd_ad

jax.config.update("jax_enable_x64", True)

KB = 8.617333262e-5
N_A = 6.022e23
P_BAR = 10.0
F_TOTAL = 1e-6
RHOA_MOL = 1e18 / N_A
GAS = ("CO2", "H2", "CO", "H2O")
SITE_OF = {"*h": "h", "H*h": "h"}
CAP = 0.5
N_SURF = np.array([1, 2, 1, 1, 2, 2, 2])       # surface reactants per step, R1..R7
PARAMS = [f"lnA_{j}" for j in range(7)] + [f"Ea_{j}" for j in range(7)]
FIT = [4, 5, 6]                                  # R5-R7


@lru_cache(maxsize=1)
def inputs():
    """(ln A, Ea, dE, dS) of the seven steps: the authors' frozen generating values."""
    L4 = data.load("frozen/rwgs_L4_definitive.json")
    corr = data.load("frozen/rwgs_thermo_correction_v2.json")
    return (np.asarray(L4["logA_true"], float), np.asarray(L4["Ea_fwd_true_eV"], float),
            np.asarray(corr["dE_reconciled_eV"], float), np.asarray(corr["dS_eV_per_K"], float))


def formation(dX):
    """Species values (H or S) reproducing step values dX."""
    v = dict.fromkeys(("CO2", "H2", "H2O", "*h", "*s"), 0.0)
    v["CO2*s"] = dX[0]
    v["H*h"] = dX[1] / 2
    v["H2O*s"] = dX[3]
    v["OH*s"] = v["H2O*s"] + dX[5] - v["H*h"]
    v["O*s"] = v["OH*s"] + dX[6] - v["H*h"]
    v["CO*s"] = v["CO2*s"] + dX[4] - v["O*s"]
    v["CO"] = v["CO*s"] - dX[2]
    return v


def build_mkm(T):
    lA, Ea, dE, dS = inputs()
    H, S = formation(dE), formation(dS)
    m = mk.Model("rwgs_rh211", T=T, R=KB)
    sh = m.site("*h", density=CAP, H=0.0, S=0.0)
    ss = m.site("*s", density=CAP, H=0.0, S=0.0)
    g = {n: m.gas(n, H=H[n], S=S[n]) for n in GAS}
    a = {n: m.adsorbate(n, site=(sh if SITE_OF.get(n) == "h" else ss), H=H[n], S=S[n])
         for n in ("H*h", "CO2*s", "CO*s", "O*s", "OH*s", "H2O*s")}
    steps = [g["CO2"] + ss >> a["CO2*s"], g["H2"] + 2 * sh >> 2 * a["H*h"], g["CO"] + ss >> a["CO*s"],
             g["H2O"] + ss >> a["H2O*s"], a["CO2*s"] + ss >> a["CO*s"] + a["O*s"],
             a["H2O*s"] + sh >> a["OH*s"] + a["H*h"], a["OH*s"] + sh >> a["O*s"] + a["H*h"]]
    for j, st in enumerate(steps):
        m.step(st, A=float(np.exp(lA[j])), Ea=float(Ea[j]))
    return m


def make_pfr(T, W):
    """f(logA(7), Ea(7)) -> outlet mole fractions (len(W), 4) in GAS order."""
    feed = {"CO2": 0.5 * F_TOTAL, "H2": 0.5 * F_TOTAL, "CO": 0.0, "H2O": 0.0}
    sim = mk.compile_jax(build_mkm(float(T)),
                         mk.JaxPFR(feed=feed, basis="molar_flow", pressure=P_BAR, cat_density=RHOA_MOL),
                         parameters=PARAMS)
    shift = jnp.asarray(N_SURF * np.log(CAP))
    W = [float(w) for w in W]
    return lambda logA, Ea: sim(jnp.concatenate([jnp.asarray(logA, float) + shift, jnp.asarray(Ea, float)]),
                                W=W)["mole_fraction"]


def make_experiment(names, temps, mode, bounds, priors=None, per_T=None, ykey="y_obs"):
    """mode 'lnk': names are ln kf of R5-R7 at the single temperature in temps;
    mode 'arr': names are lnA5-7, Ea5-7 shared by all temperatures.
    per_T: {T: {W, sigma, ykey}} (default results/rwgs_data_v3.json)."""
    D = data.load("results/rwgs_data_v3.json")
    per_T = D["per_T"] if per_T is None else per_T
    lA0, Ea0, _, _ = inputs()

    @dataclass
    class RWGSExperiment(Experiment):
        fns: list = field(default_factory=list)
        rnames: list = field(default_factory=list)
        sigma: dict = field(default_factory=dict)

        def create_model(self, **kwargs):
            import discopt.modeling as dm
            m = dm.Model("rwgs")
            params = {n: m.continuous(n, lb=bounds[n][0], ub=bounds[n][1]) for n in names}
            responses = {}
            for k, (fn, rn) in enumerate(zip(self.fns, self.rnames)):
                node = dm.custom(lambda *e, fn=fn: fn(jnp.stack([jnp.asarray(v, float) for v in e])),
                                 name=f"T{k}")(*params.values())
                responses.update({n: node[i] for i, n in enumerate(rn)})
            for n in (priors or {}):
                responses[f"prior_{n}"] = params[n]
            return ExperimentModel(model=m, unknown_parameters=params, design_inputs={},
                                   responses=responses, measurement_error=dict(self.sigma))

    ex = RWGSExperiment()
    for T in temps:
        Wt = per_T[T].get("W", D["W"])
        f, Tf = make_pfr(float(T), Wt), float(T)
        if mode == "lnk":
            lf0 = lA0 - Ea0 / (KB * Tf)
            def raw(x, f=f, lf0=lf0):
                return f(jnp.asarray(lf0).at[jnp.asarray(FIT)].set(x), jnp.zeros(7)).reshape(-1)
        else:
            def raw(x, f=f):
                return f(jnp.asarray(lA0).at[jnp.asarray(FIT)].set(x[:3]),
                         jnp.asarray(Ea0).at[jnp.asarray(FIT)].set(x[3:])).reshape(-1)
        rn = [f"T{T}_{i}_{g}" for i in range(len(Wt)) for g in GAS]
        ex.fns.append(fwd_ad(raw))
        ex.rnames.append(rn)
        ex.sigma.update(zip(rn, np.asarray(per_T[T]["sigma"]).ravel()))
    for n, (mu, sd) in (priors or {}).items():
        ex.sigma[f"prior_{n}"] = sd
    y = {n: float(v) for T, rn in zip(temps, ex.rnames) for n, v in zip(rn, np.asarray(per_T[T][ykey]).ravel())}
    y.update({f"prior_{n}": mu for n, (mu, sd) in (priors or {}).items()})
    return ex, y


def chi2(ex, x, y):
    pred = np.concatenate([np.asarray(fn(jnp.asarray(x))) for fn in ex.fns])
    names = [n for rn in ex.rnames for n in rn]
    return float(sum(((p - y[n]) / ex.sigma[n]) ** 2 for p, n in zip(pred, names)))
