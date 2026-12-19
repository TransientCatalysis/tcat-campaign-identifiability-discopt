"""RWGS Ea_R5 profile (paper Fig. 4b) on discopt-mkm's compile_jax reactor (the campaign's rwgs.make_pfr).

The authors' protocol (pipeline/profile_rwgs.py): data results/rwgs_profile_data_v3.json; all 14
kinetic coordinates (ln A, Ea of R1-R7) free except the profiled Ea5; ln A within +-10 of
Eyring(750 K), Ea in [-0.5, 2.5] eV; chi2 over five temperatures, with the Eyring penalty
sum(((ln A - ln(kB 750/h))/2)^2) ("prior") or without ("noprior").

Fits: discopt estimate_parameters(method="trf", fixed_parameters={"Ea5": v}). Each point is refitted
from two starts, our own neighbouring point (continuation outward from our MLE) and the authors'
saved parameters at that point where they have one, and keeps the lower objective.

Run through ``python pipeline/run.py rwgs_profile [max_ea5]`` (about 90 minutes on 4 processes for
the whole grid), which writes results/rwgs_profile.json. With max_ea5, grid points above it are
skipped and listed in "skipped". Finished points are cached in results/rwgs_profile_points.jsonl (not
committed), so an interrupted run resumes. A refit that hits its evaluation limit (200, then 1000)
from every start is recorded with obj = inf and discopt's status; nothing is retried beyond that.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from tcat_campaign_identifiability_discopt.data import RESULTS
KB, H_EV = 8.617333262e-5, 4.135667696e-15
EY750 = float(np.log(KB * 750.0 / H_EV))
NAMES = [f"lnA{i}" for i in range(1, 8)] + [f"Ea{i}" for i in range(1, 8)]
FREE = [n for n in NAMES if n != "Ea5"]
FINE = np.round(np.r_[np.arange(0.936, 0.9455, 0.001), np.arange(0.955, 0.9625, 0.001)], 4).tolist()
_EX = {}


def build(use_prior):
    if use_prior in _EX:
        return _EX[use_prior]
    import jax.numpy as jnp
    from discopt.estimate import Experiment, ExperimentModel
    from tcat_campaign_identifiability_discopt import data
    from tcat_campaign_identifiability_discopt.coox import fwd_ad
    from tcat_campaign_identifiability_discopt.rwgs import GAS, make_pfr

    P = data.load("results/rwgs_profile_data_v3.json")
    bounds = {n: ((EY750 - 10, EY750 + 10) if n.startswith("lnA") else (-0.5, 2.5)) for n in NAMES}
    priors = {n: (EY750, 2.0) for n in NAMES[:7]} if use_prior else {}

    @dataclass
    class Full(Experiment):
        fns: list = field(default_factory=list)
        rnames: list = field(default_factory=list)
        sigma: dict = field(default_factory=dict)

        def create_model(self, **kwargs):
            import discopt.modeling as dm
            m = dm.Model("rwgs_full")
            params = {n: m.continuous(n, lb=bounds[n][0], ub=bounds[n][1]) for n in NAMES}
            resp = {}
            for k, (fn, rn) in enumerate(zip(self.fns, self.rnames)):
                node = dm.custom(lambda *e, fn=fn: fn(jnp.stack([jnp.asarray(v, float) for v in e])),
                                 name=f"T{k}")(*params.values())
                resp.update({n: node[i] for i, n in enumerate(rn)})
            for n in priors:
                resp[f"prior_{n}"] = params[n]
            return ExperimentModel(model=m, unknown_parameters=params, design_inputs={},
                                   responses=resp, measurement_error=dict(self.sigma))

    ex, y = Full(), {}
    for T, d in P.items():
        f = make_pfr(float(T), d["W"])
        ex.fns.append(fwd_ad(lambda x, f=f: f(x[:7], x[7:]).reshape(-1)))
        rn = [f"T{T}_{i}_{g}" for i in range(len(d["W"])) for g in GAS]
        ex.rnames.append(rn)
        ex.sigma.update(zip(rn, np.asarray(d["sigma"]).ravel()))
        y.update(zip(rn, np.asarray(d["y_meas"]).ravel().tolist()))
    for n, (mu, sd) in priors.items():
        ex.sigma[f"prior_{n}"] = sd
        y[f"prior_{n}"] = mu
    _EX[use_prior] = (ex, y)
    return ex, y


def chi2(ex, y, x):
    import jax.numpy as jnp
    pred = np.concatenate([np.asarray(fn(jnp.asarray(x))) for fn in ex.fns])
    names = [n for rn in ex.rnames for n in rn]
    return float(sum(((p - y[n]) / ex.sigma[n]) ** 2 for p, n in zip(pred, names)))


def refit(task, ea5, x0, budgets=(200, 1000)):
    """Fixed-Ea5 refit (ea5 None: the free MLE). x0: dict over NAMES."""
    from discopt.estimate import estimate_parameters
    ex, y = build(task == "prior")
    g = dict(x0)
    if ea5 is not None:
        g["lnA5"] = float(np.clip(g["lnA5"] + (ea5 - g["Ea5"]) / (KB * 750.0), EY750 - 10 + 1e-6, EY750 + 10 - 1e-6))
        g["Ea5"] = ea5
    t = time.time()
    r = None
    for nfev in budgets:
        try:
            r = estimate_parameters(ex, y, initial_guess=g, fixed_parameters={"Ea5": ea5} if ea5 is not None else None,
                                    method="trf", solver_options=dict(ftol=1e-12, xtol=1e-12, gtol=1e-10, max_nfev=nfev))
            break
        except ValueError as e:      # discopt raises on local_limit and drops the iterate
            err = str(e)
    if r is None:
        return {"Ea5": ea5, "obj": float("inf"), "chi2": None, "x": g, "status": err, "wall_s": time.time() - t}
    x = {n: float(r.parameters[n]) if n in r.parameters else float(g[n]) for n in NAMES}
    obj = float(r.objective)
    if not np.isfinite(obj):
        obj = float("inf")
    return {"Ea5": x["Ea5"], "obj": obj, "chi2": chi2(ex, y, [x[n] for n in NAMES]), "x": x,
            "status": str(r.solve_result.status), "wall_s": time.time() - t}


def truth():
    from tcat_campaign_identifiability_discopt.rwgs import inputs
    lA, Ea, _, _ = inputs()
    return dict(zip(NAMES, np.r_[lA, Ea].tolist()))


def _theirs():
    from tcat_campaign_identifiability_discopt import data
    A = data.load("results/rwgs_profile_v3.json")
    return {(r["prior"], round(r["Ea_R5"], 4)): {**dict(zip(FREE, r["x"])), "Ea5": r["Ea_R5"]} for r in A["runs"]}, A


def side(args):
    """Continuation along one side of the profile from the MLE, two starts per point.
    Each finished point is appended to results/rwgs_profile_points.jsonl; a rerun reuses them."""
    task, xh, pts = args
    theirs, _ = _theirs()
    store = RESULTS / "rwgs_profile_points.jsonl"
    done = {}
    if store.exists():
        for line in open(store):
            q = json.loads(line)
            done[(q["task"], round(q["grid"], 4))] = q
    out, prev = [], xh
    for e in pts:
        if (task, round(e, 4)) in done:
            best = done[(task, round(e, 4))]
            out.append(best)
            if np.isfinite(best["obj"]):
                prev = best["x"]
            continue
        cands = [refit(task, e, prev)]
        th = theirs.get((task == "prior", round(e, 4)))
        if th is not None:
            c = refit(task, e, th)
            c["start"] = "authors"
            cands.append(c)
        cands[0]["start"] = "continuation"
        best = min(cands, key=lambda c: c["obj"])
        best["alt"] = [{k: c[k] for k in ("start", "obj", "status")} for c in cands]
        best.update(task=task, grid=e)
        out.append(best)
        if np.isfinite(best["obj"]):
            prev = best["x"]
        with open(store, "a") as fh:
            fh.write(json.dumps(best) + "\n")
        print(json.dumps({"task": task, "Ea5": e, "obj": round(best["obj"], 4), "start": best["start"],
                          "alts": [round(c["obj"], 4) for c in cands], "s": round(sum(c["wall_s"] for c in cands))}),
              flush=True)
    return out


def main(procs=4, max_ea5=None):
    """max_ea5: skip grid points above it (recorded in out["skipped"]). The points far above the
    crossings cost the most time and set no result."""
    _, A = _theirs()
    grid = sorted(set(A["grid"]) | set(FINE))
    skipped = [g for g in grid if max_ea5 is not None and g > max_ea5]
    grid = [g for g in grid if g not in skipped]
    out = {"grid": grid, "authors_grid": A["grid"], "skipped": skipped}
    t0 = time.time()
    mles = {}
    for task in ("prior", "noprior"):
        mles[task] = refit(task, None, truth())
        print(json.dumps({"task": task, "mle_Ea5": mles[task]["Ea5"], "obj": mles[task]["obj"]}), flush=True)
    jobs = []
    for task in ("prior", "noprior"):
        e0 = mles[task]["Ea5"]
        jobs.append((task, mles[task]["x"], sorted([g for g in grid if g < e0], reverse=True)))
        jobs.append((task, mles[task]["x"], sorted([g for g in grid if g >= e0])))
    with get_context("spawn").Pool(min(procs, 4)) as pool:
        res = pool.map(side, jobs)
    for task in ("prior", "noprior"):
        pts = [p for (t, _, _), r in zip(jobs, res) if t == task for p in r]
        out[task] = {"mle": mles[task], "points": sorted(pts, key=lambda p: p["Ea5"])}
    return out
