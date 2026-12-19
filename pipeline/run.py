"""The expensive runs: the paper's fits, FIM and profiles on discopt / discopt-doe / discopt-mkm.

    python pipeline/run.py fim | fit2 | profile_L3 | profile_L4 | table5 | rwgs_fit1 | rwgs_fit3
                           | profile_censored | rwgs_profile | all

`all` runs every task: about 14 minutes without the last two, which take about 20 and 90.

Each task writes results/<task>.json (results/<task>.jsonl for the multi-fit tasks), with the
identities of the code it ran on. Protocols follow the authors' pipeline scripts: fim_coox.py,
profile_coox.py (with refine_coox_crossings.py), fit_coox_levels.py, fit_rwgs.py and profile_rwgs.py. Every fit is
``discopt.estimate.estimate_parameters(method="trf")`` on the exact JAX Jacobian; profiles are
``discopt.doe.profile_likelihood``; the FIM is ``discopt.doe.compute_fim``.
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import get_context

import numpy as np

from tcat_campaign_identifiability_discopt import data
from tcat_campaign_identifiability_discopt.identity import toolchain

OUT = data.RESULTS
YCO = np.linspace(0.01, 0.5, 12).tolist()
NAMES = ("lnA1", "lnA2", "lnA3", "Ea1", "Ea2", "Ea3")


# ------------------------------------------------------------------ CO oxidation data
def coox_data():
    return data.load("results/coox_data_v3.json")


def pblocks(level):
    """Profile protocol: E2, E4 gas; L4 adds the two E9 IR bands on a linspace CO ladder."""
    from tcat_campaign_identifiability_discopt.coox import W_E2, W_E4
    b = (("gas", "E2", 450.0, W_E2), ("gas", "E4", 550.0, W_E4))
    if level == "L4":
        b += (("bands", "E9_450", 450.0, YCO), ("bands", "E9_500", 500.0, YCO))
    return b


def pdata_sigma(level):
    P = data.load("results/coox_profile_data_v3.json")
    y, s = {}, {}
    for kind, lab, T, X in pblocks(level):
        cols = ("CO", "O2", "CO2") if kind == "gas" else ("bandCO", "bandO")
        for i in range(len(X)):
            for j, c in enumerate(cols):
                y[f"{lab}_{i}_{c}"] = float(P[lab]["y_meas"][i][j])
                s[f"{lab}_{i}_{c}"] = float(P[lab]["sigma"][i][j])
    return y, s


def blocks(level):
    D = coox_data()
    gas = lambda e: ("gas", e, D[e]["T"], D[e]["W"])  # noqa: E731
    th = lambda T: ("thCO", f"E9_{T}", float(T), D["E9"][T]["y_CO"])  # noqa: E731
    return {"L1": (gas("E1"),), "L3": (gas("E2"), gas("E4")),
            "L4": (gas("E2"), gas("E4"), th("450"), th("500"))}[level]


def data_sigma(level):
    D = coox_data()
    y, s = {}, {}
    for kind, lab, T, X in blocks(level):
        if kind == "gas":
            for i in range(len(X)):
                for j, c in enumerate(("CO", "O2", "CO2")):
                    y[f"{lab}_{i}_{c}"] = float(D[lab]["y_meas"][i][j])
                    s[f"{lab}_{i}_{c}"] = float(D[lab]["sigma"][i][j])
        else:
            d = D["E9"][lab.split("_")[1]]
            for i in range(len(X)):
                y[f"{lab}_{i}_thCO"] = float(d["A_meas"][i])
                s[f"{lab}_{i}_thCO"] = float(d["sigma"])
    return y, s


# ------------------------------------------------------------------ tasks
def fim():
    """Paper Fig. 2: FIM of (Ea2, Ea3) summed over E1, E2, E4 at the generating values."""
    from discopt.doe import compute_fim
    from tcat_campaign_identifiability_discopt.coox import EA_TRUE, W_E1, W_E2, W_E4, PFRExperiment
    F, per = np.zeros((2, 2)), {}
    for lab, T, W in (("E1", 500.0, W_E1), ("E2", 450.0, W_E2), ("E4", 550.0, W_E4)):
        f = np.asarray(compute_fim(PFRExperiment(T=T, W=W), {"Ea2": EA_TRUE[1], "Ea3": EA_TRUE[2]}).fim)
        per[lab] = f.tolist()
        F += f
    ev, vec = np.linalg.eigh(F)
    strong = vec[:, -1]
    return {"per_experiment": per, "eig": ev.tolist(),
            "E1_share_strong": float(strong @ np.asarray(per["E1"]) @ strong / ev[-1])}


def fit2():
    """Two-parameter (Ea2, Ea3) MLE on the profile data, L3 and L4."""
    from discopt.estimate import estimate_parameters
    from tcat_campaign_identifiability_discopt.coox import CampaignExperiment
    out = {}
    for level in ("L3", "L4"):
        y, s = pdata_sigma(level)
        r = estimate_parameters(CampaignExperiment(blocks=pblocks(level), sigma=s), y,
                                initial_guess={"Ea2": 0.981, "Ea3": 0.75}, method="trf")
        out[level] = {"Ea2": float(r.parameters["Ea2"]), "Ea3": float(r.parameters["Ea3"]),
                      "objective": float(r.objective), "status": str(r.solve_result.status)}
    return out


def profile(level):
    """Paper R3: profile likelihood of Ea3 (Ea2 the nuisance), L3 and L4."""
    from discopt.doe import profile_likelihood
    from discopt.estimate import estimate_parameters
    from tcat_campaign_identifiability_discopt.coox import CampaignExperiment
    y, s = pdata_sigma(level)
    ex = CampaignExperiment(blocks=pblocks(level), sigma=s)
    mle = estimate_parameters(ex, y, initial_guess={"Ea2": 0.981, "Ea3": 0.75}, method="trf")
    p = profile_likelihood(ex, y, "Ea3", initial_estimate=mle, estimator_kwargs={"method": "trf"})
    d = {k: getattr(p, k) for k in ("theta_hat", "objective_hat", "ci_lower", "ci_upper", "shape") if hasattr(p, k)}
    d["theta_values"] = np.asarray(p.theta_values).tolist()
    d["neg_log_lik"] = np.asarray(p.neg_log_lik).tolist()
    return d


def table5_one(job):
    """One Table 5 fit: 6 parameters (lnA, Ea of R1-R3), MAP with the authors' priors and box."""
    level, seed = job
    from discopt.estimate import estimate_parameters
    from tcat_campaign_identifiability_discopt.coox import EA_TRUE, CampaignExperiment, eyring
    rng = np.random.default_rng(1000 + seed)
    pert = rng.uniform(-0.25, 0.25, size=2)
    Ea_init = [0.0, max(EA_TRUE[1] + pert[0], 0.0), max(EA_TRUE[2] + pert[1], 0.0)]
    lA0 = float(np.log(eyring(500.0)))
    mu = dict(zip(NAMES, [lA0] * 3 + Ea_init))
    sd = dict(zip(NAMES, [1.0, 1.0, 1.0, 1e-3, 0.5, 0.5]))
    lo = dict(zip(NAMES, [lA0 - 15] * 3 + [-0.05, 0.0, 0.0]))
    hi = dict(zip(NAMES, [lA0 + 15] * 3 + [0.05, 3.0, 3.0]))
    y, s = data_sigma(level)
    ex = CampaignExperiment(blocks=blocks(level), fit=NAMES, nominal=dict(mu),
                            bounds={n: (lo[n], hi[n]) for n in NAMES},
                            priors={n: (mu[n], sd[n]) for n in NAMES}, sigma=s)
    yy = {**y, **ex.prior_data()}

    def chi2_of(x):
        pred = ex.predict(x)
        return sum(((pred[n] - y[n]) / s[n]) ** 2 for n in y)

    def fit(start):
        r = estimate_parameters(ex, yy, initial_guess=dict(start), parameter_scale=dict(sd), method="trf")
        x = [float(r.parameters[n]) for n in NAMES]
        return x, str(r.solve_result.status)

    t = time.time()
    x, status = fit(mu)
    out = {"level": level, "seed": seed, "Ea_init": Ea_init}
    # Plateau restart. A start can sit where the data do not depend on the parameters at all: at
    # L1 start 4, Ea2 = 0.731 eV converts all the CO by the first loading, so every reading is
    # flat in Ea2 and the exact gradient is zero. Trust-region then stops where it began. When a
    # fit ends at its start, scan Ea2 over its box on a coarse grid with the other parameters at
    # the start (MAP objective: chi2 + prior), and refit from the best grid point. The authors'
    # profile_coox.py brackets Ea2 the same way (coarse grid, then a local solve).
    if max(abs(a - mu[n]) for a, n in zip(x, NAMES)) < 1e-9:
        prior = lambda v: sum(((v[i] - mu[n]) / sd[n]) ** 2 for i, n in enumerate(NAMES))  # noqa: E731
        grid = np.round(np.arange(0.0, 1.5 + 1e-9, 0.025), 3)   # the lower half of the 0-3 eV box
        trial = []
        for g in grid:
            v = [mu[n] for n in NAMES]
            v[NAMES.index("Ea2")] = float(g)
            trial.append(chi2_of(v) + prior(v))
        g_best = float(grid[int(np.argmin(trial))])
        out["plateau_restart"] = {"first_Ea_fit": x[3:], "first_chi2_per_N": chi2_of(x) / len(y),
                                  "first_status": status, "scan_Ea2": grid.tolist(), "scan_obj": trial,
                                  "restart_Ea2": g_best}
        x, status = fit({**mu, "Ea2": g_best})
    out.update({"Ea_fit": x[3:], "lnA_fit": x[:3], "chi2_per_N": chi2_of(x) / len(y), "status": status,
                "wall_s": time.time() - t})
    return out


def rwgs_fit1_one(job):
    """Per-temperature fit of ln k_f of R5-R7 (R1-R4 at truth); box +- 0.4 eV-equivalent."""
    T, s = job
    from discopt.estimate import estimate_parameters
    from tcat_campaign_identifiability_discopt.rwgs import FIT, KB, chi2, inputs, make_experiment
    lA0, Ea0, _, _ = inputs()
    Tf = float(T)
    lf0 = (lA0 - Ea0 / (KB * Tf))[FIT]
    q0 = lf0 - np.random.default_rng(1000 + s).uniform(-0.3, 0.3, 3) / (KB * Tf)
    bw = 0.4 / (KB * Tf)
    names = ["lnk5", "lnk6", "lnk7"]
    ex, y = make_experiment(names, [T], "lnk", {n: (q - bw, q + bw) for n, q in zip(names, q0)})
    t = time.time()
    r = estimate_parameters(ex, y, initial_guess=dict(zip(names, q0)), method="trf")
    x = np.array([r.parameters[n] for n in names])
    return {"T": T, "seed": s, "lnk_fit": x.tolist(), "dEa_equiv_err": (-(x - lf0) * KB * Tf).tolist(),
            "chi2": chi2(ex, x, y), "status": str(r.solve_result.status), "wall_s": time.time() - t}


def rwgs_fit3_one(job):
    """Joint (ln A, Ea) of R5-R7 over five temperatures, from a seed's Arrhenius regression,
    with the Eyring penalty (as a Gaussian prior on ln A, sd 0.367) and without."""
    s, p0, use_prior = job
    from discopt.estimate import estimate_parameters
    from tcat_campaign_identifiability_discopt.rwgs import FIT, chi2, inputs, make_experiment
    lA0, Ea0, _, _ = inputs()
    names = ["lnA5", "lnA6", "lnA7", "Ea5", "Ea6", "Ea7"]
    truth = np.r_[lA0[FIT], Ea0[FIT]]
    lo, hi = truth - np.r_[[5.0] * 3, [0.6] * 3], truth + np.r_[[5.0] * 3, [0.6] * 3]
    p0 = np.clip(np.asarray(p0), lo + 1e-9, hi - 1e-9)
    D = data.load("results/rwgs_data_v3.json")
    n_data = sum(np.asarray(D["per_T"][T]["y_obs"]).size for T in D["per_T"])
    prior_sd = 1.0 / (np.sqrt(n_data) * np.sqrt(1e-2 / 3) / 0.3)
    priors = {n: (lA0[j], prior_sd) for n, j in zip(names[:3], FIT)} if use_prior else None
    ex, y = make_experiment(names, list(D["per_T"]), "arr", {n: (a, b) for n, a, b in zip(names, lo, hi)}, priors)
    t = time.time()
    r = estimate_parameters(ex, y, initial_guess=dict(zip(names, p0)), method="trf")
    x = np.array([r.parameters[n] for n in names])
    at_b = bool(np.any(np.isclose(x, lo, atol=1e-6)) or np.any(np.isclose(x, hi, atol=1e-6)))
    return {"seed": s, "prior": use_prior, "x": x.tolist(), "dlogA": (x[:3] - truth[:3]).tolist(),
            "dEa": (x[3:] - truth[3:]).tolist(), "chi2": chi2(ex, x, y), "at_bound": at_b,
            "status": str(r.solve_result.status), "wall_s": time.time() - t}


def arrhenius(fit1):
    """Per-seed regression of the fit1 ln k_f(T) -> (ln A, Ea), the joint fits' starts."""
    from tcat_campaign_identifiability_discopt.rwgs import KB
    temps = sorted({r["T"] for r in fit1}, key=float)
    Ts = np.array([float(T) for T in temps])
    X = np.column_stack([np.ones_like(Ts), -1.0 / (KB * Ts)])
    out = []
    for s in sorted({r["seed"] for r in fit1}):
        lk = np.array([next(r["lnk_fit"] for r in fit1 if r["T"] == T and r["seed"] == s) for T in temps])
        beta = np.linalg.lstsq(X, lk, rcond=1e-14)[0]
        out.append({"seed": s, "lnA": beta[0].tolist(), "Ea": beta[1].tolist()})
    return out


def _guarded(args):
    """Run one job; a failure becomes a record naming it, not a dead pool."""
    fn, job = args
    try:
        return fn(job)
    except Exception as e:  # noqa: BLE001
        import traceback
        return {"job": list(job) if isinstance(job, tuple) else job, "error": repr(e)[:300],
                "traceback": traceback.format_exc()[-2000:]}


def pool_map(fn, jobs, procs=5):
    with get_context("spawn").Pool(procs) as pool:
        return list(pool.imap(_guarded, [(fn, j) for j in jobs]))


def main(task):
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    if task == "fim":
        res = fim()
    elif task == "fit2":
        res = fit2()
    elif task in ("profile_L3", "profile_L4"):
        res = profile(task.split("_")[1])
    elif task == "table5":
        res = {"fits": pool_map(table5_one, [(lv, sd) for lv in ("L1", "L3", "L4") for sd in range(5)])}
    elif task == "rwgs_fit1":
        temps = list(data.load("results/rwgs_data_v3.json")["per_T"])
        res = {"fits": pool_map(rwgs_fit1_one, [(T, s) for T in temps for s in range(5)])}
    elif task == "profile_censored":
        import censored
        res = censored.main()
    elif task == "rwgs_profile":
        import rwgs_profile
        # Up to 1.0 eV by default, as in results/; `run.py rwgs_profile 2` runs the authors' whole grid.
        res = rwgs_profile.main(4, max_ea5=float(sys.argv[2]) if len(sys.argv) > 2 and task == sys.argv[1] else 1.0)
    elif task == "rwgs_fit3":
        f2 = arrhenius(json.load(open(OUT / "rwgs_fit1.json"))["fits"])
        res = {"starts": f2, "fits": pool_map(rwgs_fit3_one, [(r["seed"], r["lnA"] + r["Ea"], pr)
                                                               for pr in (True, False) for r in f2])}
    elif task == "all":
        for t in ("fim", "fit2", "profile_L3", "profile_L4", "table5", "rwgs_fit1", "rwgs_fit3",
                  "profile_censored", "rwgs_profile"):
            main(t)
        return
    else:
        raise SystemExit(__doc__)
    res["wall_s"] = time.time() - t0
    res["toolchain"] = toolchain()
    res["data"] = {"repository": "TransientCatalysis/tcat-campaign-identifiability", "commit": data.AUTHORS_COMMIT}
    json.dump(res, open(OUT / f"{task}.json", "w"), indent=1, default=str)
    print(f"{task}: {res['wall_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
