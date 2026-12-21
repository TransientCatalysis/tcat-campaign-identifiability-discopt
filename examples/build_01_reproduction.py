"""Author `01_reproduction.ipynb` from source, then execute it. EDIT THIS FILE, never the .ipynb.

    python examples/build_01_reproduction.py             # author, guard, execute
    python examples/build_01_reproduction.py --no-execute  # author only -> a .draft.ipynb

Reads results/*.json (pipeline/run.py) and the authors' registered paper numbers
(TCAT_IDENT_REPO/results/paper_numbers). `agree(macro, value)` claims our value inside the
AUTHORS' band for that number, so a disagreement fails the notebook; where the two toolchains
differ for a stated reason the claim band is written here, literally, beside the reason.
"""
from __future__ import annotations

from tcat_campaign.notebook import Notebook

nb = Notebook(__file__, "01_reproduction.ipynb", min_cells=21, min_markdown=10)

nb.md("""
# The identifiability benchmark on a second toolchain

Gusmão, Yu & Medford, *Parameter identifiability in inverse microkinetic modeling* (arXiv
2612.17205), rerun on discopt, discopt-doe and discopt-mkm. The data, generating values and
noise draws are the authors' (`tcat-campaign-identifiability`, commit e53a104), read
unchanged. No `tcat-kinetics` code runs here. Each number below is set against the authors'
registered paper number: a claim inside their band is agreement between two independent
implementations.

Maturity: **working**. Synthetic data only.
""")

nb.code("""
import json
import numpy as np
from tcat_campaign.claims import ClaimRegister
from tcat_campaign_identifiability_discopt import data
from tcat_campaign_identifiability_discopt.rwgs import KB, inputs

P = ClaimRegister()
PAPER = data.paper_numbers()
R = {t: json.loads((data.RESULTS / f"{t}.json").read_text())
     for t in ("fim", "fit2", "profile_L3", "profile_L4", "table5", "rwgs_fit1", "rwgs_fit3",
               "profile_censored", "rwgs_profile")}
rows = []

def agree(macro, value):
    \"\"\"Our value inside the authors' registered band.\"\"\"
    n = PAPER[macro]
    lo, hi = n["band"]
    rows.append(("band", macro, n["what"], n["value"], float(value), f"[{lo}, {hi}]"))
    P.claim(f"{macro}: {n['what']}", value, lo, hi)

def near(macro, value, tol):
    \"\"\"Our value within an absolute tolerance `tol` of the authors' (their band is the
    printed precision, tighter than the agreement of two optimizers on the same data).\"\"\"
    n = PAPER[macro]
    rows.append(("tol", macro, n["what"], n["value"], float(value), f"+-{tol:g}"))
    P.claim(f"{macro}: |ours - authors| ({n['what']})", abs(float(value) - n["value"]), 0.0, tol)

def shown(macro, value):
    \"\"\"Shown beside the authors' value, not claimed against it (the reason is in the prose).\"\"\"
    n = PAPER[macro]
    rows.append(("shown", macro, n["what"], n["value"], float(value), "-"))
""")

nb.md("""
## Which code produced these numbers

Every result file records the version, the tcat source digest and the git sha of the three
libraries it ran on, and the version and digest of the solvers under them: pounce-solver
(which discopt requires) and SciPy (whose `least_squares` takes the trust-region steps). `campaign.json`
pins the three libraries as `toolchain.txt` installs them; the identities the results record are
printed here. discopt's digest differs between the two (the reason is in the record's `notes`).
""")

nb.code("""
chains = {json.dumps(r["toolchain"], sort_keys=True) for r in R.values()}
assert len(chains) == 1, "results were computed on different toolchains"
for name, lib in R["fim"]["toolchain"].items():
    print(f"{name:12s} {lib['version']}+{lib['digest']}")
    print(f"git_sha     {lib['git_sha']}" if "git_sha" in lib else f"installed   {lib['installed']} build")
print("data        tcat-campaign-identifiability", R["fim"]["data"]["commit"])
""")

nb.md("""
## Fig. 2: Fisher information of (Ea2, Ea3), E1 + E2 + E4

`discopt.doe.compute_fim` on the exact JAX Jacobian of discopt-mkm's PFR, at the generating
values with the paper's noise model.
""")

nb.code("""
ev = np.asarray(R["fim"]["eig"])
mant = lambda v: v / 10 ** np.floor(np.log10(v))
agree("pnFimStrongMant", mant(ev[1])); agree("pnFimStrongExp", np.floor(np.log10(ev[1])))
agree("pnFimWeakMant", mant(ev[0]));   agree("pnFimWeakExp", np.floor(np.log10(ev[0])))
agree("pnFimSpanDecades", np.log10(ev[1] / ev[0]))
agree("pnFimEOneStrongPct", 100 * R["fim"]["E1_share_strong"])
print("eigenvalues", ev)
""")

nb.md("""
## R3: profile likelihood of Ea3

`discopt.doe.profile_likelihood`, Ea2 the nuisance parameter. At L3 the profile is flat
(Ea3 is not identifiable from gas data alone); at L4 the two IR bands give an upper limit.
""")

nb.code("""
nll3 = np.asarray(R["profile_L3"]["neg_log_lik"])
agree("pnCoLThreeMaxDelta", float(np.ptp(nll3)))
agree("pnCoUpperSquared", R["profile_L4"]["ci_upper"])
print("L3:", R["profile_L3"]["shape"], " L4:", R["profile_L4"]["shape"], "upper", R["profile_L4"]["ci_upper"])
print("2-parameter MLE:", {k: R["fit2"][k] for k in ("L3", "L4")})
""")

nb.md("""
### The censored likelihood

Readings whose noisy value fell below zero were reported as zero and flagged (17 at L4). The
censored (Tobit) likelihood scores each one by the probability of a reading at or below zero,
−2 log Φ(−ŷ/σ), in place of its squared residual. In discopt this is a residual
√(−2 log Φ(−ŷ/σ)) against an observation of 0 with σ = 1, so
`estimate_parameters(method="trf")` minimises the censored objective exactly (the authors use
the same device in `fit_e1_e8.py`). Each Ea2 refit starts from the best point of the authors'
coarse Ea2 grid and is checked against a scan around it; the L4 upper limit is refined with
0.001 eV refits, as the authors refine theirs.
""")

nb.code("""
C = R["profile_censored"]
A = data.load("results/coox_profile_v3.json")["profiles"]
agree("pnCoUpperCensored", C["L4"]["censored_ci_hi_fine"])
for lv in ("L3", "L4"):
    ours = np.array([p["obj"] for p in C[lv]["censored"]]); theirs = np.array(A[f"{lv}_censored"]["obj"])
    P.claim(f"{lv} censored profile: max |ours - authors| over the 15 grid points", float(np.max(np.abs(ours - theirs))), 0.0, 1e-3)
sq = np.array([p["obj"] for p in C["L4"]["squared"]])
P.claim("squared objective recomputed this way vs profile_likelihood at its own points (L4 upper limit, eV)",
        abs(C["L4"]["squared_ci_hi_fine"] - R["profile_L4"]["ci_upper"]), 0.0, 1e-3)
P.claim("refits beaten by the scan around them", sum(p["scan_beats_fit"] for lv in ("L3", "L4")
        for k in ("squared", "censored", "squared_fine", "censored_fine") for p in C[lv].get(k, [])), 0, 0)
print("L4 upper limit: squared", round(C["L4"]["squared_ci_hi_fine"], 4), " censored", round(C["L4"]["censored_ci_hi_fine"], 4))
""")

nb.md("""
## Table 5: six-parameter MAP fits, three levels × five starts

`discopt.estimate.estimate_parameters(method="trf")` with the authors' priors, box and starts.
Summaries as the authors compute them: mean and population SD of |ΔEa| over the starts,
and mean χ²/N.

The authors band each number at its printed precision (±5e-6 eV for the L3 |ΔEa2|, for
example). Two optimizers on the same data agree to the precision the data fix, not to the
last printed digit, so where the agreement is finer than the physics but coarser than the
band the claim is a stated absolute tolerance instead (`near`).
""")

nb.code("""
fits = R["table5"]["fits"]
assert not [f for f in fits if "error" in f], "a Table 5 fit raised"
truth = np.array([0.0, 0.981, 0.75])
def level(lv, keep=lambda f: True):
    fs = [f for f in fits if f["level"] == lv and keep(f)]
    e = np.abs(np.array([f["Ea_fit"] for f in fs]) - truth)
    return fs, e, float(np.mean([f["chi2_per_N"] for f in fs]))
fs, e, chi = level("L3")
agree("pnCoFitLThreeChi", chi)
near("pnCoFitLThreeDEaTwo", e[:, 1].mean(), 2e-5); near("pnCoFitLThreeDEaTwoSD", e[:, 1].std(), 1e-5)
near("pnCoFitLThreeDEaThree", e[:, 2].mean(), 0.002); near("pnCoFitLThreeDEaThreeSD", e[:, 2].std(), 0.002)
fs, e, chi = level("L4")
agree("pnCoFitLFourChi", chi)
near("pnCoFitLFourDEaTwo", e[:, 1].mean(), 2e-5); agree("pnCoFitLFourDEaTwoSD", e[:, 1].std())
shown("pnCoFitLFourDEaThree", e[:, 2].mean()); shown("pnCoFitLFourDEaThreeSD", e[:, 2].std())
agree("pnCoFitEaTwoMultiT", np.mean([f["Ea_fit"][1] for f in fits if f["level"] in ("L3", "L4")]))
""")

nb.md("""
### L4: Ea3 is bounded on one side, and fits stop at different points below the bound

At L4 the profile of Ea3 gives only an upper limit (0.852 eV, above). Below it χ² is nearly
flat, and each optimizer stops somewhere in that valley. From the same starts, our seeds 3
and 4 stop at Ea3 = 0.634 and 0.566 eV where the authors' reach 0.792 and 0.742 eV, at χ²
higher by 0.025; at seed 2 ours is lower by 0.009. Differences of that size are far inside
the 3.84 that sets the interval, so the L4 mean |ΔEa3| (ours 0.117 eV, theirs 0.072 eV) is a
statement about where the runs stopped, not about the data, and it is shown rather than
claimed. What is claimed: every L3 and L4 fit is within Δχ² = 0.05 of the authors' fit from
the same start.
""")

nb.code("""
N = {"L3": 57, "L4": 81}
theirs = {(r["level"], r["seed"]): r for r in map(json.loads, open(data.AUTHORS / "results" / "coox_levels_v3.jsonl"))}
dchi = {(f["level"], f["seed"]): (f["chi2_per_N"] - theirs[(f["level"], f["seed"])]["chi2_per_N"]) * N[f["level"]]
        for f in fits if f["level"] in N}
for k, v in sorted(dchi.items()):
    f = next(g for g in fits if (g["level"], g["seed"]) == k)
    print(f"{k[0]} seed {k[1]}: Ea3 ours {f['Ea_fit'][2]:.4f}, authors {theirs[k]['Ea_fit'][2]:.4f};  chi2 ours - authors {v:+.4f}")
P.claim("max |chi2 ours - authors| over the 10 L3/L4 fits", max(abs(v) for v in dchi.values()), 0.0, 0.05)
""")

nb.md("""
### L1: one start is on a flat region

L1 fits E1 alone. Seed 4 starts at Ea2 = 0.731 eV, where CO is fully converted at every E1
loading, so the outlet does not depend on the parameters and the gradient of χ² is zero to
working precision. With exact derivatives the first trust-region fit stops at the start
(χ²/N ≈ 3.8e6). `table5_one` then restarts: it scans Ea2 from 0 to 1.5 eV with the other
parameters at the start and refits from the best point, as the authors' profile code
brackets Ea2. The rule applies to every fit; only this one triggers it. The authors' fit,
with finite differences, left the region on numerical noise in the difference quotient.

Ea2 at L1 is not identifiable: χ²/N is the same for every converged start while Ea2 varies,
trading against ln A2. So the L1 |ΔEa2| summaries depend on where each run stopped along that
valley, and are not compared.
""")

nb.code("""
fs, e, chi = level("L1")
s4 = next(f for f in fits if f["level"] == "L1" and f["seed"] == 4)
P.claim("L1 seed 4: first fit stays at its start (chi2/N)", s4["plateau_restart"]["first_chi2_per_N"], 1e6, 1e7)
P.claim("plateau restarts among the 15 Table 5 fits", sum("plateau_restart" in f for f in fits), 1, 1)
agree("pnCoFitLOneChi", chi)
print("L1 Ea2 by seed:", [round(f["Ea_fit"][1], 4) for f in sorted(fits, key=lambda f: f["seed"]) if f["level"] == "L1"])
""")

nb.md("""
## Table 6: RWGS, per-temperature and joint fits

Twenty-five per-temperature fits of ln k₅–k₇ (R1–R4 at truth), then ten joint fits of
(ln A, Ea) for R5–R7 over five temperatures, from each seed's Arrhenius regression, with the
Eyring penalty and without. R5 is identified: its barrier error agrees with the authors' to
2e-5 eV and its largest |Δln A| to 3e-4.
""")

nb.code("""
lA, Ea, _, _ = inputs()
f1 = R["rwgs_fit1"]["fits"]; f3 = R["rwgs_fit3"]["fits"]
assert not [f for f in f1 + f3 if "error" in f], "an RWGS fit raised"
dlnk5 = max(abs(f["lnk_fit"][0] - (lA[4] - Ea[4] / (KB * float(f["T"])))) for f in f1)
near("pnRwgsFitDlnkFiveMax", dlnk5, 2e-5)
agree("pnRwgsFitEaFiveJoint", np.mean([f["dEa"][0] for f in f3]))
for prior, arm in ((True, "Prior"), (False, "Free")):
    s = [f for f in f3 if f["prior"] == prior]
    near(f"pnRwgsFitRFiveDEa{arm}", np.mean([f["dEa"][0] for f in s]), 5e-5)
    near(f"pnRwgsFitRFiveDlnA{arm}", max(abs(f["dlogA"][0]) for f in s), 5e-4)
""")

nb.md("""
R6 and R7 are not identifiable in the joint fit: their barriers move by 0.4–0.6 eV from the
truth along a valley where χ² changes in the third decimal. Both toolchains find that valley
(large negative ΔEa for R6 and R7, χ² equal to within 0.01 across our ten fits), but where each
run stops on it is not a property of the data, so the R6/R7 means are shown, not claimed
against the authors' values.
""")

nb.code("""
for prior, arm in ((True, "Prior"), (False, "Free")):
    d = np.array([f["dEa"] for f in f3 if f["prior"] == prior])
    shown(f"pnRwgsFitRSixDEa{arm}", d[:, 1].mean()); shown(f"pnRwgsFitRSevenDEa{arm}", d[:, 2].mean())
P.claim("R6 barrier error, mean of the ten joint fits (eV)", np.mean([f["dEa"][1] for f in f3]), -0.47, -0.40)
P.claim("R7 barrier error, mean of the ten joint fits (eV)", np.mean([f["dEa"][2] for f in f3]), -0.62, -0.56)
P.claim("spread of chi2 over the ten joint fits", float(np.ptp([f["chi2"] for f in f3])), 0.0, 0.01)
""")

nb.md("""
### R5 profile

Ea_R5 fixed on the authors' grid up to 1.0 eV (18 of their 22 points; the four above, 1.05–1.6
eV, are far outside the crossings and cost the most time, and were skipped) plus 0.001 eV points
near the two crossings; the other 13 kinetic coordinates refitted (`estimate_parameters(method="trf")`), with the Eyring
penalty and without. Each point keeps the better of two starts: the neighbouring point
(continuation outward from our free fit) and the authors' saved parameters at that point. A
refit that hits its evaluation limit from every start has no value; one that ends above both
neighbours stopped early. Both are left out of the crossings. Near the minimum our profile
matches the authors'; far from it ours is lower, because several of their far refits stopped
at their iteration limit.

The authors register the largest |penalty − no penalty| objective for 0.955 ≤ Ea_R5 ≤ 0.975
(their band 0–0.05). Ours is larger, 1.2 at 0.975 eV, because our no-penalty refits there
reach fits up to 1.2 below theirs. It is shown, not claimed.
""")

nb.code("""
RP = R["rwgs_profile"]
AP = data.load("results/rwgs_profile_v3.json")

def usable(points):
    # converged points: finite, and not above both finite neighbours
    pts = sorted(points, key=lambda p: p["grid"])
    keep, bad = [], []
    for i, p in enumerate(pts):
        nb_ = [pts[j]["obj"] for j in (i - 1, i + 1) if 0 <= j < len(pts) and np.isfinite(pts[j]["obj"])]
        ok = np.isfinite(p["obj"]) and not (len(nb_) == 2 and p["obj"] > max(nb_))
        (keep if ok else bad).append(p)
    return keep, bad

def crossings(x, d, thr=3.84):
    i0 = int(np.argmin(d)); lo = hi = None
    for k in range(i0, 0, -1):
        if d[k - 1] > thr >= d[k]:
            lo = x[k] + (thr - d[k]) / (d[k - 1] - d[k]) * (x[k - 1] - x[k]); break
    for k in range(i0, len(x) - 1):
        if d[k + 1] > thr >= d[k]:
            hi = x[k] + (thr - d[k]) / (d[k + 1] - d[k]) * (x[k + 1] - x[k]); break
    return lo, hi

print("skipped grid points (eV):", RP["skipped"])
agrid = np.round([g for g in AP["grid"] if g not in RP["skipped"]], 4)
for task, key in (("prior", "with_prior"), ("noprior", "no_prior")):
    keep, bad = usable(RP[task]["points"])
    x = np.array([p["grid"] for p in keep]); y = np.array([p["obj"] for p in keep])
    on = np.isin(np.round(x, 4), agrid)
    lo, hi = crossings(x[on], y[on] - y.min())
    th = AP["ci95"][key]
    P.claim(f"R5 {task}: lower 95% limit on the authors' grid, |ours - authors| (eV)", abs(lo - th["lo"]), 0.0, 1e-3)
    P.claim(f"R5 {task}: upper 95% limit on the authors' grid, |ours - authors| (eV)", abs(hi - th["hi"]), 0.0, 1e-3)
    theirs = {round(r["Ea_R5"], 4): r["obj"] for r in AP["runs"] if r["prior"] == (task == "prior")}
    worse = max(p["obj"] - theirs[round(p["grid"], 4)] for p in keep if round(p["grid"], 4) in theirs)
    P.claim(f"R5 {task}: largest (ours - authors) objective at a shared grid point", worse, -1e9, 0.01)
    print(f"{task}: interval {lo:.4f}-{hi:.4f}, authors {th['lo']:.4f}-{th['hi']:.4f}; "
          f"unconverged {[(p['grid'], 'fail' if not np.isfinite(p['obj']) else 'stopped early') for p in bad]}")
    if task == "noprior":
        inside = [g for g in agrid if lo < g < hi]
        agree("pnRwgsLoFreeBracketHi", min(inside))
kp = {round(p["grid"], 4): p["obj"] for p in usable(RP["prior"]["points"])[0]}
kn = {round(p["grid"], 4): p["obj"] for p in usable(RP["noprior"]["points"])[0]}
shown("pnRwgsHighSideGap", max(abs(kp[g] - kn[g]) for g in kp if g in kn and 0.955 <= g <= 0.975))
""")

nb.md("""
## Summary

Each of the authors' registered numbers that this campaign computes: inside their band
(`band`), within a stated tolerance of their value (`tol`), or shown beside it with the reason
above (`shown`).
""")

nb.code("""
w = max(len(r[1]) for r in rows)
for kind, macro, what, theirs, ours, crit in rows:
    print(f"{kind:5s} {macro:{w}s} authors {theirs:<11.6g} ours {ours:<11.6g} {crit:22s} {what}")
count = {k: sum(r[0] == k for r in rows) for k in ("band", "tol", "shown")}
print(count)
P.claim("paper numbers inside the authors' band", count["band"], 16, 16)
P.claim("paper numbers within a stated tolerance", count["tol"], 10, 10)
P.claim("paper numbers shown, not claimed", count["shown"], 7, 7)
""")

nb.code("""
P.check_claims()
""")

if __name__ == "__main__":
    nb.main()
