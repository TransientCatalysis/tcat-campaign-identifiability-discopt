# tcat-campaign-identifiability-discopt

A second toolchain for the identifiability benchmark of Gusmão, Yu & Medford
(arXiv 2612.17205). It runs the paper's analyses on discopt, discopt-doe and discopt-mkm.
The inputs are the authors' frozen generating values, synthetic data and noise draws, read
unchanged from [`tcat-campaign-identifiability`](https://github.com/TransientCatalysis/tcat-campaign-identifiability).

No `tcat-kinetics` code runs here, so where a number below agrees with the paper, two
independent implementations agree.

| Paper item | Here |
|---|---|
| Fig. 2 FIM of (Ea2, Ea3), E1 + E2 + E4 | `discopt.doe.compute_fim` on discopt-mkm's PFR |
| Table 5: 15 MAP fits, levels L1/L3/L4 × 5 starts | `discopt.estimate.estimate_parameters(method="trf")` |
| R3 profiles of Ea3, L3 and L4 | `discopt.doe.profile_likelihood` |
| Fig. 4a censored (Tobit) Ea3 profiles, L3 and L4 | `estimate_parameters(method="trf")`, censored terms as residuals |
| Fig. 4b RWGS R5 profile, with and without the penalty | `estimate_parameters(method="trf")` on discopt-mkm's PFR, 13 parameters refitted |
| Table 6: 25 per-temperature and 10 joint RWGS fits | `estimate_parameters(method="trf")` on discopt-mkm's PFR |
| Table 8 (isotope switch) | not here: discopt-mkm's compiled reactors cannot express its feed switch yet |

## Layout

- `src/tcat_campaign_identifiability_discopt/`: the study's own code.
  - `coox.py` and `rwgs.py`: the mechanisms, declared with discopt-mkm. The reactors are its
    `compile_jax` simulations, and the discopt `Experiment` classes that fit them are here too.
  - `data.py`: where the inputs come from.
  - `identity.py`: records which code produced each result.
- `pipeline/run.py`: the expensive runs. Each writes `results/<task>.json`.
- `examples/build_01_reproduction.py`: the exhibit. Of the authors' 30 registered numbers it
  computes, 14 fall inside their band and 10 within a stated tolerance of their value. The
  other 6 are shown but not claimed, because they measure where an optimizer stopped along a
  direction the data do not fix (L4 Ea3; RWGS R6 and R7). The reason for each is given
  beside it.

## Run it

```bash
pip install -r toolchain.txt         # discopt, discopt-doe and discopt-mkm at the pinned commits
pip install -e ".[dev,notebook]"     # with the three tcat standards installed
export TCAT_IDENT_REPO=/path/to/tcat-campaign-identifiability   # at commit e53a104
python pipeline/run.py all           # about 2 hours: 14 minutes, plus 20 and 90 for the two new profiles
python examples/build_01_reproduction.py
tcat-campaign check .
```

## Things worth knowing

- **RWGS site fractions.** The paper writes mass action on fractions of the whole site
  inventory, with each of the two site types holding half of it. discopt-mkm uses fractions
  of each site type. A step with n surface reactants is converted by ln A + n ln 0.5
  (`rwgs.py`).
- **Substeps.** The CO-oxidation reactors use 32 `compile_jax` substeps. That needs
  discopt-mkm with the fix for #34: before it, `JaxPFR` returned NaN past a steep conversion
  front, which one Table 5 fit reaches under SciPy 1.18.
- **L1 seed 4.** This start sits where CO is fully converted, so the exact gradient is zero
  and the first trust-region fit stops there. A fit that ends at its start is restarted from
  the best point of a coarse Ea2 scan, and then reaches the authors' χ²/N. The authors'
  finite-difference fit got out on numerical noise instead.
- **What is pinned.** `campaign.json` pins the tcat kit the exhibit runs (tcat-campaign,
  tcat-data). discopt, discopt-doe and discopt-mkm are named, not pinned, for two reasons. A
  pin's version must be semver, and discopt's is PEP 440 (`0.17.1.dev0`). The two plugins
  install as the namespace packages `discopt.doe` and `discopt.mkm`, which a pin name cannot
  reach. Their exact commits are in `toolchain.txt`. Each result records the version, tcat
  source digest and git sha of all three, plus the version and digest of pounce-solver and
  SciPy, and the exhibit prints them.

MIT. Copyright (c) 2026 John Kitchin.
