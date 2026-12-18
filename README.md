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
| Table 6: 25 per-temperature and 10 joint RWGS fits | `estimate_parameters(method="trf")` on discopt-mkm's PFR |
| Table 8 (isotope switch), RWGS R5 profile | not yet in this campaign |

## Layout

- `src/tcat_campaign_identifiability_discopt/`: the study's own code.
  - `coox.py` and `rwgs.py`: the mechanisms, declared with discopt-mkm. The reactors are its
    `compile_jax` simulations, and the discopt `Experiment` classes that fit them are here too.
  - `data.py`: where the inputs come from.
  - `identity.py`: records which code produced each result.
- `pipeline/run.py`: the expensive runs. Each writes `results/<task>.json`.
- `examples/build_01_reproduction.py`: the exhibit. It checks every reproduced number
  against the authors' registered paper number and its band.

## Run it

```bash
pip install -r toolchain.txt         # discopt, discopt-doe and discopt-mkm at the pinned commits
pip install -e ".[dev,notebook]"     # with the three tcat standards installed
export TCAT_IDENT_REPO=/path/to/tcat-campaign-identifiability   # at commit e53a104
python pipeline/run.py all           # about 15 minutes on a laptop
python examples/build_01_reproduction.py
tcat-campaign check .
```

## Two conventions worth knowing

- **RWGS site fractions.** The paper writes mass action on fractions of the whole site
  inventory, with each of the two site types holding half of it. discopt-mkm uses fractions
  of each site type. A step with n surface reactants is converted by ln A + n ln 0.5
  (`rwgs.py`).
- **Pinning the discopt plugins.** discopt is pinned as a library in `campaign.json`.
  discopt-doe and discopt-mkm install as the namespace packages `discopt.doe` and
  `discopt.mkm`, which a library pin cannot name yet, because pin names map to import names
  by '-' → '_'. Their version, tcat source digest and git sha are recorded beside every
  result and printed by the exhibit.

MIT. Copyright (c) 2026 John Kitchin.
