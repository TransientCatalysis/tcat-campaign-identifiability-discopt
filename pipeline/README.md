# pipeline/

`run.py` does the expensive runs (FIM, two-parameter fits, profiles, Table 5, the RWGS fits, the
censored Ea3 profiles and the RWGS R5 profile) and writes each to `results/<task>.json` with its
wall time and the identity of discopt, discopt-doe, discopt-mkm, pounce-solver and SciPy.
`censored.py` and `rwgs_profile.py` hold the last two tasks. The exhibit reads those files, so it builds in seconds.

    python pipeline/run.py all     # or one task: fim, fit2, profile_L3, profile_L4, table5, rwgs_fit1,
                                   #   rwgs_fit3, profile_censored (~20 min), rwgs_profile (~90 min)
