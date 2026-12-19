# pipeline/

`run.py` does the expensive runs (FIM, two-parameter fits, profiles, Table 5, the RWGS fits) and
writes each to `results/<task>.json` with its wall time and the identity of discopt, discopt-doe
and discopt-mkm. The exhibit reads those files, so it builds in seconds.

    python pipeline/run.py all     # or one task: fim, fit2, profile_L3, profile_L4, table5, rwgs_fit1, rwgs_fit3
