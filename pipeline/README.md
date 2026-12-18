# pipeline/

The expensive runs -- each a script that writes into a store under `TCAT_STORE` and prints what it minted, so a notebook can read results in minutes instead of re-fitting for hours. Keep each run's provenance in the store, never in a pickle beside it.
