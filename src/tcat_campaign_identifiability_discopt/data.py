"""Where the study's inputs come from: the authors' campaign (data spoke).

Every number this campaign fits is read from TransientCatalysis/tcat-campaign-identifiability
(frozen generating parameters, synthetic data and noise draws). Point ``TCAT_IDENT_REPO`` at a
checkout of it; the default is a sibling directory. ``AUTHORS_COMMIT`` is the commit the
committed results were computed against, and nothing is read from a checkout at any other
commit, or from one whose ``frozen/`` or ``results/`` differ from it (`verify_authors`).
"""
from __future__ import annotations

import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUTHORS = Path(os.environ.get("TCAT_IDENT_REPO", ROOT.parent / "tcat-campaign-identifiability"))
AUTHORS_COMMIT = "e53a104"
RESULTS = ROOT / "results"


def _git(*args) -> str:
    done = subprocess.run(["git", "-C", str(AUTHORS), *args], capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"cannot check the authors' campaign at {AUTHORS}: {done.stderr.strip()}. "
                           f"Point TCAT_IDENT_REPO at a git checkout of it at {AUTHORS_COMMIT}.")
    return done.stdout.strip()


@lru_cache(maxsize=None)
def verify_authors() -> None:
    """Refuse a checkout of the authors' campaign that is not the data the results record.

    Checked once per process, before the first read.
    """
    head = _git("rev-parse", "HEAD")
    if not head.startswith(AUTHORS_COMMIT):
        raise RuntimeError(f"the authors' campaign at {AUTHORS} is at {head[:12]}, not {AUTHORS_COMMIT}: "
                           f"run `git -C {AUTHORS} checkout {AUTHORS_COMMIT}`.")
    changed = _git("status", "--porcelain", "--", "frozen", "results")
    if changed:
        raise RuntimeError(f"the authors' campaign at {AUTHORS} has uncommitted changes to its data:\n{changed}")


@lru_cache(maxsize=None)
def load(rel: str):
    """A JSON file of the authors' campaign, by path relative to its root."""
    verify_authors()
    return json.load(open(AUTHORS / rel))


def paper_numbers() -> dict:
    """The authors' registered paper numbers: macro -> {value, band, text, what}."""
    verify_authors()
    out = {}
    for f in sorted((AUTHORS / "results" / "paper_numbers").glob("*.json")):
        out.update(json.load(open(f)))
    return out
