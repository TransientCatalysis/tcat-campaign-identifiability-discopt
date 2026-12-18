"""Where the study's inputs come from: the authors' campaign (data spoke).

Every number this campaign fits is read from TransientCatalysis/tcat-campaign-identifiability
(frozen generating parameters, synthetic data and noise draws). Point ``TCAT_IDENT_REPO`` at a
checkout of it; the default is a sibling directory. ``AUTHORS_COMMIT`` is the commit the
committed results were computed against.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUTHORS = Path(os.environ.get("TCAT_IDENT_REPO", ROOT.parent / "tcat-campaign-identifiability"))
AUTHORS_COMMIT = "e53a104"
RESULTS = ROOT / "results"


@lru_cache(maxsize=None)
def load(rel: str):
    """A JSON file of the authors' campaign, by path relative to its root."""
    return json.load(open(AUTHORS / rel))


def paper_numbers() -> dict:
    """The authors' registered paper numbers: macro -> {value, band, text, what}."""
    out = {}
    for f in sorted((AUTHORS / "results" / "paper_numbers").glob("*.json")):
        out.update(json.load(open(f)))
    return out
