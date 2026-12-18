"""The campaign's recipe: which manifests, which calibrations, which parameters --
so a notebook cell shows the science and not the shell.

Nothing here changes what a tool computes: every id a Session mints comes from
the tool's own command line, so a notebook that uses this and one that spells the
argv out by hand mint the same artifacts. The claim register comes from the
standard; the recipe is yours.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from tcat_campaign.claims import ClaimRegister


def inputs(ids) -> list[str]:
    return [flag for aid in ids for flag in ("--in", aid)]


def params(**kv) -> list[str]:
    return [flag for k, v in kv.items() if v is not None for flag in ("--param", f"{k}={v}")]


class Session(ClaimRegister):
    def __init__(self, store=None):
        super().__init__()
        # Not /tmp: on a shared machine that directory is shared, and a store
        # is written to by whatever this session runs.
        self.store = Path(store or os.environ.get("TCAT_STORE")
                          or Path.home() / "tcat-stores" / "campaign-example")
        self.store.mkdir(parents=True, exist_ok=True)

    def run(self, *argv) -> str:
        """Run a conforming tool; return the ONE artifact id it prints."""
        done = subprocess.run([*map(str, argv), "--store", str(self.store)], capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"{argv[0]} failed:\n{done.stderr[-3000:]}")
        return done.stdout.strip().splitlines()[-1]

    def provenance(self, artifact_id: str) -> dict:
        """Print and return which code made an artifact.

        `tcat-campaign check` requires every executed exhibit to show the
        `git_sha` of the code behind its results, and refuses `dirty` and
        `unknown`: so call this on each result a notebook quotes. A sha is
        recoverable only when the tool runs from a COMMITTED git checkout
        (`pip install -e` of a clean tree); a wheel install records `unknown`.
        """
        from tcat_tool.sdk.store.local import LocalStore

        record = LocalStore(self.store).provenance(artifact_id)
        tool = record.get("tool", {})
        print(f"artifact {artifact_id}")
        print(f"tool     {tool.get('name')} {tool.get('version')}")
        print(f"git_sha  {tool.get('git_sha')}")
        return record

    # REPLACE: the recipe. For example
    # def fit(self, spec_id, conc_ids, **overrides):
    #     return self.run("tcat-fit", "--in", spec_id, *inputs(conc_ids), *params(**overrides))
