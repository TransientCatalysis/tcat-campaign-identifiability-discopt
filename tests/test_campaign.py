"""The notebook builders must author drafts, and the campaign must pass `tcat-campaign check`."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_every_builder_authors_a_draft_and_never_touches_the_committed_notebook(tmp_path):
    """`--no-execute` runs each builder's static guards and writes `<stem>.draft.ipynb`;
    an executed, committed exhibit beside it must come out byte-identical."""
    builders = sorted((ROOT / "examples").glob("build_*.py"))
    assert builders, "no notebook builders in examples/"
    for builder in builders:
        stem = builder.stem.removeprefix("build_")
        committed = ROOT / "examples" / f"{stem}.ipynb"
        before = committed.read_bytes() if committed.exists() else None
        done = subprocess.run([sys.executable, str(builder), "--no-execute"],
                              capture_output=True, text=True, cwd=ROOT)
        assert done.returncode == 0, f"{builder.name}: {done.stderr}"
        draft = ROOT / "examples" / f"{stem}.draft.ipynb"
        assert draft.exists(), f"{builder.name} wrote no draft"
        draft.unlink()
        assert (committed.read_bytes() if committed.exists() else None) == before, (
            f"{builder.name} --no-execute changed {committed.name}")


def test_the_record_is_a_valid_campaign_document():
    from tcat_data import validate_campaign
    record = json.loads((ROOT / "campaign.json").read_text())
    assert validate_campaign(record).ok


def test_the_campaign_passes_its_own_gate():
    """`tcat-campaign check` is the gate: it fails until the pins are written
    (`tcat-campaign pin .`) and the toolchain installed is the pinned one."""
    from tcat_campaign import cli
    assert cli.check(ROOT) == []
