"""The authors' data are read only from a clean checkout at the recorded commit."""
from __future__ import annotations

import json
import subprocess

import pytest

from tcat_campaign_identifiability_discopt import data


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com",
                           "-c", "commit.gpgsign=false", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def clear():
    data.verify_authors.cache_clear()
    data.load.cache_clear()


@pytest.fixture
def authors(tmp_path, monkeypatch):
    """A stand-in for the authors' campaign, with AUTHORS_COMMIT set to its HEAD."""
    repo = tmp_path / "authors"
    (repo / "results" / "paper_numbers").mkdir(parents=True)
    (repo / "frozen").mkdir()
    (repo / "results" / "d.json").write_text('{"x": 1}')
    (repo / "results" / "paper_numbers" / "p.json").write_text('{"pn": {"value": 2}}')
    (repo / "frozen" / "f.json").write_text("{}")
    git(tmp_path, "init", "-q", str(repo))
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "data")
    monkeypatch.setattr(data, "AUTHORS", repo)
    monkeypatch.setattr(data, "AUTHORS_COMMIT", git(repo, "rev-parse", "HEAD")[:7])
    clear()
    yield repo
    clear()


READERS = [lambda: data.load("results/d.json"), data.paper_numbers]


def test_the_recorded_commit_is_read(authors):
    assert data.load("results/d.json") == {"x": 1}
    assert data.paper_numbers() == {"pn": {"value": 2}}


@pytest.mark.parametrize("read", READERS)
def test_another_commit_is_refused(authors, read):
    git(authors, "commit", "-q", "--allow-empty", "-m", "moved")
    with pytest.raises(RuntimeError, match="not " + data.AUTHORS_COMMIT):
        read()


@pytest.mark.parametrize("read", READERS)
def test_edited_data_are_refused(authors, read):
    (authors / "results" / "d.json").write_text(json.dumps({"x": 3}))
    with pytest.raises(RuntimeError, match="uncommitted changes"):
        read()


@pytest.mark.parametrize("read", READERS)
def test_a_directory_that_is_not_a_checkout_is_refused(tmp_path, monkeypatch, read):
    monkeypatch.setattr(data, "AUTHORS", tmp_path / "absent")
    clear()
    with pytest.raises(RuntimeError, match="TCAT_IDENT_REPO"):
        read()
    clear()
