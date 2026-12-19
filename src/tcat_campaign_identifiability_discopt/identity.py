"""Which code computed a result: version, tcat source digest and git sha of each library.

discopt pins as a tcat `library` (campaign.json). Its plugins discopt-doe and discopt-mkm
install as the namespace packages ``discopt.doe`` and ``discopt.mkm``, which a campaign pin
cannot name yet (a pin name is mapped to an import name by '-' -> '_'), so their identities
are recorded here, beside every result, in the same `<version>+<digest8>` form.
"""
from __future__ import annotations

import importlib.metadata
import subprocess

LIBRARIES = {"discopt": "discopt", "discopt-doe": "discopt.doe", "discopt-mkm": "discopt.mkm"}
# The solvers underneath. discopt requires pounce-solver (>= 0.22 for discopt 0.17); with
# estimate_parameters(method="trf") the trust-region steps are scipy.optimize.least_squares'.
# Recorded by installed version and the tcat source digest of the package directory.
SOLVERS = {"pounce-solver": "pounce", "scipy": "scipy"}


def _git(path, *args):
    try:
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def library(import_name: str) -> dict:
    from tcat_data.spoke import normalised_source_digest
    from tcat_tool.sdk.identity import package_dir

    where = package_dir(import_name)
    digest = normalised_source_digest(where)[0]
    sha = _git(where, "rev-parse", "HEAD")
    dirty = bool(_git(where, "status", "--porcelain", "--", "."))
    return {"import": import_name, "digest": digest[:8], "git_sha": (sha + ("-dirty" if dirty else "")) if sha else "unknown",
            "_path": str(where)}


def _version(dist, path):
    """Installed metadata, else the package's __version__, else the checkout's pyproject."""
    import re
    from pathlib import Path
    from tcat_data.spoke import package_version
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        pass
    v = package_version(Path(path))
    if v:
        return v
    for parent in Path(path).parents:
        pp = parent / "pyproject.toml"
        if pp.is_file():
            m = re.search(r'^version\s*=\s*"([^"]+)"', pp.read_text(), re.M)
            return m.group(1) if m else None
    return None


def toolchain() -> dict:
    out = {}
    for dist, mod in {**LIBRARIES, **SOLVERS}.items():
        rec = library(mod)
        rec["version"] = _version(dist, rec.pop("_path"))
        if dist in SOLVERS and rec["git_sha"] == "unknown":
            # an installed release build, not a git checkout: identified by version and digest
            del rec["git_sha"]
            rec["installed"] = "release"
        out[dist] = rec
    return out
