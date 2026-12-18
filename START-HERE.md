# Start here

A **campaign** is where science happens and where nothing is implemented: it combines data
spokes and tool spokes into a study. If you are about to write a fitter, a sensor model or a
design criterion, stop -- that is a tool spoke (`tcat-spoke init --kind tool`), and this
campaign depends on it.

1. **`tcat-campaign init <your-repo>`** (= `tcat-spoke init --kind campaign`) has written this
   skeleton. Install the standards, then each tool and library you run, then
   `pip install -e ".[dev,notebook]"`. Install each tool you will quote from a commit: a
   `name @ git+https://...@<sha>` requirement (the wheel built from it records that commit)
   or an editable install of a COMMITTED checkout. Only a tool deposited by hand (a copied
   tree, a wheel built outside a git checkout) records `git_sha: unknown`, which `check`
   refuses.
2. **Fill `campaign.json`**: id, title, description, the data spoke(s) by name, the tools and
   libraries you run as `{"name": ..., "kind": "tool"|"library"}` entries, and the same tools
   in **`toolchain.txt`** (how CI installs them). Then `tcat-campaign pin .` -- it records the
   installed identity of every tool and library. That file is your manifest and your lockfile.
3. **`tcat-campaign check .` is the gate**, locally and in CI: valid record, pins satisfied, no
   `Tool` in `src/`, every committed notebook executed clean with a recoverable sha. A
   notebook shows that sha by calling `S.provenance(artifact_id)` on the results it quotes.
4. **Write the recipe** in `src/<campaign>/session.py` (rename the package), and the first
   exhibit in `examples/build_01_*.py` on the kit. Edit builders, never `.ipynb`s. Every
   number the prose asserts is a `S.claim(...)`.
5. **Expensive runs go in `pipeline/`**, writing into a store; notebooks read them back.
6. **Upgrading a tool** is deliberate: install it, `tcat-campaign pin .`, re-execute the
   exhibits that depend on it, commit the record and the notebooks together.

## A campaign in your own account

The full path for someone outside the collaboration -- data, tool, campaign, CI -- is
`tcat-campaign-standard/OUTSIDE-USE.md`. In short:

A campaign does not have to live in the TransientCatalysis org, and nothing in it reaches
the org unless someone pushes it. `tcat-spoke init --kind campaign --owner <your-account>
<your-repo>` makes the url, the copyright line and the citation yours; links to the standards
and the CI install still point at the org, because that is where the toolchain is. Three
things to know about a campaign outside the org:

- **CI needs no secret for the public toolchain.** The standards and the org's tools are
  public. Only if this campaign depends on a PRIVATE repository (a tool you keep private in
  your account, say) add `TCAT_HUB_TOKEN` to this repository (`gh secret set
  TCAT_HUB_TOKEN`): a token that can read that repository. Org secrets do not reach a
  personal account.
- **Your store is yours.** Tools write to a local store (`--store`, or `TCAT_STORE`);
  nothing is registered or published anywhere until you run a push yourself.
- **Connecting later is a transfer, not a rewrite.** Identities are digests over the code you
  ran, so a study pinned to the org's tools mints the same artifact ids wherever it lives;
  moving the repository into the org (GitHub's transfer keeps history) changes no pin.

Your own tools and libraries can live in your account too (`--kind tool --owner`); a frozen
campaign locks them at their own urls, and CI installs them in the same step (with the
token, when they are private).

Rules and reasons: `tcat-campaign-standard/CAMPAIGN.md`. The worked example: `tcat-campaign-synth-coox`.
