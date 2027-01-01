---
name: release
description: Cut a Dagster AI release end to end. Use when the maintainer says "cut a release", "prep a patch", "ship 0.1.x", or asks what a release would contain. Covers the change preview, the title pun, the release notes, the checks on the built package, the draft release, and verifying PyPI.
---

# Cutting a release

A Dagster AI release is a GitHub release on `main` titled `v<version>: <pun>`. A prerelease
such as `v0.2.0a1` is titled with its tag alone and gets no pun. Publishing
it creates the tag and runs `publish.yml`, which builds `dagster-ai`, verifies it, and
uploads it to PyPI through the `pypi` environment. The version comes from the tag, so there is nothing to bump.
PyPI files are immutable, so a bad release gets a follow-up patch, never a re-tag.

Agents prepare the release and stop at a draft. The maintainer picks the title, signs
off on the notes, and publishes. Whenever something is waiting on the maintainer, send
the direct link to that item with one line on what approving it does.

## Security fixes

A fix for an unpublished vulnerability stays in the advisory's private fork until the
release that ships it is being cut. Publish the release and the advisory the same day.
Merging the fix earlier shows people the hole before users have a version to upgrade to.
Leave advisory IDs and details out of public text until then.

## Procedure

1. **Preview what's in it.**

   ```bash
   git fetch origin --tags && git log v<prev>..origin/main --format='%h %s'
   gh api -X POST repos/prefectlabs/dagster-ai/releases/generate-notes \
     -f tag_name=v<new> -f target_commitish=main -f previous_tag_name=v<prev> --jq .body
   ```

   For the first release, drop `v<prev>..` and the `previous_tag_name` field.
   Read the two most recent releases for voice: `gh release list -L 5`, then
   `gh release view <tag>` on each. Until this project has a few of its own, use
   `gh release view --repo PrefectHQ/fastmcp`.

   `.github/release.yml` groups the generated list by PR label. Anything under
   **Other Changes** has no label yet. Read each of those PRs, give it one of the labels
   below, and run the preview again:

   ```bash
   gh api repos/prefectlabs/dagster-ai/issues/<number>/labels -f 'labels[]=<label>'
   ```

   | Label | Use it for |
   |---|---|
   | `operation` | a new `ai.*` operation |
   | `feature` | something users couldn't do before |
   | `enhancement` | an improvement to something that exists |
   | `bug` | a fix |
   | `documentation` | a change to the README or docs only |
   | `dependencies` | a dependency upgrade |
   | `ignore in release notes` | CI, tests, release tooling, version bumps |

   Add `breaking change` as well when code or saved data from `v<prev>` needs a change.
   Breaking an API that was never released doesn't count. Use `security` for a fix only
   after its advisory is public.

2. **Classify the changes.** Sort every user-facing change into fixes, tightenings,
   loosenings, new defaults, new capabilities, and dependency changes. Compare
   `pyproject.toml` and the public `__all__` with `v<prev>`, since a dropped dependency
   or export can break users without a PR saying so. Each tightening, new default, or
   removal gets a sentence in the notes with what to do about it. Recommend a patch or
   minor version; the maintainer decides.

3. **Check everything.** CI must be green on the commit being released:
   `gh run list --branch main --limit 5`. Then test the package a user will get, from
   outside the checkout, since tests in the repository import the source tree:

   ```bash
   uv build --no-sources -o /tmp/dagster-ai-dist
   uvx twine check --strict /tmp/dagster-ai-dist/*
   cd "$(mktemp -d)"
   uv run --isolated --no-project --with /tmp/dagster-ai-dist/*.whl \
     python -c "import dagster_ai; print(dagster_ai.AI)"
   ```

   The default test suite uses stand-in models. `tests/live` calls real ones, and the
   `Live tests` workflow runs it on `main`, so that must be green too. Add a live test for
   each new operation before releasing it. By hand, `uv run pytest -m live` needs a
   provider key and costs money, so ask first, and run any README example it doesn't cover.
   Checkmate builds on this package. From a Checkmate checkout, run
   `uv run --with /tmp/dagster-ai-dist/*.whl pytest tests/integrations/test_dagster_ai.py`
   and mention any break in the notes.

   Open the README's links and the docs site signed out. A failure stops the release.

4. **Propose titles.** Skip this for a prerelease. Offer several and recommend one. The name matters: it is a pun
   on what this release contains, two to four words, a familiar phrase bent toward the
   main theme ("Cache Me If You Can", "Trust, but Proxy", "Hooked on a Feeling"). A pun
   on the project's name alone is not enough. Data pipelines, assets, and AI all
   have plenty of phrases to bend. Check
   `gh release list --limit 60` here and in `PrefectHQ/fastmcp` to avoid repeats.

5. **Write the notes** in a file outside the repository, with no heading, because the
   release title is the heading. Before drafting, read the published notes of several
   FastMCP point releases, such as v3.1.0, v3.3.0, and v3.4.0, and match their length.

   A patch gets a sentence or two. A minor release gets one or two short paragraphs,
   about 60 to 150 words in total. The first sentence names the version and says what the
   main feature does. The rest lists the other changes with their API names. State each
   change plainly, in the third person. Leave out code blocks, sample data, scenarios that
   motivate a feature, and claims about how good or important it is. The docs hold the
   examples, so link to them.

   Add a **Before upgrading** list when a change from step 2 will break setups people
   already run. While the project has few users, tell the maintainer about smaller changes
   and leave them out of the notes. Leave out how the release was made: test runs, retries,
   reverts, and review rounds. When people other than the maintainer contributed, thank
   them and include the count.

   Get sign-off on the title and notes together before creating anything on GitHub.

6. **Draft the release.** After sign-off (for the first release, drop
   `--notes-start-tag`):

   ```bash
   gh release create v<new> --draft --target "$(git rev-parse origin/main)" \
     --title "v<new>: <pun>" --notes-file /tmp/notes.md \
     --generate-notes --notes-start-tag v<prev>
   ```

   A draft has no tag and publishes nothing. It is pinned to that commit, so delete and
   recreate it if a later change has to be included. Check that the compare link at the
   bottom reads `v<prev>...v<new>`, then send the maintainer the draft's link.

7. **Watch the publish run** once the maintainer publishes, and send its link if the
   `pypi` environment is waiting for approval.

   ```bash
   gh run watch $(gh run list --event release --branch v<new> --limit 1 --json databaseId --jq '.[0].databaseId') --exit-status
   curl -fsS https://pypi.org/pypi/dagster-ai/<new>/json | jq -r .info.version
   ```

   Finish by installing the published version in an empty directory and repeating the
   import check from step 3.

## Gotchas

- Prereleases upload to PyPI like any release. Tag them with a PEP 440 version such as
  `v0.2.0a1`, pass `--prerelease`, and keep the notes short.
- Without `--notes-start-tag`, a prerelease tag can become the start of the change list
  and silently shorten it.
