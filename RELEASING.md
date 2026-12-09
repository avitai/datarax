# Releasing Datarax

Datarax publishes through `.github/workflows/publish.yml` with PyPI trusted
publishing. No commit or tag push creates a release by itself. Release timing and
versioning stay under operator control. The manual `target=github-release` workflow
path creates a GitHub Release for an explicit existing tag with
`softprops/action-gh-release@v3` and `generate_release_notes: true`, then
publishes to PyPI. Publishing an existing GitHub Release also runs the PyPI upload
path.

## Release Checklist

1. Activate the local environment.

   ```bash
   source activate.sh
   ```

2. Bump `version` in `pyproject.toml` (the one source of the version; `datarax.__version__`
   reads it from the installed package), then run `uv lock` so the lock records it and
   `uv sync --locked --inexact` so the editable install reports it.
3. Update `CHANGELOG.md` by moving unreleased entries under the new version and
   date.
4. Run the release checks.

   ```bash
   uv lock --check
   uv run pre-commit run --all-files
   uv run mkdocs build --strict --clean
   rm -rf dist/
   uv build
   uv run twine check --strict dist/*
   ```

5. Commit the version, lock, and changelog updates on a branch and open a pull request. `main`
   changes only through a pull request whose blocking checks passed, merged by rebase:

   ```bash
   gh pr create --base main --fill
   gh pr merge --rebase   # once its checks have passed
   ```

   macOS validation runs separately on the nightly schedule (`macos.yml`, 05:00 UTC when `main`
   moves) and on manual dispatch, rather than blocking each release cut.

6. Pull `main` and create and push an annotated tag on the exact merged release commit. Only the
   tag is pushed: `main` itself changes only through pull requests.

   ```bash
   git switch main
   git pull --ff-only
   target_sha=$(git rev-parse HEAD)
   git tag -a vX.Y.Z -m "datarax X.Y.Z" "$target_sha"
   git push origin vX.Y.Z
   ```

7. Run `Publish to PyPI` from the tag, with `target=github-release` and `version_tag=vX.Y.Z`:

   ```bash
   gh workflow run publish.yml --ref vX.Y.Z -f target=github-release -f version_tag=vX.Y.Z
   ```

   The workflow builds the distributions, verifies via `check-release` that the wheel and
   sdist agree on a single version matching both the run's `refs/tags/vX.Y.Z` ref and
   `version_tag`, creates the GitHub Release with generated release notes, and then
   publishes to PyPI. A published GitHub Release and a `target=pypi` dispatch run the same
   version-to-tag check before uploading.

8. Confirm the upload from a throwaway environment.

   ```bash
   uv venv /tmp/datarax-smoke && uv pip install --python /tmp/datarax-smoke datarax==X.Y.Z
   ```

## Manual Release Recovery

If the manual generated-release workflow is interrupted before creating the
GitHub Release, create the release from the exact tagged commit:

```bash
gh release create vX.Y.Z --target "$target_sha" --generate-notes
```

Publishing that release triggers the same PyPI upload workflow.

## TestPyPI

Use the manual `workflow_dispatch` path in `publish.yml` with `target=testpypi`
when validating the trusted publishing setup before a real release.

## PyPI Trusted Publishing

PyPI must trust:

- Owner: `avitai`
- Repository: `datarax`
- Workflow: `publish.yml`
- Environment: `pypi`

If PyPI rejects the publish with `invalid-publisher`, verify the trusted
publisher registration before looking for repository secrets. The expected
publisher identity is:

```text
repo:avitai/datarax:environment:pypi
```

For TestPyPI, the expected environment is `testpypi`.
