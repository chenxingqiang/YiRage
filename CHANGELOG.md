# Changelog

All notable changes to YiRage will be documented in this file.

## Unreleased

- Build Test fetches CUTLASS and nlohmann/json when the git checkout has no
  submodule contents, builds the Rust libs before CMake, and no longer hides
  an LLVM apt failure.
- Added a native serving release gate (`scripts/validate_serving_cert.py
  --require-native`). The torch parity gate still accepts a failed native tier.
- Apple GPU family detection returns unknown (0) instead of pretending to be M2.
- MPS numeric checks use dtype tolerances, and the MPS store test must reload
  a saved entry.
- Platform support text no longer says every listed backend is fully supported.
  The tiers are in `docs/backend_capabilities.yaml`.

- Added this changelog as the canonical release-notes target referenced by
  package metadata.
- Clarified repository configuration and documentation inconsistencies found
  during project audit.
- Removed the broken `yirage` console-script entry that pointed at a
  non-existent `yirage.cli:main`, which previously installed an unusable
  `yirage` command.
- Aligned the `setup.py` package description with `pyproject.toml` so both
  surfaces note the native runtime requirement consistently.
- Added a regression test that every `[project.scripts]` entry in
  `pyproject.toml` resolves to a real, importable target.
