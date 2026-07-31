# Contributing

Contributions that improve correctness, portability, documentation, or
reproducibility are welcome.

1. Create a focused branch and keep changes scoped.
2. Add or update tests for behavioral changes.
3. Run `python -m pytest -q` from the repository root.
4. Do not commit EEG recordings, subject identifiers, checkpoints, access
   tokens, local paths, or generated experiment outputs.
5. Describe compatibility effects on preprocessing, checkpoints, and public
   layer numbering in the pull request.

Bug reports should include a minimal reproduction and environment versions,
without private EEG data.
