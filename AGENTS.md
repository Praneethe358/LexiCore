# Working on LexiCore

Read [the maintenance guide](docs/PROJECT_STATUS.md) before editing.

Keep documents, embeddings and provider keys out of Git. Use deterministic synthetic inputs for retrieval regressions.

Run `make doctor` and `make check` before a PR. Record any skipped integration checks and update the guide when interfaces or setup change. Stage only the intended paths and exclude credentials and local runtime data.
