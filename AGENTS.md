## Agent skills

### Coding standards

Read `docs/standards/CODING_STANDARDS.md` during code review for judgement-call standards (tooling handles mechanical checks; see `Makefile`).

### Writing standards

Read `docs/standards/WRITING_STANDARDS.md` before writing or reviewing documentation, tutorials, READMEs, or prose.

### Pre-push CI verification

Before pushing or opening a PR, run every local CI mirror in `Makefile` and `.github/workflows/` — including `check`, `test`, `test-floors` (restoring `uv.lock` and the locked env afterwards), and `docs-ci`. If `make` is unavailable, run the underlying `uv` commands directly.

### Design alignment

When an issue has open API/architecture trade-offs or carries the `ready-for-human` label, present concrete options and trade-offs and wait for user alignment before editing code.

### Issue tracker

Issues are tracked in GitHub Issues for `QuantClimate/wager`, using the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
