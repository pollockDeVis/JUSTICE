# AGENTS.md

Instructions for AI coding agents (GitHub Copilot, Claude Code and others)
working in this repository. `CLAUDE.md` only points here.

## Project

**JUSTICE** (JUST Integrated Climate Economy): an open-source integrated
assessment modelling framework for exploring how modelling assumptions shape
climate policies and their distributive justice outcomes.

## Working in this repository

- **The docs are a scaffold.** Do not fill the outline pages in `docs/` until
  the restructuring and the MOMA fixes are done. `docs/moma_options.md` is the
  exception: it records the MOMA fixes.
- **Core model first.** ruff, basedpyright and the whitespace hooks cover the
  core model only (the files listed in `pyproject.toml`). The utilities, the
  visualizer, RL, the solvers and the scripts join when they are restructured.
- **NU must not change.** `tests/regression` checks the outputs of the
  Normative Uncertainty (NU) paper bit for bit against v1.1.0 and must keep
  passing.

## Commands

- `uv sync`: install the locked environment (Python 3.10). `uv sync --extra rl`
  adds the MOMARL dependencies of `rl/` (torch and others; needs swig).
- `uv run pytest`: the tests. The full-ensemble tests need about 6 GB of
  memory each.
- `uv run ruff check --fix . && uv run ruff format .`: lint and format.
- `uv run basedpyright`: type check.
- `uv run pre-commit install`: once per clone; the hooks then run on every
  commit and commit message.
- `uv run pre-commit run --all-files`: every hook, as CI runs them.
- `uv run --only-group docs mkdocs serve`: preview the docs.

## Commits

- No AI attribution in commit messages: no `Co-Authored-By:` line for Claude
  or any other agent, and no `Claude-Session:` link. A commit-message hook
  enforces this.
- Ask the user before pushing.
