# AGENTS.md

Instructions for AI coding agents (GitHub Copilot, Claude Code and others)
working in this repository. `CLAUDE.md` only points here. The state of the
work is in `context/`.

## Project

**JUSTICE** (JUST Integrated Climate Economy): an open-source integrated
assessment modelling framework for exploring how modelling assumptions shape
climate policies and their distributive justice outcomes.

## Golden rules

- **Every commit is Palok's.** Author and committer are always
  `PBiswas <p.biswas@tudelft.nl>`. In a new clone or workspace, set
  `git config user.name` and `git config user.email` before the first
  commit, and check them with `git var GIT_AUTHOR_IDENT`. Never commit as
  Claude or any other AI.
- **Commit messages describe the change only.** No `Co-Authored-By:` or
  session lines, and no mention of AI tools, agents or assistants, or of who
  asked for the change.
- Commit-message hooks check both. Ask before pushing; never commit to
  `main`.

## Start and finish every task

- **Start:** read [context/active.md](context/active.md). For a component,
  read its line in [context/map.md](context/map.md). What was decided is in
  [context/decisions.md](context/decisions.md): build on it, and say so when
  you propose to change it.
- **Finish:** the tests and `uv run pre-commit run --all-files` green; the
  `context/` files brought up to date (the `update-context` skill in
  `.claude/skills/`); then the commit.
- When you break a rule or a check misses something, add it to
  [context/divergence.md](context/divergence.md) with what now prevents a
  repeat.

## Working with the user

- **Ask before** pushing, deleting a branch, or deciding anything the notes
  and `context/` leave open. Never commit to `main`.
- **Give a time or memory figure only from a measurement.** Check free
  memory before the full test suite or a model run with many members.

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
- `uv run pytest`: the tests. `tests/test_justice.py` and the NU
  re-evaluation case need about 6 GB each; with less than 12 GB free, run
  one test file per process.
- `uv run ruff check --fix . && uv run ruff format .`: lint and format.
- `uv run basedpyright`: type check.
- `uv run pre-commit install`: once per clone; the hooks then run on every
  commit and commit message.
- `uv run pre-commit run --all-files`: every hook, as CI runs them.
- `uv run --only-group docs mkdocs serve`: preview the docs.
