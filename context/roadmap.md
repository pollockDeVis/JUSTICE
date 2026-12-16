# Roadmap

Planned and proposed work. When an idea is dropped, say why in one line, so
it is not proposed again without its cost. Budget: 150 lines.

## MOMA rerun

- [ ] Pilot, seeding check, epsilons, job setup, HPC environment, then the
  joint and single-agent runs and the paper pipeline:
  [features/moma_rerun.md](features/moma_rerun.md).

## Branches and releases

- [ ] Push, when the user says: `nu-region-mapping-fix` (`ae639dd`,
  `f407e7e`, rewritten without attribution), `fixes-v1.2` and `justice-v2`.
- [ ] NU release from `main` (user). Proposed: tag `main` as it is, and
  cherry-pick only the region-map commits (`55bae82`, `548e1d7`) if the NU
  figures need them. Not decided.

## JUSTICE v2

After the MOMA paper (user). Scope in [product.md](product.md); Fable's plan
in `dev-notes/fable/` will refine these items.

- [ ] Choose the array framework for CPU and GPU (for example JAX or
  PyTorch) with a benchmark on a reduced JUSTICE (user: decide later).
- [ ] JUSTICE's own FaIR, checked against the `fair` library; later the
  latest FaIR (2.2.4) and its calibration.
- [ ] The optimization suite: MOEAs on CPU and GPU, MM-Borg as an optional
  backend, a single-objective optimizer; later an own island-model MOEA.
- [ ] Remove the EMA workbench and Platypus from the core; an EMA connector.
- [ ] A module structure for modules from RICE50x and other work; the region
  set not hard-coded (RICE50x now has 58 regions).
- [ ] A GUI for simple simulation and optimization runs.
- [ ] Restructure the modules MOMA needs first, then the rest (user). Bring
  each module under ruff, basedpyright and the whitespace hooks when it is
  restructured.
- [ ] Fix the 196 ruff findings in the core model, then remove their
  per-file ignores in `pyproject.toml` (user: fix, not skip).
- [ ] Clear the 33 basedpyright errors and delete the baseline.
- [ ] A justfile with the common commands, as in antislop-scaffolding (user:
  later).
- [ ] Fill the docs once the restructuring and the fixes are done (user).
- [ ] Decide: line length 88 (now) or 100.
- [ ] Decide: data out of git, and a pre-commit hook that blocks data files,
  as in antislop-scaffolding.
- [ ] Bring RL back into the default environment when it is needed again
  (`uv sync --extra rl` works now; needs swig).
- [ ] Record the NU digests on the Mac (optional).

## Proposed

- [ ] **Move the docs to Zensical before 5 May 2027**, when Material for
  MkDocs reaches end of life (from antislop-scaffolding). Zensical reads
  `mkdocs.yml`; try `zensical build` next to `mkdocs build --strict`.
- [ ] Newer Python and numpy. The NU outputs are bit-exact only with numpy
  1.24.3, which needs Python below 3.12; the NU test would fall back to its
  tolerance.
