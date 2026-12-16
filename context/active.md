# Active

What is being worked on now and what comes next. Read this first. One line
per item; tick an item when it is done, and move what lasts to the other
context files. Budget: 120 lines (the `update-context` skill).

Last updated: 2026-12-16.

## Now

- [ ] Build the prompt for Fable's JUSTICE v2 design outline with the user
  (high-level architecture and the MOMA direction). Fable gets the repo, the
  papers and the RICE50+ GAMS model. The answers also fill
  [product.md](product.md).

## Next

- [ ] Discuss the restructure and the port (which modules first, how they are
  checked), the HPC environment with uv, and the v2 brainstorm.
- [ ] The MOMA rerun: pilot, seeding check, epsilons, job setup. Open parts
  are in [features/moma_rerun.md](features/moma_rerun.md).
- [ ] Push `nu-region-mapping-fix`, `fixes-v1.2` and `justice-v2` when the
  user says so (nothing pushed since 2026-12-16; see
  [roadmap.md](roadmap.md), *Branches and releases*).

## Recently done

- [x] 2026-12-16: `context/` folder and the `update-context` skill, as in
  antislop-scaffolding.
- [x] 2026-12-16: the MOMARL dependencies are an optional extra, `rl`
  (`9bcb036`).
- [x] 2026-12-16: uv, ruff, basedpyright, pre-commit and CI on the core
  model (`ab2f664` to `5fdbe58`).
- [x] 2026-12-16: `fixes-v1.2` merged into `justice-v2` (`72c3b43`).
- [x] 2026-12-16: MOMA fixes 1 to 8 on `fixes-v1.2`, all opt-in; fix 6 is
  prepared only (`30faf8a` to `bad4da1`, [docs](../docs/moma_options.md)).
