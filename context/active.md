# Active

What is being worked on now and what comes next. Read this first. One line
per item; tick an item when it is done, and move what lasts to the other
context files. Budget: 120 lines (the `update-context` skill).

Last updated: 2026-12-16.

## Now

- [ ] Fable's review: the user gives Fable `dev-notes/fable/PROMPT.md`; Fable
  writes its plan to `dev-notes/fable/` (MOMA first, then v2).

## Next

- [ ] The MOMA paper first: experiments, HPC set-up, pilots, launches before
  the Christmas break, the joint run, re-evaluation on the HPC, submission in
  January 2027 ([features/moma_rerun.md](features/moma_rerun.md)).
- [ ] Bring what lasts from Fable's plan into `context/` (decisions, roadmap,
  the MOMA brief).
- [ ] Push `nu-region-mapping-fix`, `fixes-v1.2` and `justice-v2` when the
  user says so. `justice-v2` needs `--force-with-lease`: its first commit
  (`269a9cf` on GitHub) was rewritten as `9e8f76a`.
- [ ] JUSTICE v2 after MOMA ([product.md](product.md),
  [roadmap.md](roadmap.md)).

## Recently done

- [x] 2026-12-16: history rewritten so that every commit is authored by
  PBiswas and no message mentions AI; hooks now check both.
- [x] 2026-12-16: the prompt for Fable's review, built with the user;
  `product.md` filled in.
- [x] 2026-12-16: `context/` folder and the `update-context` skill, as in
  antislop-scaffolding.
- [x] 2026-12-16: the MOMARL dependencies are an optional extra, `rl`
  (`37dee30`).
- [x] 2026-12-16: uv, ruff, basedpyright, pre-commit and CI on the core
  model (`032c82c` to `8222edb`).
