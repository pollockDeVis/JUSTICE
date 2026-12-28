# Active

What is being worked on now and what comes next. Read this first. One line
per item; tick an item when it is done, and move what lasts to the other
context files. Budget: 120 lines (the `update-context` skill).

Last updated: 2026-12-28.

## Now

- [ ] Build the MOMA rerun pipeline on a new branch `moma-rerun` from
  `justice-v2`, task by task as in the build brief
  `dev-notes/fable/01b_moma_build_brief.md` (git-ignored; plan and reasons in
  `01_moma_plan.md`, findings in `00_review.md`):
  - [x] B1 pure rate of time preference per region
    (`regional_time_preference`);
  - [x] B2 run folder, manifest, Borg `maxTime`, stages `pilot` and `joint`
    (`analysis/moma_pipeline`, `analysis/games/g0`, `g1`, `g1m`);
  - [x] B3 post-processing stages (`reference`, `candidates`, `payoff`,
    `equilibria`, `convergence` stub, `bundle`);
  - [x] B4 SLURM scripts (`analysis/hpc/`: `smoke.sh`, `driver.sh`,
    `single_agent_array.sh`, `status.sh`), untested on the cluster;
  - [x] B6 single-agent stage and verdict (`single`, `verdict`);
  - [x] B5 decile welfare (options without default for the damage and gain
    elasticities and the floor rebalancing; values to come from Palok);
  - [x] B7 re-evaluation on 1001 members (`reevaluate`, `--payoff` for X3).
  - [x] fix 9: the model after a reset starts from the state of a new model.
  - [x] DelftBlue tooling: `setup_remote.sh`, `build_borg.sh`,
    `preflight.sh`, `mpi_test.sh`, `analysis/check_seeding.py`,
    `candidates --rows`; `moma_hpc/hpc.sh` outside git; Python 3.10 by
    curl and tar; jobs run from a local runtime (`runtime.tar`).
  Launches on DelftBlue by Saturday 19 December.
- [x] On DelftBlue: MPI test passed (2010039), smoke job (2010359: 51
  evaluations/s with 55 workers, 0.58 GB per process), g0 driver done
  (2027919, 12:15 h). Single-agent array 2027930 queued (18 Dec).
- [x] g0's front never below 0.5 above 2 °C: cause found (RBF radius bound;
  `decisions.md`). Launch g0r, g1s, g1d (radius bound 5, two seeds).
- [x] All MOMA runs are finished and pulled (2026-12-28): g0r, g1s, g1d, g2,
  g3l, zerodiscount, zerodiscountall, samewarming, fairambitious. The paper
  plan and the locked narrative are in
  `MOMA_Paper/notes/next_steps_after_reviews.md`.
- [x] g0r, g1s, g1d, g2, g3 launched 2026-12-18 (decisions.md); g1s and g3
  running since 2026-12-19, the others queued. Then the acceptance check,
  hypervolume curves and single-agent verdicts.
- [ ] Copy the optimization data off DelftBlue scratch to the project drive
  `smb://tudelft.net/staff-umbrella/justicedrive/` after every run
  (`moma_hpc/hpc.sh drive-sync`), and keep the Mac folders there with
  `moma_hpc/drive_sync.sh push` (decisions.md, 2026-12-20). To confirm on the
  first use: the Mac mount point, the drive quota, the `drive-check` result.

## Next

- [ ] Bring what lasts from the review into `context/` as each task lands
  (decisions, [features/moma_rerun.md](features/moma_rerun.md), roadmap).
- [ ] After the break: analysis, figures and submission in January 2027.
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
