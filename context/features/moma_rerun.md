# Feature: the MOMA rerun

What is still open before and during the MOMA rerun. The fixes are done and
documented in [docs/moma_options.md](../../docs/moma_options.md); the
background is in the MOMA paper notes (`known_issues_momadps.md` and
`handoff_justice_fixes_2026-12-16.md`). Delete this brief when the rerun is
done. Budget: 100 lines.

## Left to build

1. **HPC environment** (the user): uv on the cluster, MM-Borg compiled again.
2. **Job setup** (step 5 of the handoff note):
   - separate entry points for the joint and the single-agent run, with
     arguments instead of hand edits of `analysis/hpc_run.py`;
   - one folder per run (for example
     `data/runs/moma_joint/<jobid>_<seed>/`), each with a `manifest.json`
     (commit, config, arguments, seeds, SLURM job id, times, status) and a
     `DONE` marker;
   - Borg `maxTime` just under the SLURM walltime, so a run always writes its
     archive;
   - a launcher that retries a failed start and skips finished runs;
     `--requeue` for node failures;
   - the 15 single-agent runs as one job array (index to profile and region),
     started with a SLURM dependency;
   - snapshots every 1,000 evaluations if `libborgmm.so` exports
     `BORG_Algorithm_output_frequency` (`nm -D`);
   - memory per rank from `sacct` on the January jobs (16 GB per core was
     probably far too much);
   - the single-agent array without its test settings (10 minutes, 200
     evaluations); a smaller budget first, extended only while the corrected
     hypervolume still rises.
3. **Seeding check** (fix 5): trial runs on the HPC (user), and the Borg C
   source: do `borgms` and `borgmm` reseed in `ms_run`?
4. **Pilot** (fix 6): 5 islands, 10,000 to 20,000 evaluations per island, all
   fixes, a smaller welfare epsilon than 10 (user). Then
   `analysis/check_archive_direction.py` and `analysis/pilot_epsilons.py`;
   set `epsilons` in `analysis/momadps_config.json` and the coarse filter in
   notebook section 1b. If no filter leaves five candidates per region, stop
   and discuss.
5. **Experiments** (user, 2026-12-16; Fable assesses them): different
   discounting for developed and for developing or vulnerable regions;
   inequality within regions over consumption deciles, as in RICE50x
   (`mod_inequality.gms`, data in `RICE50v2/data_ed57.zip`). Expected results
   written down before the runs; every variant reported. Chosen before the
   joint run; short pilots first. The discounting is the option
   `regional_time_preference` (B1, done); the deciles are B5.
6. **Joint run**, then the pipeline: archives, reference set, five
   candidates, payoff table of 3,125 profiles, Pareto-Nash set and the
   non-dominance filter, focal profiles and simulations, 15 single-agent
   runs, hypervolume curves, `MOMA_reproduction.ipynb` end to end. The
   re-evaluation (1001 members) and the post-processing run on the HPC,
   chained after each optimization; only the analysis runs locally.
7. **Timeline**: several experiments launched by Saturday 19 December 2026,
   the last day before the Christmas break (user), analysed after it;
   submission in January 2027.

## Open questions

- The submission date in January.
- Which branch the rerun runs from: `fixes-v1.2` as it is, or `justice-v2`
  after the MOMA modules are restructured.
- The pilot's welfare epsilon (random policies differ by 0.02 to 0.05 per
  region with isoelastic utility, measured 2026-12-16).
- A linear-utility sensitivity run: optional (user).

## How it is checked

- `tests/regression` passes: the NU outputs are unchanged.
- The pilot and final archives are epsilon-nondominated in the declared
  directions (`analysis/check_archive_direction.py`).
- Each policy input covers most of [0, 1] (`analysis/check_moma_input_scaling.py`).
- The corrected hypervolume levels off before the evaluation budget ends.
