# Feature: the MOMA rerun

What is still open before and during the MOMA rerun. The fixes are done and
documented in [docs/moma_options.md](../../docs/moma_options.md); the
background is in the MOMA paper notes (`known_issues_momadps.md` and
`handoff_justice_fixes_2026-12-16.md`). Delete this brief when the rerun is
done. Budget: 100 lines.

## Left to build

1. **HPC environment**: scripted (`analysis/hpc/setup_remote.sh`,
   `build_borg.sh`, `preflight.sh`; from the Mac, `moma_hpc/hpc.sh deploy`),
   tested against a stand-in cluster in the cloud workspace; to run on
   DelftBlue (the user signs in).
2. **Job setup** (step 5 of the handoff note): entry points, run folders,
   manifest, `DONE` markers, Borg `maxTime` and the snapshot interval are
   done (`analysis/moma_pipeline`, B2), and so are the SLURM scripts
   (`analysis/hpc/`, B4: driver with `--requeue` that skips finished stages,
   the single-agent array with a dependency). Left:
   - `mpi_test.sh` on DelftBlue (13 cores, about 20 minutes): every stage of
     g0, shrunk, through the production scripts. First run (job 2004375):
     every stage worked up to `equilibria`, but took 4.5 to 5.5 minutes
     (environment read from BeeGFS); again with the local runtime;
   - the smoke job (`analysis/hpc/smoke.sh`): modules, memory, `mpirun` or
     `srun`, throughput; then the walltimes;
   - `nm -D libborgmm.so` on the cluster: the source exports
     `BORG_Algorithm_output_frequency` and `ms_max_time`;
   - memory per rank from `sacct` on the January jobs (16 GB per core was
     probably far too much);
   - the single-agent array without its test settings (10 minutes, 200
     evaluations); a smaller budget first, extended only while the corrected
     hypervolume still rises.
3. **Seeding check** (fix 5): `analysis/check_seeding.py`, passed with
   MM-Borg in the cloud workspace; on DelftBlue with
   `mpi_test.sh` and `SEEDING=1` (user). The C source does not reseed in
   `ms_run`.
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

## Working on DelftBlue (learned 2026-12-16)

- The agent cannot reach DelftBlue (no route from the Mac VM or the cloud
  workspace). Palok runs `moma_hpc/hpc.sh` on his Mac; every call is logged
  in `moma_hpc/logs/`, which the agent reads through the connected folder.
  Diagnostics go there as scripts (`./hpc.sh run <script>`).
- Only committed code reaches the cluster (`git archive` of `moma-rerun`, one
  copy per commit); the Mac clone stays on `fixes-v1.2`, so nothing may
  depend on its working tree.
- BeeGFS (`/scratch`, `/home`) is slow per file (tens of ms) and the compute
  nodes cache almost none of it: never run Python from an environment on
  scratch; jobs use the local runtime (`runtime.tar`, `runtime.sh`).
- A plain Python (the runtime) reads `~/.local/lib/python3.10/site-packages`
  before its own packages: jobs export `PYTHONNOUSERSITE=1` (an old scipy
  there shadowed the locked one in the smoke job).
- uv's own Python install stalls on scratch; `setup_remote.sh` uses curl and
  tar. Login-node internet is fast (43 MB/s).
- Never edit a script while bash runs it (bash reads it as it goes): the
  code copies on the cluster are never changed for that reason.
- A stand-in cluster in the cloud workspace (sshd, fake `sbatch`) tests
  `hpc.sh`, but not the file system or SLURM itself: only `mpi_test.sh` on
  DelftBlue does.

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
