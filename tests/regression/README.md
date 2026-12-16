# NU regression test

The Normative Uncertainty (NU) paper reproduces with JUSTICE v1.1.0 (tag `v1.1.0`,
commit `553ef65`). `test_nu_regression.py` checks that the current code gives
bit-identical outputs on both NU code paths:

- the optimization objective, `model_wrapper_emodps`, for the four SSP2
  minimum-regret policies (utilitarian and prioritarian, temperature and welfare
  regret), with the 50 climate members and the reference scenario SSP245 of
  `analysis/normative_uncertainty_optimization.json`;
- the re-evaluation, `run_model_with_optimal_policy`, for the utilitarian
  temperature-regret policy with all 1001 climate members in SSP245.

Every output array is compared through a SHA-256 digest of its dtype, shape and
bytes. Behavior changes for MOMA must be opt-in, with the v1.1.0 behavior as the
default, so this test must keep passing.

## Environments

The last bits of the outputs depend on the platform: numpy 1.24 uses its own
AVX-512 `exp`, `log` and `pow` on x86 CPUs that have AVX-512 and the system math
library elsewhere. The digests are therefore recorded per environment (operating
system, CPU architecture, numpy version and AVX-512 use; see
`nu_cases.environment_key`). Recorded on Dec 16, 2026:

| Environment | Cases |
|---|---|
| `Linux-x86_64-numpy1.24.3-avx512` (reference) | all 5 |
| `Linux-x86_64-numpy1.24.3` (x86 without AVX-512, e.g. most CI runners) | all 5 |
| `Linux-aarch64-numpy1.24.3` | the 4 optimization cases |

In an environment without digests, the test compares the objectives (relative
tolerance 1e-9) and the diagnostic arrays (absolute tolerance 1e-6) with the
reference environment and warns that the comparison was not exact. Between the
recorded environments, v1.1.0 differs by up to 5.6e-11 relative in the objectives
and 8.1e-8 absolute in the diagnostics; the growth-limit change of commit
`7b7ba25` moved the welfare objective by 1.1e-6 relative and the mean emission
control rate by 2.6e-3, so the tolerances catch a real change.

To get an exact check on a new machine (for example macOS arm64), record it once:
see below.

## Files

- `golden/nu_policies.csv`: the archived policies, copied as text from the NU
  reference sets (`data/temporary/NU_DATA/mmBorg/reproduce/`).
- `golden/nu_v1.1.0.json`: per environment, the digests and objectives; also the
  archived objectives.
- `golden/nu_v1.1.0.npz`: diagnostic arrays from the reference environment (mean
  and 95th percentile of the global temperature, mean emission control rate). They
  show where outputs first differ, and they are the tolerance check.

## Running

```bash
PYTHONPATH=. python -m pytest tests/regression
```

The re-evaluation case needs about 6 GB of memory (peak measured on Dec 16, 2026:
6.2 GB). Both cases take about 35 seconds together. On a machine with less
memory, run `-k "not reevaluation"`.

## Recording an environment

Only with the v1.1.0 code. Use a git worktree of the tag, or a `git archive`
extract that the script checks file by file against the tag:

```bash
git archive v1.1.0 justice solvers config data/input JUSTICE_example.py \
    analysis/normative_uncertainty_optimization.json | tar -x -C /tmp/v110
cd /tmp/v110
python /path/to/this/repo/tests/regression/record_nu_golden.py \
    --git-dir /path/to/this/repo/.git   # add --paths emodps below 6 GB of memory
```

The script adds the environment to `golden/nu_v1.1.0.json` and leaves the others
as they are.

## Notes from the recording (Dec 16, 2026)

- The outputs are deterministic within an environment: repeated runs in new
  processes give the same digests.
- The policies must be read from the archived text. pandas' default CSV parser,
  which the NU pipeline uses, does not round-trip every float exactly, so values
  re-written with `%.17g` and read back differ in the last bit (2,052 of 7,134
  values in the utilitarian SSP2 reference set).
- v1.1.0 reproduces the archived objectives to about 6e-11 relative, not bit for
  bit: the archive was computed on the cluster. Without AVX-512 the objectives come
  closest (for example welfare 103.4590362003 against 103.4590362006 in the
  archive).
