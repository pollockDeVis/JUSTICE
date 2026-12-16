"""
Record the NU golden outputs with JUSTICE v1.1.0, for the environment it runs in.

Run with this script from the fixes branch, on a copy of the v1.1.0 code: a git
checkout of the tag, or a `git archive` extract checked against the tag.

    git worktree add ../justice-v1.1.0 v1.1.0
    cd ../justice-v1.1.0
    python /path/to/fixes-branch/tests/regression/record_nu_golden.py

    # or, without a worktree:
    git archive v1.1.0 justice solvers config data/input JUSTICE_example.py \
        analysis/normative_uncertainty_optimization.json | tar -x -C /tmp/v110
    cd /tmp/v110
    python /path/to/fixes-branch/tests/regression/record_nu_golden.py \
        --git-dir /path/to/fixes-branch/.git

The digests of each environment (see nu_cases.environment_key) are merged into
golden/nu_v1.1.0.json. The reference environment also writes golden/nu_v1.1.0.npz
(diagnostic arrays) and, with --nu-data, golden/nu_policies.csv (the cases, copied
as text from the NU reference sets). `--paths emodps` skips the re-evaluation case,
which needs about 6 GB of memory.
"""

import argparse
import datetime
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The SSP2 minimum-regret policies of the NU paper
# (min_regret_policy_indices.json in the NU data folder).
CASES = [
    {"swf": "UTILITARIAN", "reference_ssp": "SSP2", "regret_type": "Temperature_Regret", "policy_index": 25},
    {"swf": "UTILITARIAN", "reference_ssp": "SSP2", "regret_type": "Welfare_Regret", "policy_index": 9},
    {"swf": "PRIORITARIAN", "reference_ssp": "SSP2", "regret_type": "Temperature_Regret", "policy_index": 0},
    {"swf": "PRIORITARIAN", "reference_ssp": "SSP2", "regret_type": "Welfare_Regret", "policy_index": 4},
]
for _case in CASES:
    _case["case"] = f"{_case['swf']}_{_case['reference_ssp']}_{_case['regret_type']}"

# The v1.1.0 code the NU paths run; an archive extract must hold all of it.
CODE_PATHS = ["justice/", "solvers/", "config/", "data/input/", "JUSTICE_example.py",
              "analysis/normative_uncertainty_optimization.json"]


def _git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def _blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check_v110(repo: Path, git_dir):
    """Refuse to record from anything other than the v1.1.0 code."""
    import nu_cases

    if (repo / ".git").exists():
        commit = _git("-C", str(repo), "rev-parse", "HEAD").strip()
        if commit != nu_cases.V110_COMMIT:
            sys.exit(f"{repo} is at {commit}, not v1.1.0 ({nu_cases.V110_COMMIT})")
        if _git("-C", str(repo), "status", "--porcelain", "--untracked-files=no").strip():
            sys.exit(f"{repo} has uncommitted changes")
        return "git checkout of v1.1.0"
    if git_dir is None:
        sys.exit(f"{repo} is not a git checkout; pass --git-dir to check it against v1.1.0")
    listing = _git(f"--git-dir={git_dir}", "ls-tree", "-r", nu_cases.V110_COMMIT, "--", *CODE_PATHS)
    mismatched = []
    for line in listing.splitlines():
        meta, name = line.split("\t", 1)
        mode, kind, sha = meta.split()
        if kind != "blob" or mode == "120000":
            continue
        path = repo / name
        if not path.is_file() or _blob_sha1(path) != sha:
            mismatched.append(name)
    if mismatched:
        sys.exit(f"{len(mismatched)} files differ from v1.1.0, e.g. {mismatched[:5]}")
    return "git archive of v1.1.0, checked file by file"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", default=Path.cwd(), type=Path,
                        help="the v1.1.0 code (default: the current folder)")
    parser.add_argument("--git-dir", type=Path, help="git directory to check an archive against")
    parser.add_argument("--nu-data", type=Path,
                        help="NU data folder; (re)builds golden/nu_policies.csv")
    parser.add_argument("--paths", default="emodps,reevaluation",
                        help="code paths to record (default: emodps,reevaluation)")
    args = parser.parse_args()
    repo = args.repo.resolve()

    sys.path.insert(0, str(repo))
    sys.path.insert(1, str(HERE))
    import fair
    import numpy as np

    import nu_cases

    source = check_v110(repo, args.git_dir)
    environment = nu_cases.environment_key()
    if args.nu_data is not None:
        if environment != nu_cases.REFERENCE_ENVIRONMENT:
            sys.exit("build the cases in the reference environment only")
        nu_cases.build_policies_csv(args.nu_data, CASES)
    policies = nu_cases.load_policies()

    paths = set(args.paths.split(","))
    results = {}
    if "emodps" in paths:
        results.update(nu_cases.run_emodps_cases(repo, policies))
    if "reevaluation" in paths:
        results.update(nu_cases.run_reevaluation_case())

    golden = (
        json.loads(nu_cases.GOLDEN_JSON.read_text())
        if nu_cases.GOLDEN_JSON.exists()
        else {"reference": "JUSTICE v1.1.0", "commit": nu_cases.V110_COMMIT,
              "reference_environment": nu_cases.REFERENCE_ENVIRONMENT, "environments": {}}
    )
    archive = policies.set_index("case")[nu_cases.OBJECTIVES]
    golden["archive_objectives"] = {
        case: [float(v) for v in archive.loc[case]] for case in archive.index
    }
    golden["environments"][environment] = {
        "recorded": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "fair": fair.__version__},
        "cases": {
            case: {
                "objectives": None if summary["objectives"] is None
                else [float(v) for v in summary["objectives"]],
                "digests": summary["digests"],
            }
            for case, summary in sorted(results.items())
        },
    }
    golden["environments"] = dict(sorted(golden["environments"].items()))
    nu_cases.GOLDEN_JSON.write_text(json.dumps(golden, indent=2) + "\n")
    if environment == nu_cases.REFERENCE_ENVIRONMENT:
        np.savez_compressed(nu_cases.GOLDEN_NPZ, **nu_cases.to_npz_dict(results))

    print(f"{environment} ({source}):")
    for case, summary in sorted(results.items()):
        objectives = None if summary["objectives"] is None else list(summary["objectives"])
        print(f"  {case}: objectives {objectives}, {len(summary['digests'])} digests")


if __name__ == "__main__":
    main()
