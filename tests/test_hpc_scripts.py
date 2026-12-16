"""
B4: the SLURM scripts of the MOMA rerun (analysis/hpc). SLURM and MPI are not
here, so the driver runs with its environment overrides: no modules, no mpirun,
EpsNSGAII with a tiny budget, a game with two climate members. The payoff table
(3,125 model runs) is too long for a test: a wrapper around Python stops the
driver there with exit code 3, as candidates does when no coarse filter leaves
five policies (which of the two happens depends on the tiny archives).
"""

import json
import os
import shutil
import subprocess
import sys

import pytest

import moma_sites

HPC = moma_sites.REPO_ROOT / "analysis" / "hpc"
SCRIPTS = ["driver.sh", "single_agent_array.sh", "status.sh", "smoke.sh", "mpi_test.sh",
           "build_borg.sh", "preflight.sh", "setup_remote.sh"]
MODULE_DEFAULT = 'MODULES=${MOMA_MODULES-"2026 cpu openmpi"}'


@pytest.mark.parametrize("script", SCRIPTS)
def test_scripts_parse(script):
    subprocess.run(["bash", "-n", str(HPC / script)], check=True)
    assert os.access(HPC / script, os.X_OK)


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="no shellcheck")
def test_shellcheck_is_clean():
    subprocess.run(["shellcheck", *[str(HPC / s) for s in SCRIPTS]], check=True)


@pytest.mark.parametrize("script", [s for s in SCRIPTS
                                    if s not in ("status.sh", "build_borg.sh")])
def test_every_job_loads_the_same_modules(script):
    """One module stack for the environment, Borg and every job: MPI libraries
    of different stacks are not compatible."""
    assert MODULE_DEFAULT in (HPC / script).read_text()


@pytest.mark.skipif(shutil.which("gcc") is None, reason="no gcc")
def test_build_borg_refuses_sources_without_the_multi_master_file(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "borg.c").write_text("int x;\n")
    result = subprocess.run(
        ["bash", str(HPC / "build_borg.sh"), str(tmp_path / "src"), str(tmp_path / "build")],
        capture_output=True, text=True)
    assert result.returncode != 0
    assert not (tmp_path / "build" / "libborgmm.so").exists()


def _python_without_payoff(tmp_path):
    wrapper = tmp_path / "python"
    wrapper.write_text(
        "#!/bin/bash\n"
        'for a in "$@"; do [ "$a" = payoff ] && { echo "payoff: not run here"; exit 3; }; done\n'
        f'exec "{sys.executable}" "$@"\n')
    wrapper.chmod(0o755)
    return wrapper


def _environment(tmp_path, game_file):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SLURM_", "OMPI_", "PMI_", "BORG_"))}
    env.update({
        "MOMA_REPO": str(moma_sites.REPO_ROOT), "MOMA_RUNS": str(tmp_path / "runs"),
        "MOMA_PY": str(_python_without_payoff(tmp_path)), "WORKERS": "1",
        "MOMA_MODULES": "", "MOMA_MPIRUN": "",
        "MOMA_GAME_FILE": str(game_file), "USER": "tester",
        "MOMA_OPT_ARGS": "--optimizer EpsNSGAII --population-size 10 --nfe 20",
    })
    return env


def test_the_driver_runs_the_stages_in_order_and_stops_with_exit_code_3(tmp_path):
    config = json.loads((moma_sites.REPO_ROOT / "analysis/games/g0.json").read_text())
    config["climate_ensemble_members"] = config["climate_ensemble_members"][:2]
    config["game"]["name"] = "tiny"
    game_file = tmp_path / "tiny.json"
    game_file.write_text(json.dumps(config))
    env = _environment(tmp_path, game_file)
    done = subprocess.run(["bash", str(HPC / "driver.sh"), "tiny"], env=env,
                          capture_output=True, text=True, timeout=1200)
    assert done.returncode == 3, done.stdout[-3000:] + done.stderr[-3000:]
    status = (tmp_path / "runs/tiny/STATUS").read_text().split("\n")
    lines = [line.split()[:2] for line in status if line]
    assert lines[:6] == [
        ["prepilot", "DONE"], ["pilot", "DONE"], ["epsilons", "DONE"],
        ["joint_seed_66", "DONE"], ["joint_seed_555", "DONE"], ["reference", "DONE"]]
    assert lines[6:] in ([["candidates", "NEEDS_DECISION"]], [["candidates", "DONE"]])
    decided = lines[6] == ["candidates", "DONE"]
    if decided:
        assert "payoff: not run here" in done.stdout

    report = subprocess.run(["bash", str(HPC / "status.sh")], env=env,
                            capture_output=True, text=True, check=True).stdout
    assert "== tiny" in report and "reference DONE" in report
    assert ("needs attention" in report) is not decided

    # resubmitting resumes: every finished stage is skipped
    again = subprocess.run(["bash", str(HPC / "driver.sh"), "tiny"], env=env,
                           capture_output=True, text=True, timeout=600)
    assert again.returncode == 3
    assert again.stdout.count("skipped") == 6 + decided
