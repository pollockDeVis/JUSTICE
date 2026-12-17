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
           "build_borg.sh", "build_runtime.sh", "preflight.sh", "setup_remote.sh"]
MODULE_DEFAULT = 'MODULES=${MOMA_MODULES-"2026 cpu openmpi"}'


@pytest.mark.parametrize("script", SCRIPTS)
def test_scripts_parse(script):
    subprocess.run(["bash", "-n", str(HPC / script)], check=True)
    assert os.access(HPC / script, os.X_OK)


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="no shellcheck")
def test_shellcheck_is_clean():
    subprocess.run(["shellcheck", "-x", *[str(HPC / s) for s in [*SCRIPTS, "runtime.sh"]]],
                   check=True, cwd=moma_sites.REPO_ROOT)


JOB_SCRIPTS = ["driver.sh", "single_agent_array.sh", "smoke.sh", "mpi_test.sh"]


@pytest.mark.parametrize("script", JOB_SCRIPTS)
def test_every_job_runs_from_the_local_runtime(script):
    text = (HPC / script).read_text()
    assert 'source "$REPO/analysis/hpc/runtime.sh"' in text
    assert text.index("runtime.sh") < text.index('cd "$REPO"')


def test_the_runtime_ignores_the_users_own_packages():
    assert "export PYTHONNOUSERSITE=1" in (HPC / "runtime.sh").read_text()
    assert "export PYTHONNOUSERSITE=1" in (HPC / "build_runtime.sh").read_text()


def _fake_runtime(repo):
    """A runtime.tar with a python3.10 that prints its own path, and some code."""
    build = repo / "build"
    (build / "python" / "bin").mkdir(parents=True)
    (build / "code").mkdir()
    (build / "code" / "COMMIT").write_text("abc\n")
    python = build / "python" / "bin" / "python3.10"
    python.write_text("#!/bin/bash\necho \"$0\"\n")
    python.chmod(0o755)
    subprocess.run(["tar", "-cf", str(repo / "runtime.tar"), "-C", str(build),
                    "python", "code"], check=True)
    shutil.rmtree(build)


def _source_runtime(repo, tmp, **env):
    script = (f'REPO={repo}; PY=old; source {HPC / "runtime.sh"}; '
              'echo "REPO=$REPO"; echo "PY=$PY"')
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True,
                         env={"PATH": os.environ["PATH"], "TMPDIR": str(tmp), **env},
                         check=True).stdout
    return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)


def test_runtime_unpacks_once_per_job_and_moves_repo_and_python(tmp_path):
    repo, tmp = tmp_path / "copy", tmp_path / "job_tmp"
    repo.mkdir(); tmp.mkdir()
    _fake_runtime(repo)
    first = _source_runtime(repo, tmp)
    local = tmp / "moma_runtime"
    assert first["REPO"] == str(local / "code")
    assert first["PY"] == str(local / "python" / "bin" / "python3.10")
    assert (local / "code" / "COMMIT").read_text() == "abc\n"
    (local / "code" / "marker").write_text("kept")  # a second source reuses it
    second = _source_runtime(repo, tmp)
    assert second == first and (local / "code" / "marker").exists()


def test_without_a_runtime_or_when_switched_off_nothing_changes(tmp_path):
    repo, tmp = tmp_path / "copy", tmp_path / "job_tmp"
    repo.mkdir(); tmp.mkdir()
    assert _source_runtime(repo, tmp) == {"REPO": str(repo), "PY": "old"}
    _fake_runtime(repo)
    assert _source_runtime(repo, tmp, MOMA_LOCAL_RUNTIME="0") == {
        "REPO": str(repo), "PY": "old"}
    assert not (tmp / "moma_runtime").exists()


@pytest.mark.parametrize("script", [s for s in SCRIPTS
                                    if s not in ("status.sh", "build_borg.sh",
                                                 "build_runtime.sh")])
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
