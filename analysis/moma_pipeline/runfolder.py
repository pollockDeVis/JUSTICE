"""
The run folder of a game: config.json, manifest.json, STATUS and one folder per
stage, each finished by a DONE marker.

    <run>/config.json  manifest.json  STATUS
    <run>/00_prepilot/  01_pilot/  02_joint/seed_<s>/  03_reference/  04_game/
    <run>/05_reeval/    06_single/profile_<p>/agent_<k>/    07_convergence/
    <run>/results_<game>.tar.gz

Several stages can share a folder (pilot and epsilons in 01_pilot, for example).
The stage that owns a folder empties all of it when it starts; the others remove
only their own outputs. The owner's marker is DONE, the others' DONE.<stage>.
"""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_NEEDS_DECISION = 3

RUNNING, DONE, FAILED, NEEDS_DECISION = "RUNNING", "DONE", "FAILED", "NEEDS_DECISION"

CONFIG_FILE = "config.json"
MANIFEST_FILE = "manifest.json"
STATUS_FILE = "STATUS"
COMMIT_FILE = "COMMIT"

LOCK_TIMEOUT_S = 120.0  # wait at most this long for another process's lock
LOCK_STALE_S = 300.0  # a lock older than this was left by a killed process


class StageFailed(Exception):
    """A stage cannot go on; the message says why. STATUS becomes FAILED."""


class NeedsDecision(Exception):
    """A stage stops for a decision by the user. STATUS becomes NEEDS_DECISION and
    the command exits with code 3."""


def now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def log(stage: str, message: str) -> None:
    print(f"[moma_pipeline {stage}] {message}", flush=True)


def mpi_rank() -> int:
    """The MPI rank of this process (0 outside mpirun), as run_optimization reads it."""
    from run_optimization import _mpi_rank

    return _mpi_rank()


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, data: Any) -> None:
    """Write JSON through a temporary file, so readers never see half a file."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextlib.contextmanager
def locked(path: Path) -> Iterator[None]:
    """An exclusive lock next to path, for the files several jobs update (STATUS,
    manifest.json). Made with O_EXCL, which works on network file systems."""
    lock = Path(f"{path}.lock")
    deadline = time.monotonic() + LOCK_TIMEOUT_S
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            with contextlib.suppress(FileNotFoundError):
                if time.time() - lock.stat().st_mtime > LOCK_STALE_S:
                    lock.unlink()
                    continue
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"could not lock {path}: remove {lock} if stale"
                ) from None
            time.sleep(0.05)
    try:
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            lock.unlink()


# --------------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------------
def commit_of(repo_root: Path = REPO_ROOT) -> dict:
    """The commit the code comes from: git rev-parse HEAD, or the file COMMIT in
    the repository root when there is no .git (the code reaches the cluster by
    rsync without .git)."""
    repo_root = Path(repo_root)
    if (repo_root / ".git").exists():
        try:
            head = subprocess.run(
                ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            ).stdout.strip()
            dirty = subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo_root),
                    "status",
                    "--porcelain",
                    "--untracked-files=no",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            ).stdout.strip()
            return {"commit": head, "source": "git", "modified_files": bool(dirty)}
        except (OSError, subprocess.SubprocessError):
            pass
    commit_file = repo_root / COMMIT_FILE
    if commit_file.is_file():
        return {"commit": commit_file.read_text().strip(), "source": COMMIT_FILE}
    return {"commit": None, "source": "unknown"}


def environment() -> dict:
    """The Python packages: `uv pip freeze` when uv is on the PATH, else the
    installed distributions (the same list, read by Python)."""
    packages, source = None, None
    uv = shutil.which("uv")
    if uv:
        try:
            out = subprocess.run(
                [uv, "pip", "freeze", "--python", sys.executable],
                capture_output=True,
                text=True,
                check=True,
                timeout=120,
            ).stdout
            packages, source = out.split(), "uv pip freeze"
        except (OSError, subprocess.SubprocessError):
            packages = None
    if packages is None:
        from importlib import metadata

        packages = sorted(
            {f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()},
            key=str.lower,
        )
        source = "importlib.metadata"
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "packages_source": source,
    }


def job() -> dict:
    """Host and SLURM job of this process."""
    record = {"host": socket.gethostname()}
    for key in [
        "SLURM_JOB_ID",
        "SLURM_ARRAY_JOB_ID",
        "SLURM_ARRAY_TASK_ID",
        "SLURM_NTASKS",
        "SLURM_RESTART_COUNT",
    ]:
        if key in os.environ:
            record[key.lower()] = os.environ[key]
    return record


# --------------------------------------------------------------------------------
# Run folder and stages
# --------------------------------------------------------------------------------
@dataclass(frozen=True)
class Stage:
    """One stage instance: its STATUS key, its folder and its DONE marker.

    outputs None: the stage owns its folder and empties all of it when it starts.
    Otherwise it removes only these entries (files or folders) of the folder."""

    key: str
    folder: Path
    marker: str = "DONE"
    outputs: tuple[str, ...] | None = None
    mpi: bool = False  # run by every MPI rank (the optimizations)

    @property
    def done_path(self) -> Path:
        return self.folder / self.marker

    def is_done(self) -> bool:
        return self.done_path.exists()

    def clear(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        if self.outputs is None:
            entries = list(self.folder.iterdir())
        else:
            entries = [self.folder / name for name in (*self.outputs, self.marker)]
        for entry in entries:
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            elif entry.exists() or entry.is_symlink():
                entry.unlink()


class RunFolder:
    def __init__(self, path: Path | str):
        self.path = Path(path).resolve()

    # --- files -----------------------------------------------------------------
    @property
    def config_path(self) -> Path:
        return self.path / CONFIG_FILE

    @property
    def manifest_path(self) -> Path:
        return self.path / MANIFEST_FILE

    @property
    def status_path(self) -> Path:
        return self.path / STATUS_FILE

    def read_config(self) -> dict:
        if not self.config_path.is_file():
            raise StageFailed(f"{self.config_path} is missing: run prepilot first")
        return read_json(self.config_path)

    def write_config(self, config: Mapping[str, Any]) -> None:
        write_json(self.config_path, dict(config))

    @property
    def game(self) -> dict:
        return self.read_config()["game"]

    # --- STATUS --------------------------------------------------------------
    def read_status(self) -> dict[str, str]:
        """{stage key: the rest of its line}."""
        if not self.status_path.is_file():
            return {}
        status = {}
        for line in self.status_path.read_text().splitlines():
            if line.strip():
                key, _, rest = line.partition(" ")
                status[key] = rest
        return status

    def set_status(self, key: str, state: str) -> None:
        with locked(self.status_path):
            status = self.read_status()
            status[key] = f"{state} {now()}"
            tmp = self.status_path.with_name(f".{STATUS_FILE}.{os.getpid()}.tmp")
            tmp.write_text("".join(f"{k} {v}\n" for k, v in status.items()))
            tmp.replace(self.status_path)

    # --- manifest ------------------------------------------------------------
    def read_manifest(self) -> dict:
        if not self.manifest_path.is_file():
            return {}
        return read_json(self.manifest_path)

    def update_manifest(self, update: Callable[[dict], None]) -> None:
        with locked(self.manifest_path):
            manifest = self.read_manifest()
            update(manifest)
            write_json(self.manifest_path, manifest)

    def create_manifest(self, game_file: Path, config: Mapping[str, Any]) -> None:
        """The top of manifest.json: the game, the hash of its file, the commit, the
        environment and the host. Stage records already present are kept."""
        record = {
            "game": config["game"]["name"],
            "game_file": str(Path(game_file).resolve()),
            "game_sha256": sha256(game_file),
            "created": now(),
            "commit": commit_of(),
            "environment": environment(),
            **job(),
        }

        def update(manifest: dict) -> None:
            stages = manifest.get("stages", {})
            manifest.clear()
            manifest.update(record)
            manifest["stages"] = stages

        self.update_manifest(update)

    def record_stage(self, key: str, **fields: Any) -> None:
        def update(manifest: dict) -> None:
            manifest.setdefault("stages", {}).setdefault(key, {}).update(fields)

        self.update_manifest(update)

    # --- stages --------------------------------------------------------------
    def stage(
        self,
        key: str,
        folder: str,
        marker: str = "DONE",
        outputs: Sequence[str] | None = None,
        mpi: bool = False,
    ) -> Stage:
        return Stage(
            key=key,
            folder=self.path / folder,
            marker=marker,
            outputs=None if outputs is None else tuple(outputs),
            mpi=mpi,
        )

    def require(self, *stages: Stage) -> None:
        missing = [s.key for s in stages if not s.is_done()]
        if missing:
            raise StageFailed(f"these stages are not DONE yet: {missing}")


def _raise_on_sigterm(signum, frame):  # SLURM sends SIGTERM at the walltime
    raise SystemExit(128 + signum)


def run_stage(
    run: RunFolder,
    stage: Stage,
    body: Callable[[], Any],
    arguments: Mapping[str, Any] | None = None,
    seeds: Sequence[int] | None = None,
) -> int:
    """Run body as the stage: skip it when its DONE marker exists; otherwise (rank 0)
    empty the stage's outputs, mark it RUNNING, run it, then record the end in STATUS
    and the manifest and write the marker last. Returns the exit code."""
    rank = mpi_rank()
    if not stage.mpi and rank != 0:
        return EXIT_OK  # a serial stage started under mpirun: rank 0 does the work
    if stage.is_done():
        if rank == 0:
            log(stage.key, f"DONE already ({stage.done_path}); skipped")
        return EXIT_OK

    if rank == 0:
        signal.signal(signal.SIGTERM, _raise_on_sigterm)
        run.path.mkdir(parents=True, exist_ok=True)
        stage.clear()
        run.set_status(stage.key, RUNNING)
        run.record_stage(
            stage.key,
            arguments=dict(arguments or {}),
            seeds=None if seeds is None else [int(s) for s in seeds],
            start=now(),
            end=None,
            status=RUNNING,
            commit=commit_of()["commit"],
            **job(),
        )
        log(stage.key, f"started in {stage.folder}")

    try:
        body()
    except NeedsDecision as decision:
        if rank == 0:
            run.set_status(stage.key, NEEDS_DECISION)
            run.record_stage(
                stage.key, end=now(), status=NEEDS_DECISION, reason=str(decision)
            )
            log(stage.key, f"NEEDS_DECISION: {decision}")
        return EXIT_NEEDS_DECISION
    except BaseException as error:
        if rank == 0:
            run.set_status(stage.key, FAILED)
            run.record_stage(
                stage.key,
                end=now(),
                status=FAILED,
                reason=f"{type(error).__name__}: {error}",
            )
            log(stage.key, "FAILED")
        if isinstance(error, StageFailed):
            print(f"error: {error}", file=sys.stderr, flush=True)
            return EXIT_FAILED
        traceback.print_exc()
        return EXIT_FAILED

    if rank == 0:
        run.set_status(stage.key, DONE)
        run.record_stage(stage.key, end=now(), status=DONE)
        stage.done_path.touch()  # the last action
        log(stage.key, "DONE")
    return EXIT_OK
