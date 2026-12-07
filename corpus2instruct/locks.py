from __future__ import annotations

import errno
import fcntl
import json
import os
import socket
import time
from pathlib import Path


class RunLock:
    """Advisory lock over one shard of a run directory.

    Uses flock rather than a PID file. A PID means nothing across a container
    boundary, where the namespace renumbers it, or across nodes, where another
    host's PID may well exist locally; flock is released by the kernel when the
    holder dies, however it dies, so a killed job never leaves a stale lock.

    Each shard takes its own lock, so replicas of the same run coexist while a
    second worker on the same shard is refused.

    flock is reliable on a local filesystem. On NFS it degrades to whatever the
    server offers, which is one more reason for a run directory to live on
    local storage and be staged out at the end.
    """

    def __init__(self, run_dir: str | Path, shard_index: int = 0, shard_count: int = 1) -> None:
        if shard_count < 1 or not 0 <= shard_index < shard_count:
            raise ValueError(f"invalid shard {shard_index}/{shard_count}")
        self.run_dir = Path(run_dir)
        self.shard_index = shard_index
        self.shard_count = shard_count
        suffix = "" if shard_count == 1 else f".shard-{shard_index:03d}"
        self.path = self.run_dir / f"run{suffix}.lock"
        self.fd: int | None = None

    def _owner(self) -> str:
        try:
            return self.path.read_text(encoding="utf-8").strip() or "an unknown process"
        except OSError:
            return "an unknown process"

    def __enter__(self) -> "RunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            owner = self._owner()
            os.close(fd)
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                raise RuntimeError(f"run is already locked by {owner}: {self.path}") from exc
            raise
        os.ftruncate(fd, 0)
        os.write(
            fd,
            json.dumps(
                {
                    "host": socket.gethostname(),
                    "pid": os.getpid(),
                    "shard": f"{self.shard_index}/{self.shard_count}",
                    "slurm_job": os.environ.get("SLURM_JOB_ID"),
                    "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            ).encode("utf-8"),
        )
        os.fsync(fd)
        self.fd = fd
        return self

    def __exit__(self, *_args) -> None:
        if self.fd is None:
            return
        try:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
        finally:
            os.close(self.fd)
            self.fd = None
            # Leaving the file behind is harmless: the lock lives on the open
            # descriptor, not on the path. Unlinking would race a worker that
            # already opened it.
