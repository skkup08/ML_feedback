"""Small, standard-library-only utilities shared by the overnight runner."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_json(path, max_bytes=24 * 1024 * 1024):
    path = Path(path)
    if path.stat().st_size > max_bytes:
        raise ValueError("JSON exceeds the size limit")
    return json.loads(path.read_text(encoding="utf-8"))


def inside(path, root):
    return Path(path).resolve().is_relative_to(Path(root).resolve())


def safe_relative(root, relative):
    rel = Path(relative)
    result = (Path(root) / rel).resolve()
    if rel.is_absolute() or ".." in rel.parts or not inside(result, root):
        raise ValueError("Invalid relative path")
    return result


class DeadlineReached(RuntimeError):
    pass


class Budget:
    def __init__(self, deadline_utc):
        end = datetime.fromisoformat(str(deadline_utc).replace("Z", "+00:00"))
        if end.tzinfo is None:
            raise ValueError("deadline_utc must include a timezone")
        seconds = min(8 * 3600.0, max(0.0, (end - datetime.now(timezone.utc)).total_seconds()))
        self.end_monotonic = time.monotonic() + seconds
        self.deadline_utc = end.isoformat().replace("+00:00", "Z")

    def remaining(self):
        return max(0.0, self.end_monotonic - time.monotonic())

    def check(self, reserve=0.0):
        if self.remaining() <= reserve:
            raise DeadlineReached("The configured wall-clock budget has ended")

    def request_timeout(self, maximum=30):
        self.check(1)
        return max(1, min(float(maximum), self.remaining() - 0.5))


def _terminate_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    # A leader may already have exited while a grandchild holds stdout open.
    # The process group, not only the Popen leader, owns this stage's lifetime.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass


def run_process(command, log_path, budget, *, env=None, cwd=None,
                stage_limit=None, announce_seconds=45, echo=True):
    """Stream child output and kill its process group when the budget expires.

    No shell invocation, idle keep-alive, browser automation, or endless retry.
    The log is for commands that receive public sources or local paths only.
    """
    budget.check(4)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    end = started + min(budget.remaining() - 3, float(stage_limit or budget.remaining()))
    timed_out = False
    process = subprocess.Popen([str(x) for x in command], cwd=cwd, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               bufsize=0, start_new_session=True)
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    last_announcement = started
    pending = b""
    try:
        with log_path.open("wb") as stream:
            while True:
                now = time.monotonic()
                if now >= end and not timed_out:
                    timed_out = True
                    _terminate_group(process)
                if timed_out and time.monotonic() >= end + 6:
                    break
                for key, _ in selector.select(timeout=min(0.5, max(0.0, end - now))):
                    data = os.read(key.fd, 65536)
                    if data:
                        stream.write(data)
                        stream.flush()
                        if echo:
                            pending += data
                            while b"\n" in pending:
                                line, pending = pending.split(b"\n", 1)
                                print(line.decode("utf-8", errors="replace"), flush=True)
                    else:
                        selector.unregister(key.fileobj)
                if process.poll() is not None and not selector.get_map():
                    break
                if echo and time.monotonic() - last_announcement >= announce_seconds:
                    print("[진행] 현재 단계 실행 중 · 남은 전체 예산 약 "
                          + str(int(budget.remaining() // 60)) + "분", flush=True)
                    last_announcement = time.monotonic()
            if pending and echo:
                print(pending.decode("utf-8", errors="replace"), flush=True)
    finally:
        selector.close()
        if process.stdout:
            process.stdout.close()
        _terminate_group(process)
    return {"returncode": process.returncode, "timed_out": timed_out,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "log_path": str(log_path)}


def worker_environment(deps, package, work):
    env = os.environ.copy()
    roots = str(deps).split(os.pathsep) if deps else []
    env["PYTHONPATH"] = os.pathsep.join(str(Path(x).resolve()) for x in roots + [str(package)] if x)
    env["PYTHONNOUSERSITE"] = "1"
    env["MPLCONFIGDIR"] = str(Path(work) / "matplotlib_cache")
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["TF_CPP_MIN_LOG_LEVEL"] = "2"
    return env
