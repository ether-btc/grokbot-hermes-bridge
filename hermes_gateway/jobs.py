"""In-memory registry for background hermes_agent runs.

The store keeps a strong reference to every running task. Finished jobs stay
until HERMES_AGENT_JOB_TTL_SECONDS (default 3600). At most 32 jobs are stored
at once. A start at that cap evicts the oldest finished job (status done or
error; smallest finished time, then smallest created time) and starts the new
job. too_many_jobs is returned only when every stored job is still running.
A closed store returns cancelled and starts nothing.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import secrets
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional, Union

TIMEOUT_ENV = "HERMES_AGENT_JOB_TIMEOUT_SECONDS"
TTL_ENV = "HERMES_AGENT_JOB_TTL_SECONDS"
DEFAULT_TIMEOUT_SECONDS = 600.0
DEFAULT_TTL_SECONDS = 3600.0
MAX_JOBS = 32

RESULT_FIELDS = ("ok", "answer", "session_id", "error", "elapsed_ms", "truncated")

CoroFactory = Callable[..., Union[Awaitable[Any], Any]]


def _positive_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if value <= 0:
        return default
    return value


def result_dict(
    *,
    ok: bool,
    answer: str = "",
    session_id: Optional[str] = None,
    error: Optional[str] = None,
    elapsed_ms: float = 0.0,
    truncated: bool = False,
) -> dict:
    return {
        "ok": ok,
        "answer": answer,
        "session_id": session_id,
        "error": error,
        "elapsed_ms": elapsed_ms,
        "truncated": truncated,
    }


def _coerce_result(value: Any, elapsed_ms: float) -> dict:
    if isinstance(value, dict):
        source: Any = value
    else:
        source = {name: getattr(value, name) for name in RESULT_FIELDS if hasattr(value, name)}
        if "ok" not in source:
            return result_dict(ok=False, error="internal_error", elapsed_ms=elapsed_ms)

    answer = source.get("answer", "")
    if not isinstance(answer, str):
        answer = "" if answer is None else str(answer)
    error = source.get("error")
    if error is not None and not isinstance(error, str):
        error = "internal_error"
    session_id = source.get("session_id")
    if session_id is not None and not isinstance(session_id, str):
        session_id = None
    raw_elapsed = source.get("elapsed_ms")
    if not isinstance(raw_elapsed, (int, float)):
        raw_elapsed = elapsed_ms
    return result_dict(
        ok=bool(source.get("ok", False)),
        answer=answer,
        session_id=session_id,
        error=error,
        elapsed_ms=float(raw_elapsed),
        truncated=bool(source.get("truncated", False)),
    )


def _timeout_param(factory: Callable[..., Any]) -> Optional[str]:
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        return None
    for name in ("timeout_seconds", "timeout"):
        param = signature.parameters.get(name)
        if param is None:
            continue
        if param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return name
    for param in signature.parameters.values():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return "timeout_seconds"
    return None


@dataclass
class Job:
    """Public job record. ``task`` is the strong reference, not part of the result."""

    job_id: str
    status: str
    result: Optional[dict]
    created: float
    finished: Optional[float]
    task: Optional[asyncio.Task] = None


class JobStore:
    """Track running hermes_agent work until it finishes or the TTL passes."""

    def __init__(
        self,
        *,
        max_jobs: int = MAX_JOBS,
        timeout_seconds: Optional[float] = None,
        ttl_seconds: Optional[float] = None,
    ) -> None:
        self.max_jobs = max_jobs
        self.timeout_seconds = (
            _positive_env(TIMEOUT_ENV, DEFAULT_TIMEOUT_SECONDS)
            if timeout_seconds is None else timeout_seconds
        )
        self.ttl_seconds = (
            _positive_env(TTL_ENV, DEFAULT_TTL_SECONDS)
            if ttl_seconds is None else ttl_seconds
        )
        self._jobs: dict[str, Job] = {}
        self._tasks: set[asyncio.Task] = set()
        self._closed = False

    def start(self, coro_factory: CoroFactory) -> Union[str, dict]:
        """Start ``coro_factory`` in the background.

        Returns the job id. A closed store returns ``cancelled`` and starts
        nothing. When the store is at its cap, the oldest finished job is
        evicted first: status ``done`` or ``error``, smallest ``finished``,
        then smallest ``created``. ``too_many_jobs`` is returned only when
        every stored job is still running.
        """
        self._purge()
        if self._closed:
            return result_dict(ok=False, error="cancelled")
        while len(self._jobs) >= self.max_jobs:
            if not self._evict_oldest_finished():
                return result_dict(ok=False, error="too_many_jobs")

        job_id = secrets.token_urlsafe()
        while job_id in self._jobs:
            job_id = secrets.token_urlsafe()
        job = Job(
            job_id=job_id,
            status="running",
            result=None,
            created=time.monotonic(),
            finished=None,
        )
        task = asyncio.create_task(self._run(job, coro_factory), name=f"hermes-job-{job_id}")
        job.task = task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        self._jobs[job_id] = job
        return job_id

    def get(self, job_id: str) -> Optional[Job]:
        """Return the job, or None if it is unknown or past its TTL."""
        self._purge()
        return self._jobs.get(job_id)

    async def shutdown(self) -> None:
        """Cancel running tasks and wait until those cancellations finish."""
        self._closed = True
        running = [job.task for job in self._jobs.values() if job.task is not None and not job.task.done()]
        for task in running:
            task.cancel()
        for task in running:
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

    def _purge(self) -> None:
        if self.ttl_seconds < 0:
            return
        now = time.monotonic()
        stale = [
            job_id
            for job_id, job in self._jobs.items()
            if job.finished is not None and (now - job.finished) >= self.ttl_seconds
        ]
        for job_id in stale:
            self._jobs.pop(job_id, None)

    def _evict_oldest_finished(self) -> bool:
        """Drop the oldest done or error job. Return False if none exist."""
        candidates = [
            job
            for job in self._jobs.values()
            if job.status in ("done", "error") and job.finished is not None
        ]
        if not candidates:
            return False
        oldest = min(candidates, key=lambda job: (job.finished, job.created))
        self._jobs.pop(oldest.job_id, None)
        return True

    async def _run(self, job: Job, coro_factory: CoroFactory) -> None:
        try:
            param = _timeout_param(coro_factory)
            if param is not None:
                outcome = coro_factory(**{param: self.timeout_seconds})
                if inspect.isawaitable(outcome):
                    outcome = await outcome
            else:
                outcome = await asyncio.wait_for(self._invoke(coro_factory), self.timeout_seconds)
            elapsed_ms = (time.monotonic() - job.created) * 1000.0
            job.result = _coerce_result(outcome, elapsed_ms)
            job.status = "done" if job.result.get("ok") else "error"
            job.finished = time.monotonic()
        except asyncio.CancelledError:
            self._fail(job, "cancelled")
            raise
        except TimeoutError:
            self._fail(job, "timeout")
        except Exception:
            self._fail(job, "internal_error")

    async def _invoke(self, coro_factory: CoroFactory) -> Any:
        outcome = coro_factory()
        if inspect.isawaitable(outcome):
            return await outcome
        return outcome

    def _fail(self, job: Job, code: str) -> None:
        elapsed_ms = (time.monotonic() - job.created) * 1000.0
        job.status = "error"
        job.result = result_dict(ok=False, error=code, elapsed_ms=elapsed_ms)
        job.finished = time.monotonic()
