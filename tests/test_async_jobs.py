from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from starlette.testclient import TestClient

from hermes_gateway.agent import HermesAgent, HermesResult
from hermes_gateway.jobs import JobStore, result_dict
from hermes_gateway.mcp.config import load_config
from hermes_gateway.mcp.gateway import build_app
from hermes_gateway.mcp.oauth import HermesOAuthProvider
from hermes_gateway.mcp.server import _TOOL_NAMES, build_hermes_server

OWNER_CODE = "this-is-a-test-owner-code-with-more-than-32-chars"  # pragma: allowlist secret
_JOB_ENV_KEYS = ("HERMES_AGENT_JOB_TIMEOUT_SECONDS", "HERMES_AGENT_JOB_TTL_SECONDS")


def _config(tmp: str | None = None):
    env = {
        "HERMES_BRIDGE_SECRET": OWNER_CODE,
        "HERMES_BRIDGE_PUBLIC_BASE_URL": "https://mcp.example.com",
    }
    if tmp is not None:
        env["HERMES_BRIDGE_OAUTH_CLIENTS_FILE"] = str(Path(tmp) / "clients.json")
    return load_config(environ=env)


class FakeAgent:
    def __init__(
        self,
        *,
        gate: asyncio.Event | None = None,
        answer: str = "worker-answer",
        session_id: str | None = "abcdefghijklmnop",
        ok: bool = True,
        error: str | None = None,
        raises: BaseException | None = None,
        delay: float = 0.0,
    ) -> None:
        self.gate = gate
        self.entered = asyncio.Event()
        self.answer = answer
        self.session_id = session_id
        self.ok = ok
        self.error = error
        self.raises = raises
        self.delay = delay
        self.work_calls: list[dict] = []
        self.ask_calls: list[dict] = []

    async def work_async(self, question, context=None, session_id=None, model=None, timeout_seconds=None):
        self.work_calls.append({
            "question": question,
            "context": context,
            "session_id": session_id,
            "model": model,
            "timeout_seconds": timeout_seconds,
        })
        self.entered.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.raises is not None:
            raise self.raises
        return HermesResult(
            self.answer,
            self.ok,
            12.3,
            error=self.error,
            truncated=False,
            session_id=self.session_id,
        )

    async def ask_async(self, question, context=None):
        self.ask_calls.append({"question": question, "context": context})
        return HermesResult("ask-answer", True, 1.0)

    async def status_async(self):
        return {"ok": True, "service": "hermes", "calls": 1, "tools": list(_TOOL_NAMES)}


def _decode_tool_result(result) -> dict:
    if isinstance(result, tuple):
        content, structured = result
        if isinstance(structured, dict) and "result" in structured:
            value = structured["result"]
            return json.loads(value) if isinstance(value, str) else value
        result = content
    if isinstance(result, list):
        item = result[0]
        text = getattr(item, "text", None)
        if text is not None:
            return json.loads(text)
    if isinstance(result, dict):
        if "result" in result and isinstance(result["result"], str):
            return json.loads(result["result"])
        return result
    raise AssertionError(f"unexpected tool result: {result!r}")


async def _call(server, name: str, arguments: dict) -> dict:
    return _decode_tool_result(await server.call_tool(name, arguments))


async def _wait_for_status(server, job_id: str, wanted: set[str], timeout: float = 2.0) -> dict:
    deadline = time.monotonic() + timeout
    payload = None
    while time.monotonic() < deadline:
        payload = await _call(server, "hermes_agent_poll", {"job_id": job_id})
        if payload.get("status") in wanted:
            return payload
        await asyncio.sleep(0.01)
    raise AssertionError(f"job {job_id} did not reach {wanted}: {payload!r}")


class AsyncJobServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._env_backup = {key: os.environ.get(key) for key in _JOB_ENV_KEYS}
        for key in _JOB_ENV_KEYS:
            os.environ.pop(key, None)

    def tearDown(self) -> None:
        for key, value in self._env_backup.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_tools_registered_with_new_names(self) -> None:
        async def inner() -> None:
            server = build_hermes_server(_config(), agent=FakeAgent())
            tools = await server.list_tools()
            names = [tool.name for tool in tools]
            self.assertEqual(set(names), {
                "hermes_ask",
                "hermes_status",
                "hermes_agent",
                "hermes_agent_start",
                "hermes_agent_poll",
            })
            self.assertEqual(tuple(_TOOL_NAMES), (
                "hermes_ask",
                "hermes_status",
                "hermes_agent",
                "hermes_agent_start",
                "hermes_agent_poll",
            ))
        asyncio.run(inner())

    def test_start_returns_quickly_and_poll_tracks_running_then_done(self) -> None:
        async def inner() -> None:
            gate = asyncio.Event()
            agent = FakeAgent(gate=gate)
            server = build_hermes_server(_config(), agent=agent)
            started_at = time.monotonic()
            started = await _call(server, "hermes_agent_start", {"message": "do work"})
            elapsed = time.monotonic() - started_at
            self.assertLess(elapsed, 0.5)
            self.assertTrue(started["ok"])
            self.assertEqual(started["status"], "running")
            self.assertIsNone(started["error"])
            self.assertIsInstance(started["job_id"], str)
            job_id = started["job_id"]

            await asyncio.wait_for(agent.entered.wait(), timeout=1.0)
            running = await _call(server, "hermes_agent_poll", {"job_id": job_id})
            self.assertTrue(running["ok"])
            self.assertEqual(running["status"], "running")
            self.assertEqual(running["answer"], "")
            self.assertIsNone(running["session_id"])
            self.assertIsNone(running["error"])

            gate.set()
            done = await _wait_for_status(server, job_id, {"done", "error"})
            self.assertEqual(done["status"], "done")
            self.assertTrue(done["ok"])
            self.assertEqual(done["answer"], "worker-answer")
            self.assertEqual(done["session_id"], "abcdefghijklmnop")
            self.assertIsNone(done["error"])
            self.assertEqual(agent.work_calls[0]["question"], "do work")
            self.assertEqual(agent.work_calls[0]["timeout_seconds"], 600.0)
        asyncio.run(inner())

    def test_poll_when_done_includes_session_id(self) -> None:
        async def inner() -> None:
            agent = FakeAgent(session_id="session-xyz")
            server = build_hermes_server(_config(), agent=agent)
            started = await _call(server, "hermes_agent_start", {"message": "hi", "session_id": "session-xyz"})
            done = await _wait_for_status(server, started["job_id"], {"done", "error"})
            self.assertEqual(done["status"], "done")
            self.assertEqual(done["session_id"], "session-xyz")
            self.assertEqual(agent.work_calls[0]["session_id"], "session-xyz")
        asyncio.run(inner())

    def test_invalid_and_unknown_job_id(self) -> None:
        async def inner() -> None:
            server = build_hermes_server(_config(), agent=FakeAgent())
            for job_id in ("nope", "", "invalid/job/id"):
                result = await _call(server, "hermes_agent_poll", {"job_id": job_id})
                self.assertEqual(result, {
                    "ok": False,
                    "job_id": job_id,
                    "status": "error",
                    "answer": "",
                    "session_id": None,
                    "error": "job_not_found",
                    "elapsed_ms": 0,
                    "truncated": False,
                })
        asyncio.run(inner())

    def test_model_not_allowed_does_not_start_job(self) -> None:
        async def inner() -> None:
            agent = FakeAgent()
            server = build_hermes_server(_config(), agent=agent)
            result = await _call(server, "hermes_agent_start", {"message": "hi", "model": "bad/model"})
            self.assertEqual(result, {
                "ok": False,
                "job_id": None,
                "status": "error",
                "error": "model_not_allowed",
            })
            self.assertEqual(agent.work_calls, [])
            for model in ("xai-oauth/grok-4.7", "xaiOauth/grok-4.7", None):
                started = await _call(server, "hermes_agent_start", {"message": "hi", "model": model})
                self.assertTrue(started["ok"], model)
                await _wait_for_status(server, started["job_id"], {"done", "error"})
        asyncio.run(inner())

    def test_worker_failure_becomes_error_status(self) -> None:
        async def inner() -> None:
            server = build_hermes_server(
                _config(),
                agent=FakeAgent(ok=False, error="agent_exit_2", session_id=None),
            )
            started = await _call(server, "hermes_agent_start", {"message": "fail"})
            result = await _wait_for_status(server, started["job_id"], {"done", "error"})
            self.assertEqual(result["status"], "error")
            self.assertFalse(result["ok"])
            self.assertEqual(result["error"], "agent_exit_2")
        asyncio.run(inner())

    def test_worker_exception_and_timeout_become_error_status(self) -> None:
        async def inner() -> None:
            for exc, code in (
                (asyncio.TimeoutError(), "timeout"),
                (RuntimeError("boom"), "internal_error"),
            ):
                server = build_hermes_server(_config(), agent=FakeAgent(raises=exc))
                started = await _call(server, "hermes_agent_start", {"message": "fail"})
                result = await _wait_for_status(server, started["job_id"], {"done", "error"})
                self.assertEqual(result["status"], "error")
                self.assertFalse(result["ok"])
                self.assertEqual(result["error"], code)
        asyncio.run(inner())

    def test_poll_redacts_secret_from_answer_and_error(self) -> None:
        async def inner() -> None:
            agent = FakeAgent(
                answer=f"leaked secret {OWNER_CODE} here",
                ok=False,
                error=f"failed with {OWNER_CODE}",
                session_id="session-1",
            )
            server = build_hermes_server(_config(), agent=agent)
            started = await _call(server, "hermes_agent_start", {"message": "hi"})
            result = await _wait_for_status(server, started["job_id"], {"done", "error"})
            self.assertNotIn(OWNER_CODE, result["answer"])
            self.assertNotIn(OWNER_CODE, result["error"])
            self.assertIn("<redacted>", result["answer"])
            self.assertIn("<redacted>", result["error"])
        asyncio.run(inner())

    def test_poll_rejects_missing_auth_for_new_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _config(tmp)
            provider = HermesOAuthProvider(cfg)
            server = build_hermes_server(cfg, agent=FakeAgent(), auth_provider=provider)
            app = build_app(cfg, server=server)
            calls = (
                ("hermes_agent_start", {"message": "hi"}),
                ("hermes_agent_poll", {"job_id": "anything"}),
            )
            with TestClient(app, base_url="http://localhost") as client:
                for index, (tool, arguments) in enumerate(calls):
                    response = client.post(
                        "/mcp",
                        headers={"content-type": "application/json"},
                        json={
                            "jsonrpc": "2.0",
                            "id": index + 1,
                            "method": "tools/call",
                            "params": {"name": tool, "arguments": arguments},
                        },
                    )
                    self.assertEqual(response.status_code, 401, tool)
                    self.assertEqual(response.json()["error"], "Unauthorized")

    def test_existing_tools_unchanged(self) -> None:
        async def inner() -> None:
            agent = FakeAgent()
            server = build_hermes_server(_config(), agent=agent)

            asked = await _call(server, "hermes_ask", {"question": "hello"})
            self.assertEqual(asked, {
                "answer": "ask-answer",
                "ok": True,
                "error": None,
                "elapsed_ms": 1.0,
                "truncated": False,
            })
            self.assertEqual(
                agent.ask_calls[0]["question"],
                "@@model:gpt-6.1-sol\nhello",
            )

            status = await _call(server, "hermes_status", {})
            self.assertTrue(status["ok"])
            self.assertEqual(status["tools"], list(_TOOL_NAMES))

            worked = await _call(server, "hermes_agent", {"message": "task"})
            self.assertEqual(worked, {
                "ok": True,
                "answer": "worker-answer",
                "session_id": "abcdefghijklmnop",
                "error": None,
                "elapsed_ms": 12.3,
                "truncated": False,
            })
            self.assertIsNone(agent.work_calls[0]["timeout_seconds"])
        asyncio.run(inner())

    def test_ttl_cleanup(self) -> None:
        async def inner() -> None:
            os.environ["HERMES_AGENT_JOB_TTL_SECONDS"] = "0.05"
            server = build_hermes_server(_config(), agent=FakeAgent(answer="done"))
            started = await _call(server, "hermes_agent_start", {"message": "hi"})
            await _wait_for_status(server, started["job_id"], {"done", "error"})
            await asyncio.sleep(0.1)
            result = await _call(server, "hermes_agent_poll", {"job_id": started["job_id"]})
            self.assertEqual(result["status"], "error")
            self.assertEqual(result["error"], "job_not_found")
        asyncio.run(inner())

    def test_app_lifespan_shuts_down_job_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _config(tmp)
            provider = HermesOAuthProvider(cfg)
            server = build_hermes_server(cfg, agent=FakeAgent(), auth_provider=provider)
            app = build_app(cfg, server=server)
            job_store = server._hermes_job_store
            self.assertFalse(job_store._closed)
            with TestClient(app, base_url="http://localhost"):
                self.assertFalse(job_store._closed)
            self.assertTrue(job_store._closed)


class JobStoreTests(unittest.TestCase):
    def test_finished_ok_false_is_error_and_timeout_passed_as_keyword(self) -> None:
        async def inner() -> None:
            captured = {}

            async def factory(timeout_seconds):
                captured["timeout_seconds"] = timeout_seconds
                return result_dict(ok=False, error="worker_failed")

            store = JobStore(timeout_seconds=42.0)
            job_id = store.start(factory)
            self.assertIsInstance(job_id, str)
            deadline = time.monotonic() + 1.0
            job = store.get(job_id)
            while job is not None and job.status == "running" and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
                job = store.get(job_id)
            self.assertIsNotNone(job)
            self.assertEqual(captured["timeout_seconds"], 42.0)
            self.assertEqual(job.status, "error")
            self.assertFalse(job.result["ok"])
            self.assertEqual(job.result["error"], "worker_failed")
            await store.shutdown()
        asyncio.run(inner())

    def test_factory_without_timeout_param_uses_outer_timeout(self) -> None:
        async def inner() -> None:
            async def slow():
                await asyncio.sleep(5)
                return result_dict(ok=True)

            store = JobStore(timeout_seconds=0.02)
            job_id = store.start(slow)
            deadline = time.monotonic() + 1.0
            job = store.get(job_id)
            while job is not None and job.status == "running" and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
                job = store.get(job_id)
            self.assertEqual(job.status, "error")
            self.assertEqual(job.result["error"], "timeout")
            await store.shutdown()
        asyncio.run(inner())

    def test_job_cap_returns_too_many_jobs(self) -> None:
        async def inner() -> None:
            gate = asyncio.Event()

            async def blocked(timeout_seconds=None):
                await gate.wait()
                return result_dict(ok=True)

            store = JobStore(max_jobs=2, timeout_seconds=5.0)
            first = store.start(blocked)
            second = store.start(blocked)
            self.assertIsInstance(first, str)
            self.assertIsInstance(second, str)
            rejected = store.start(blocked)
            self.assertIsInstance(rejected, dict)
            self.assertFalse(rejected["ok"])
            self.assertEqual(rejected["error"], "too_many_jobs")
            gate.set()
            await asyncio.sleep(0.02)
            await store.shutdown()
        asyncio.run(inner())

    def test_at_cap_evicts_oldest_finished_job(self) -> None:
        async def inner() -> None:
            store = JobStore(max_jobs=2, timeout_seconds=5.0, ttl_seconds=3600.0)

            async def fail(timeout_seconds=None):
                return result_dict(ok=False, error="worker_failed")

            async def succeed(timeout_seconds=None):
                return result_dict(ok=True, answer="done")

            async def wait_finished(job_id: str):
                deadline = time.monotonic() + 1.0
                job = store.get(job_id)
                while job is not None and job.status == "running" and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                    job = store.get(job_id)
                self.assertIsNotNone(job)
                self.assertIn(job.status, ("done", "error"))
                return job

            oldest = store.start(fail)
            self.assertIsInstance(oldest, str)
            oldest_job = await wait_finished(oldest)
            self.assertEqual(oldest_job.status, "error")

            newer = store.start(succeed)
            self.assertIsInstance(newer, str)
            newer_job = await wait_finished(newer)
            self.assertEqual(newer_job.status, "done")
            self.assertGreater(newer_job.finished, oldest_job.finished)
            self.assertEqual(len(store._jobs), store.max_jobs)

            started = store.start(succeed)
            self.assertIsInstance(started, str)
            self.assertIsNone(store.get(oldest))
            self.assertIsNotNone(store.get(newer))
            self.assertLessEqual(len(store._jobs), store.max_jobs)
            await store.shutdown()

        asyncio.run(inner())

    def test_at_cap_all_running_returns_too_many_jobs(self) -> None:
        async def inner() -> None:
            gate = asyncio.Event()

            async def blocked(timeout_seconds=None):
                await gate.wait()
                return result_dict(ok=True)

            store = JobStore(max_jobs=2, timeout_seconds=5.0)
            first = store.start(blocked)
            second = store.start(blocked)
            self.assertIsInstance(first, str)
            self.assertIsInstance(second, str)
            self.assertEqual(len(store._jobs), store.max_jobs)
            rejected = store.start(blocked)
            self.assertIsInstance(rejected, dict)
            self.assertFalse(rejected["ok"])
            self.assertEqual(rejected["error"], "too_many_jobs")
            self.assertEqual(len(store._jobs), store.max_jobs)
            gate.set()
            await store.shutdown()

        asyncio.run(inner())

    def test_ttl_purges_finished_jobs_only(self) -> None:
        async def inner() -> None:
            store = JobStore(ttl_seconds=0.02, timeout_seconds=5.0)

            async def quick(timeout_seconds=None):
                return result_dict(ok=True, answer="done")

            job_id = store.start(quick)
            deadline = time.monotonic() + 1.0
            job = store.get(job_id)
            while job is not None and job.status == "running" and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
                job = store.get(job_id)
            self.assertEqual(job.status, "done")
            await asyncio.sleep(0.05)
            self.assertIsNone(store.get(job_id))
            await store.shutdown()
        asyncio.run(inner())


class AgentAsyncTimeoutTests(unittest.TestCase):
    def test_work_async_timeout_seconds_clamped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "hermes"
            binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(binary, 0o700)
            home = root / "home"
            home.mkdir()
            agent = HermesAgent(
                hermes_bin=str(binary),
                hermes_home=str(home),
                ask_timeout_seconds=12,
            )
            seen: list[float] = []

            async def fake_run(argv, timeout, *, include_turns):
                seen.append(timeout)
                return b"ok\n", b"", 0

            agent._run_async = fake_run

            async def inner() -> None:
                await agent.work_async("hi")
                await agent.work_async("hi", timeout_seconds=3)
                await agent.work_async("hi", timeout_seconds=9999)

            asyncio.run(inner())
            self.assertEqual(seen, [12.0, 3.0, 1800.0])

    def test_status_payload_lists_all_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "hermes"
            binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(binary, 0o700)
            home = root / "home"
            home.mkdir()
            agent = HermesAgent(hermes_bin=str(binary), hermes_home=str(home))
            payload = agent._status_payload(True, None, [])
            self.assertEqual(payload["tools"], [
                "hermes_ask",
                "hermes_status",
                "hermes_agent",
                "hermes_agent_start",
                "hermes_agent_poll",
            ])


if __name__ == "__main__":
    unittest.main()
