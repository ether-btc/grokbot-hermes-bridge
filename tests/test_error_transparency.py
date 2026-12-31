from __future__ import annotations

import asyncio
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hermes_gateway.agent import (
    HermesAgent,
    MAX_ERROR_DETAIL_LEN,
    MAX_STDERR_BYTES,
    _clip_tail,
    _extract_stop_reason,
)

OWNER_CODE = "this-is-a-test-owner-code-with-more-than-32-chars"


def _make_agent(tmp: str, **kwargs) -> HermesAgent:
    root = Path(tmp)
    binary = root / "hermes"
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(binary, 0o700)
    home = root / "home"
    home.mkdir()
    return HermesAgent(hermes_bin=str(binary), hermes_home=str(home), **kwargs)


class _FakeStream:
    def __init__(self, data: bytes) -> None:
        self._buf = data

    async def read(self, size: int) -> bytes:
        if not self._buf:
            return b""
        chunk, self._buf = self._buf[:size], self._buf[size:]
        return chunk


class _FakeProc:
    def __init__(self, stdout: bytes = b"", stderr: bytes = b"", rc: int = 0) -> None:
        self.stdout = _FakeStream(stdout)
        self.stderr = _FakeStream(stderr)
        self.returncode = None
        self.pid = 99999
        self._rc = rc

    async def wait(self) -> int:
        self.returncode = self._rc
        return self._rc


class ErrorTransparencyTests(unittest.TestCase):
    def test_work_async_nonzero_preserves_partial_answer_and_session_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = _make_agent(tmp)

            async def fake_run(argv, timeout, *, include_turns):
                return b"partial answer\n@@session:session-abc12345\n", b"", 1

            agent._run_async = fake_run
            result = asyncio.run(agent.work_async("hello"))
            self.assertFalse(result.ok)
            self.assertEqual(result.answer, "partial answer")
            self.assertEqual(result.session_id, "session-abc12345")
            self.assertEqual(result.error, "agent_exit_1")

    def test_work_async_nonzero_extracts_stop_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = _make_agent(tmp)

            async def fake_run(argv, timeout, *, include_turns):
                return (
                    b"partial answer\n@@session:session-abc12345\n",
                    b"Turn ended: reason=max_iterations_reached(12/12) model=grok-4.7\n",
                    1,
                )

            agent._run_async = fake_run
            result = asyncio.run(agent.work_async("hello"))
            self.assertFalse(result.ok)
            self.assertEqual(result.answer, "partial answer")
            self.assertEqual(result.session_id, "session-abc12345")
            self.assertEqual(result.error, "agent_exit_1: max_iterations_reached(12/12)")

    def test_work_async_nonzero_falls_back_to_redacted_stderr_tail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = _make_agent(tmp, redact_secrets=(OWNER_CODE,))

            async def fake_run(argv, timeout, *, include_turns):
                return (
                    b"partial answer\n@@session:session-abc12345\n",
                    f"warning: failed with {OWNER_CODE} and Bearer tok123\n".encode(),
                    2,
                )

            agent._run_async = fake_run
            result = asyncio.run(agent.work_async("hello"))
            self.assertFalse(result.ok)
            self.assertEqual(result.answer, "partial answer")
            self.assertEqual(result.session_id, "session-abc12345")
            self.assertTrue(result.error.startswith("agent_exit_2: "))
            self.assertIn("warning: failed with", result.error)
            self.assertIn("<redacted>", result.error)
            self.assertNotIn(OWNER_CODE, result.error)
            self.assertNotIn("tok123", result.error)

    def test_ask_async_nonzero_preserves_partial_answer_and_stop_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = _make_agent(tmp, redact_secrets=(OWNER_CODE,))

            async def fake_run(argv, timeout, *, include_turns):
                return (
                    f"partial ask with {OWNER_CODE}\n".encode(),
                    b"Turn ended: reason=budget_exhausted model=x\n",
                    2,
                )

            agent._run_async = fake_run
            result = asyncio.run(agent.ask_async("hello"))
            self.assertFalse(result.ok)
            self.assertNotIn(OWNER_CODE, result.answer)
            self.assertIn("<redacted>", result.answer)
            self.assertEqual(result.error, "agent_exit_2: budget_exhausted")

    def test_sync_ask_nonzero_preserves_partial_answer(self) -> None:
        def fake_runner(*args, **kwargs):
            return subprocess.CompletedProcess(
                args[0], 2,
                stdout="partial sync answer\n",
                stderr="reason=max_iterations_reached(2/2)\n",
            )

        with tempfile.TemporaryDirectory() as tmp:
            agent = _make_agent(tmp, runner=fake_runner)
            result = agent.ask("hello")
            self.assertFalse(result.ok)
            self.assertEqual(result.answer, "partial sync answer")
            self.assertEqual(result.error, "agent_exit_2: max_iterations_reached(2/2)")

    def test_collect_keeps_only_last_4kb_of_stderr(self) -> None:
        self.assertEqual(MAX_STDERR_BYTES, 4096)
        stderr = b"HEAD_MARKER" + b"A" * 6000 + b"TAIL_MARKER"
        proc = _FakeProc(stdout=b"out\n", stderr=stderr, rc=1)

        async def inner():
            return await HermesAgent._collect(proc)

        stdout, stderr_tail, rc = asyncio.run(inner())
        self.assertEqual(stdout, b"out\n")
        self.assertEqual(rc, 1)
        self.assertEqual(len(stderr_tail), MAX_STDERR_BYTES)
        self.assertTrue(stderr_tail.endswith(b"TAIL_MARKER"))
        self.assertNotIn(b"HEAD_MARKER", stderr_tail)

    def test_work_async_end_to_end_bounded_redacted_stderr(self) -> None:
        captured = {}

        async def fake_spawner(*argv, **kwargs):
            captured.update(kwargs)
            return fake_proc

        with tempfile.TemporaryDirectory() as tmp:
            raw_stderr = (
                b"HEAD_SHOULD_BE_DROPPED " + OWNER_CODE.encode() + b" " + b"A" * 6000
                + b" " + OWNER_CODE.encode() + b" Bearer tok123 TAIL_MARKER"
            )
            fake_proc = _FakeProc(
                stdout=b"partial answer\n@@session:session-abc12345\n",
                stderr=raw_stderr,
                rc=1,
            )
            agent = _make_agent(
                tmp, spawner=fake_spawner, redact_secrets=(OWNER_CODE,), max_turns=1
            )
            result = asyncio.run(agent.work_async("hello"))
            self.assertIs(captured["stderr"], asyncio.subprocess.PIPE)
            self.assertFalse(result.ok)
            self.assertEqual(result.answer, "partial answer")
            self.assertEqual(result.session_id, "session-abc12345")
            self.assertTrue(result.error.startswith("agent_exit_1: "))
            self.assertIn("TAIL_MARKER", result.error)
            self.assertNotIn("HEAD_SHOULD_BE_DROPPED", result.error)
            self.assertIn("<redacted>", result.error)
            self.assertNotIn(OWNER_CODE, result.error)
            self.assertNotIn("tok123", result.error)
            self.assertLessEqual(len(result.error), len("agent_exit_1: ") + MAX_ERROR_DETAIL_LEN)

    def test_work_async_nonzero_falls_back_to_agent_log_tail_stop_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = _make_agent(tmp)
            log_path = Path(tmp) / "agent.log"
            session_id = "local-sess123"
            log_path.write_text(
                "2026-12-30 09:00:00,000 INFO [local-sess123] agent.conversation_loop: "
                "Turn ended: reason=old_reason model=grok-4.7 session=local-sess123\n"
                + ("x" * 70000)
                + "\n2026-12-31 10:08:56,807 INFO [local-sess123] agent.conversation_loop: "
                "Turn ended: reason=max_iterations_reached(24/24) model=grok-4.7 "
                "api_calls=24/24 session=local-sess123\n",
                encoding="utf-8",
            )

            async def fake_run(argv, timeout, *, include_turns):
                return (
                    f"partial answer\n@@session:{session_id}\n".encode(),
                    b"",
                    1,
                )

            agent._run_async = fake_run
            with patch.dict(os.environ, {"HERMES_AGENT_LOG_PATH": str(log_path)}):
                result = asyncio.run(agent.work_async("hello"))
            self.assertFalse(result.ok)
            self.assertEqual(result.session_id, session_id)
            self.assertEqual(result.error, "agent_exit_1: max_iterations_reached(24/24)")

    def test_work_async_nonzero_missing_log_file_falls_back_to_base_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = _make_agent(tmp)
            missing = Path(tmp) / "does-not-exist" / "agent.log"

            async def fake_run(argv, timeout, *, include_turns):
                return (
                    b"partial answer\n@@session:local-missinglog\n",
                    b"",
                    1,
                )

            agent._run_async = fake_run
            with patch.dict(os.environ, {"HERMES_AGENT_LOG_PATH": str(missing)}):
                result = asyncio.run(agent.work_async("hello"))
            self.assertFalse(result.ok)
            self.assertEqual(result.session_id, "local-missinglog")
            self.assertEqual(result.error, "agent_exit_1")

    def test_work_async_nonzero_log_stop_reason_is_redacted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = _make_agent(tmp, redact_secrets=(OWNER_CODE,))
            log_path = Path(tmp) / "agent.log"
            session_id = "local-redact1"
            log_path.write_text(
                "2026-12-31 10:08:56,807 INFO [local-redact1] agent.conversation_loop: "
                f"Turn ended: reason=stop_with_{OWNER_CODE} model=grok-4.7 "
                "session=local-redact1\n",
                encoding="utf-8",
            )

            async def fake_run(argv, timeout, *, include_turns):
                return (
                    f"partial answer\n@@session:{session_id}\n".encode(),
                    b"",
                    1,
                )

            agent._run_async = fake_run
            with patch.dict(os.environ, {"HERMES_AGENT_LOG_PATH": str(log_path)}):
                result = asyncio.run(agent.work_async("hello"))
            self.assertFalse(result.ok)
            self.assertTrue(result.error.startswith("agent_exit_1: stop_with_"))
            self.assertIn("<redacted>", result.error)
            self.assertNotIn(OWNER_CODE, result.error)

    def test_extract_stop_reason_variants(self) -> None:
        self.assertEqual(
            _extract_stop_reason("Turn ended: reason=max_iterations_reached(12/12) model=x"),
            "max_iterations_reached(12/12)",
        )
        self.assertEqual(_extract_stop_reason("turn_exit_reason=budget_exhausted"), "budget_exhausted")
        self.assertEqual(_extract_stop_reason("plain stderr without a reason"), None)
        self.assertIsNone(_extract_stop_reason("reason=unknown"))
        self.assertEqual(len(_clip_tail("word " * 200, 40)), 40)


if __name__ == "__main__":
    unittest.main()
