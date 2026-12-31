from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from pathlib import Path

from hermes_gateway.agent import HermesAgent, HermesResult, HermesUnavailableError
from hermes_gateway.mcp.config import load_config
from hermes_gateway.mcp.gateway import build_app
from hermes_gateway.mcp.oauth import HermesOAuthProvider
from hermes_gateway.mcp.server import build_hermes_server


OWNER_CODE = "this-is-a-test-owner-code-with-more-than-32-chars"


class GatewayConfigTests(unittest.TestCase):
    def test_ready_requires_secret_and_https_base_url(self) -> None:
        self.assertFalse(load_config(environ={}).ready)
        self.assertFalse(load_config(environ={"HERMES_BRIDGE_SECRET": OWNER_CODE}).ready)
        cfg = load_config(
            environ={
                "HERMES_BRIDGE_SECRET": OWNER_CODE,
                "HERMES_BRIDGE_PUBLIC_BASE_URL": "https://mcp.example.com",
            }
        )
        self.assertTrue(cfg.ready)

    def test_placeholders_and_http_fail_closed(self) -> None:
        cfg = load_config(
            environ={
                "HERMES_BRIDGE_SECRET": "hermes-bridge-secret",  # pragma: allowlist secret
                "HERMES_BRIDGE_PUBLIC_BASE_URL": "http://mcp.example.com",
            }
        )
        self.assertFalse(cfg.ready)

    def test_owner_code_is_not_a_bearer_token(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(
                environ={
                    "HERMES_BRIDGE_SECRET": OWNER_CODE,
                    "HERMES_BRIDGE_PUBLIC_BASE_URL": "https://mcp.example.com",
                    "HERMES_BRIDGE_OAUTH_CLIENTS_FILE": str(Path(tmp) / "clients.json"),
                }
            )
            provider = HermesOAuthProvider(cfg)
            self.assertIsNone(asyncio.run(provider.load_access_token(OWNER_CODE)))

    def test_server_and_hardened_app_build_with_current_mcp_sdk(self) -> None:
        class FakeAgent:
            async def ask_async(self, question: str, context: str | None = None) -> HermesResult:
                return HermesResult("example", True, 1.0)

            async def status_async(self) -> dict[str, object]:
                return {"ok": True}

        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_config(
                environ={
                    "HERMES_BRIDGE_SECRET": OWNER_CODE,
                    "HERMES_BRIDGE_PUBLIC_BASE_URL": "https://mcp.example.com",
                    "HERMES_BRIDGE_OAUTH_CLIENTS_FILE": str(Path(tmp) / "clients.json"),
                }
            )
            provider = HermesOAuthProvider(cfg)
            server = build_hermes_server(cfg, agent=FakeAgent(), auth_provider=provider)
            app = build_app(cfg, server=server)
            self.assertTrue(callable(app))


class HermesAdapterTests(unittest.TestCase):
    def test_binary_and_home_are_fail_closed(self) -> None:
        with self.assertRaises(HermesUnavailableError):
            HermesAgent(hermes_bin="relative/hermes", hermes_home="relative/home")

    def test_question_is_one_bounded_argv_item(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "hermes"
            binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(binary, 0o700)
            home = root / "home"
            home.mkdir()
            agent = HermesAgent(hermes_bin=str(binary), hermes_home=str(home))
            argv = agent._ask_argv("hello --version; still data")
            self.assertEqual(argv[0], str(binary))
            self.assertEqual(len(argv), 2)
            self.assertEqual(argv[1], "--oneshot=hello --version; still data")

    def test_refused_session_is_not_reported_as_a_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "hermes"
            binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(binary, 0o700)
            home = root / "home"
            home.mkdir()
            agent = HermesAgent(hermes_bin=str(binary), hermes_home=str(home))

            async def fake_run(argv, timeout, *, include_turns):
                return b"@@error:session_not_allowed\n", b"", 2

            agent._run_async = fake_run
            result = asyncio.run(agent.work_async("hello", session_id="abcdefghijklmnop"))
            self.assertFalse(result.ok)
            self.assertEqual(result.error, "session_not_allowed")
            self.assertNotIn("session_id", result.to_dict())

    def test_allowed_model_lands_in_work_argv_before_dashes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "hermes"
            binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(binary, 0o700)
            home = root / "home"
            home.mkdir()
            agent = HermesAgent(hermes_bin=str(binary), hermes_home=str(home))
            argv = agent._work_argv("do it", model="xai-oauth/grok-4.7")
            self.assertIn("--model", argv)
            idx_model = argv.index("--model")
            idx_dash = argv.index("--")
            self.assertLess(idx_model, idx_dash)
            self.assertEqual(argv[idx_model + 1], "xai-oauth/grok-4.7")

    def test_unknown_model_returns_error_without_spawning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "hermes"
            binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(binary, 0o700)
            home = root / "home"
            home.mkdir()
            agent = HermesAgent(hermes_bin=str(binary), hermes_home=str(home))

            called = {"value": False}

            async def fake_run(argv, timeout, *, include_turns):
                called["value"] = True
                return b"", b"", 0

            agent._run_async = fake_run
            result = asyncio.run(agent.work_async("hello", model="nope"))
            self.assertFalse(result.ok)
            self.assertEqual(result.error, "model_not_allowed")
            self.assertFalse(called["value"])

    def test_parse_work_output_model_error(self) -> None:
        answer, session_id, error = HermesAgent._parse_work_output("@@error:model\n")
        self.assertEqual(answer, "")
        self.assertIsNone(session_id)
        self.assertEqual(error, "model_not_allowed")


if __name__ == "__main__":
    unittest.main()
