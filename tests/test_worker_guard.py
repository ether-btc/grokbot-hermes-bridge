from __future__ import annotations

import unittest
from pathlib import Path

from hermes_gateway.worker_guard import decide

WORKER = {"HERMES_GROK_WORKER": "1"}
HOME = Path.home()


class WorkerGuardTests(unittest.TestCase):
    def test_unset_env_does_not_block(self) -> None:
        self.assertIsNone(decide("terminal", {"command": "systemctl restart demo"}, {}))

    def test_service_restart_blocked_and_status_allowed(self) -> None:
        blocked = decide("terminal", {"command": "systemctl restart demo"}, WORKER)
        self.assertEqual(blocked["action"], "block")
        self.assertIsNone(decide("terminal", {"command": "systemctl status demo"}, WORKER))

    def test_dev_commands_allowed(self) -> None:
        for command in ("pytest -q", "omp", "mcode", "opencode", "freehand-boxed", "git status"):
            self.assertIsNone(decide("terminal", {"command": command}, WORKER), command)

    def test_trading_messaging_and_secrets_blocked(self) -> None:
        for command in (
            "curl https://api.telegram.org/bot",
            "gopass show demo",
            "bankr balance",
            "git push --force origin main",
            "crontab -e",
        ):
            self.assertEqual(decide("terminal", {"command": command}, WORKER)["action"], "block", command)
        self.assertIsNone(decide("terminal", {"command": "crontab -l"}, WORKER))

    def test_file_paths(self) -> None:
        outside = decide("write_file", {"path": str(HOME / ".ssh" / "authorized_keys")}, WORKER)
        inside = decide("write_file", {"path": str(HOME / "projects" / "grok-offload" / "note.txt")}, WORKER)
        self.assertEqual(outside["action"], "block")
        self.assertIsNone(inside)

    def test_unknown_tool_and_broken_quote_blocked(self) -> None:
        self.assertEqual(decide("definitely_not_a_tool", {}, WORKER)["action"], "block")
        self.assertEqual(decide("terminal", {"command": 'echo "unterminated'}, WORKER)["action"], "block")
