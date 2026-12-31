from __future__ import annotations

import importlib.machinery
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

HOME = Path.home()
BOX = HOME / ".hermes" / "bin" / "freehand-boxed"
WRAPPER = HOME / ".local" / "libexec" / "grok-bridge" / "hermes"
PROMPT = (
    "Reply pong.\n"
    f"path {HOME / 'projects'} xaiOauth/grok-4.7 (note): \"quoted\""
    " and ondo-perps"
)


class PromptPassingTests(unittest.TestCase):
    def test_question_text_is_not_treated_as_a_path(self) -> None:
        box = importlib.machinery.SourceFileLoader("freehand_boxed", str(BOX)).load_module()
        self.assertIsNone(box.argument_refusal(["-p", PROMPT]))
        self.assertIsNone(box.argument_refusal(["--prompt=" + PROMPT]))
        refused = box.argument_refusal([str(HOME / "projects" / "ondo-perps")])
        self.assertIsNotNone(refused)

    def test_worker_accepts_the_grok_model_and_drops_the_bad_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seen = root / "argv"
            fake = root / "hermes"
            fake.write_text(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$SEEN\"\n"
                "echo pong\necho 'session_id: abcdefghijklmnop' >&2\n",
                encoding="utf-8",
            )
            os.chmod(fake, 0o700)
            env = os.environ.copy()
            env["GROK_BRIDGE_HERMES_BIN"] = str(fake)
            env["SEEN"] = str(seen)
            for key in (
                "HERMES_BRIDGE_WORKER_SKILLS",
                "HERMES_BRIDGE_WORKER_MAX_TURNS",
                "HERMES_BRIDGE_WORKER_RUN_BUDGET",
            ):
                env.pop(key, None)
            good = subprocess.run(
                [str(WRAPPER), "agent", "--model", "xaiOauth/grok-4.7", "--", PROMPT],
                env=env, capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(good.returncode, 0, good.stderr)
            recorded = seen.read_text(encoding="utf-8")
            args = recorded.splitlines()
            self.assertIn("grok-4.7", args)
            self.assertIn("--provider", args)
            self.assertEqual(args[args.index("--provider") + 1], "xai-oauth")
            self.assertNotIn("-s", args)
            self.assertNotIn("cloudflare-security-audit", args)
            self.assertEqual(args[args.index("--max-turns") + 1], "24")
            self.assertEqual(args[args.index("--run-budget") + 1], "420")
            self.assertNotIn("grokbot", recorded)
            self.assertIn("@@session:abcdefghijklmnop", good.stdout)

            bad = subprocess.run(
                [str(WRAPPER), "agent", "--model", "other/nope", "--", "hi"],
                env=env, capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(bad.stdout.strip(), "@@error:model")

    def test_worker_env_config_clamps_and_validates_skills(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seen = root / "argv"
            fake = root / "hermes"
            fake.write_text(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$SEEN\"\n"
                "echo pong\n",
                encoding="utf-8",
            )
            os.chmod(fake, 0o700)
            env = os.environ.copy()
            env["GROK_BRIDGE_HERMES_BIN"] = str(fake)
            env["SEEN"] = str(seen)
            env["HERMES_BRIDGE_WORKER_MAX_TURNS"] = "999"
            env["HERMES_BRIDGE_WORKER_RUN_BUDGET"] = "1"
            env["HERMES_BRIDGE_WORKER_SKILLS"] = (
                "cloudflare-security-audit,bad/slug,second.good_1"
            )
            result = subprocess.run(
                [str(WRAPPER), "agent", "--", "hi"],
                env=env, capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            args = seen.read_text(encoding="utf-8").splitlines()
            self.assertEqual(args[args.index("--max-turns") + 1], "40")
            self.assertEqual(args[args.index("--run-budget") + 1], "30")
            skill_values = [args[i + 1] for i, item in enumerate(args) if item == "-s"]
            self.assertEqual(skill_values, ["cloudflare-security-audit", "second.good_1"])

            env["HERMES_BRIDGE_WORKER_MAX_TURNS"] = "not-a-number"
            env["HERMES_BRIDGE_WORKER_RUN_BUDGET"] = "0"
            result = subprocess.run(
                [str(WRAPPER), "agent", "--", "hi"],
                env=env, capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            args = seen.read_text(encoding="utf-8").splitlines()
            self.assertEqual(args[args.index("--max-turns") + 1], "24")
            self.assertEqual(args[args.index("--run-budget") + 1], "30")
