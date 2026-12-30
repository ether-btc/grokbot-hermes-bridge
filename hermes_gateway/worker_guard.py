"""Guard for the Grok worker session.

Active only when HERMES_GROK_WORKER=1. Every other Hermes session, including
the desktop chat, is untouched. When the flag is set, a tool that is not on
the allow list is blocked, and a failure inside the check is blocked too.
"""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path

ENV_FLAG = "HERMES_GROK_WORKER"
PROJECTS = Path.home() / "projects"
_HOME = Path.home()

_ALLOWED_TOOLS = {
    "terminal",
    "process_manage",
    "read_file",
    "write_file",
    "patch",
    "search_files",
}
_PROCESS_ACTIONS = {"poll", "wait", "list", "log", "status"}
_FILE_TOOLS = {"read_file", "write_file", "patch", "search_files"}

# Read-only service inspection. Changing a service is blocked below.
_SYSTEMCTL_READ = {"status", "is-active", "is-enabled", "show", "list-units", "list-timers", "cat"}

_HARD_BLOCK = re.compile(
    r"(?i)("
    r"api\.telegram\.org|\bt\.me/|\bgopass\b|\bbankr\b|"
    r"\bsudo\b|\bshutdown\b|\breboot\b|\bmkfs\b|\bsystemd-run\b|"
    r"\btelinit\b|\bhermes\s+cron\b|\bcronjob_manage\b"
    r")"
)
_ABS_PATH = re.compile(r"(?:~|/)/?[^\s'\"|;<>&]+")


def _block(message: str) -> dict:
    return {"action": "block", "message": message}


def enabled(env: dict | None = None) -> bool:
    source = os.environ if env is None else env
    return source.get(ENV_FLAG) == "1"


def decide(tool_name: str, args: dict | None, env: dict | None = None) -> dict | None:
    """Return a block directive, or None to let the tool run."""
    if not enabled(env):
        return None
    try:
        return _decide(tool_name or "", args if isinstance(args, dict) else {})
    except Exception:
        return _block("blocked: the worker guard could not check this call")


def _decide(tool_name: str, args: dict) -> dict | None:
    if tool_name not in _ALLOWED_TOOLS:
        return _block(f"blocked: {tool_name or 'unknown tool'} is not available on this worker")
    if tool_name in _FILE_TOOLS:
        return _check_file(args)
    if tool_name == "process_manage":
        action = str(args.get("action") or "").strip().lower()
        if action not in _PROCESS_ACTIONS:
            return _block("blocked: this worker can check jobs, not signal or kill them")
        return None
    return _check_command(str(args.get("command") or ""))


def _check_file(args: dict) -> dict | None:
    raw = args.get("path")
    if raw is None or str(raw).strip() in {"", "."}:
        return None
    path = _resolve(str(raw))
    if not _under(path, PROJECTS):
        return _block("blocked: files stay inside the project folders")
    return None


def _check_command(command: str) -> dict | None:
    text = command.strip()
    if not text:
        return _block("blocked: empty command")
    if _HARD_BLOCK.search(text):
        return _block("blocked: trading, messaging, secrets, and host control are not available")
    try:
        tokens = shlex.split(text)
    except ValueError:
        return _block("blocked: the command could not be read, so it was refused")
    if _service_change(tokens) or _cron_change(tokens) or _force_push(tokens):
        return _block("blocked: changing services, cron, or a force-push is not available")
    for token in tokens:
        if token.startswith("cd"):
            continue
        for match in _ABS_PATH.findall(token):
            if not _path_allowed(match):
                return _block("blocked: that path is outside the project folders")
    # A bare `cd somewhere` is its own token sequence.
    if tokens and tokens[0] == "cd" and len(tokens) >= 2 and not _path_allowed(tokens[1]):
        return _block("blocked: that directory is outside the project folders")
    return None


def _service_change(tokens: list[str]) -> bool:
    for index, token in enumerate(tokens):
        if token not in {"systemctl", "service"}:
            continue
        rest = [item for item in tokens[index + 1 :] if not item.startswith("-")]
        if not rest:
            return True
        return rest[0] not in _SYSTEMCTL_READ
    return False


def _cron_change(tokens: list[str]) -> bool:
    if "crontab" not in tokens:
        return False
    return tokens != ["crontab", "-l"] and not (len(tokens) >= 2 and tokens[-2:] == ["crontab", "-l"])


def _force_push(tokens: list[str]) -> bool:
    if "push" not in tokens or "git" not in tokens:
        return False
    return any(token in {"-f", "--force", "--force-with-lease"} or token.startswith("--force") for token in tokens)


def _resolve(raw: str) -> Path:
    return Path(os.path.expanduser(raw)).resolve()


def _under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _path_allowed(raw: str) -> bool:
    if raw in {".", "./"}:
        return True
    path = _resolve(raw)
    if _under(path, PROJECTS):
        return True
    text = str(path)
    if text.startswith("/usr/") or text.startswith("/bin/") or text.startswith("/lib/") or text in {"/usr", "/bin", "/lib"}:
        return True
    if text.startswith("/tmp/") or text == "/tmp":
        return True
    if text.startswith(str(_HOME / ".local" / "bin") + os.sep):
        return True
    if text.startswith(str(_HOME / ".hermes" / "bin") + os.sep):
        return True
    if text.startswith(str(_HOME / ".hermes" / "cache" / "scratch") + os.sep):
        return True
    return False
