"""Hermes MCP server.

Builds the MCP ``FastMCP`` server exposing *exactly* two tools backed by the
live local Hermes agent through the bounded :mod:`hermes_gateway.agent` adapter:

  * ``hermes_ask``  — bounded question -> answer from the real Hermes agent
    (single subprocess call, hard timeout, clamped turn budget);
  * ``hermes_status`` — non-sensitive service status (``hermes status`` only,
    strictly filtered).

No shell/exec tool and no generic Hermes API are exposed here or anywhere in
the gateway. Building the server is fail-closed: a missing or non-executable
Hermes binary raises :class:`hermes_gateway.agent.HermesUnavailableError` so the
gateway never starts serving without a working backend. DNS-rebinding
protection (Host/Origin validation) is enabled via ``transport_security``;
the outer :mod:`hermes_gateway.mcp.gateway` hardening layer adds auth,
rate/concurrency/payload/timeout limits and redaction.
"""

from __future__ import annotations

import json
import logging
import time
from functools import partial
from typing import Optional

from mcp.server.fastmcp import FastMCP
from mcp.server.auth.settings import AuthSettings, ClientRegistrationOptions
from mcp.server.transport_security import TransportSecuritySettings

from ..agent import HermesAgent
from ..jobs import JobStore
from .config import GatewayConfig
from .security import redact_text

logger = logging.getLogger("hermes_gateway.mcp.server")

__all__ = ["build_hermes_server"]

_TOOL_NAMES = (
    "hermes_ask",
    "hermes_status",
    "hermes_agent",
    "hermes_agent_start",
    "hermes_agent_poll",
)

_WORK_MODELS = frozenset({"xai-oauth/grok-4.7", "xaiOauth/grok-4.7"})


def build_hermes_server(
    config: GatewayConfig,
    agent: Optional[HermesAgent] = None,
    auth_provider: Optional[object] = None,
) -> FastMCP:
    """Build the FastMCP Hermes server.

    ``agent`` is injectable for tests; defaults to a :class:`HermesAgent`
    wired to the local Hermes runtime described by ``config`` (fail-closed).
    """
    agent = agent or HermesAgent(
        name=config.service_name,
        hermes_bin=config.hermes_bin,
        hermes_home=config.hermes_home,
        max_turns=config.max_turns,
        ask_timeout_seconds=config.ask_timeout_seconds,
        redact_secrets=(config.secret,) if config.secret else (),
    )

    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        # Accept both the bare hostname used by TLS reverse proxies and the
        # host:port form used by direct/local clients. The outer gateway
        # middleware still validates the same configured hostname allowlist.
        allowed_hosts=[
            candidate
            for host in config.allowed_hosts
            for candidate in (host, f"{host}:*")
        ],
        allowed_origins=list(config.allowed_origins),
    )

    auth_settings = None
    if auth_provider is not None and config.public_base_url:
        auth_settings = AuthSettings(
            issuer_url=config.public_base_url,
            resource_server_url=f"{config.public_base_url}{config.mcp_path}",
            client_registration_options=ClientRegistrationOptions(
                enabled=True,
                valid_scopes=["hermes"],
                default_scopes=["hermes"],
            ),
            required_scopes=["hermes"],
        )

    job_store = JobStore()

    server = FastMCP(
        name=config.service_name,
        instructions=(
            "Hermes gateway. Exposes hermes_ask, hermes_status, hermes_agent, "
            "hermes_agent_start, and hermes_agent_poll. "
            "hermes_agent is a guarded worker. hermes_ask stays a single Freehand question."
        ),
        streamable_http_path=config.mcp_path,
        json_response=True,
        stateless_http=True,
        auth_server_provider=auth_provider,
        auth=auth_settings,
        transport_security=security,
        debug=False,
    )
    server._hermes_job_store = job_store

    allowed_models = (
        "gpt-6.3-astra",
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-6.1-terra",
        "gpt-6.1-sol",
        "gpt-6-astra",
        "gpt-6-sol",
        "gpt-6-luna",
        "gpt-5.6-luna",
    )
    default_model = "gpt-6.1-sol"

    @server.tool()
    async def hermes_ask(question: str, context: Optional[str] = None, model: Optional[str] = None) -> str:
        """Ask Freehand on the Pi one question and return the bounded answer.

        Args:
            question: The question or request to route.
            context: Optional non-sensitive context (treated as non-executable).
            model: Optional Freehand model. Omit it for gpt-6.1-sol. Use gpt-6.3-astra for harder work. Other allowed names: gpt-6.2-astra, gpt-6.2-sol, gpt-6.1-terra, gpt-6-astra, gpt-6-sol, gpt-6-luna, gpt-5.6-luna.
        """
        chosen = (model or "").strip() or default_model
        if chosen not in allowed_models:
            return json.dumps({"answer": "", "ok": False, "error": "model_not_allowed", "elapsed_ms": 0, "truncated": False})
        routed = f"@@model:{chosen}\n{question}"
        result = await agent.ask_async(question=routed, context=context)
        return json.dumps(result.to_dict(), ensure_ascii=False)

    @server.tool()
    async def hermes_status() -> str:
        """Return non-sensitive Hermes service status (hermes status, filtered)."""
        return json.dumps(await agent.status_async(), ensure_ascii=False)

    @server.tool()
    async def hermes_agent(message: str, context: Optional[str] = None, session_id: Optional[str] = None,
                           model: Optional[str] = None) -> str:
        """Run a bounded Hermes worker task and return the result. The model argument is optional and only "xai-oauth/grok-4.7" or "xaiOauth/grok-4.7" are accepted.

        Args:
            message: The task or request to run.
            context: Optional non-sensitive context (treated as non-executable).
            session_id: Optional worker session id previously created by this tool.
            model: Optional model name; only "xai-oauth/grok-4.7" or "xaiOauth/grok-4.7" are accepted.
        """
        result = await agent.work_async(question=message, context=context, session_id=session_id, model=model)
        return json.dumps({
            "ok": result.ok,
            "answer": result.answer,
            "session_id": result.session_id,
            "error": result.error,
            "elapsed_ms": round(result.elapsed_ms, 1),
            "truncated": result.truncated,
        }, ensure_ascii=False)

    @server.tool()
    async def hermes_agent_start(message: str, context: Optional[str] = None,
                                 session_id: Optional[str] = None,
                                 model: Optional[str] = None) -> str:
        """Start a bounded Hermes worker task in the background and return its job id.

        Args:
            message: The task or request to run.
            context: Optional non-sensitive context (treated as non-executable).
            session_id: Optional worker session id previously created by hermes_agent.
            model: Optional model name; only "xai-oauth/grok-4.7" or "xaiOauth/grok-4.7" are accepted.
        """
        if model is not None and model not in _WORK_MODELS:
            return json.dumps({
                "ok": False,
                "job_id": None,
                "status": "error",
                "error": "model_not_allowed",
            }, ensure_ascii=False)
        factory = partial(
            agent.work_async,
            question=message,
            context=context,
            session_id=session_id,
            model=model,
        )
        started = job_store.start(factory)
        if isinstance(started, dict):
            return json.dumps({
                "ok": False,
                "job_id": None,
                "status": "error",
                "error": started.get("error") or "internal_error",
            }, ensure_ascii=False)
        return json.dumps({
            "ok": True,
            "job_id": started,
            "status": "running",
            "error": None,
        }, ensure_ascii=False)

    @server.tool()
    async def hermes_agent_poll(job_id: str) -> str:
        """Poll a background Hermes worker task started by hermes_agent_start."""
        job = job_store.get(job_id) if isinstance(job_id, str) else None
        if job is None:
            return json.dumps({
                "ok": False,
                "job_id": job_id,
                "status": "error",
                "answer": "",
                "session_id": None,
                "error": "job_not_found",
                "elapsed_ms": 0,
                "truncated": False,
            }, ensure_ascii=False)
        if job.status == "running" or job.result is None:
            elapsed = (time.monotonic() - job.created) * 1000.0
            return json.dumps({
                "ok": True,
                "job_id": job_id,
                "status": "running",
                "answer": "",
                "session_id": None,
                "error": None,
                "elapsed_ms": round(elapsed, 1),
                "truncated": False,
            }, ensure_ascii=False)
        secrets = [config.secret] if config.secret else []
        result = job.result
        answer = redact_text(result.get("answer", ""), secrets)
        error = redact_text(result.get("error"), secrets)
        return json.dumps({
            "ok": bool(result.get("ok", False)),
            "job_id": job_id,
            "status": job.status,
            "answer": answer or "",
            "session_id": result.get("session_id"),
            "error": error,
            "elapsed_ms": round(float(result.get("elapsed_ms") or 0.0), 1),
            "truncated": bool(result.get("truncated", False)),
        }, ensure_ascii=False)

    if auth_provider is not None:
        server.custom_route("/oauth/approve", methods=["GET", "POST"])(auth_provider.approval)

    return server
