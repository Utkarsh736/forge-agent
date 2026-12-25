"""HTTP transport for the Forge API (stdlib server, JSON + SSE).

Streamed turns are represented as Server-Sent Events when the request asks
for them (``{"stream": true}``): ``text_delta`` events carry partial text
as it arrives, followed by tool/compaction notifications and a final
``turn_completed`` event whose payload is the same turn view a
non-streamed request returns. Clients that never opt in get one JSON
response — streaming is additive, never required.
"""

from __future__ import annotations

import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote, urlparse

from forge_agent import __version__
from forge_agent.api.service import (
    AgentService,
    ApiError,
    ApiValidationError,
)
from forge_agent.observability import get_logger
from forge_agent.runtime.events import AgentEvent, EventType
from forge_agent.runtime.loop import TurnResult
from forge_agent.sessions import SessionNotFoundError, SessionRecord, SessionStoreError

MAX_BODY_BYTES = 1_000_000
_log = get_logger("forge.api.http")


class _SseEventSink:
    """Runtime event sink that writes SSE frames to the HTTP response."""

    def __init__(self, handler: BaseHTTPRequestHandler) -> None:
        self._handler = handler

    def emit(self, event: AgentEvent) -> None:
        if event.type is EventType.TEXT_DELTA:
            self._send(
                "text_delta",
                {"text": event.text_delta, "step": event.step},
            )
        elif event.type is EventType.TOOL_CALL_REQUESTED:
            self._send(
                "tool_call_requested",
                {
                    "tool_call_id": event.tool_call_id,
                    "tool_name": event.tool_name,
                    "step": event.step,
                },
            )
        elif event.type is EventType.TOOL_CALL_COMPLETED:
            self._send(
                "tool_call_completed",
                {
                    "tool_call_id": event.tool_call_id,
                    "tool_name": event.tool_name,
                    "status": event.tool_status,
                    "error": event.error,
                    "step": event.step,
                },
            )
        elif event.type is EventType.CONTEXT_COMPACTED:
            self._send(
                "context_compacted",
                {
                    "compacted_messages": event.compacted_messages,
                    "tokens_before": event.context_tokens_before,
                    "tokens_after": event.context_tokens_after,
                    "step": event.step,
                },
            )

    def send_final(self, view: dict[str, Any]) -> None:
        self._send("turn_completed", view)
        self._send("done", {})

    def send_error(self, message: str) -> None:
        self._send("error", {"error": message})

    def _send(self, name: str, payload: dict[str, Any]) -> None:
        frame = f"event: {name}\ndata: {json.dumps(payload)}\n\n"
        self._handler.wfile.write(frame.encode("utf-8"))
        self._handler.wfile.flush()


def _record_view(record: SessionRecord) -> dict[str, Any]:
    return {
        "id": record.id,
        "created_at": record.created_at.isoformat(),
        "updated_at": record.updated_at.isoformat(),
        "title": record.title,
        "messages": [m.model_dump(mode="json") for m in record.messages],
        "turns": [t.to_dict() for t in record.turns],
    }


def _turn_view(session_id: str, result: TurnResult) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "stop_reason": result.stop_reason.value,
        "content": result.content,
        "message": result.message.model_dump(mode="json") if result.message else None,
        "steps": result.steps,
        "usage": result.usage.model_dump() if result.usage else None,
        "duration_seconds": result.duration_seconds,
        "error": str(result.error) if result.error else None,
        "tool_results": [
            {
                "tool_call_id": item.tool_call_id,
                "tool_name": item.tool_name,
                "status": item.status.value,
                "content": item.content,
                "error": item.error,
            }
            for item in result.tool_results
        ],
    }


def create_server(
    service: AgentService,
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    api_token: str | None = None,
) -> ThreadingHTTPServer:
    """Build (but do not start) the API HTTP server."""

    class Handler(BaseHTTPRequestHandler):
        server_version = f"Forge/{__version__}"

        def log_message(self, format: str, *args: Any) -> None:
            _log.debug(format, *args)

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def do_DELETE(self) -> None:
            self._dispatch("DELETE")

        def do_PUT(self) -> None:
            self._dispatch("PUT")

        def do_PATCH(self) -> None:
            self._dispatch("PATCH")

        # -- routing ------------------------------------------------------

        def _dispatch(self, method: str) -> None:
            try:
                self._route(method)
            except ApiError as exc:
                self._send_json(exc.status_code, {"error": str(exc)})
            except SessionNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
            except SessionStoreError as exc:
                _log.error("persistence_error", extra={"error": str(exc)})
                self._send_json(500, {"error": str(exc)})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:  # last-resort guard keeps the API framed
                _log.exception("api_error")
                self._send_json(500, {"error": str(exc) or exc.__class__.__name__})

        def _route(self, method: str) -> None:
            parsed = urlparse(self.path)
            parts = [unquote(p) for p in parsed.path.split("/") if p]

            if parts == ["healthz"] and method == "GET":
                self._send_json(200, {"status": "ok", "version": __version__})
                return
            if parts == ["readyz"] and method == "GET":
                self._readyz()
                return

            self._require_auth()

            if parts == ["sessions"] and method == "GET":
                self._send_json(
                    200,
                    {
                        "sessions": [
                            {
                                "id": s.id,
                                "created_at": s.created_at.isoformat(),
                                "updated_at": s.updated_at.isoformat(),
                                "message_count": s.message_count,
                                "title": s.title,
                            }
                            for s in service.list_sessions()
                        ]
                    },
                )
                return
            if parts == ["sessions"] and method == "POST":
                body = self._read_json()
                session_id = body.get("session_id") or body.get("id")
                if session_id is not None and not isinstance(session_id, str):
                    raise ApiValidationError("session id must be a string")
                record, created = service.create_session(session_id)
                self._send_json(201 if created else 200, _record_view(record))
                return
            if len(parts) == 2 and parts[0] == "sessions":
                session_id = parts[1]
                if method == "GET":
                    self._send_json(200, _record_view(service.get_session(session_id)))
                    return
                if method == "DELETE":
                    service.delete_session(session_id)
                    self._send_empty(204)
                    return
                raise ApiError("method not allowed", status_code=405)
            if (
                len(parts) == 3
                and parts[0] == "sessions"
                and parts[2] == "cancel"
                and method == "POST"
            ):
                session_id = parts[1]
                active = service.cancel(session_id)
                self._send_json(
                    200,
                    {
                        "session_id": session_id,
                        "active": active,
                        "cancelling": active,
                    },
                )
                return
            if (
                len(parts) == 3
                and parts[0] == "sessions"
                and parts[2] == "turns"
                and method == "POST"
            ):
                self._post_turn(parts[1])
                return
            if parts and parts[0] == "sessions":
                raise ApiError("method not allowed", status_code=405)
            raise ApiError("not found", status_code=404)

        def _readyz(self) -> None:
            health = service.connectors.health_all()
            ready = all(h.status.value == "ok" for h in health.values())
            self._send_json(
                200 if ready else 503,
                {
                    "status": "ready" if ready else "not_ready",
                    "connectors": {
                        name: {"status": h.status.value, "detail": h.detail}
                        for name, h in health.items()
                    },
                },
            )

        def _post_turn(self, session_id: str) -> None:
            body = self._read_json()
            content = body.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ApiValidationError("content must be a non-blank string")
            stream = body.get("stream") is True
            if not stream:
                result = service.run_turn(session_id, content)
                self._send_json(200, _turn_view(session_id, result))
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            sink = _SseEventSink(self)
            try:
                result = service.run_turn(
                    session_id, content, event_sink=sink, streaming=True
                )
            except ApiError as exc:
                sink.send_error(str(exc))
                return
            except Exception as exc:
                sink.send_error(str(exc) or exc.__class__.__name__)
                return
            sink.send_final(_turn_view(session_id, result))

        # -- helpers ------------------------------------------------------

        def _require_auth(self) -> None:
            if not api_token:
                return
            header = self.headers.get("Authorization", "")
            provided = header[len("Bearer ") :] if header.startswith("Bearer ") else ""
            if not secrets.compare_digest(provided, api_token):
                raise ApiError("unauthorized", status_code=401)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                raise ApiError("request body too large", status_code=413)
            raw = self.rfile.read(length) if length else b""
            if not raw:
                return {}
            try:
                data = json.loads(raw)
            except ValueError as exc:
                raise ApiValidationError("request body must be valid JSON") from exc
            if not isinstance(data, dict):
                raise ApiValidationError("request body must be a JSON object")
            return data

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_empty(self, status: int) -> None:
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.service = service  # type: ignore[attr-defined]
    return server


def run_server(
    service: AgentService,
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    api_token: str | None = None,
) -> None:
    """Start connectors and serve until interrupted."""
    failures = service.start()
    for name, error in failures.items():
        _log.error("connector_start_failed", extra={"error": f"{name}: {error}"})
    server = create_server(service, host, port, api_token=api_token)
    _log.info(
        "api_listening",
        extra={
            "forge_event": "api_listening",
            "error": f"{host}:{server.server_address[1]}",
        },
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        service.stop()


__all__ = ["create_server", "run_server"]
