"""Connectors: long-lived external integrations with a managed lifecycle.

A *connector* is Forge's term for an outbound integration that lives
beyond a single request or tool call — a database, an MCP server, a
webhook sink, a queue. That distinguishes connectors from the two
existing extension points:

- **Providers** answer model requests; they are configured per process
  and have no lifecycle beyond construction/close.
- **Tools** do one unit of work per call inside a turn.
- **Connectors** are started once, health-checked, and stopped at
  shutdown; failures are isolated so one bad integration cannot stop the
  others (or the API).

``ConnectorRegistry`` owns registration-order startup, reverse-order
shutdown, and aggregated health reporting.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

from forge_agent.sessions import SessionRepository


class ConnectorStatus(StrEnum):
    OK = "ok"
    DEGRADED = "degraded"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class ConnectorHealth:
    status: ConnectorStatus = ConnectorStatus.OK
    detail: str = ""


@runtime_checkable
class Connector(Protocol):
    """A long-lived integration with start/stop/health lifecycle."""

    name: str

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def healthcheck(self) -> ConnectorHealth: ...


class FunctionConnector:
    """Adapt plain callables into a :class:`Connector` (tests, glue code)."""

    def __init__(
        self,
        name: str,
        *,
        on_start: Callable[[], None] | None = None,
        on_stop: Callable[[], None] | None = None,
        on_health: Callable[[], ConnectorHealth] | None = None,
    ) -> None:
        self.name = name
        self._on_start = on_start
        self._on_stop = on_stop
        self._on_health = on_health

    def start(self) -> None:
        if self._on_start is not None:
            self._on_start()

    def stop(self) -> None:
        if self._on_stop is not None:
            self._on_stop()

    def healthcheck(self) -> ConnectorHealth:
        if self._on_health is None:
            return ConnectorHealth()
        return self._on_health()


class RepositoryConnector:
    """Expose a session repository as a health-checkable connector."""

    def __init__(
        self, repository: SessionRepository, name: str = "session-repository"
    ) -> None:
        self.name = name
        self._repository = repository

    def start(self) -> None:
        self._repository.ping()

    def stop(self) -> None:
        return None

    def healthcheck(self) -> ConnectorHealth:
        try:
            self._repository.ping()
        except Exception as exc:
            return ConnectorHealth(ConnectorStatus.ERROR, str(exc))
        return ConnectorHealth()


class ConnectorRegistry:
    """Registered connectors with isolated lifecycle failures."""

    def __init__(self) -> None:
        self._connectors: dict[str, Connector] = {}

    def register(self, connector: Connector) -> Connector:
        name = getattr(connector, "name", None)
        if not isinstance(name, str) or not name.strip():
            raise TypeError("connector must provide a non-blank name")
        for method in ("start", "stop", "healthcheck"):
            if not callable(getattr(connector, method, None)):
                raise TypeError(f"connector must provide a callable {method}()")
        if name in self._connectors:
            raise ValueError(f"connector already registered: {name}")
        self._connectors[name] = connector
        return connector

    def start_all(self) -> dict[str, str]:
        """Start in registration order; returns failures by connector name."""
        failures: dict[str, str] = {}
        for connector in self._connectors.values():
            try:
                connector.start()
            except Exception as exc:
                failures[connector.name] = str(exc) or exc.__class__.__name__
        return failures

    def stop_all(self) -> dict[str, str]:
        """Stop in reverse registration order; returns failures by name."""
        failures: dict[str, str] = {}
        for connector in reversed(list(self._connectors.values())):
            try:
                connector.stop()
            except Exception as exc:
                failures[connector.name] = str(exc) or exc.__class__.__name__
        return failures

    def health_all(self) -> dict[str, ConnectorHealth]:
        health: dict[str, ConnectorHealth] = {}
        for connector in self._connectors.values():
            try:
                health[connector.name] = connector.healthcheck()
            except Exception as exc:
                health[connector.name] = ConnectorHealth(
                    ConnectorStatus.ERROR, str(exc) or exc.__class__.__name__
                )
        return health

    @property
    def healthy(self) -> bool:
        return all(
            health.status is ConnectorStatus.OK for health in self.health_all().values()
        )

    def __contains__(self, name: object) -> bool:
        return name in self._connectors

    def __len__(self) -> int:
        return len(self._connectors)

    def __iter__(self) -> Iterator[Connector]:
        return iter(self._connectors.values())

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._connectors)


__all__ = [
    "Connector",
    "ConnectorHealth",
    "ConnectorRegistry",
    "ConnectorStatus",
    "FunctionConnector",
    "RepositoryConnector",
]
