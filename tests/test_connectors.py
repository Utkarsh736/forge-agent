from __future__ import annotations

import pytest

from forge_agent.connectors import (
    ConnectorHealth,
    ConnectorRegistry,
    ConnectorStatus,
    FunctionConnector,
    RepositoryConnector,
)


def recorder(events: list[str], label: str, *, fail: bool = False) -> FunctionConnector:
    def action() -> None:
        events.append(label)
        if fail:
            raise RuntimeError(f"{label} failed")

    return FunctionConnector(label, on_start=action, on_stop=action)


def test_lifecycle_order_and_failure_isolation() -> None:
    events: list[str] = []
    registry = ConnectorRegistry()
    registry.register(recorder(events, "first"))
    registry.register(recorder(events, "broken", fail=True))
    registry.register(recorder(events, "last"))

    failures = registry.start_all()
    assert events == ["first", "broken", "last"]
    assert failures == {"broken": "broken failed"}

    events.clear()
    failures = registry.stop_all()
    assert events == ["last", "broken", "first"]
    assert failures == {"broken": "broken failed"}


def test_duplicate_and_invalid_registration_rejected() -> None:
    registry = ConnectorRegistry()
    registry.register(FunctionConnector("db"))

    with pytest.raises(ValueError, match="already registered: db"):
        registry.register(FunctionConnector("db"))
    with pytest.raises(TypeError, match="non-blank name"):
        registry.register(object())  # type: ignore[arg-type]


def test_health_aggregation_isolates_failures() -> None:
    def broken_health() -> ConnectorHealth:
        raise RuntimeError("down")

    registry = ConnectorRegistry()
    registry.register(FunctionConnector("ok"))
    registry.register(FunctionConnector("bad", on_health=broken_health))
    registry.register(
        FunctionConnector(
            "degraded",
            on_health=lambda: ConnectorHealth(ConnectorStatus.DEGRADED, "slow"),
        )
    )

    health = registry.health_all()

    assert health["ok"].status is ConnectorStatus.OK
    assert health["bad"].status is ConnectorStatus.ERROR
    assert health["bad"].detail == "down"
    assert health["degraded"].status is ConnectorStatus.DEGRADED
    assert not registry.healthy


class FakeRepository:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.pings = 0

    def ping(self) -> None:
        self.pings += 1
        if self.fail:
            raise RuntimeError("database unreachable")


def test_repository_connector_health() -> None:
    ok = RepositoryConnector(FakeRepository())  # type: ignore[arg-type]
    bad = RepositoryConnector(FakeRepository(fail=True), name="bad-repo")  # type: ignore[arg-type]

    assert ok.healthcheck().status is ConnectorStatus.OK
    bad_health = bad.healthcheck()
    assert bad_health.status is ConnectorStatus.ERROR
    assert "database unreachable" in bad_health.detail


def test_registry_container_protocol() -> None:
    registry = ConnectorRegistry()
    registry.register(FunctionConnector("a"))

    assert "a" in registry
    assert len(registry) == 1
    assert registry.names == ("a",)
    assert [c.name for c in registry] == ["a"]
