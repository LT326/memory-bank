"""/api/health 检查单测（mock 各依赖，不连服务，CI 可跑）。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from fastapi.testclient import TestClient

import app.main as main_module


def _patch_checks(monkeypatch, **overrides):
    async def ok(cfg):
        return None

    for name in (
        "_check_postgres",
        "_check_milvus",
        "_check_deepseek",
        "_check_dashscope",
    ):
        monkeypatch.setattr(main_module, name, overrides.get(name.lstrip("_"), ok))
    monkeypatch.setattr(main_module, "get_settings", lambda: SimpleNamespace())


def test_check_health_all_ok(monkeypatch):
    _patch_checks(monkeypatch)
    result = asyncio.run(main_module.check_health())
    assert result["status"] == "ok"
    assert set(result["checks"]) == {"postgres", "milvus", "deepseek", "dashscope"}
    assert all(item["ok"] is True for item in result["checks"].values())
    assert all(
        isinstance(item["latency_ms"], int) for item in result["checks"].values()
    )


def test_check_health_degraded_and_sanitizes_error(monkeypatch):
    async def fail(cfg):
        raise RuntimeError("auth failed for sk-secret-123456 on request")

    _patch_checks(monkeypatch, check_deepseek=fail)
    result = asyncio.run(main_module.check_health())
    assert result["status"] == "degraded"
    deepseek = result["checks"]["deepseek"]
    assert deepseek["ok"] is False
    assert "sk-secret-123456" not in deepseek["error"]
    assert "sk-***" in deepseek["error"]
    assert len(deepseek["error"]) <= 200
    assert result["checks"]["postgres"]["ok"] is True


def test_check_health_timeout_is_degraded(monkeypatch):
    async def slow(cfg):
        await asyncio.sleep(0.05)

    _patch_checks(monkeypatch, check_postgres=slow)
    monkeypatch.setattr(main_module, "HEALTH_CHECK_TIMEOUT_SEC", 0.01)
    result = asyncio.run(main_module.check_health())
    assert result["status"] == "degraded"
    assert result["checks"]["postgres"]["ok"] is False
    assert "TimeoutError" in result["checks"]["postgres"]["error"]


def test_health_route_returns_degraded_never_500(monkeypatch):
    async def boom():
        raise RuntimeError("settings missing")

    monkeypatch.setattr(main_module, "check_health", boom)
    client = TestClient(main_module.app)
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "degraded", "checks": {}}


def test_health_route_ok_shape(monkeypatch):
    payload = {
        "status": "ok",
        "checks": {
            "postgres": {"ok": True, "latency_ms": 1},
            "milvus": {"ok": True, "latency_ms": 2},
            "deepseek": {"ok": True, "latency_ms": 3},
            "dashscope": {"ok": True, "latency_ms": 4},
        },
    }

    async def fake_health():
        return payload

    monkeypatch.setattr(main_module, "check_health", fake_health)
    client = TestClient(main_module.app)
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == payload
