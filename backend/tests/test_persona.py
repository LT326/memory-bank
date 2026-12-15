"""persona 校验/渲染/接口单测（不连 DB，CI 可跑）。"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app import prompt


def _persona(**overrides) -> prompt.Persona:
    values = {
        "name": "小忆",
        "personality": "温和、耐心、记性好",
        "style": "口语化、简洁",
        "relationship": "长期陪伴的朋友",
        "deep_thinking": True,
    }
    values.update(overrides)
    return prompt.Persona(**values)


def test_render_persona_contains_labels_and_values():
    text = prompt.render_persona(_persona(name="测试助手", personality="活泼"))
    assert "姓名：测试助手" in text
    assert "性格：活泼" in text
    assert "风格：口语化、简洁" in text
    assert "关系：长期陪伴的朋友" in text


def test_validate_persona_trims_and_rejects_invalid():
    cleaned = prompt.validate_persona(_persona(name="  小忆  ", personality="  温和  "))
    assert cleaned.name == "小忆"
    assert cleaned.personality == "温和"
    for overrides in (
        {"name": "   "},
        {"name": "x" * 101},
        {"personality": " "},
        {"style": "x" * 2001},
        {"relationship": "x" * 2001},
    ):
        with pytest.raises((ValueError, TypeError)):
            prompt.validate_persona(_persona(**overrides))
    with pytest.raises(TypeError):
        prompt.validate_persona(_persona(deep_thinking=1))


def test_save_persona_validates_before_db():
    with pytest.raises(ValueError):
        asyncio.run(prompt.save_persona(_persona(name="")))
    with pytest.raises(TypeError):
        asyncio.run(prompt.save_persona(_persona(deep_thinking=1)))


class _Cursor:
    def __init__(self, row) -> None:
        self.row = row
        self.statements: list[str] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, sql, params=None):
        self.statements.append(sql)

    async def fetchone(self):
        return self.row


class _Conn:
    def __init__(self, row) -> None:
        self.row = row

    def cursor(self):
        return _Cursor(self.row)


def test_load_persona_reads_row_or_falls_back(monkeypatch):
    row = ("新名", "新性格", "新风格", "新关系", False)
    conn = _Conn(row)

    @asynccontextmanager
    async def fake_connection():
        yield conn

    monkeypatch.setattr(prompt, "connection", fake_connection)
    loaded = asyncio.run(prompt.load_persona())
    assert loaded == prompt.Persona("新名", "新性格", "新风格", "新关系", False)

    empty_conn = _Conn(None)

    @asynccontextmanager
    async def fake_connection_empty():
        yield empty_conn

    monkeypatch.setattr(prompt, "connection", fake_connection_empty)
    monkeypatch.setattr(
        prompt,
        "get_settings",
        lambda: type("Cfg", (), {"thinking_chat_default": False})(),
    )
    fallback = asyncio.run(prompt.load_persona())
    assert fallback.name == prompt.DEFAULT_PERSONA.name
    assert fallback.deep_thinking is False


def test_persona_routes(monkeypatch):
    saved_calls: list[prompt.Persona] = []

    async def fake_load():
        return _persona(deep_thinking=False)

    async def fake_save(persona: prompt.Persona):
        saved_calls.append(persona)
        return persona

    monkeypatch.setattr(prompt, "load_persona", fake_load)
    monkeypatch.setattr(prompt, "save_persona", fake_save)
    client = TestClient(main_module.app)

    response = client.get("/api/persona")
    assert response.status_code == 200
    assert response.json() == {
        "name": "小忆",
        "personality": "温和、耐心、记性好",
        "style": "口语化、简洁",
        "relationship": "长期陪伴的朋友",
        "deep_thinking": False,
    }

    payload = {
        "name": "  小新  ",
        "personality": " 活泼 ",
        "style": "幽默",
        "relationship": "朋友",
        "deep_thinking": False,
    }
    response = client.put("/api/persona", json=payload)
    assert response.status_code == 200
    assert response.json()["name"] == "小新"
    assert saved_calls[0].name == "小新"
    assert saved_calls[0].personality == "活泼"


def test_persona_put_validation_422(monkeypatch):
    async def should_not_call(persona):
        raise AssertionError("invalid payload should not reach save_persona")

    monkeypatch.setattr(prompt, "save_persona", should_not_call)
    client = TestClient(main_module.app)
    base = {
        "name": "小忆",
        "personality": "温和",
        "style": "简洁",
        "relationship": "朋友",
        "deep_thinking": True,
    }
    bad_payloads = [
        {**base, "name": "   "},
        {**base, "name": "x" * 101},
        {**base, "style": "x" * 2001},
        {**base, "deep_thinking": "yes"},
        {k: v for k, v in base.items() if k != "relationship"},
    ]
    for payload in bad_payloads:
        response = client.put("/api/persona", json=payload)
        assert response.status_code == 422
