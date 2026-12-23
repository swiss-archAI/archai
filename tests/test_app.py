"""Web app routing and public rate limits: / redirects to /site/, /api/ask is limited per IP and by daily LLM calls."""
import asyncio, json
from pathlib import Path

import pytest
from starlette.requests import Request

import app


def test_root_redirects_to_site():
    r = next(r for r in app.app.routes if getattr(r, "path", None) == "/").endpoint()
    assert r.status_code == 307 and r.headers["location"] == "site/"


def test_site_mount_serves_page_and_runtime():
    site = next(r for r in app.app.routes if getattr(r, "path", None) == "/site")
    root = Path(site.app.directory)
    assert (root / "index.html").exists() and (root / "support.js").exists()
    assert 'src="./support.js"' in (root / "index.html").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def _isolated_limits(monkeypatch):
    clock = {"t": 1_700_000_000.0}
    monkeypatch.setattr(app, "ASK_LIMITER", app.SlidingWindowLimiter(15, 60, now=lambda: clock["t"]))
    monkeypatch.setattr(app, "LLM_BUDGET", app.DailyBudget(500, now=lambda: clock["t"]))
    monkeypatch.setattr(app.llm, "KEY", "none")
    monkeypatch.setattr(app.llm, "on_call", app._record_llm_call)
    monkeypatch.setattr(app.qa, "answer", lambda *a, **k: {"sources": []})
    monkeypatch.setitem(app.state, "idx", object())
    return clock


def _ask(xff=None):
    headers = [(b"x-forwarded-for", xff.encode())] if xff else []
    scope = {"type": "http", "method": "POST", "path": "/api/ask", "headers": headers, "client": ("127.0.0.1", 12345),
             "query_string": b"", "server": ("testserver", 80), "scheme": "http", "http_version": "1.1", "root_path": ""}
    return asyncio.run(app.ask(app.Ask(question="Wie alt war der Lehrer in Hörndli?"), Request(scope)))


def test_ask_rate_limits_by_forwarded_client_ip(_isolated_limits):
    app.ASK_LIMITER.limit = 1
    assert isinstance(_ask(xff="203.0.113.7, 10.0.0.1"), dict)
    limited = _ask(xff="203.0.113.7, 10.0.0.1")
    assert limited.status_code == 429 and int(limited.headers["retry-after"]) >= 1
    assert json.loads(limited.body)["detail"]
    assert isinstance(_ask(xff="203.0.113.8, 10.0.0.1"), dict)


def test_rate_limit_window_resets_and_budget_needs_key(_isolated_limits):
    app.ASK_LIMITER.limit = 1
    assert isinstance(_ask(xff="198.51.100.4"), dict)
    assert _ask(xff="198.51.100.4").status_code == 429
    _isolated_limits["t"] += 61
    assert isinstance(_ask(xff="198.51.100.4"), dict)
    app.LLM_BUDGET.limit = 1
    app.LLM_BUDGET.consume()
    assert isinstance(_ask(xff="198.51.100.5"), dict)


def test_global_llm_daily_budget_with_key(monkeypatch, _isolated_limits):
    app.ASK_LIMITER.limit = 100
    app.LLM_BUDGET.limit = 2
    monkeypatch.setattr(app.llm, "KEY", "test-key")
    calls = {"n": 0}

    def fake_answer(*a, **k):
        calls["n"] += 1
        app.llm.on_call()  # one Apertus request per answer
        return {"sources": []}
    monkeypatch.setattr(app.qa, "answer", fake_answer)
    assert isinstance(_ask(xff="203.0.113.9"), dict)
    assert isinstance(_ask(xff="203.0.113.9"), dict)
    limited = _ask(xff="203.0.113.9")
    assert limited.status_code == 429 and int(limited.headers["retry-after"]) >= 1
    assert calls["n"] == 2


def test_health_stays_open_when_limited(monkeypatch, _isolated_limits):
    app.ASK_LIMITER.limit = 1
    app.LLM_BUDGET.limit = 1
    monkeypatch.setattr(app.llm, "KEY", "test-key")
    app.LLM_BUDGET.consume()
    assert _ask(xff="203.0.113.10").status_code == 429
    assert app.health()["ready"] is True
