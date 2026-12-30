"""Web app routing and public rate limits: / redirects to /site/, /api/ask is limited per IP, per visitor and by daily LLM calls."""
from __future__ import annotations

import asyncio, json, os, shutil, subprocess, sys
from pathlib import Path
from typing import Any

import pytest
from starlette.requests import Request
from starlette.responses import JSONResponse

import app


def test_root_redirects_to_site() -> None:
    r = next(r for r in app.app.routes if getattr(r, "path", None) == "/").endpoint()
    assert r.status_code == 307 and r.headers["location"] == "site/"


def test_site_mount_serves_page_and_runtime() -> None:
    site = next(r for r in app.app.routes if getattr(r, "path", None) == "/site")
    root = Path(site.app.directory)
    assert (root / "index.html").exists() and (root / "support.js").exists()
    assert 'src="./support.js"' in (root / "index.html").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def _isolated_limits(monkeypatch: pytest.MonkeyPatch) -> dict[str, float]:
    clock = {"t": 1_700_000_000.0}
    monkeypatch.setattr(app, "ASK_LIMITER", app.SlidingWindowLimiter(15, 60, now=lambda: clock["t"]))
    monkeypatch.setattr(app, "LLM_BUDGET", app.DailyBudget(500, now=lambda: clock["t"]))
    monkeypatch.setattr(app, "VISITOR_BUDGET", app.DailyKeyedBudget(20, now=lambda: clock["t"]))
    monkeypatch.setattr(app, "TRUSTED_PROXY_HOPS", 1)
    monkeypatch.setattr(app.llm, "KEY", "none")
    monkeypatch.setattr(app.llm, "on_call", app._record_llm_call)
    monkeypatch.setattr(app.qa, "answer", lambda *a, **k: {"sources": []})
    monkeypatch.setitem(app.state, "idx", object())
    return clock


def _ask(xff: str | None = None, question: str = "Wie alt war der Lehrer in Hörndli?") -> dict[str, Any] | JSONResponse:
    headers = [(b"x-forwarded-for", xff.encode())] if xff else []
    scope = {"type": "http", "method": "POST", "path": "/api/ask", "headers": headers, "client": ("127.0.0.1", 12345),
             "query_string": b"", "server": ("testserver", 80), "scheme": "http", "http_version": "1.1", "root_path": ""}
    return asyncio.run(app.ask(app.Ask(question=question), Request(scope)))


def test_ask_rate_limits_by_forwarded_client_ip(_isolated_limits: dict[str, float]) -> None:
    app.ASK_LIMITER.limit = 1
    assert isinstance(_ask(xff="10.0.0.1, 203.0.113.7"), dict)
    limited = _ask(xff="198.51.100.99, 203.0.113.7")
    assert limited.status_code == 429 and int(limited.headers["retry-after"]) >= 1
    assert json.loads(limited.body)["detail"]
    assert isinstance(_ask(xff="10.0.0.1, 203.0.113.8"), dict)


def test_forwarded_header_ignored_without_trusted_proxy(_isolated_limits: dict[str, float]) -> None:
    app.TRUSTED_PROXY_HOPS = 0
    app.ASK_LIMITER.limit = 1
    assert isinstance(_ask(xff="203.0.113.7"), dict)
    assert _ask(xff="203.0.113.8").status_code == 429


def test_rate_limit_window_resets_and_budget_needs_key(_isolated_limits: dict[str, float]) -> None:
    app.ASK_LIMITER.limit = 1
    assert isinstance(_ask(xff="198.51.100.4"), dict)
    assert _ask(xff="198.51.100.4").status_code == 429
    _isolated_limits["t"] += 61
    assert isinstance(_ask(xff="198.51.100.4"), dict)
    app.LLM_BUDGET.limit = 1
    app.LLM_BUDGET.consume()
    assert isinstance(_ask(xff="198.51.100.5"), dict)


def test_global_llm_daily_budget_with_key(monkeypatch: pytest.MonkeyPatch, _isolated_limits: dict[str, float]) -> None:
    app.ASK_LIMITER.limit = 100
    app.LLM_BUDGET.limit = 2
    monkeypatch.setattr(app.llm, "KEY", "test-key")
    calls = {"n": 0}

    def fake_answer(idx: Any, q: str, k: int, use_llm: bool, rewrite: str) -> dict[str, Any]:
        if use_llm:
            app.llm.on_call()  # one Apertus request per answer
            calls["n"] += 1
        return {"sources": [], "answer_source": "apertus" if use_llm else "extractive"}
    monkeypatch.setattr(app.qa, "answer", fake_answer)
    for _ in range(2):
        assert _ask(xff="203.0.113.9") == {"sources": [], "answer_source": "apertus"}
    assert _ask(xff="203.0.113.9") == {"sources": [], "answer_source": "extractive", "apertus_limited": True}
    assert calls["n"] == 2
    _isolated_limits["t"] += 86400  # the next UTC day
    assert _ask(xff="203.0.113.9")["answer_source"] == "apertus"

def _imported_constant(name: str, value: str | None = None) -> str:
    """app.<name> from a fresh interpreter: `just test` loads .env into the environment, so the ambient value is configuration."""
    env = {k: v for k, v in os.environ.items() if k != name}
    if value is not None:
        env[name] = value
    run = subprocess.run([sys.executable, "-c", f"import app; print(app.{name})"], cwd=app.ROOT, env=env,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    return run.stdout.strip()


def test_limits_default_to_50000_llm_calls_and_500_questions_per_visitor() -> None:
    # the per-visitor quota binds well below the global call budget, so the global budget is the outer ceiling and 0 still disables either
    assert _imported_constant("LLM_DAILY_CALL_LIMIT") == "50000"
    assert _imported_constant("ASK_DAILY_LIMIT_PER_VISITOR") == "500"
    assert _imported_constant("ASK_DAILY_LIMIT_PER_VISITOR", "7") == "7"  # a configured value still applies
    budget = app.DailyKeyedBudget(0)
    assert all(budget.consume("203.0.113.50") for _ in range(100))


def test_per_visitor_daily_quota_keeps_the_global_budget_for_others(monkeypatch: pytest.MonkeyPatch, _isolated_limits: dict[str, float]) -> None:
    app.ASK_LIMITER.limit = 100
    app.LLM_BUDGET.limit = 100
    app.VISITOR_BUDGET.limit = 2
    monkeypatch.setattr(app.llm, "KEY", "test-key")

    def fake_answer(idx: Any, q: str, k: int, use_llm: bool, rewrite: str) -> dict[str, Any]:
        if use_llm:
            app.llm.on_call()
        return {"sources": [], "answer_source": "apertus" if use_llm else "extractive"}

    monkeypatch.setattr(app.qa, "answer", fake_answer)
    for _ in range(2):
        assert _ask(xff="203.0.113.20")["answer_source"] == "apertus"
    assert _ask(xff="203.0.113.20") == {"sources": [], "answer_source": "extractive", "apertus_limited": True}
    assert _ask(xff="203.0.113.21")["answer_source"] == "apertus"  # another visitor is unaffected
    assert app.LLM_BUDGET._count == 3
    _isolated_limits["t"] += 86400  # next UTC day: the visitor's quota is back
    assert _ask(xff="203.0.113.20")["answer_source"] == "apertus"


def test_over_visitor_quota_answers_without_apertus(monkeypatch: pytest.MonkeyPatch, _isolated_limits: dict[str, float]) -> None:
    app.ASK_LIMITER.limit = 100
    app.LLM_BUDGET.limit = 100
    app.VISITOR_BUDGET.limit = 1
    monkeypatch.setattr(app.llm, "KEY", "test-key")
    calls = {"apertus": 0}
    modes = []

    def fake_answer(idx: Any, q: str, k: int, use_llm: bool, rewrite: str) -> dict[str, Any]:
        modes.append((use_llm, rewrite))
        if use_llm:
            app.llm.on_call()  # one Apertus request per answer
            calls["apertus"] += 1
        return {"sources": [], "answer_source": "apertus" if use_llm else "extractive"}

    monkeypatch.setattr(app.qa, "answer", fake_answer)
    assert _ask(xff="203.0.113.30")["answer_source"] == "apertus"
    out = _ask(xff="203.0.113.30")  # over the visitor's own daily quota: no 429, no Apertus
    assert out == {"sources": [], "answer_source": "extractive", "apertus_limited": True}
    assert modes == [(True, app.REWRITE), (False, app.REWRITE)]
    assert calls["apertus"] == 1 and app.LLM_BUDGET._count == 1


def test_visitor_counter_full_refuses_new_keys_and_keeps_spent_quotas() -> None:
    """A full visitor map must never evict a same-day count, or a spent visitor would get a fresh quota."""
    clock = {"t": 1_700_000_000.0}
    budget = app.DailyKeyedBudget(1, now=lambda: clock["t"], max_keys=2)
    assert budget.consume("203.0.113.40")
    assert not budget.consume("203.0.113.40")  # that visitor's quota is spent
    assert budget.consume("203.0.113.41")
    assert not budget.consume("203.0.113.42")  # full map: a newly seen key is refused, no count is evicted
    assert not budget.consume("203.0.113.40")  # so the first visitor's spent quota stays spent
    assert not budget.consume("203.0.113.41")
    assert budget._counts == {"203.0.113.40": 1, "203.0.113.41": 1}
    clock["t"] += 86400  # the next UTC day the map starts empty again
    assert budget.consume("203.0.113.42")

def test_wordless_question_spends_no_visitor_quota(monkeypatch: pytest.MonkeyPatch, _isolated_limits: dict[str, float]) -> None:
    app.ASK_LIMITER.limit = 100
    app.LLM_BUDGET.limit = 100
    app.VISITOR_BUDGET.limit = 1
    monkeypatch.setattr(app.llm, "KEY", "test-key")
    modes = []

    def fake_answer(idx: Any, q: str, k: int, use_llm: bool, rewrite: str) -> dict[str, Any]:
        modes.append(use_llm)
        return {"sources": [], "answer_source": "apertus" if use_llm else "invalid_input"}

    monkeypatch.setattr(app.qa, "answer", fake_answer)
    out = _ask(xff="203.0.113.60", question="??")  # passes Ask, qa answers invalid_input without Apertus
    assert modes == [False] and out == {"sources": [], "answer_source": "invalid_input"}
    assert app.VISITOR_BUDGET._counts == {} and app.LLM_BUDGET._count == 0
    assert _ask(xff="203.0.113.60")["answer_source"] == "apertus"  # the visitor's real question still gets the quota


def test_budget_running_out_mid_question_answers_without_apertus(monkeypatch: pytest.MonkeyPatch, _isolated_limits: dict[str, float]) -> None:
    app.LLM_BUDGET.limit = 1
    monkeypatch.setattr(app.llm, "KEY", "test-key")
    modes = []

    def fake_answer(idx: Any, q: str, k: int, use_llm: bool, rewrite: str) -> dict[str, Any]:
        modes.append((use_llm, rewrite))
        if use_llm:
            app.llm.on_call()
            app.llm.on_call()  # the second request of the same question is over the budget
        return {"sources": [], "answer_source": "extractive"}
    monkeypatch.setattr(app.qa, "answer", fake_answer)
    assert _ask(xff="203.0.113.9") == {"sources": [], "answer_source": "extractive", "apertus_limited": True}
    assert modes == [(True, app.REWRITE), (False, "off")]


def test_per_ip_limit_still_applies_without_budget(monkeypatch: pytest.MonkeyPatch, _isolated_limits: dict[str, float]) -> None:
    app.ASK_LIMITER.limit = 1
    app.LLM_BUDGET.limit = 1
    monkeypatch.setattr(app.llm, "KEY", "test-key")
    app.LLM_BUDGET.consume()
    assert _ask(xff="203.0.113.9")["apertus_limited"] is True
    assert _ask(xff="203.0.113.9").status_code == 429


def test_health_stays_open_when_limited(monkeypatch: pytest.MonkeyPatch, _isolated_limits: dict[str, float]) -> None:
    app.ASK_LIMITER.limit = 1
    app.LLM_BUDGET.limit = 1
    monkeypatch.setattr(app.llm, "KEY", "test-key")
    app.LLM_BUDGET.consume()
    assert isinstance(_ask(xff="203.0.113.10"), dict)
    assert _ask(xff="203.0.113.10").status_code == 429
    assert app.health()["ready"] is True


def test_sim_answers_use_extractive_fallback_on_budget_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    import time
    from archai import site
    monkeypatch.setattr(site, "_SIM", {"answers": None, "running": False})
    calls = []

    def fake_answer(idx: Any, q: str, k: int = 6, use_llm: bool = True, rewrite: str = "off") -> dict[str, Any]:
        calls.append(use_llm)
        if use_llm:
            raise RuntimeError("daily LLM call budget reached")
        return {"sources": [], "answer_source": "extractive"}

    monkeypatch.setattr(site.qa, "answer", fake_answer)
    assert site.sim_answers(object(), True) is None
    for _ in range(100):
        if site._SIM["answers"] is not None:
            break
        time.sleep(0.01)
    assert all("error" not in a for a in site._SIM["answers"])
    assert calls.count(False) == len(site.SIM_QS)


def test_site_shows_429_detail_and_retry_before_fallback() -> None:
    html = (Path(app.ROOT) / "static/site/index.html").read_text(encoding="utf-8")
    assert "res.status === 429" in html and "body.retry_after" in html and "Retry after" in html
    assert html.index("item.kind === 'rate limited'") < html.index("if (!item) try")


# The site's live answer path is JavaScript in static/site/index.html; these run that script itself (node), so the
# live reply the page shows is tested as behaviour rather than as source text.
_NODE_HARNESS = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const script = html.match(/<script type="text\/x-dc" data-dc-script>\n([\s\S]*?)\n<\/script>/)[1];
const payload = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
class DCLogic {}
const stub = { addEventListener(){}, removeEventListener(){}, scrollTo(){}, querySelectorAll: () => [], innerWidth: 1200,
  innerHeight: 800, matchMedia: () => ({ matches: false }), location: { host: 'localhost' },
  body: { appendChild(){} }, documentElement: { style: {} }, createElement: () => ({ style: {}, appendChild(){} }) };
const sandbox = { DCLogic, window: stub, document: stub, navigator: { userAgent: 'node' }, performance: { now: () => 0 },
  requestAnimationFrame: () => 0, cancelAnimationFrame(){}, setTimeout, clearTimeout, setInterval(){}, clearInterval(){},
  console, fetch: async () => ({ status: 200, ok: true, headers: { get: () => null }, json: async () => payload }) };
const keys = Object.keys(sandbox);
const mod = new Function(...keys, script + '\n;return { Component, liveSim };')(...keys.map(k => sandbox[k]));
const [mode, question] = [process.argv[4], process.argv[5]];
if (mode === 'liveSim') process.stdout.write(JSON.stringify(mod.liveSim(payload, question)));
else {  // the page's own chatSend: one POST /api/ask, then whatever answer the visitor is shown
  const seen = { custom: [], chatText: question, simBusy: false };
  const comp = { state: seen, setState(p) { Object.assign(this.state, typeof p === 'function' ? p(this.state) : p); } };
  mod.Component.prototype.chatSend.call(comp, question)
    .then(() => process.stdout.write(JSON.stringify(seen.custom[seen.custom.length - 1])));
}
"""


def _site_answer(tmp_path: Path, mode: str, payload: dict[str, Any], question: str) -> dict[str, Any]:
    """Runs the site's own live-answer JavaScript (static/site/index.html) on a payload and returns its result."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed; the site's live answer path cannot be executed here")
    harness = tmp_path / "site_harness.js"
    harness.write_text(_NODE_HARNESS, encoding="utf-8")
    data = tmp_path / "payload.json"
    data.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    run = subprocess.run([node, str(harness), str(Path(app.ROOT) / "static/site/index.html"), str(data), mode, question],
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def _pupil_payload(text: str, question: str) -> dict[str, Any]:
    return {"question": question, "answer": text, "answer_source": "aggregate", "cited": [1, 2],
            "number_check": {"ok": True, "failures": []},
            "sources": [{"cite": "BAR B0 1000/1483, Nr. 1", "text": "Mädchen 47", "score": 0.9, "url": "u", "doc_id": "d1"}]}


def test_live_pupil_totals_answer_is_shown_instead_of_a_canned_one(tmp_path: Path) -> None:
    """A daily-budget answer without Apertus is a code-computed total (render_pupil_totals): no "Result" heading, so
    the site must keep the returned text and its computed sum line, and must not swap in a demo answer."""
    from archai.qa import aggregate_pupils, render_pupil_totals
    hits = [{"id": f"stapfer:antwort:{n}", "doc_id": f"stapfer:transkription:{n}", "kind": "stapfer", "qno": "III.12",
             "text": f"Bern, Testquartier (Lehrer: Test) 1799. Frage III.12 (Schulkinder.): Mädchen {v}.",
             "cite": f"BAR B0 1000/1483, Nr. {n}, S. 1", "page": 1, "url": "u", "facsimile": None, "score": 0.5}
            for n, v in ((1, 47), (2, 60))]
    q = "Wie viele Schülerinnen gab es total in Bern?"
    text = render_pupil_totals(aggregate_pupils(hits, q), q)
    assert text.startswith("Berechnet") and "Ergebnis" not in text and "107" in text  # the agreement case: 47 + 60
    payload = _pupil_payload(text, q)

    shown = _site_answer(tmp_path, "liveSim", payload, q)
    assert shown["live"] is True and shown["ans"], "the computed answer was reduced to an empty string"
    assert "107" in shown["ans"] and "Summe" in shown["ans"]

    chat = _site_answer(tmp_path, "chatSend", payload, q)
    assert chat["live"] is True and "demo stand-in" not in chat["kind"], "the live reply was replaced by a stand-in"
    assert "107" in chat["ans"] and "Summe" in chat["ans"]
    assert "Summe der oben aufgeführten eindeutigen Angaben: 47 + 60 = 107" in chat["full"]["answer"]


def test_live_aggregate_answer_with_result_heading_still_narrows_to_the_result(tmp_path: Path) -> None:
    """The dataq engine writes "Result: …": that heading still selects the code-written result line, as before."""
    q = "How many schools were there in Lausanne in 1799?"
    text = ("Computed from the cited records, not stated in any single source.\nPlan: schools · places: lausanne · count\n\n"
            "- Lausanne, Place de la Palud [1]\n\nResult: 11 schools\n\nSources audited.")
    shown = _site_answer(tmp_path, "liveSim", _pupil_payload(text, q), q)
    assert shown["ans"] == "Result: 11 schools"  # the boilerplate header is dropped, the result line kept


def test_reply_with_no_answer_text_still_falls_back_to_a_stand_in(tmp_path: Path) -> None:
    """A reply that carries no answer text at all cannot be shown, so the demo fallback still covers it."""
    q = "Wie viele Schülerinnen gab es total in Bern?"
    chat = _site_answer(tmp_path, "chatSend", {"answer": "", "answer_source": "aggregate"}, q)
    assert chat["ans"] and "demo stand-in" in chat["kind"], "a reply with no answer must still fall back"
