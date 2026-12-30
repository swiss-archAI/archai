"""Web demo for ArchAI: cited Q&A over the Stapfer-Enquête 1799 and the Federal Consultations 1960-1991.

The qa.Index is built once, in a background thread at startup (1-2 min), so the page is reachable while it warms up."""
import json, math, os, random, re, sys, threading, time
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # qa.py reads data/out relative to the working directory
sys.path.insert(0, str(ROOT / "src"))
if __name__ == "__main__" and (ROOT / ".env").exists():  # `uv run app.py` reads .env, as `just run` and docker compose do
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        k, sep, v = line.partition("=")
        if sep and k.strip() and not k.lstrip().startswith("#"):
            os.environ.setdefault(k.strip(), v.strip())

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from archai import qa, llm, stats

OUT = ROOT / "data" / "out"
REWRITE = os.environ.get("QA_REWRITE", "dynamic")  # dynamic | apertus | gaps | off; measured in data/out/qa_eval.json
state = {"idx": None, "error": None, "seconds": None}
RECORDS = {}
PLACES = []  # one point per geocoded Stapfer sheet, for the map


def _env_int(name: str, default: int) -> int:
    try: return max(0, int(os.environ.get(name, default)))
    except (TypeError, ValueError): return default


class SlidingWindowLimiter:
    """Bounded, dependency-free in-process sliding-window limiter (one dict key per client IP)."""

    def __init__(self, limit: int, window_seconds: float = 60.0, max_keys: int = 4096, now: Callable[[], float] = time.time) -> None:
        self.limit, self.window, self.max_keys, self.now = limit, float(window_seconds), max_keys, now
        self._hits, self._lock = {}, threading.Lock()

    def check(self, key: str) -> tuple[bool, int]:
        if self.limit <= 0:
            return True, 0
        now = self.now(); cutoff = now - self.window
        with self._lock:
            if len(self._hits) >= self.max_keys and key not in self._hits:
                for k in [k for k, q in self._hits.items() if not q or q[-1] <= cutoff]:
                    del self._hits[k]
                while len(self._hits) >= self.max_keys:
                    self._hits.pop(next(iter(self._hits)))
            q = self._hits.setdefault(key, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.limit:
                return False, max(1, math.ceil(q[0] + self.window - now))
            q.append(now)
            return True, 0


class DailyBudget:
    """In-process UTC-day call budget, reset at midnight UTC; the web app counts Apertus HTTP calls against it."""

    def __init__(self, limit: int, now: Callable[[], float] = time.time) -> None:
        self.limit, self.now, self._day, self._count = limit, now, None, 0
        self._lock = threading.Lock()

    def _roll(self) -> None:
        day = int(self.now() // 86400)
        if day != self._day:
            self._day, self._count = day, 0

    def check(self) -> tuple[bool, int]:
        if self.limit <= 0:
            return True, 0
        with self._lock:
            self._roll()
            if self._count < self.limit:
                return True, 0
            return False, max(1, math.ceil((self._day + 1) * 86400 - self.now()))

    def consume(self) -> bool:
        if self.limit <= 0: return True
        with self._lock:
            self._roll()
            if self._count >= self.limit: return False
            self._count += 1
            return True


class DailyKeyedBudget:
    """In-process UTC-day quota per key (visitor IP), reset at midnight UTC; at most max_keys keys per day.

    Once the map is full, daily counts that are already there are never evicted: a newly seen key is refused
    (its question is answered without Apertus) until the next UTC day, so a spent visitor never gets a fresh quota."""

    def __init__(self, limit: int, now: Callable[[], float] = time.time, max_keys: int = 4096) -> None:
        self.limit, self.now, self.max_keys = limit, now, max_keys
        self._day, self._counts, self._lock = None, {}, threading.Lock()

    def _roll(self, day: int) -> None:
        if day != self._day:
            self._day, self._counts = day, {}

    def consume(self, key: str) -> bool:
        if self.limit <= 0:
            return True
        with self._lock:
            self._roll(int(self.now() // 86400))
            if key not in self._counts and len(self._counts) >= self.max_keys:
                return False  # full: keep every same-day count, refuse keys not seen yet
            if self._counts.get(key, 0) >= self.limit:
                return False
            self._counts[key] = self._counts.get(key, 0) + 1
            return True

ASK_RATE_LIMIT_PER_MIN = _env_int("ASK_RATE_LIMIT_PER_MIN", 15)  # 0 disables the per-IP limit
LLM_DAILY_CALL_LIMIT = _env_int("LLM_DAILY_CALL_LIMIT", 50000)  # 0 disables the daily LLM-call budget
ASK_DAILY_LIMIT_PER_VISITOR = _env_int("ASK_DAILY_LIMIT_PER_VISITOR", 500)  # 0 disables the per-visitor question quota; keyed on _client_ip, so one shared key behind a proxy shares it
TRUSTED_PROXY_HOPS = _env_int("TRUSTED_PROXY_HOPS", 0)  # 0: socket peer; N: Nth X-Forwarded-For hop from the right
ASK_LIMITER = SlidingWindowLimiter(ASK_RATE_LIMIT_PER_MIN)
LLM_BUDGET = DailyBudget(LLM_DAILY_CALL_LIMIT)
VISITOR_BUDGET = DailyKeyedBudget(ASK_DAILY_LIMIT_PER_VISITOR)


class LLMBudgetExceeded(RuntimeError): pass


def _record_llm_call() -> None:
    if not LLM_BUDGET.consume(): raise LLMBudgetExceeded("daily LLM call budget reached")


llm.on_call = _record_llm_call  # count every HTTP request through the Apertus client


def _client_ip(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    if TRUSTED_PROXY_HOPS <= 0:
        return peer
    hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",") if h.strip()]
    return hops[-TRUSTED_PROXY_HOPS] if len(hops) >= TRUSTED_PROXY_HOPS else peer


def _limited(message: str, retry_after: int) -> JSONResponse:
    return JSONResponse(status_code=429, content={"detail": message, "retry_after": retry_after}, headers={"Retry-After": str(retry_after)})


def _load() -> None:
    t0 = time.time()
    try:
        meta = {}  # filter fields not carried in records.jsonl
        for l in open(OUT / "stapfer_documents.jsonl", encoding="utf-8"):
            d = json.loads(l)
            meta[d["doc_id"]] = {"conf": (d["schools"] or [{}])[0].get("confession"),
                                 "district": (d["places"] or [{}])[0].get("district_today")}
        for l in open(OUT / "records.jsonl", encoding="utf-8"):
            r = json.loads(l); RECORDS[r["record_id"]] = r
            pl = next((p for p in r.get("places") or [] if p.get("lat")), None)
            if pl:
                org = (r.get("organisations") or [{}])[0]
                pupils = [x["count"] for x in r["quantities"]["pupils"]]
                PLACES.append({"id": r["record_id"], "name": pl["name"], "today": pl.get("municipality_today"), "school": org.get("name"),
                               "type": org.get("type"), "lang": r["language"], "pupils": max(pupils) if pupils else None,
                               **meta.get(r["record_id"], {}), "lat": pl["lat"], "lon": pl["lon"], "url": r["provenance"]["viewer_url"]})
        for r in qa.onboarded_records():  # datasets added with archai.onboard --publish
            RECORDS[r["record_id"]] = r
        state["idx"] = qa.Index()
    except Exception as e:  # surfaced through /api/health instead of killing the server
        state["error"] = f"{type(e).__name__}: {e}"
    state["seconds"] = round(time.time() - t0, 1)
    print(f"[archai] index ready in {state['seconds']}s, {len(RECORDS)} records, error={state['error']}", flush=True)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    threading.Thread(target=_load, daemon=True).start()  # the page is reachable while the index warms up
    yield


app = FastAPI(title="ArchAI – Deciphering Swiss archives with Apertus", lifespan=lifespan)


class Ask(BaseModel):
    question: str = Field(min_length=2, max_length=500)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ready": state["idx"] is not None, "error": state["error"], "build_seconds": state["seconds"],
            "records": len(RECORDS), "apertus_configured": llm.KEY not in ("", "none"), "model": llm.MODEL}


@app.post("/api/ask")
async def ask(body: Ask, request: Request) -> Any:
    key = _client_ip(request)
    allowed, retry_after = ASK_LIMITER.check(key)
    if not allowed:
        return _limited("Too many questions from this address, please wait and retry.", retry_after)
    if state["idx"] is None:
        raise HTTPException(503, state["error"] or "Index is still loading, try again in a minute.")
    q = body.question.strip()
    has_key = llm.KEY not in ("", "none")
    valid = qa.has_words(q)  # a wordless question is answered invalid_input without Apertus: charge no quota for it
    use_llm = valid and has_key and LLM_BUDGET.check()[0] and VISITOR_BUDGET.consume(key)  # no word, no key, no daily budget or no visitor quota -> no Apertus
    limited = valid and has_key and not use_llm
    try:
        out = await run_in_threadpool(qa.answer, state["idx"], q, 6, use_llm, REWRITE)
    except LLMBudgetExceeded:  # the budget ran out during this question: answer it again without Apertus
        limited = True
        out = await run_in_threadpool(qa.answer, state["idx"], q, 6, False, "off")
    if limited:
        out["apertus_limited"] = True
    for h in out["sources"]:  # coordinates for the map, from the record (database gazetteer)
        pl = next((p for p in (RECORDS.get(h["doc_id"]) or {}).get("places") or [] if p.get("lat")), None)
        h["geo"] = {"name": pl["name"], "lat": pl["lat"], "lon": pl["lon"]} if pl else None
    return out


@app.get("/api/places")
def places() -> list[dict[str, Any]]:
    return PLACES


# ---- game: guess where a 1799 school was from its own answers (place names masked) ----
CLUE_SECTIONS = {"III.12": "Pupils", "IV.16": "Teacher's pay", "II.7": "School books", "II.5": "What is taught",
                 "II.6": "When school is held", "IV.15": "Schoolhouse", "III.11.d": "Teacher's age", "III.11.e": "Teacher's family",
                 "II.9": "Hours per day", "IV.14": "School fees"}
BLOCK = re.compile(r"\[([IVX]+\.[^\]]*)\] (.*?)(?=\n\n\[|\Z)", re.S)


def _mask(text: str, names: list[str | None]) -> str:
    for n in sorted({n for n in names if n and len(n) >= 3}, key=len, reverse=True):
        text = re.sub(re.escape(n), "▇▇▇", text, flags=re.I)
        for part in re.split(r"[\s,/()-]+", n):  # "Lausanne, Saint Laurent" -> also mask the parts
            if len(part) >= 4:
                text = re.sub(rf"\b{re.escape(part)}\b", "▇▇▇", text, flags=re.I)
    return text


def game_round(rid: str) -> dict[str, Any] | None:
    r = RECORDS[rid]
    pl = next((p for p in r["places"] if p.get("lat")), None)
    names = [p["name"] for p in r["places"]] + [p.get("municipality_today") for p in r["places"]] + \
            [o["name"] for o in r.get("organisations") or []] + [x["name"] for x in r.get("persons") or []]
    clues, seen = [], set()
    for qno, text in BLOCK.findall(r["text"]):
        sec = next((k for k in CLUE_SECTIONS if qno == k or qno.startswith(k + ".")), None)
        t = " ".join(text.split())
        if not sec or sec in seen or not (12 <= len(t) <= 260):
            continue
        seen.add(sec)
        clues.append({"topic": CLUE_SECTIONS[sec], "question_no": qno, "text": _mask(t, names)})
    if len(clues) < 3 or not pl:
        return None
    pupils = r["quantities"]["pupils"]
    return {"id": rid, "language": r["language"], "clues": clues[:4],
            "reveal": {"lat": pl["lat"], "lon": pl["lon"], "name_1799": pl["name"], "municipality_today": pl.get("municipality_today"),
                       "school": (r.get("organisations") or [{}])[0].get("name"), "teacher": ", ".join(x["name"] for x in r.get("persons") or []),
                       "pupils": max(x["count"] for x in pupils) if pupils else None,  # largest count stated (sheets list winter/summer/total)
                       "signature": r["provenance"]["archive_signature"], "url": r["provenance"]["viewer_url"]}}


class Round(BaseModel):
    ids: list[str] = []      # pool from the map filters; empty = all schools
    exclude: list[str] = []  # sheets already played this game


@app.post("/api/game/round")
def game(body: Round) -> dict[str, Any]:
    if not PLACES:
        raise HTTPException(503, "Records are still loading.")
    skip = set(body.exclude)
    pool = [i for i in body.ids if i in RECORDS and i not in skip] if body.ids else [p["id"] for p in PLACES if p["id"] not in skip]
    for rid in random.sample(pool, len(pool)):
        if g := game_round(rid):
            return g
    raise HTTPException(404, "No playable sheet in this selection: widen the filters.")


@app.get("/api/record/{record_id:path}")
def record(record_id: str) -> dict[str, Any]:
    if not RECORDS and state["idx"] is None:
        raise HTTPException(503, "Records are still loading.")
    if record_id not in RECORDS:
        raise HTTPException(404, f"No record {record_id!r}")
    return RECORDS[record_id]


@app.get("/api/metrics")
def metrics() -> dict[str, Any]:
    return {"metrics": json.loads((OUT / "metrics.json").read_text()),
            "bern_eval": json.loads((OUT / "bern_eval.json").read_text())}


@app.get("/api/site")
async def site_data() -> dict[str, Any]:
    """Real examples for every tab of the presentation site (archai.site); the simulator's example answers join once
    they have run through the answer path in the background."""
    if state["idx"] is None:
        raise HTTPException(503, state["error"] or "Index is still loading, try again in a minute.")
    from archai import site
    out = await run_in_threadpool(site.build, state["idx"], RECORDS, game_round, json.loads((OUT / "metrics.json").read_text()))
    return out | {"sim": site.sim_answers(state["idx"], llm.KEY not in ("", "none"))}


@app.get("/api/stats")
def corpus_stats(query: str = "all", section: str | None = None, page: int | None = None) -> dict[str, Any]:
    """Aggregates over the whole corpus in SQL (stats.py / DuckDB); each block names the rows it counted."""
    try:
        return stats.summary(query=query, section=section, page=page)
    except stats.CorpusMissing as e:
        raise HTTPException(503, str(e)) from e
    except (stats.UnsupportedQuery, stats.InvalidFilter) as e:
        raise HTTPException(400, str(e)) from e


@app.get("/")
def index() -> RedirectResponse:  # a redirect, not the page itself: the site loads ./support.js relative to /site/
    return RedirectResponse("site/")


# the ArchAI presentation site (6 tabs); its Q&A simulator calls /api/ask and its evidence tab /api/metrics
app.mount("/site", StaticFiles(directory=ROOT / "static" / "site", html=True), name="site")


if __name__ == "__main__":  # uv run app.py  ->  http://127.0.0.1:8791 (PORT=9000 uv run app.py for another port)
    import uvicorn
    port = int(os.environ.get("PORT", "8791"))
    print(f"\n  ArchAI:   http://127.0.0.1:{port}\n"
          f"  Apertus:  {'on' if llm.KEY not in ('', 'none') else 'off (no key in .env: cited passages only)'}\n", flush=True)
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=port)
