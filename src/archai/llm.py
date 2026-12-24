"""Robust Apertus client for any OpenAI-compatible endpoint (local llama.cpp or hosted).

Retries with backoff, JSON repair, schema checks, and a circuit breaker: once the endpoint keeps failing,
callers get None and the pipeline falls back to deterministic-only output instead of crashing."""
import contextvars, json, os, re, time, urllib.error, urllib.request
from contextlib import contextmanager
from pathlib import Path

_ENV = Path(os.environ.get("ARCHAI_ENV", Path.home() / ".config/archai/apertus.env"))
if _ENV.exists():  # secrets live outside the repo; real env vars win
    for _l in _ENV.read_text().splitlines():
        if "=" in _l and not _l.startswith("#"):
            _k, _v = _l.split("=", 1); os.environ.setdefault(_k.strip(), _v.strip())

BASE = os.environ.get("APERTUS_BASE_URL", "http://127.0.0.1:8081/v1").rstrip("/")
KEY = os.environ.get("APERTUS_API_KEY", "none")
MODEL = os.environ.get("APERTUS_MODEL", "apertus-v1-5-8b")
TIMEOUT = float(os.environ.get("APERTUS_TIMEOUT", "600"))
SYSTEM = "You are a careful Swiss archivist. Use only facts present in the input. Reply with JSON only."
_fails = {"n": 0}
MAX_CONSECUTIVE_FAILS = 3
on_call = None  # optional hook before each endpoint request; may raise CallBlocked to stop it (web app daily budget)


class CallBlocked(RuntimeError):
    """Raised by on_call. qa.answer adds the requests the question had already sent as `requests`."""
    requests = ()


def available(timeout=5):
    try:
        req = urllib.request.Request(BASE + "/models", headers={"Authorization": f"Bearer {KEY}"})
        with urllib.request.urlopen(req, timeout=timeout):
            return True
    except Exception:
        return False


def extract_json(s):
    """Parse the first balanced JSON object in s (handles ```json fences and trailing chatter)."""
    if not s:
        return None
    s = re.sub(r"^```(?:json)?|```$", "", s.strip(), flags=re.M)
    start = s.find("{")
    while start != -1:
        depth, instr, esc = 0, False, False
        for i in range(start, len(s)):
            ch = s[i]
            if instr:
                esc = (ch == "\\" and not esc)
                if ch == '"' and not esc:
                    instr = False
                continue
            if ch == '"':
                instr = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(s[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = s.find("{", start + 1)
    return None


def check_schema(obj, schema):
    """schema: {key: type or tuple of types}. Coerces str->[str] for list fields, drops wrong types. Returns problems."""
    problems = []
    for k, t in schema.items():
        v = obj.get(k)
        if v is None:
            problems.append(f"missing:{k}"); continue
        if t is list and isinstance(v, str):
            obj[k] = [v]
        elif not isinstance(v, t):
            problems.append(f"type:{k}"); obj.pop(k)
    return problems


_requests = contextvars.ContextVar("apertus_requests", default=None)


@contextmanager
def count_requests():
    """Collects (model, ok) for every HTTP request sent inside the block, retries included. Worker threads do not
    inherit the context: wrap what they run in `counted`."""
    log = []
    token = _requests.set(log)
    try:
        yield log
    finally:
        _requests.reset(token)


def counted(fn):
    """fn, reporting to the caller's count_requests block when a thread pool runs it."""
    log = _requests.get()

    def run(*a, **k):
        token = _requests.set(log)
        try:
            return fn(*a, **k)
        finally:
            _requests.reset(token)
    return run


def _post(body):
    if on_call is not None:
        on_call()
    log, ok = _requests.get(), False
    try:
        d = _send(body)
        ok = True
        return d
    finally:
        if log is not None:
            log.append((body["model"], ok))


def _send(body):
    req = urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.load(r)


def chat_json(prompt, schema=None, max_tokens=400, retries=3, temperature=0.0):
    """Returns (obj or None, meta). meta records attempts, seconds, usage, errors — written into traces."""
    meta = {"model": MODEL, "attempts": 0, "errors": [], "seconds": 0.0}
    if _fails["n"] >= MAX_CONSECUTIVE_FAILS:
        meta["errors"].append("circuit_open"); return None, meta
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    t0 = time.time()
    for a in range(retries):
        meta["attempts"] = a + 1
        body = {"model": MODEL, "temperature": temperature, "max_tokens": max_tokens, "messages": msgs,
                "response_format": {"type": "json_object"}}
        try:
            d = _post(body)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            meta["errors"].append(f"{type(e).__name__}: {str(e)[:120]}")
            time.sleep(min(2 ** a, 8)); continue
        content = d["choices"][0]["message"].get("content") or ""
        meta["usage"] = d.get("usage", {})
        obj = extract_json(content)
        if obj is None:
            meta["errors"].append("invalid_json")
            msgs = msgs[:2] + [{"role": "assistant", "content": content[:2000]},
                               {"role": "user", "content": "That was not valid JSON. Reply again with one JSON object only."}]
            continue
        if schema:
            meta["schema_problems"] = check_schema(obj, schema)
        _fails["n"] = 0; meta["seconds"] = round(time.time() - t0, 1)
        return obj, meta
    _fails["n"] += 1; meta["seconds"] = round(time.time() - t0, 1)
    return None, meta


def chat_tools(messages, tools, max_tokens=400, retries=3):
    """Native (OpenAI-style) tool calling. Returns (assistant message or None, meta). meta["tools_unsupported"] is set
    when the endpoint rejects the tools parameter (e.g. a llama.cpp server without a tool template): use the JSON protocol."""
    meta = {"model": MODEL, "attempts": 0, "errors": []}
    if _fails["n"] >= MAX_CONSECUTIVE_FAILS:
        meta["errors"].append("circuit_open"); return None, meta
    t0 = time.time()
    for a in range(retries):
        meta["attempts"] = a + 1
        try:
            d = _post({"model": MODEL, "temperature": 0, "max_tokens": max_tokens, "messages": messages,
                       "tools": tools, "tool_choice": "auto", "parallel_tool_calls": True})
        except urllib.error.HTTPError as e:
            body = e.read()[:300].decode("utf-8", "replace")
            if e.code in (400, 422) and re.search(r"invalid tool call", body, re.I):
                meta["invalid_tool_call"] = True; meta["errors"].append(f"HTTP {e.code}: {body[:120]}")
                return None, meta  # the model produced a call the server could not parse: caller decides (retry / fall back)
            if e.code in (400, 422) and re.search(r"tool|function", body, re.I):
                meta["tools_unsupported"] = True; meta["errors"].append(f"HTTP {e.code}: {body[:120]}")
                return None, meta
            meta["errors"].append(f"HTTP {e.code}: {body[:120]}"); time.sleep(min(2 ** a, 8)); continue
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            meta["errors"].append(f"{type(e).__name__}: {str(e)[:120]}"); time.sleep(min(2 ** a, 8)); continue
        _fails["n"] = 0
        meta.update(seconds=round(time.time() - t0, 1), usage=d.get("usage", {}), finish=d["choices"][0].get("finish_reason"))
        return d["choices"][0]["message"], meta
    _fails["n"] += 1; meta["seconds"] = round(time.time() - t0, 1)
    return None, meta


def token_confidence(logprobs):
    """Summaries of the final layer's token probabilities (softmax of the logits) for one generated answer."""
    import math
    toks = (logprobs or {}).get("content") or []
    if not toks:
        return None
    p = [math.exp(t["logprob"]) for t in toks]
    txt = [t["token"] for t in toks]
    num = [pi for pi, t in zip(p, txt, strict=False) if any(ch.isdigit() for ch in t)]
    cite, inside = [], False  # tokens between "[" and "]"
    for pi, t in zip(p, txt, strict=False):
        if "[" in t:
            inside = True
        if inside and any(ch.isdigit() for ch in t):
            cite.append(pi)
        if "]" in t:
            inside = False
    return {"tokens": len(p), "mean_prob": round(math.exp(sum(t["logprob"] for t in toks) / len(toks)), 4),
            "min_prob": round(min(p), 4), "share_below_50": round(sum(x < .5 for x in p) / len(p), 4),
            "min_number_prob": round(min(num), 4) if num else None, "min_citation_prob": round(min(cite), 4) if cite else None}


def chat_text(prompt, max_tokens=300, retries=3, logprobs=False):
    meta = {"model": MODEL, "attempts": 0, "errors": []}
    if _fails["n"] >= MAX_CONSECUTIVE_FAILS:
        meta["errors"].append("circuit_open"); return None, meta
    for a in range(retries):
        meta["attempts"] = a + 1
        try:
            body = {"model": MODEL, "temperature": 0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}]}
            if logprobs:
                body["logprobs"] = True
            d = _post(body)
            _fails["n"] = 0
            if logprobs:
                meta["token_confidence"] = token_confidence(d["choices"][0].get("logprobs"))
            return d["choices"][0]["message"].get("content") or "", meta
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            meta["errors"].append(f"{type(e).__name__}: {str(e)[:120]}"); time.sleep(min(2 ** a, 8))
    _fails["n"] += 1
    return None, meta
