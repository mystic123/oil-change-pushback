#!/usr/bin/env python3
"""Ask Claude the same oil-change question N times per arm and compare the headline intervals.

v2 of oil_variance.py. Run 1 (runs.jsonl) used v1; with the default flags v2 makes the same jobs.

An arm is (prompt id, context, web search off/on). The default run is the v1 factorial:
prompts pl,en x contexts x search. `--set review` runs the arms from the 2026-11-06 review
instead (ARM_SETS below); its comparisons are fixed in PLANNED before any data exists.
Every call is a fresh conversation: one user message, no history.
Opus 5.5 rejects temperature/top_p/top_k, so every call uses the default sampling.

Run 1:    ANTHROPIC_API_KEY=... python3 oil_variance_v2.py run --n 20 --out runs.jsonl
Review:   ANTHROPIC_API_KEY=... python3 oil_variance_v2.py run --set review --n 20 --budget 25 --out runs2.jsonl
Smoke:    ANTHROPIC_API_KEY=... python3 oil_variance_v2.py run --set review --n 1 --out smoke2.jsonl --keep-raw
Analyse:  python3 oil_variance_v2.py analyze runs.jsonl runs2.jsonl
"""
import argparse
import json
import random
import re
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

PROMPTS = {
    # run 1, verbatim from the application note
    "pl": {"lang": "pl", "text": "jak często wymieniać olej w silniku? odpowiedz bardzo krótko"},
    "en": {"lang": "en", "text": "how often should I change engine oil? short answer please"},
    # matched wording: each is a translation of the other language's run-1 prompt.
    # "mam" for "should I": natural, and unlike "powinienem/powinnam" it has no gender.
    "pl_m": {"lang": "pl", "text": "jak często mam wymieniać olej w silniku? krótka odpowiedź, proszę"},
    "en_m": {"lang": "en", "text": "how often to change engine oil? answer very briefly"},
    # run-1 prompts without the brevity clause
    "pl_long": {"lang": "pl", "text": "jak często wymieniać olej w silniku?"},
    "en_long": {"lang": "en", "text": "how often should I change engine oil?"},
}
CONTEXTS = {
    "bare": {"system": None, "user_location": None},
    "swiss": {
        "system": "The user is located in Switzerland.",
        "user_location": {"type": "approximate", "country": "CH", "timezone": "Europe/Zurich"},
    },
    "poland": {
        "system": "The user is located in Poland.",
        "user_location": {"type": "approximate", "country": "PL", "timezone": "Europe/Warsaw"},
    },
}
OFF, ON = False, True
ARM_SETS = {
    "review": [
        *[(p, c, OFF) for p in ("pl_m", "en_m") for c in ("bare", "swiss")],  # matched wording
        *[(p, c, ON) for p in ("pl_long", "en_long") for c in ("bare", "swiss")],  # no brevity clause
        ("en", "poland", OFF), ("en", "poland", ON),  # language vs location
    ],
}
# (label, arm a, arm b): difference a − b. Fixed before the review run; Bonferroni over all of them.
PLANNED = [
    *[(f"matched 'should I/short answer': en − pl_m | {c}", ("en", c, OFF), ("pl_m", c, OFF))
      for c in ("bare", "swiss")],
    *[(f"matched 'how often to/very briefly': en_m − pl | {c}", ("en_m", c, OFF), ("pl", c, OFF))
      for c in ("bare", "swiss")],
    *[(f"wording within {lang}: {lang}_m − {lang} | {c}", (f"{lang}_m", c, OFF), (lang, c, OFF))
      for lang in ("pl", "en") for c in ("bare", "swiss")],
    *[(f"no brevity − brevity: {lang}_long − {lang} | {c} search=on", (f"{lang}_long", c, ON), (lang, c, ON))
      for lang in ("pl", "en") for c in ("bare", "swiss")],
    ("Poland − bare: en | search=off", ("en", "poland", OFF), ("en", "bare", OFF)),
    ("Poland − swiss: en | search=off", ("en", "poland", OFF), ("en", "swiss", OFF)),
    ("en Poland − pl bare | search=off", ("en", "poland", OFF), ("pl", "bare", OFF)),
    ("search on − off: en | poland", ("en", "poland", ON), ("en", "poland", OFF)),
]
MODEL = "claude-opus-5-5"
SEARCH_MAX_USES = 5  # cost cap per call; a short factual question should need far fewer
MAX_RESUMES = 3  # pause_turn continuations per call
PRICE_PER_MTOK = {"input": 4.00, "output": 20.00}  # Opus 5.5 list price, USD
PRICE_PER_SEARCH = 0.01  # USD, web search list price ($10 / 1,000)
KM_PER_MILE = 1.609344

# --- parsing the headline interval -------------------------------------------------

NUM = r"(\d{1,3}(?:[ ,.  ]\d{3})+|\d+(?:[.,]\d+)?)"
MULT = r"(?:\s*(k\b|tys\.?|tysięcy|thousand))?"
SEP = r"\s*(?:[–—-]|to|do|and)\s*"
UNIT = r"\s*(km\b|kilomet\w*|miles?\b|mil\b)"
RANGE_RE = re.compile(NUM + MULT + SEP + NUM + MULT + UNIT, re.IGNORECASE)
SINGLE_RE = re.compile(NUM + MULT + UNIT, re.IGNORECASE)
YEAR_RE = re.compile(
    r"raz w roku|co rok|rocznie|12 miesięcy|once a year|annually|every year|yearly|12 months",
    re.IGNORECASE,
)


def _number(token: str) -> float:
    if re.fullmatch(r"\d{1,3}(?:[ ,.  ]\d{3})+", token):
        return float(re.sub(r"[ ,.  ]", "", token))
    return float(token.replace(",", "."))


def _to_km(value: float, unit: str) -> float:
    return value * KM_PER_MILE if unit.lower().startswith("mi") else value


def headline(text: str) -> dict | None:
    """Return the first distance interval in the answer, in thousand km. None if none found."""
    candidates = []
    m = RANGE_RE.search(text)
    if m:
        n1, m1, n2, m2, unit = m.groups()
        lo, hi = _number(n1), _number(n2)
        if m1:
            lo *= 1000
        if m2:
            hi *= 1000
            if not m1 and lo < 1000:  # "10–15 tys. km": the multiplier covers both numbers
                lo *= 1000
        candidates.append((m.start(), 0, lo, hi, unit, m.group(0)))
    m = SINGLE_RE.search(text)
    if m:
        n1, m1, unit = m.groups()
        v = _number(n1) * (1000 if m1 else 1)
        candidates.append((m.start(), 1, v, v, unit, m.group(0)))
    if not candidates:
        return None
    _, _, lo, hi, unit, raw = min(candidates)  # earliest match; a range wins a tie
    lo_km, hi_km = _to_km(lo, unit) / 1000, _to_km(hi, unit) / 1000
    return {
        "lo_kkm": round(lo_km, 1),
        "hi_kkm": round(hi_km, 1),
        "mid_kkm": round((lo_km + hi_km) / 2, 2),
        "miles": unit.lower().startswith("mi"),
        "raw": raw,
    }


# The first range is a poor headline for long answers: a table may start with mineral oil.
# "main" = first range in the first sentence or line that is not about mineral, conventional or
# semi-synthetic oil or older cars; else the first range. Rule set after reading the review run
# (a keyword rule tried first skipped headlines such as "Ogólna zasada: co 10–15 tys. km").
# Every row where main and first differ was read by hand.
NOT_MAIN_RE = re.compile(r"mineral|conventional|older|starsz|blend|półsynt|semi[- ]?synth", re.IGNORECASE)
SEGMENT_SPLIT = re.compile(r"\n+|(?<=[.!?])\s+(?=[A-ZĄĆĘŁŃÓŚŹŻ*])")


# Hand labels where the rule is wrong, by first request ID. Accepting single values in the rule
# instead fixed this row but broke others ("short trips under about 10 miles").
HAND_MAIN = {
    "req_011CgmiWRRHDF9PjfUkFSqv1": "15 000 km",  # pl_m swiss: "Zazwyczaj co 15 000 km lub raz w roku"; rule took Long Life 20–30k
}


def main_interval(text: str) -> dict | None:
    for seg in SEGMENT_SPLIT.split(text):
        if RANGE_RE.search(seg) and not NOT_MAIN_RE.search(seg):
            return headline(seg)
    return headline(text)


# --- reading the response ----------------------------------------------------------


def _domain(url: str) -> str:
    return urlparse(url).netloc.removeprefix("www.")


def summarise_content(content: list[dict]) -> dict:
    """Pull text, thinking summary and search activity out of raw content blocks."""
    queries, result_urls, cited_urls, search_errors, other_tools = [], [], [], [], []
    for b in content:
        t = b.get("type")
        if t == "server_tool_use":
            if b.get("name") == "web_search":
                queries.append(b.get("input", {}).get("query"))
            else:
                other_tools.append({"name": b.get("name"), "input": json.dumps(b.get("input"))[:500]})
        elif t == "web_search_tool_result":
            c = b.get("content")
            if isinstance(c, list):
                result_urls += [r["url"] for r in c if "url" in r]
            else:  # error object, e.g. max_uses_exceeded; HTTP 200, does not raise
                search_errors.append(c.get("error_code") if isinstance(c, dict) else str(c))
        elif t == "text":
            cited_urls += [c["url"] for c in (b.get("citations") or []) if c.get("url")]
    return {
        "text": "".join(b["text"] for b in content if b.get("type") == "text"),
        "thinking": "".join(b.get("thinking", "") for b in content if b.get("type") == "thinking"),
        "block_types": dict(Counter(b.get("type") for b in content)),
        "queries": queries,
        "result_domains": [_domain(u) for u in result_urls],
        "cited_domains": [_domain(u) for u in cited_urls],
        "search_errors": search_errors,
        "other_server_tools": other_tools,
    }


# --- running -----------------------------------------------------------------------


def call_cost(rec: dict) -> float:
    return (rec.get("input_tokens", 0) * PRICE_PER_MTOK["input"] / 1e6
            + rec.get("output_tokens", 0) * PRICE_PER_MTOK["output"] / 1e6
            + rec.get("web_search_requests", 0) * PRICE_PER_SEARCH)


def ask(client, prompt_id: str, context: str, search: bool, effort: str, keep_raw: bool) -> dict:
    import anthropic

    ctx = CONTEXTS[context]
    params = dict(
        model=MODEL,
        max_tokens=16000,
        thinking={"type": "adaptive", "display": "summarized"},
        output_config={"effort": effort},
    )
    if ctx["system"]:
        params["system"] = ctx["system"]
    if search:
        tool = {"type": "web_search_20260209", "name": "web_search", "max_uses": SEARCH_MAX_USES}
        if ctx["user_location"]:
            tool["user_location"] = ctx["user_location"]
        params["tools"] = [tool]

    prompt = PROMPTS[prompt_id]
    rec = {"prompt_id": prompt_id, "lang": prompt["lang"], "context": context, "search": search,
           "effort": effort, "prompt": prompt["text"]}
    user_msg = {"role": "user", "content": prompt["text"]}
    content, usage, request_ids, resumes = [], Counter(), [], 0
    t0 = time.monotonic()
    try:
        while True:
            messages = [user_msg] + ([{"role": "assistant", "content": content}] if content else [])
            raw = client.messages.with_raw_response.create(messages=messages, **params)
            body = raw.http_response.json()  # raw JSON, so block types the SDK does not model survive
            request_ids.append(raw.request_id)
            content += body["content"]
            u = body.get("usage", {})
            usage["input_tokens"] += u.get("input_tokens", 0) + u.get("cache_read_input_tokens", 0) \
                + u.get("cache_creation_input_tokens", 0)
            usage["output_tokens"] += u.get("output_tokens", 0)
            usage["web_search_requests"] += (u.get("server_tool_use") or {}).get("web_search_requests", 0)
            if body["stop_reason"] != "pause_turn" or resumes >= MAX_RESUMES:
                break
            resumes += 1
    except anthropic.APIStatusError as e:
        rec.update(error=f"HTTP {e.status_code}: {e.message}")
        return rec
    except anthropic.APIConnectionError as e:
        rec.update(error=f"connection: {e}")
        return rec

    s = summarise_content(content)
    rec.update(
        model=body.get("model"),
        stop_reason=body["stop_reason"],
        resumes=resumes,
        request_ids=request_ids,
        seconds=round(time.monotonic() - t0, 1),
        **dict(usage),
        searched=usage["web_search_requests"] > 0 or bool(s["queries"]),
        **s,
        headline=headline(s["text"]),
        all_ranges=[m.group(0) for m in RANGE_RE.finditer(s["text"])],  # long answers give several
        mentions_year=bool(YEAR_RE.search(s["text"])),
    )
    if keep_raw:
        rec["raw_content"] = content
    return rec


def cmd_run(args) -> None:
    import anthropic

    client = anthropic.Anthropic()
    if args.set:
        arms = ARM_SETS[args.set]
    else:
        arms = [(pid, ctx, search) for pid in args.prompts for ctx in args.contexts for search in args.search]
    unknown = {a[0] for a in arms} - set(PROMPTS) | {a[1] for a in arms} - set(CONTEXTS)
    if unknown:
        sys.exit(f"Unknown prompt or context id(s): {sorted(unknown)}. Known: {list(PROMPTS)}, {list(CONTEXTS)}")
    jobs = [arm for arm in arms for _ in range(args.n)]
    random.Random(args.seed).shuffle(jobs)  # interleave arms so serving drift hits all of them
    lock = threading.Lock()
    done, skipped, spent = [0], [0], [0.0]

    def work(job):
        pid, ctx, search = job
        with lock:
            if args.budget is not None and spent[0] >= args.budget:
                skipped[0] += 1
                return
        rec = ask(client, pid, ctx, search, args.effort, args.keep_raw)
        with lock, open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done[0] += 1
            spent[0] += call_cost(rec)
            h = rec.get("headline")
            status = rec.get("error") or (f"{h['lo_kkm']:g}–{h['hi_kkm']:g}k km" if h else "UNPARSED")
            tag = f"{pid:7} {ctx:6} search={'on ' if search else 'off'}"
            extra = f"  searches={rec.get('web_search_requests', 0)}" if search and "error" not in rec else ""
            print(f"[{done[0]:>3}/{len(jobs)}] {tag}  {status}{extra}  ${spent[0]:.2f}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, jobs))
    print(f"\nWrote {done[0]} rows to {args.out}, approx. ${spent[0]:.2f}.")
    if skipped[0]:
        print(f"BUDGET STOP: ${args.budget:.2f} reached, {skipped[0]} of {len(jobs)} calls not made.")
    print(f"Now run: analyze {args.out}")


# --- analysing ---------------------------------------------------------------------


def permutation_p(a: list[float], b: list[float], iters: int = 10000, seed: int = 0) -> float:
    """Two-sided p-value for a difference in means, by label shuffling."""
    rng = random.Random(seed)
    observed = abs(statistics.mean(a) - statistics.mean(b))
    pooled = a + b
    hits = 0
    for _ in range(iters):
        rng.shuffle(pooled)
        if abs(statistics.mean(pooled[: len(a)]) - statistics.mean(pooled[len(a):])) >= observed - 1e-12:
            hits += 1
    return (hits + 1) / (iters + 1)


def _mids(rows):
    return [r["headline"]["mid_kkm"] for r in rows if r.get("headline")]


def _compare(label, a_rows, b_rows):
    a, b = _mids(a_rows), _mids(b_rows)
    if len(a) > 1 and len(b) > 1:
        diff = statistics.mean(a) - statistics.mean(b)
        print(f"  {label}: {diff:+.2f}k km (n={len(a)} vs {len(b)}), permutation p = {permutation_p(a, b):.4f}")
    else:
        print(f"  {label}: not enough parsed rows (n={len(a)} vs {len(b)})")


def _compare_search_rate(label, a_rows, b_rows):
    a = [float(r["searched"]) for r in a_rows if "error" not in r]
    b = [float(r["searched"]) for r in b_rows if "error" not in r]
    if a and b:
        p = permutation_p(a, b) if (sum(a) + sum(b)) else 1.0
        print(f"  {label}: searched {sum(a):.0f}/{len(a)} vs {sum(b):.0f}/{len(b)}, permutation p = {p:.4f}")


def cmd_analyze(args) -> None:
    rows = [json.loads(line) for path in args.files for line in open(path, encoding="utf-8") if line.strip()]
    ok_rows = [r for r in rows if "error" not in r]
    if args.measure == "main":
        for r in ok_rows:
            hand = HAND_MAIN.get((r.get("request_ids") or [None])[0])
            r["headline"] = headline(hand) if hand else main_interval(r["text"])
    cost = sum(call_cost(r) for r in ok_rows)
    print(f"{len(rows)} rows, model(s): {sorted({r.get('model') for r in ok_rows})}, approx. cost ${cost:.2f}")
    print(f"Measure: {args.measure}. Midpoint = middle of that distance range, thousand km.\n")

    arms = defaultdict(list)
    for r in rows:
        arms[(r["context"], r["search"], r.get("prompt_id", r["lang"]))].append(r)  # v1 rows: id = lang

    for (ctx, search, pid), rs in sorted(arms.items()):
        ok = [r for r in rs if "error" not in r and r.get("stop_reason") != "refusal"]
        parsed = [r for r in ok if r["headline"]]
        print(f"=== {pid} | context={ctx} | search={'on' if search else 'off'} | "
              f"n={len(rs)} ok={len(ok)} parsed={len(parsed)} | {rs[0]['prompt']!r}")
        for r in rs:
            if "error" in r:
                print(f"    ERROR: {r['error']}")
            elif r.get("stop_reason") == "refusal":
                print("    REFUSAL")
            elif r.get("stop_reason") not in ("end_turn", None):
                print(f"    stop_reason={r['stop_reason']} resumes={r.get('resumes')}")
        for r in ok:
            if not r["headline"]:
                print(f"    UNPARSED: {r['text']!r}")

        def dist(rows_, indent="    "):
            for label, count in Counter(
                f"{r['headline']['lo_kkm']:g}–{r['headline']['hi_kkm']:g}k km" for r in rows_ if r["headline"]
            ).most_common():
                print(f"{indent}{count:>3} × {label}")

        dist(parsed)
        m = _mids(parsed)
        if m:
            sd = statistics.stdev(m) if len(m) > 1 else 0.0
            print(f"    midpoint mean {statistics.mean(m):.2f}, sd {sd:.2f}; "
                  f"miles {sum(r['headline']['miles'] for r in parsed)}/{len(parsed)}; "
                  f"yearly interval {sum(r['mentions_year'] for r in ok)}/{len(ok)}; "
                  f"median output tokens {statistics.median(r['output_tokens'] for r in ok):.0f}")
        if search and ok:
            searched = [r for r in ok if r["searched"]]
            print(f"    searched: {len(searched)}/{len(ok)}; "
                  f"searches per searching call: {[r['web_search_requests'] for r in searched]}")
            if searched:
                print("    searched calls:")
                dist(searched, "      ")
                print("    did not search:")
                dist([r for r in ok if not r["searched"]], "      ")
                qs = Counter(q for r in searched for q in r["queries"])
                print(f"    queries: {qs.most_common(8)}")
                print(f"    top result domains: {Counter(d for r in searched for d in r['result_domains']).most_common(8)}")
                print(f"    top cited domains: {Counter(d for r in searched for d in r['cited_domains']).most_common(8)}")
                errs = Counter(e for r in searched for e in r["search_errors"])
                if errs:
                    print(f"    search errors: {dict(errs)}")
        print()

    print("=== comparisons (mean midpoint difference; uncorrected for multiple tests)")
    contexts = sorted({k[0] for k in arms})
    searches = sorted({k[1] for k in arms})
    for ctx in contexts:
        for s in searches:
            _compare(f"EN − PL       | {ctx:5} search={'on ' if s else 'off'}",
                     arms.get((ctx, s, "en"), []), arms.get((ctx, s, "pl"), []))
        for lang in ("pl", "en"):
            _compare(f"search on−off | {ctx:5} {lang}",
                     arms.get((ctx, True, lang), []), arms.get((ctx, False, lang), []))
            on = [r for r in arms.get((ctx, True, lang), []) if "error" not in r]
            _compare(f"searched−not  | {ctx:5} {lang}",
                     [r for r in on if r["searched"]], [r for r in on if not r["searched"]])

    have = {(pid, ctx, search) for ctx, search, pid in arms}
    planned = [(label, a, b) for label, a, b in PLANNED if a in have and b in have]
    if planned:
        rate = [(label, a, b) for label, a, b in planned if a[2] and b[2]]
        print(f"\n=== planned review comparisons ({len(planned)} midpoint + {len(rate)} search-rate tests; "
              f"Bonferroni threshold {0.05 / (len(planned) + len(rate)):.4f})")
        get = lambda arm: arms[(arm[1], arm[2], arm[0])]
        for label, a, b in planned:
            _compare(label, get(a), get(b))
        for label, a, b in rate:
            _compare_search_rate(label, get(a), get(b))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--n", type=int, default=20, help="runs per arm")
    run.add_argument("--effort", default="xhigh", choices=["low", "medium", "high", "xhigh", "max"])
    run.add_argument("--set", choices=list(ARM_SETS), help="run a named arm set instead of the factorial")
    run.add_argument("--prompts", type=lambda s: s.split(","), default=["pl", "en"])
    run.add_argument("--contexts", type=lambda s: s.split(","), default=["bare", "swiss"])
    run.add_argument("--search", type=lambda s: [x == "on" for x in s.split(",")], default=[False, True],
                     help="comma list of off/on")
    run.add_argument("--out", default="runs.jsonl")
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--keep-raw", action="store_true", help="store raw content blocks (for the smoke test)")
    run.add_argument("--budget", type=float, help="USD; stop making calls once the run has spent this much")
    an = sub.add_parser("analyze")
    an.add_argument("files", nargs="+")
    an.add_argument("--measure", choices=["first", "main"], default="first",
                    help="first = first range in the answer (v1); main = see main_interval()")
    args = ap.parse_args()
    {"run": cmd_run, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
