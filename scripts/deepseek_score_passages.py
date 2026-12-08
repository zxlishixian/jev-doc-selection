"""Score the same 500 x 20 passages with DeepSeek (cheapest model, thinking off), using Jev's prompt.

Supervisor's point 4 (12-07): a cheap general LLM as a pointwise ranker. Same questions, passages,
instructions and criteria as Jev (passage_helps_v1); only the model differs. The score is P("useful") read
from the logprobs of the first answer token, so ties are rare.

Steps; only `run` costs money (`balance` is free).

    # offline: build the requests from Jev's frozen requests (refuses to overwrite)
    python3 -I scripts/deepseek_score_passages.py prepare \
        --jev results/jev_scores/triviaqa_pilot500_v1 --out results/deepseek_scores/triviaqa_pilot500_flash_v2

    # free: show the account balance
    python3 -I scripts/deepseek_score_passages.py balance --env ../jev_searchaudit/.env.deepseek

    # paid: send at most --max-requests requests that were never attempted
    python3 -I scripts/deepseek_score_passages.py run --out results/deepseek_scores/triviaqa_pilot500_flash_v2 \
        --env ../jev_searchaudit/.env.deepseek --max-requests 1

    # offline: validate, write scores (also as results/rerank/deepseek-flash/scores.jsonl), summary, report
    python3 -I scripts/deepseek_score_passages.py report --out results/deepseek_scores/triviaqa_pilot500_flash_v2

Rules kept from the Jev scoring: the key is read from DEEPSEEK_API_KEY or the --env file into memory only,
passed to curl on stdin, never printed, and removed from any error text. Every request is logged in
attempts.jsonl before it is sent and is never sent again; failures are not retried (only `run --retry-failed`,
when the user asks, resends each failed request once). `run` stops after
--stop-after-errors failures in a row, and on HTTP 402 (insufficient balance) at once.
"""

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
import os
import http.client
import ssl
import sys
import threading
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jev_score_passages import (CRITERIA, INSTRUCTIONS, PROMPT_VERSION, now, quantiles,  # noqa: E402
                                read_jsonl, sha256_file)

BASE = "https://api.deepseek.com"
MODEL = "deepseek-flash"
# USD per 1M tokens, api-docs.deepseek.com/quick_start/pricing (read 2026-12-08). Peak = 2 x off-peak.
PRICE_OFFPEAK = {"cache_hit": 0.003, "cache_miss": 0.15, "output": 0.6}
PEAK_UTC = [(1, 4), (6, 10)]  # Mon-Fri, excluding Chinese public holidays (not modelled: counted as peak)
def system_text(instructions: str = INSTRUCTIONS, criteria: dict = CRITERIA) -> str:
    return (instructions + "\n\nChoose exactly one label:\n"
            + "\n".join(f"- {k}: {v}" for k, v in criteria.items())
            + "\n\nReply with the label only (useful or not_useful), nothing else.")


SYSTEM = system_text()  # passage_helps_v1; other prompts come from the Jev manifest at prepare time
MAX_TOKENS = 8
# temperature 0 makes the returned logprobs one-hot (chosen token 0.0, the rest -9999; seen in the v1 smoke
# test), so keep the model's own distribution: temperature 1. Only the first token's top logprobs are used.
TEMPERATURE = 1
TOP_LOGPROBS = 10


def build_body(state: str, system: str = SYSTEM) -> dict:
    # The fixed system message comes first so DeepSeek's prefix cache can serve it.
    return {"model": MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": state}],
            "thinking": {"type": "disabled"}, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
            "logprobs": True, "top_logprobs": TOP_LOGPROBS, "stream": False}


def is_peak(iso: str) -> bool:
    t = datetime.datetime.fromisoformat(iso).astimezone(datetime.timezone.utc)
    return t.weekday() < 5 and any(a <= t.hour < b for a, b in PEAK_UTC)


# ---------------------------------------------------------------- prepare
def prepare(args) -> None:
    out = args.out
    if os.path.exists(os.path.join(out, "manifest.json")):
        raise SystemExit(f"{out}/manifest.json exists: requests are frozen, not rebuilt. Use a new --out.")
    jm = json.load(open(os.path.join(args.jev, "manifest.json"), encoding="utf-8"))
    jreq = os.path.join(args.jev, "requests.jsonl")
    if sha256_file(jreq) != jm["requests_sha256"]:
        raise SystemExit("Jev requests.jsonl does not match its manifest checksum.")
    system = system_text(jm["instructions"], jm["criteria"])  # same prompt as the Jev run
    os.makedirs(out, exist_ok=True)
    n = 0
    with open(os.path.join(out, "requests.jsonl"), "w", encoding="utf-8") as f:
        for r in read_jsonl(jreq):
            f.write(json.dumps({"id": r["id"], "query_id": r["query_id"], "rank": r["rank"], "docid": r["docid"],
                                "body": build_body(r["body"]["state"], system)}, ensure_ascii=False) + "\n")
            n += 1
    manifest = {
        "created": now(), "model": MODEL, "url": BASE + "/chat/completions", "prompt_version": jm["prompt_version"],
        "system": system, "state_template": jm["state_template"], "thinking": "disabled", "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS, "top_logprobs": TOP_LOGPROBS,
        "score": "P(useful) from the first answer token's top logprobs: tokens starting with 'use' vs 'not', renormalised",
        "price_usd_per_1m_offpeak": PRICE_OFFPEAK, "peak_hours_utc_mon_fri": PEAK_UTC,
        "source": {"jev_dir": args.jev, "jev_requests_sha256": jm["requests_sha256"]},
        "n_requests": n, "requests_sha256": sha256_file(os.path.join(out, "requests.jsonl")),
    }
    json.dump(manifest, open(os.path.join(out, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"prepared {n} requests in {out}")


# ---------------------------------------------------------------- api
def read_key(env_path: str) -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key and env_path and os.path.exists(env_path):
        for line in open(env_path, encoding="utf-8"):
            name, sep, value = line.strip().partition("=")
            if sep and name == "DEEPSEEK_API_KEY":
                key = value.strip().strip("\"'")
    if not key or key.startswith("YOUR_") or any(c.isspace() for c in key):
        raise SystemExit("DEEPSEEK_API_KEY not found (environment variable or --env file).")
    return key


# One keep-alive HTTPS connection per worker thread (through $https_proxy when set). Opening a new TLS
# connection for every request through the local proxy failed now and then (SSL_ERROR_SYSCALL, 12-08);
# reusing the connection avoids most handshakes. Connecting sends nothing, so it is retried with backoff.
CAFILE = "/etc/ssl/cert.pem"  # python.org builds on macOS ship without a CA bundle
_tls = threading.local()


def _new_conn(timeout: int):
    host = BASE.split("://", 1)[1]
    ctx = ssl.create_default_context(cafile=CAFILE if os.path.exists(CAFILE) else None)
    proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or ""
    if proxy.startswith("http://"):
        u = urllib.parse.urlparse(proxy)
        c = http.client.HTTPSConnection(u.hostname, u.port or 80, timeout=timeout, context=ctx)
        c.set_tunnel(host, 443)
    else:
        c = http.client.HTTPSConnection(host, 443, timeout=timeout, context=ctx)
    c.connect()
    return c


def get_conn(timeout: int, tries: int = 6):
    """This thread's open connection, or a new one. Raises ConnectionError if it cannot connect."""
    c = getattr(_tls, "conn", None)
    if c is not None:
        return c
    err = None
    for i in range(tries):
        try:
            _tls.conn = _new_conn(timeout)
            return _tls.conn
        except (OSError, http.client.HTTPException) as e:
            err = e
            time.sleep(min(30, 2 ** i))
    raise ConnectionError(f"could not connect after {tries} tries: {err}")


def drop_conn() -> None:
    c, _tls.conn = getattr(_tls, "conn", None), None
    if c is not None:
        try:
            c.close()
        except OSError:
            pass


def call_api(path: str, key: str, timeout: int, body_text: str = None) -> dict:
    """Send one request on this thread's connection (get_conn first). A failure after sending is recorded,
    never retried here."""
    start = time.monotonic()
    c = get_conn(timeout)
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    try:
        c.request("POST" if body_text is not None else "GET", path,
                  body=body_text.encode("utf-8") if body_text is not None else None, headers=headers)
        r = c.getresponse()
        raw, code = r.read().decode("utf-8", "replace"), r.status
        if (r.getheader("Connection") or "").lower() == "close":
            drop_conn()
    except (OSError, http.client.HTTPException) as e:
        drop_conn()
        return {"status": "transport_error", "detail": f"{type(e).__name__}: {e}".replace(key, "[REDACTED]")[:500],
                "wall_time_s": round(time.monotonic() - start, 3)}
    raw = raw.replace(key, "[REDACTED]")
    res = {"status": "ok" if code == 200 else "http_error", "http_status": code,
           "wall_time_s": round(time.monotonic() - start, 3)}
    try:
        res["raw_response"] = json.loads(raw)
    except json.JSONDecodeError:
        res.update(status="non_json_response" if code == 200 else res["status"], response_preview=raw[:1000])
    return res


def balance(args) -> None:
    res = call_api("/user/balance", read_key(args.env), 30)
    if res["status"] != "ok":
        raise SystemExit(f"balance check failed: {res['status']} {res.get('http_status')} "
                         f"{res.get('detail') or res.get('response_preview') or ''}")
    b = res["raw_response"]
    print("is_available:", b.get("is_available"))
    for x in b.get("balance_infos", []):
        print(f"  {x.get('currency')}: total {x.get('total_balance')} "
              f"(granted {x.get('granted_balance')}, topped up {x.get('topped_up_balance')})")


# ---------------------------------------------------------------- run
def run(args) -> None:
    out = args.out
    manifest = json.load(open(os.path.join(out, "manifest.json"), encoding="utf-8"))
    if sha256_file(os.path.join(out, "requests.jsonl")) != manifest["requests_sha256"]:
        raise SystemExit("requests.jsonl does not match the manifest checksum; not sending anything.")
    attempted = {a["id"] for a in read_jsonl(os.path.join(out, "attempts.jsonl"))}
    reqs = read_jsonl(os.path.join(out, "requests.jsonl"))
    if args.retry_failed:
        latest = {r["id"]: r["status"] for r in read_jsonl(os.path.join(out, "responses.jsonl"))}
        pending = [r for r in reqs if r["id"] in attempted and latest.get(r["id"]) != "ok"]
        what = "attempted but not ok (resending each once, as the user asked)"
    else:
        pending = [r for r in reqs if r["id"] not in attempted]
        what = "never attempted"
    todo = pending[:args.max_requests]
    print(f"{len(attempted)} attempted before, {len(pending)} {what}; sending {len(todo)} "
          f"(workers={args.workers}). Failures in this run are not retried.", flush=True)
    if not todo:
        return
    key = read_key(args.env)
    lock = threading.Lock()
    fa = open(os.path.join(out, "attempts.jsonl"), "a", encoding="utf-8")
    fr = open(os.path.join(out, "responses.jsonl"), "a", encoding="utf-8")
    state = {"done": 0, "ok": 0, "errors_in_row": 0, "stopped": False, "not_connected": 0}

    def fail(status: str, detail: str = "") -> None:  # caller holds the lock
        state["errors_in_row"] += 1
        if (status == "402" or state["errors_in_row"] >= args.stop_after_errors) and not state["stopped"]:
            state["stopped"] = True
            print(f"STOP: {status} {detail[:200]} ({state['errors_in_row']} failures in a row); "
                  "no new requests will be sent.", flush=True)

    def one(req):
        if state["stopped"]:
            return
        try:
            get_conn(args.timeout)  # nothing is sent while connecting
        except ConnectionError as e:
            with lock:
                state["not_connected"] += 1
                fail("connect_error", str(e))
            return
        with lock:
            if state["stopped"]:
                return
            fa.write(json.dumps({"id": req["id"], "time": now()}) + "\n")
            fa.flush()
            os.fsync(fa.fileno())
        sent = now()
        res = call_api("/chat/completions", key, args.timeout, json.dumps(req["body"], ensure_ascii=False))
        res.update(id=req["id"], time=sent)
        with lock:
            fr.write(json.dumps(res, ensure_ascii=False) + "\n")
            fr.flush()
            state["done"] += 1
            if res["status"] == "ok":
                state["ok"] += 1
                state["errors_in_row"] = 0
            else:
                fail("402" if res.get("http_status") == 402 else res["status"],
                     f"{res.get('http_status')} {res.get('detail') or res.get('response_preview') or ''}")
            if state["done"] % 500 == 0 or state["done"] == len(todo):
                print(f"  {now()} sent {state['done']}/{len(todo)}, ok {state['ok']}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, todo))
    fa.close()
    fr.close()
    print(f"done: {state['done']} sent, {state['ok']} ok, {state['not_connected']} not sent (could not connect)"
          + ("; stopped early" if state["stopped"] else ""), flush=True)


# ---------------------------------------------------------------- report
def parse(raw: dict):
    """(p_useful, label, how) or (None, None, reason)."""
    try:
        ch = raw["choices"][0]
    except (KeyError, IndexError, TypeError):
        return None, None, "no_choice"
    text = ((ch.get("message") or {}).get("content") or "").strip().lower()
    label = "not_useful" if text.startswith("not") else "useful" if text.startswith("use") else None
    first = ((ch.get("logprobs") or {}).get("content") or [None])[0]
    if first:
        pu = pn = 0.0
        for t in first.get("top_logprobs") or [{"token": first.get("token", ""), "logprob": first.get("logprob")}]:
            tok = (t.get("token") or "").strip().lower()
            lp = t.get("logprob")
            if lp is None or lp <= -9999:
                continue
            if tok.startswith("us"):  # "useful" is tokenised as "us" + "eful"
                pu += math.exp(lp)
            elif tok.startswith("not"):
                pn += math.exp(lp)
        if pu + pn > 0:
            return pu / (pu + pn), label, "logprobs"  # unrounded: tiny values still order the passages
    if label:
        return (1.0 if label == "useful" else 0.0), label, "text_only"
    return None, None, "unparsed:" + text[:40]


def report(args) -> None:
    out = args.out
    manifest = json.load(open(os.path.join(out, "manifest.json"), encoding="utf-8"))
    reqs = read_jsonl(os.path.join(out, "requests.jsonl"))
    latest = {r["id"]: r for r in read_jsonl(os.path.join(out, "responses.jsonl"))}
    passages = {(p["query_id"], p["rank"]): p for p in read_jsonl(os.path.join(args.jev, "passages.jsonl"))}
    status, how = {}, {}
    usage = {"cache_hit": [0, 0], "cache_miss": [0, 0], "output": [0, 0]}  # [off-peak, peak]
    models, lat, scores = set(), [], []
    for r in reqs:
        res = latest.get(r["id"])
        if not res:
            continue
        status[res["status"]] = status.get(res["status"], 0) + 1
        raw = res.get("raw_response") or {}
        if res["status"] == "ok":
            lat.append(res["wall_time_s"])
            models.add(raw.get("model"))
            u = raw.get("usage") or {}
            i = 1 if is_peak(res["time"]) else 0
            usage["cache_hit"][i] += u.get("prompt_cache_hit_tokens", 0)
            usage["cache_miss"][i] += u.get("prompt_cache_miss_tokens", u.get("prompt_tokens", 0))
            usage["output"][i] += u.get("completion_tokens", 0)
            p, label, h = parse(raw)
        else:
            p, label, h = None, None, "not_ok"
        how[h.split(":")[0]] = how.get(h.split(":")[0], 0) + 1
        if p is not None:
            scores.append({"query_id": r["query_id"], "rank": r["rank"], "docid": r["docid"], "p_useful": p,
                           "label": label, "how": h})
    cost = sum(PRICE_OFFPEAK[k] * (n[0] + 2 * n[1]) / 1e6 for k, n in usage.items())
    with open(os.path.join(out, "scores.jsonl"), "w", encoding="utf-8") as f:
        for s in scores:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    per_q = {}
    for s in scores:
        per_q[s["query_id"]] = per_q.get(s["query_id"], 0) + 1
    complete = {q for q, c in per_q.items() if c == 20}
    if args.rerank_out and scores:
        os.makedirs(args.rerank_out, exist_ok=True)
        with open(os.path.join(args.rerank_out, "scores.jsonl"), "w", encoding="utf-8") as f:
            for s in scores:
                if s["query_id"] in complete:
                    f.write(json.dumps({"query_id": s["query_id"], "rank": s["rank"], "docid": s["docid"],
                                        "score": s["p_useful"]}) + "\n")
    ha = [s["p_useful"] for s in scores if passages.get((s["query_id"], s["rank"]), {}).get("has_answer")]
    na = [s["p_useful"] for s in scores if not passages.get((s["query_id"], s["rank"]), {}).get("has_answer")]
    summary = {
        "model_requested": MODEL, "models_returned": sorted(m for m in models if m),
        "n_requests": len(reqs), "n_attempted": len(latest), "status_counts": status, "score_from": how,
        "questions_with_all_20_scores": len(complete),
        "tokens_offpeak_peak": usage, "cost_usd_estimate": round(cost, 4),
        "latency_s": quantiles(lat) if lat else {},
        "p_useful": quantiles([s["p_useful"] for s in scores]) if scores else {},
        "share_p_useful_ge_0.5": round(sum(s["p_useful"] >= 0.5 for s in scores) / len(scores), 4) if scores else None,
        "distinct_scores": len({s["p_useful"] for s in scores}),
        "p_useful_when_passage_has_answer": quantiles(ha) if ha else {},
        "p_useful_when_passage_lacks_answer": quantiles(na) if na else {},
    }
    json.dump(summary, open(os.path.join(out, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if args.rerank_out and scores:
        info = {"model": MODEL, "kind": "deepseek-pointwise", "prompt_version": manifest["prompt_version"],
                "n_pairs": sum(1 for s in scores if s["query_id"] in complete),
                "cost_usd_estimate": summary["cost_usd_estimate"], "latency_s_median": summary["latency_s"].get("0.5"),
                "source": out, "time": now()}
        json.dump(info, open(os.path.join(args.rerank_out, "run_info.json"), "w"), indent=1)
    lines = [f"# DeepSeek 逐篇打分（{MODEL}，提示词 {manifest['prompt_version']}）", "",
             f"- 请求 {len(reqs)}，已发 {len(latest)}，状态 {status}，分数来源 {how}",
             f"- 20 篇都有分数的题：{len(complete)}；不同分数值 {summary['distinct_scores']} 个",
             f"- token（非高峰 / 高峰）：缓存命中 {usage['cache_hit']}，未命中 {usage['cache_miss']}，输出 {usage['output']}",
             f"- 估算费用：{summary['cost_usd_estimate']} 美元（按官网单价和请求发出时间；以账户扣费为准）",
             f"- 单次耗时分位数：{summary['latency_s']}",
             f"- p_useful：含答案文档 {summary['p_useful_when_passage_has_answer']}；"
             f"不含答案 {summary['p_useful_when_passage_lacks_answer']}"]
    open(os.path.join(out, "report.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--jev", required=True, help="Jev scoring dir with manifest.json and requests.jsonl")
    p.add_argument("--out", required=True)
    b = sub.add_parser("balance")
    b.add_argument("--env", default="")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--max-requests", type=int, required=True)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--timeout", type=int, default=60)
    r.add_argument("--stop-after-errors", type=int, default=10)
    r.add_argument("--env", default="", help=".env file with DEEPSEEK_API_KEY= (used if the env var is unset)")
    r.add_argument("--retry-failed", action="store_true",
                   help="only when the user asks: resend, once, each attempted request whose latest result is not ok")
    s = sub.add_parser("report")
    s.add_argument("--out", required=True)
    s.add_argument("--jev", default="results/jev_scores/triviaqa_pilot500_v1", help="for has_answer labels")
    s.add_argument("--rerank-out", default="results/rerank/deepseek-flash",
                   help="also write scores in rerank_passages.py format here (questions with all 20 scores)")
    args = ap.parse_args()
    {"prepare": prepare, "balance": balance, "run": run, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
