"""Score retrieved passages one at a time with Jev ("would this passage help answer the question?").

Three steps; only `run` sends paid requests.

    # 1. offline: pick the questions, build every request, freeze them (refuses to overwrite)
    python3 -I scripts/jev_score_passages.py prepare --data data/specubench --dataset triviaqa \
        --n 500 --k 20 --out results/jev_scores/triviaqa_pilot500_v1

    # 2. paid: send at most --max-requests requests that were never attempted
    python3 -I scripts/jev_score_passages.py run --out results/jev_scores/triviaqa_pilot500_v1 --max-requests 1

    # 3. offline: validate the answers, write scores.jsonl, summary.json and report.md
    python3 -I scripts/jev_score_passages.py report --out results/jev_scores/triviaqa_pilot500_v1

Rules kept from the earlier Jev experiments:
- The key is read from the TYPESAFE_API_KEY environment variable, or else from the `.env` file given by
  --env, into memory only. It is passed to curl on stdin, never printed or logged, and removed from any
  error text or response.
- Every request is logged in attempts.jsonl before it is sent. A request that was attempted is never
  sent again, even if it failed: failed requests are not retried automatically. Only when the user
  asks for it, `run --retry-failed` sends each request whose latest response is not ok once more
  (still capped by --max-requests); `report` uses the latest response for each request.
- `run` stops sending new requests after --stop-after-errors consecutive failures.

Outputs in --out:
    manifest.json      settings frozen at prepare time (model, prompt, questions, data checksums)
    questions.jsonl    the selected questions with audit flags (time-sensitivity rules, alias in question)
    passages.jsonl     (query_id, rank, docid, has_answer) for the top-k passages; no passage text
    requests.jsonl     the exact request bodies (contain passage text; not committed to git)
    attempts.jsonl     one line per request, written before sending
    responses.jsonl    raw results (Jev's JSON answer, status, timing)
    scores.jsonl       validated scores: p_useful per passage
    summary.json, report.md
"""

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from answer_match import contains, has_answer, tokens  # noqa: E402
from audit_time import flag as time_flag  # noqa: E402

URL = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-1.13.0"
PROMPT_VERSION = "passage_helps_v1"
QNAME = "passage_helps"
CONNECT_TRIES = 6
INSTRUCTIONS = ("A small language model will answer the QUESTION below in a few words, using the PASSAGE as "
                "its only context. Judge whether this passage would help it give the correct answer.")
CRITERIA = {
    "useful": ("The passage contains the correct answer to the question, stated or clearly implied, so a "
               "reader of the passage can answer correctly."),
    "not_useful": ("The passage does not contain the correct answer: it is about something else, or it only "
                   "mentions the question's topic or entities without giving the answer."),
}
# Multi-hop variant (MuSiQue): a passage can help by giving a fact for an intermediate step, not only the answer.
INSTRUCTIONS_MH = ("A small language model will answer the QUESTION below in a few words, using a few passages as "
                   "its only context. Answering may need several facts from different passages, chained together. "
                   "Judge whether this passage would help: it helps if it gives the final answer or a fact needed "
                   "for one of the steps.")
CRITERIA_MH = {
    "useful": ("The passage states a fact needed to answer the question: the final answer, or an intermediate "
               "fact such as which entity the question refers to indirectly, or a link between entities in the "
               "question."),
    "not_useful": ("The passage gives no fact needed for any step: it is about something else, or it only mentions "
                   "the question's topic or entities without a needed fact."),
}
PROMPTS = {PROMPT_VERSION: (INSTRUCTIONS, CRITERIA), "passage_helps_multihop_v1": (INSTRUCTIONS_MH, CRITERIA_MH)}
QUESTION_FILES = {"triviaqa": "triviaqa-dev.jsonl", "nq": "nq-dev.jsonl", "msmarco": "gt_answer.jsonl",
                  "musique": "musique-dev.jsonl"}


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def state_text(query: str, title: str, text: str) -> str:
    return f"QUESTION: {query}\n\nPASSAGE\nTitle: {title}\n{text}"


def build_body(query: str, title: str, text: str, prompt: str = PROMPT_VERSION) -> dict:
    instructions, criteria = PROMPTS[prompt]
    return {"model": MODEL, "state": state_text(query, title, text),
            "questions": {QNAME: {"type": "choice", "instructions": instructions, "criteria": criteria}}}


# ---------------------------------------------------------------- prepare
def prepare(args) -> None:
    out = args.out
    if os.path.exists(os.path.join(out, "manifest.json")):
        raise SystemExit(f"{out}/manifest.json exists: requests are frozen, not rebuilt. Use a new --out.")
    src = os.path.join(args.data, "source_datasets", args.dataset)
    qpath = os.path.join(src, QUESTION_FILES[args.dataset])
    apath = os.path.join(src, "gt_answer.jsonl")
    ppath = os.path.join(src, "top_200_passages.jsonl")
    questions = {r["query_id"]: r["query"] for r in read_jsonl(qpath)}
    answers = {r["query_id"]: r["gt_answer"] for r in read_jsonl(apath)}

    key = lambda q: hashlib.sha256(f"{args.salt}|{q}".encode()).hexdigest()
    chosen = sorted(questions, key=key)[:args.n]
    order = {q: i for i, q in enumerate(chosen)}

    passages = {}
    with open(ppath, encoding="utf-8") as f:
        for line in f:
            js = json.loads(line)
            if js["query_id"] in order:
                passages[js["query_id"]] = js["passages"][:args.k]
    missing = [q for q in chosen if q not in passages or len(passages[q]) < args.k]
    if missing:
        raise SystemExit(f"{len(missing)} selected questions have fewer than {args.k} passages, e.g. {missing[0]!r}")

    os.makedirs(out, exist_ok=True)
    n_req = 0
    with open(os.path.join(out, "questions.jsonl"), "w", encoding="utf-8") as fq, \
         open(os.path.join(out, "passages.jsonl"), "w", encoding="utf-8") as fp, \
         open(os.path.join(out, "requests.jsonl"), "w", encoding="utf-8") as fr:
        for q in chosen:
            query, al = questions[q], answers[q]
            rules, level = time_flag(query)
            qt = tokens(query)
            fq.write(json.dumps({
                "query_id": q, "query": query, "order": order[q], "time_level": level, "time_rules": rules,
                "alias_in_question": any((t := tokens(a)) and contains(qt, t) for a in al),
            }, ensure_ascii=False) + "\n")
            for rank, p in enumerate(passages[q], 1):
                rid = f"{q}::{rank:02d}"
                fp.write(json.dumps({"query_id": q, "rank": rank, "docid": p["docid"],
                                     "has_answer": has_answer(al, p["title"] + " " + p["text"])},
                                    ensure_ascii=False) + "\n")
                fr.write(json.dumps({"id": rid, "query_id": q, "rank": rank, "docid": p["docid"],
                                     "body": build_body(query, p["title"], p["text"], args.prompt)}, ensure_ascii=False) + "\n")
                n_req += 1

    manifest = {
        "created": now(), "dataset": args.dataset, "n_questions": len(chosen), "k": args.k, "salt": args.salt,
        "selection": "first n question ids sorted by sha256(salt|query_id)",
        "model": MODEL, "url": URL, "prompt_version": args.prompt, "question_name": QNAME,
        "instructions": PROMPTS[args.prompt][0], "criteria": PROMPTS[args.prompt][1],
        "state_template": "QUESTION: {query}\\n\\nPASSAGE\\nTitle: {title}\\n{text}",
        "n_requests": n_req,
        "source_files": {os.path.basename(p): sha256_file(p) for p in (qpath, apath, ppath)},
        "requests_sha256": sha256_file(os.path.join(out, "requests.jsonl")),
    }
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(f"prepared {n_req} requests for {len(chosen)} questions in {out}")


# ---------------------------------------------------------------- run
def read_key(env_path: str) -> str:
    key = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if not key and env_path and os.path.exists(env_path):
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("TYPESAFE_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip("\"'")
    if not key or "\n" in key or "\r" in key:
        raise SystemExit("TYPESAFE_API_KEY not found (environment variable or --env file).")
    return key


def call_api(body_text: str, key: str, timeout: int) -> dict:
    config = [f'url = "{URL}"', 'request = "POST"', 'header = "Content-Type: application/json"',
              "header = " + json.dumps("Authorization: Bearer " + key), "data = " + json.dumps(body_text)]
    curl = shutil.which("curl") or "/usr/bin/curl"
    start = time.monotonic()
    # Through the local proxy the TLS handshake sometimes fails (curl 35 SSL_ERROR_SYSCALL, or 28 "SSL connection
    # timeout"). curl sends nothing before the handshake completes, so retrying those is not a resend.
    for attempt in range(CONNECT_TRIES):
        try:
            r = subprocess.run([curl, "--config", "-", "--silent", "--show-error", "--connect-timeout", "15",
                                "--max-time", str(timeout), "--write-out", "\n%{http_code}"],
                               input="\n".join(config) + "\n", text=True, capture_output=True, timeout=timeout + 15)
        except subprocess.TimeoutExpired:
            return {"status": "transport_error", "detail": "timeout", "wall_time_s": time.monotonic() - start}
        pre_send = r.returncode in (7, 35) or (r.returncode == 28 and ("SSL connection timeout" in r.stderr
                                                                        or "Connection timed out" in r.stderr))
        if not pre_send or attempt == CONNECT_TRIES - 1:
            break
        time.sleep(1 + 2 * attempt)
    elapsed = round(time.monotonic() - start, 3)
    if r.returncode:
        return {"status": "transport_error", "curl_exit": r.returncode,
                "detail": r.stderr.replace(key, "[REDACTED]")[:500], "wall_time_s": elapsed}
    raw, _, code = r.stdout.rpartition("\n")
    raw = raw.replace(key, "[REDACTED]")
    res = {"status": "ok" if code == "200" else "http_error", "http_status": int(code) if code.isdigit() else None,
           "wall_time_s": elapsed}
    try:
        res["raw_response"] = json.loads(raw)
    except json.JSONDecodeError:
        res.update(status="non_json_response" if code == "200" else res["status"], response_preview=raw[:1000])
    return res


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
        what = "attempted but not ok (resending each once, as asked)"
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
    state = {"done": 0, "errors_in_row": 0, "stopped": False, "ok": 0}

    def one(req):
        with lock:
            if state["stopped"]:
                return
            fa.write(json.dumps({"id": req["id"], "time": now()}) + "\n")
            fa.flush()
            os.fsync(fa.fileno())
        res = call_api(json.dumps(req["body"], ensure_ascii=False), key, args.timeout)
        res.update(id=req["id"], time=now())
        with lock:
            fr.write(json.dumps(res, ensure_ascii=False) + "\n")
            fr.flush()
            state["done"] += 1
            if res["status"] == "ok":
                state["ok"] += 1
                state["errors_in_row"] = 0
            else:
                state["errors_in_row"] += 1
                if state["errors_in_row"] >= args.stop_after_errors and not state["stopped"]:
                    state["stopped"] = True
                    print(f"STOP: {state['errors_in_row']} failures in a row (last: {res['status']} "
                          f"{res.get('http_status')}); no new requests will be sent.", flush=True)
            if state["done"] % 250 == 0 or state["done"] == len(todo):
                print(f"  {now()} sent {state['done']}/{len(todo)}, ok {state['ok']}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, todo))
    fa.close()
    fr.close()
    print(f"done: {state['done']} sent, {state['ok']} ok" + ("; stopped early" if state["stopped"] else ""), flush=True)


# ---------------------------------------------------------------- report
def validate(raw: dict):
    """Return (p_useful, how) or (None, reason)."""
    ans = (raw or {}).get("answers", {}).get(QNAME)
    if not isinstance(ans, dict):
        return None, "missing_answer"
    probs = ans.get("probabilities")
    if isinstance(probs, dict):
        if set(probs) != set(CRITERIA):
            return None, "unexpected_options"
        vals = list(probs.values())
        if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in vals):
            return None, "invalid_probability"
        if abs(sum(vals) - 1) > 1e-4:
            return None, "probabilities_do_not_sum_to_1"
        return float(probs["useful"]), "probabilities"
    if ans.get("choice") in CRITERIA:
        return (1.0 if ans["choice"] == "useful" else 0.0), "choice_only"
    return None, "no_probabilities_or_choice"


def quantiles(xs, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    xs = sorted(xs)
    return {str(q): round(xs[min(len(xs) - 1, int(q * len(xs)))], 4) for q in qs} if xs else {}


def report(args) -> None:
    out = args.out
    manifest = json.load(open(os.path.join(out, "manifest.json"), encoding="utf-8"))
    reqs = {r["id"]: r for r in read_jsonl(os.path.join(out, "passages.jsonl"))
            for r in [dict(r, id=f"{r['query_id']}::{r['rank']:02d}")]}
    attempts = {a["id"] for a in read_jsonl(os.path.join(out, "attempts.jsonl"))}
    responses = {r["id"]: r for r in read_jsonl(os.path.join(out, "responses.jsonl"))}

    rows, status, how_count, cost, cost_known, tokens_in, lat, models = [], {}, {}, 0.0, 0, 0, [], set()
    for rid, p in reqs.items():
        r = responses.get(rid)
        row = {"query_id": p["query_id"], "rank": p["rank"], "docid": p["docid"], "has_answer": p["has_answer"]}
        if r is None:
            row["status"] = "attempted_no_response" if rid in attempts else "not_attempted"
        elif r["status"] != "ok":
            row["status"] = f"{r['status']}:{r.get('http_status')}"
        else:
            raw = r.get("raw_response", {})
            pu, how = validate(raw)
            row["status"] = "ok" if pu is not None else f"invalid:{how}"
            if pu is not None:
                row["p_useful"] = round(pu, 6)
                how_count[how] = how_count.get(how, 0) + 1
            u = raw.get("usage", {}) or {}
            if isinstance(u.get("cost"), (int, float)):
                cost += u["cost"]
                cost_known += 1
            tokens_in += u.get("input_tokens", 0) or 0
            models.add(raw.get("model"))
            lat.append(r.get("wall_time_s", 0))
        status[row["status"]] = status.get(row["status"], 0) + 1
        rows.append(row)

    with open(os.path.join(out, "scores.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    ok = [r for r in rows if "p_useful" in r]
    by_q = {}
    for r in ok:
        by_q.setdefault(r["query_id"], []).append(r)
    full_q = [q for q, v in by_q.items() if len(v) == manifest["k"]]
    pa = [r["p_useful"] for r in ok if r["has_answer"]]
    pn = [r["p_useful"] for r in ok if not r["has_answer"]]
    summary = {
        "prompt_version": manifest["prompt_version"], "model_requested": manifest["model"],
        "models_returned": sorted(m for m in models if m), "n_requests": len(reqs), "n_attempted": len(attempts),
        "status_counts": status, "valid_by": how_count, "questions_with_all_k_scores": len(full_q),
        "cost_usd_reported": round(cost, 6), "responses_with_reported_cost": cost_known,
        "input_tokens": tokens_in,
        "cost_usd_estimate_if_unreported": round(tokens_in * 0.10 / 1e6, 6),
        "latency_s": quantiles(lat), "p_useful": quantiles([r["p_useful"] for r in ok]),
        "share_p_useful_ge_0.5": round(sum(r["p_useful"] >= 0.5 for r in ok) / len(ok), 4) if ok else None,
        "p_useful_when_passage_has_answer": quantiles(pa),
        "p_useful_when_passage_lacks_answer": quantiles(pn),
    }
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    lines = [f"# Jev 逐篇打分：{os.path.basename(os.path.normpath(out))}", "",
             f"- 生成时间：{now()}",
             f"- 模型：请求 `{manifest['model']}`，返回 {summary['models_returned']}；提示词版本 `{manifest['prompt_version']}`",
             f"- 请求：共 {len(reqs)} 条（{manifest['n_questions']} 题 × 前 {manifest['k']} 篇），已发 {len(attempts)} 条",
             f"- 状态：{status}",
             f"- 20 篇都有分数的题：{len(full_q)}",
             f"- 费用：返回的 cost 合计 {summary['cost_usd_reported']} 美元（{cost_known} 条带 cost）；输入 {tokens_in} tokens",
             f"- 单次耗时分位数（秒）：{summary['latency_s']}",
             f"- p_useful 分位数：{summary['p_useful']}；≥0.5 的比例 {summary['share_p_useful_ge_0.5']}",
             f"- 文档含答案时 p_useful 分位数：{summary['p_useful_when_passage_has_answer']}",
             f"- 文档不含答案时 p_useful 分位数：{summary['p_useful_when_passage_lacks_answer']}"]
    with open(os.path.join(out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--data", required=True)
    p.add_argument("--dataset", choices=sorted(QUESTION_FILES), default="triviaqa")
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--salt", default="jev-doc-selection-pilot-2026-12")
    p.add_argument("--prompt", choices=sorted(PROMPTS), default=PROMPT_VERSION)
    p.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--max-requests", type=int, required=True)
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--timeout", type=int, default=60)
    r.add_argument("--stop-after-errors", type=int, default=10)
    r.add_argument("--env", default="", help=".env file with TYPESAFE_API_KEY= (used if the env var is unset)")
    r.add_argument("--retry-failed", action="store_true",
                   help="only when the user asks: resend, once, requests whose latest response is not ok")
    s = sub.add_parser("report")
    s.add_argument("--out", required=True)
    args = ap.parse_args()
    {"prepare": prepare, "run": run, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
