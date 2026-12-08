"""Shared pieces for the GPU experiments: the paper's answer prompts, data loading, rankings, scoring.

The prompt strings are copied verbatim from the SpecUBench authors' code
(github.com/Trustworthy-Information-Access/LLM_specific_utility, src/dataset.py):
- no passage: `direct_generate_answer_prompt` (used by their without_passage_answer.py for TriviaQA);
- one or more passages: `generate_answer_prompt_passages`, passages joined by "\n";
- a passage is `format_passage(text, title)` = "title text".
Their generation settings: vLLM, temperature 0, max_tokens 4096, one user message, no system prompt,
apply_chat_template(..., enable_thinking=False).
"""

import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from answer_match import em, has_answer  # noqa: E402

PAPER_REPO = "https://github.com/Trustworthy-Information-Access/LLM_specific_utility (src/dataset.py)"
NO_PASSAGE = ("Answer the following question based on your internal knowledge with one or few words "
              "without the explanation. Question: {question}\n\n Answer:")
WITH_PASSAGES = ("Information: \n{pas}\n Answer the following question based on the given information or "
                 "your internal knowledge  with one or few words without the source.\n Question: {question}\n\n Answer:")
SHORT_TOKENS = 32          # our main metric only looks at the first 32 generated tokens (audit decision)
K_TOP = 20                 # BGE-M3 top-20 per question
KS = (1, 2, 3, 5)
THRESHOLDS = tuple(round(0.1 * i, 1) for i in range(1, 10))
DEFAULT_SCORES = "results/jev_scores/triviaqa_pilot500_v1"


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_passage(text: str, title: str = "") -> str:
    return f"{title.strip()} {text.strip()}".strip()


def messages(question: str, passages: list) -> list:
    if not passages:
        content = NO_PASSAGE.format(question=question)
    else:
        content = WITH_PASSAGES.format(pas="\n".join(passages), question=question)
    return [{"role": "user", "content": content}]


def job_id(qid: str, docids) -> str:
    return f"{qid}::{'|'.join(docids) if docids else 'none'}"


def load_pilot(data_dir: str, scores_dir: str = DEFAULT_SCORES, with_text: bool = True):
    """Questions of the Jev pilot with gold answers, top-20 passages (BGE order) and Jev p_useful.

    Returns {qid: {"query", "answers", "alias_in_question", "time_level", "passages": [
        {"rank", "docid", "has_answer", "p_useful", "text"}...]}} in the pilot's question order.
    """
    qs = read_jsonl(os.path.join(scores_dir, "questions.jsonl"))
    out = {q["query_id"]: {"query": q["query"], "order": q["order"], "alias_in_question": q["alias_in_question"],
                           "time_level": q["time_level"], "passages": []} for q in qs}
    for r in read_jsonl(os.path.join(scores_dir, "scores.jsonl")):
        if r["query_id"] in out:
            out[r["query_id"]]["passages"].append({k: r.get(k) for k in ("rank", "docid", "has_answer", "p_useful")})
    man = os.path.join(scores_dir, "manifest.json")
    dataset = json.load(open(man, encoding="utf-8")).get("dataset", "triviaqa") if os.path.exists(man) else "triviaqa"
    src = os.path.join(data_dir, "source_datasets", dataset)
    for r in read_jsonl(os.path.join(src, "gt_answer.jsonl")):
        if r["query_id"] in out:
            out[r["query_id"]]["answers"] = r["gt_answer"]
    if with_text:
        need = set(out)
        with open(os.path.join(src, "top_200_passages.jsonl"), encoding="utf-8") as f:
            for line in f:
                if not need:
                    break
                js = json.loads(line)
                q = js["query_id"]
                if q not in need:
                    continue
                need.discard(q)
                text = {p["docid"]: format_passage(p.get("text", ""), p.get("title", "")) for p in js["passages"][:K_TOP]}
                for p in out[q]["passages"]:
                    p["text"] = text[p["docid"]]
        if need:
            raise SystemExit(f"{len(need)} pilot questions not found in top_200_passages.jsonl")
    for q, v in out.items():
        v["passages"].sort(key=lambda p: p["rank"])
        if len(v["passages"]) != K_TOP or any(p["p_useful"] is None for p in v["passages"]):
            raise SystemExit(f"question {q} lacks some of its {K_TOP} Jev scores")
        if "answers" not in v:
            raise SystemExit(f"question {q} has no gold answers")
    return dict(sorted(out.items(), key=lambda kv: kv[1]["order"]))


def load_reranker(path: str):
    """{qid: {docid: score}} from rerank_passages.py output, or {} if the file is missing."""
    res = {}
    for r in read_jsonl(path):
        res.setdefault(r["query_id"], {})[r["docid"]] = r["score"]
    return res


def load_rankers(specs, reranker_scores: str = "") -> dict:
    """{name: {qid: {docid: score}}} from `NAME=PATH` specs (rerank_passages.py outputs).
    `reranker_scores` (the older single-file option) is the ranker named "rerank" (bge-reranker-v2-m3)."""
    res = {}
    if reranker_scores:
        res["rerank"] = load_reranker(reranker_scores)
    for spec in specs or []:
        name, _, path = spec.partition("=")
        if not name or not path or name in ("bge", "jev") or "@" in name or "_" in name:
            raise SystemExit(f"bad --ranker {spec!r}: use NAME=PATH, NAME without '_' or '@', not bge/jev")
        res[name] = load_reranker(path)
        if not res[name]:
            raise SystemExit(f"--ranker {name}: no scores in {path}")
    return res


def rankings(q: dict, rankers: dict = None) -> dict:
    """Ordered docid lists for each method: BGE-M3, Jev and every ranker in `rankers` ({name: {docid: score}}).
    Ties are broken by BGE-M3 rank."""
    ps = q["passages"]
    res = {"bge": [p["docid"] for p in ps],
           "jev": [p["docid"] for p in sorted(ps, key=lambda p: (-p["p_useful"], p["rank"]))]}
    for name, sc in (rankers or {}).items():
        res[name] = [p["docid"] for p in sorted(ps, key=lambda p: (-sc[p["docid"]], p["rank"]))]
    return res


def jev_threshold_set(q: dict, t: float, k: int) -> list:
    """Jev-ranked passages with p_useful >= t, at most k; possibly empty."""
    ranked = sorted(q["passages"], key=lambda p: (-p["p_useful"], p["rank"]))
    return [p["docid"] for p in ranked if p["p_useful"] >= t][:k]


def fold_of(qid: str) -> int:
    return int(hashlib.sha256(f"fold|{qid}".encode()).hexdigest(), 16) % 2


def strip_think(text: str) -> str:
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def judge(answers, gen: dict) -> dict:
    """Main: has_answer on the first 32 generated tokens. Also paper-style has_answer on the whole
    output, and EM on the first 32 tokens."""
    short = strip_think(gen["text_short"])
    return {"ok": has_answer(answers, short), "ok_full": has_answer(answers, strip_think(gen["text"])),
            "em": em(answers, short)}
