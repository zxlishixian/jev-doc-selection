"""Audit E: check the MS MARCO-FQA answers that Qwen3-32B extracted from the original answer sentences.

Usage:
    python3 -I scripts/audit_msmarco.py <specubench_dir> <out_dir>

Reports: coverage between the answer files; how many extracted answers are copied spans of the
original sentence; answers that occur in the question; list-like and numeric answers; question
types; mojibake in questions, answers and passages; and, for all three datasets, how often a gold
alias occurs in the top-20 retrieved passages. Writes a 100-question sample for manual checking
(not rewritten if it exists, so labels added to it are kept).
"""

import collections
import csv
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from answer_match import contains, tokens  # noqa: E402

SEED = 20261129
MOJIBAKE = re.compile("â€|Ã.|Â|�|â„¢")
YES_NO = re.compile(r"^(is|are|was|were|does|do|did|can|could|should|will|would|has|have)\b", re.I)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def alias_in(aliases, text_toks) -> bool:
    return any((t := tokens(a)) and contains(text_toks, t) for a in aliases)


def reachability(top200_path: str, answers: dict, k: int = 20):
    """Share of questions with a gold alias in the top-k passages; also count mojibake passages."""
    hit = n = moji = n_pass = 0
    with open(top200_path, encoding="utf-8") as f:
        for line in f:
            js = json.loads(line)
            al = answers.get(js["query_id"])
            if al is None:
                continue
            n += 1
            ps = js["passages"][:k]
            n_pass += len(ps)
            moji += sum(bool(MOJIBAKE.search(p["text"])) for p in ps)
            if any(alias_in(al, tokens(p["title"] + " " + p["text"])) for p in ps):
                hit += 1
    return n, hit, n_pass, moji


def main() -> None:
    root, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    src = os.path.join(root, "source_datasets")
    ms = os.path.join(src, "msmarco")

    ga = list(read_jsonl(os.path.join(ms, "gt_answer.jsonl")))
    gs = list(read_jsonl(os.path.join(ms, "gt_answer_single.jsonl")))
    ids = {r["query_id"] for r in ga}
    single_ids = {r["query_id"] for r in gs}
    print("== coverage")
    print(f"   gt_answer.jsonl {len(ga)} questions; gt_answer_single.jsonl {len(gs)} lines, {len(single_ids)} unique")
    dropped = {r["query_id"]: r for r in gs if r["query_id"] not in ids}
    empty = sum(r["answer_output"].strip() in ("[]", "") for r in dropped.values())
    print(f"   in single but not in gt_answer: {len(dropped)} (empty extraction: {empty})")

    rows = []
    for r in ga:
        al = r["gt_answer"]
        long = " ".join(r["long_answer"])
        lt, qt = tokens(long), tokens(r["query"])
        alt = [tokens(a) for a in al]
        rows.append({
            "query_id": r["query_id"], "query": r["query"], "long": long, "aliases": al,
            "n_alias": len(al),
            "empty": not al or all(not t for t in alt),
            "extractive_all": bool(al) and all(t and contains(lt, t) for t in alt),
            "extractive_none": bool(al) and not any(t and contains(lt, t) for t in alt),
            "in_question": any(t and contains(qt, t) for t in alt),
            "list_like": len(al) >= 3 or any(a.count(",") >= 2 for a in al),
            "numeric": bool(al) and all(any(ch.isdigit() for ch in a) for a in al),
            "long_alias": any(len(t) > 10 for t in alt),
            "yes_no": bool(YES_NO.match(r["query"].strip())) or any(a.strip().lower() in ("yes", "no") for a in al),
            "mojibake": bool(MOJIBAKE.search(r["query"] + long + " ".join(al))),
            "long_tokens": len(lt),
        })
    n = len(rows)
    print(f"== extracted answers ({n} questions)")
    for key in ("empty", "extractive_all", "extractive_none", "in_question", "list_like", "numeric",
                "long_alias", "yes_no", "mojibake"):
        k = sum(r[key] for r in rows)
        print(f"   {key:16s} {k:5d}  {k / n:6.1%}")
    print(f"   aliases per question: {collections.Counter(min(r['n_alias'], 5) for r in rows)}  (5 = 5 or more)")
    lens = sorted(r["long_tokens"] for r in rows)
    print(f"   original answer tokens: median {lens[n // 2]}, p90 {lens[int(0.9 * n)]}")
    first = collections.Counter((r["query"].strip().split() or [""])[0].lower() for r in rows)
    print("   first word of question:", ", ".join(f"{w} {c}" for w, c in first.most_common(15)))

    print("== gold alias in top-20 BGE-M3 passages")
    for ds in ("nq", "triviaqa", "msmarco"):
        answers = {r["query_id"]: r["gt_answer"] for r in read_jsonl(os.path.join(src, ds, "gt_answer.jsonl"))}
        k, hit, n_pass, moji = reachability(os.path.join(src, ds, "top_200_passages.jsonl"), answers)
        print(f"   {ds:9s} {hit}/{k} questions ({hit / k:.1%}); passages with mojibake {moji}/{n_pass} ({moji / n_pass:.1%})")

    sample_path = os.path.join(out_dir, "msmarco_sample_for_review.tsv")
    if os.path.exists(sample_path):
        print(f"sample: {sample_path} exists, not rewritten")
        return
    rng = random.Random(SEED)
    with open(sample_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "query_id", "query", "original_answer", "extracted", "extractive_all", "in_question",
                    "list_like", "mojibake", "claude_prelabel", "claude_note", "human_ok"])
        for i, r in enumerate(rng.sample(rows, 100), 1):
            w.writerow([i, r["query_id"], r["query"], r["long"][:400], " | ".join(r["aliases"])[:300],
                        int(r["extractive_all"]), int(r["in_question"]), int(r["list_like"]), int(r["mojibake"]),
                        "", "", ""])
    print("sample: 100 rows")


if __name__ == "__main__":
    main()
