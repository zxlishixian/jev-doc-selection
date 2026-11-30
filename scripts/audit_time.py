"""Audit A: flag time-sensitive questions with rules (no LLM, no API).

Usage:
    python3 -I scripts/audit_time.py <specubench_dir> <out_dir>

Writes, per dataset (nq, triviaqa, msmarco):
    <out_dir>/time_flags_<ds>.jsonl   one row per question: query_id, query, rules hit, level
and a stratified sample for manual checking (not rewritten if it exists, so labels are kept):
    <out_dir>/time_sample_for_review.tsv
and prints per-rule counts.

Levels: "strong" if any strong rule hits, else "weak" if a weak rule hits, else "none".
The rules aim at recall; precision and recall are estimated on the manual sample.
"""

import csv
import json
import os
import random
import re
import sys

ROLES = (r"president|vice president|prime minister|ceo|chairman|chairperson|governor|mayor|coach|"
         r"head coach|manager|captain|king|queen|monarch|leader|speaker|chief|owner|secretary|"
         r"minister|senator|director|host|commissioner|pope|champion|chancellor|ambassador|judge|"
         r"justice|attorney general|first lady|editor|principal|president of")

STRONG = {
    # words that tie the answer to the moment of asking
    "temporal_word": r"\b(current|currently|latest|now|nowadays|today|presently|at present|present[- ]day|"
                     r"the present|recent|recently|newest|upcoming|so far|to date|as of|this year|"
                     r"this season|at the moment|still|yet)\b",
    # future tense / release questions (the corpus stops in 2018); "when did X come out" is past, not flagged
    "future": r"\b(who|when|where|what|which|how) will\b|\bcoming out\b|\brelease date\b|\bnew season\b|"
              r"\bwhen (will|does|do|is|are)\b.*\b(come out|air|start|begin|end|return|out|released?|open|premiere)\b",
    # cumulative counts
    "how_many_times": r"\bhow many times\b|\bhow many \w+ (has|have)\b",
    # present-tense office holders and owners
    "who_is_role": rf"\bwho('s| is| are)\b(?:\s+\w+){{0,4}}?\s+({ROLES})\b|"
                   r"\bwho (owns|runs|leads|hosts|coaches|manages|plays for)\b",
    # record holders ("who has won the most", "holds the record")
    "record_holder": r"\b(has|have|holds?)\b.*\b(most|record)\b|\b(most|record)\b.*\b(ever|all[- ]time|in history)\b",
}
WEAK = {
    "last_next": r"\b(last|next)\b",
    "most_record": r"\b(most|record|records|all[- ]time)\b",
    # an explicit year usually anchors the answer; years near the 2018 snapshot may still be incomplete
    "recent_year": r"\b(201[5-9]|202\d)\b",
}


def question_files(root: str) -> dict:
    s = os.path.join(root, "source_datasets")
    return {
        "nq": os.path.join(s, "nq", "nq-dev.jsonl"),
        "triviaqa": os.path.join(s, "triviaqa", "triviaqa-dev.jsonl"),
        "msmarco": os.path.join(s, "msmarco", "gt_answer.jsonl"),
    }


def flag(query: str):
    q = query.lower()
    strong = [name for name, pat in STRONG.items() if re.search(pat, q)]
    weak = [name for name, pat in WEAK.items() if re.search(pat, q)]
    level = "strong" if strong else "weak" if weak else "none"
    return strong + weak, level


def main() -> None:
    root, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    sample_rows = []
    sizes = {"nq": (60, 60), "triviaqa": (40, 40), "msmarco": (0, 0)}  # (flagged, unflagged)
    for ds, path in question_files(root).items():
        rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                js = json.loads(line)
                rules, level = flag(js["query"])
                rows.append({"query_id": js["query_id"], "query": js["query"], "rules": rules, "level": level})
        with open(os.path.join(out_dir, f"time_flags_{ds}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        n = len(rows)
        print(f"== {ds}: {n} questions")
        for name in list(STRONG) + list(WEAK):
            k = sum(name in r["rules"] for r in rows)
            print(f"   {name:15s} {k:5d}  {k / n:6.1%}")
        for level in ("strong", "weak", "none"):
            k = sum(r["level"] == level for r in rows)
            print(f"   level {level:9s} {k:5d}  {k / n:6.1%}")

        n_flag, n_none = sizes[ds]
        rng = random.Random(20261129)
        flagged = [r for r in rows if r["level"] != "none"]
        unflagged = [r for r in rows if r["level"] == "none"]
        for r in rng.sample(flagged, n_flag) + rng.sample(unflagged, n_none):
            sample_rows.append([ds, r["query_id"], r["level"], ",".join(r["rules"]), r["query"], ""])

    sample_path = os.path.join(out_dir, "time_sample_for_review.tsv")
    if os.path.exists(sample_path):
        print(f"sample: {sample_path} exists, not rewritten")
        return
    with open(sample_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["dataset", "query_id", "rule_level", "rules", "query", "human_time_sensitive"])
        w.writerows(sample_rows)
    print(f"sample: {len(sample_rows)} rows")


if __name__ == "__main__":
    main()
