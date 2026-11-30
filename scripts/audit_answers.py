"""Audit B: how loose is the official substring (has_answer) judgement? No LLM, no API, no GPU.

Usage:
    python3 -I scripts/audit_answers.py <specubench_dir> <out_dir>

1. Gold aliases (NQ, TriviaQA): flag numeric, very short and long aliases, and "generic" aliases,
   i.e. aliases whose token sequence occurs in >= 1% of 20,000 random Wikipedia passages. The
   passages come from the *other* dataset's top-200 lists, so a question's own retrieval results
   never count. Aliases longer than 3 tokens are not counted (treated as specific).
2. Existing model outputs saved in SpecUBench's answer checkpoints (answers generated with the
   golden utility passages): compare EM with has_answer, by output length, and check how many
   has_answer=1 / EM=0 cases matched only generic or numeric aliases.
3. A sample of 200 outputs for manual checking: 150 with has_answer=1 and EM=0, 50 with
   has_answer=0 and a short output (possible misses). Not rewritten if the file already exists,
   so labels added to it are kept.

Also reports aliases that occur in the question itself (echoing the question then counts as
correct) and how much stripping Markdown (* and `) changes has_answer.
"""

import collections
import csv
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from answer_match import contains, em, tokens  # noqa: E402

GENERIC_DF = 0.01
PASSAGE_QUESTIONS = 100  # x 200 passages = 20,000 passages
NUMBER_WORDS = set(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
    "hundred thousand million billion first second third fourth fifth sixth seventh eighth ninth "
    "tenth".split())
SEED = 20261129


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def is_numeric(toks) -> bool:
    return bool(toks) and all(t.isdigit() or t in NUMBER_WORDS or t in ",.-–%$" for t in toks)


def sample_passages(top200_path: str, n_questions: int, rng: random.Random):
    with open(top200_path, encoding="utf-8") as f:
        n_lines = sum(1 for _ in f)
    keep = set(rng.sample(range(n_lines), n_questions))
    out = []
    with open(top200_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in keep:
                out += [p["title"] + " " + p["text"] for p in json.loads(line)["passages"]]
    return out


def alias_df(aliases_by_q: dict, passages: list) -> dict:
    """Fraction of passages containing each alias (aliases of 1-3 tokens)."""
    wanted = {tuple(t) for al in aliases_by_q.values() for a in al if 1 <= len(t := tokens(a)) <= 3}
    counts = collections.Counter()
    for text in passages:
        toks = tokens(text)
        seen = set()
        for n in (1, 2, 3):
            for i in range(len(toks) - n + 1):
                g = tuple(toks[i:i + n])
                if g in wanted:
                    seen.add(g)
        counts.update(seen)
    return {g: counts[g] / len(passages) for g in wanted}


def alias_info(a: str, df: dict) -> dict:
    t = tokens(a)
    d = df.get(tuple(t), 0.0)
    return {"alias": a, "n_tokens": len(t), "numeric": is_numeric(t),
            "short": len(t) == 1 and len(t[0]) <= 2, "long": len(t) > 10,
            "df": round(d, 4), "generic": d >= GENERIC_DF}


def clean_for_em(text: str) -> str:
    s = text.strip()
    if "</think>" in s:
        s = s.rsplit("</think>", 1)[1].strip()
    for prefix in ("Answer:", "answer:", "Final answer:", "Final Answer:"):
        if s.startswith(prefix):
            s = s[len(prefix):].strip()
    return s.strip(" \"'").rstrip(".")


def strip_md(text: str) -> str:
    return text.replace("*", " ").replace("`", " ")


def bucket(n: int) -> str:
    for hi, name in ((5, "1-5"), (15, "6-15"), (32, "16-32"), (100, "33-100")):
        if n <= hi:
            return name
    return ">100"


def main() -> None:
    root, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    src = os.path.join(root, "source_datasets")
    gold = {ds: {r["query_id"]: r["gt_answer"] for r in read_jsonl(os.path.join(src, ds, "gt_answer.jsonl"))}
            for ds in ("nq", "triviaqa")}
    queries = {ds: {r["query_id"]: r["query"] for r in read_jsonl(os.path.join(src, ds, f"{ds}-dev.jsonl"))}
               for ds in ("nq", "triviaqa")}

    # ---- 1. aliases ----
    rng = random.Random(SEED)
    info = {}
    for ds, other in (("nq", "triviaqa"), ("triviaqa", "nq")):
        passages = sample_passages(os.path.join(src, other, "top_200_passages.jsonl"), PASSAGE_QUESTIONS, rng)
        df = alias_df(gold[ds], passages)
        info[ds] = {q: [alias_info(a, df) for a in al] for q, al in gold[ds].items()}
        with open(os.path.join(out_dir, f"alias_flags_{ds}.jsonl"), "w", encoding="utf-8") as f:
            for q, al in info[ds].items():
                f.write(json.dumps({"query_id": q, "aliases": al}, ensure_ascii=False) + "\n")

        for q, al in info[ds].items():
            qt = tokens(queries[ds][q])
            for a in al:
                a["in_question"] = bool(a["n_tokens"]) and contains(qt, tokens(a["alias"]))
        with open(os.path.join(out_dir, f"alias_flags_{ds}.jsonl"), "w", encoding="utf-8") as f:
            for q, al in info[ds].items():
                f.write(json.dumps({"query_id": q, "aliases": al}, ensure_ascii=False) + "\n")
        qs = info[ds]
        n = len(qs)
        print(f"== aliases {ds}: {n} questions, {sum(len(v) for v in qs.values())} aliases, "
              f"df over {len(passages)} passages from {other}")
        for key in ("generic", "numeric", "short", "long", "in_question"):
            k = sum(any(a[key] for a in al) for al in qs.values())
            print(f"   questions with a {key:7s} alias {k:5d}  {k / n:6.1%}")
        k = sum(bool(al) and all(a["numeric"] for a in al) for al in qs.values())
        print(f"   questions whose answers are all numeric {k:5d}  {k / n:6.1%}")
        k = sum(not al for al in qs.values())
        print(f"   questions with no alias {k}")
        top = sorted({(a["df"], a["alias"].lower()) for al in qs.values() for a in al if a["generic"]}, reverse=True)
        print("   most generic:", ", ".join(f"{a} ({d:.0%})" for d, a in top[:25]))

    # ---- 2. model outputs ----
    g = os.path.join(root, "Golden_utility_passage")
    files = [
        ("nq", "Qwen3-14B", "nq/.ipynb_checkpoints/Qwen3-14B_utility_passages_answer-checkpoint.jsonl"),
        ("nq", "Qwen3-32B", "nq/.ipynb_checkpoints/Qwen3-32B_utility_passages_answer_results-checkpoint.jsonl"),
        ("nq", "Llama-3.1-8B", "nq/.ipynb_checkpoints/llama31-8b-instruct_utility_passages_answer_results-checkpoint.jsonl"),
        ("triviaqa", "Qwen3-32B", "triviaqa/.ipynb_checkpoints/Qwen3-32B_utility_passages_answer-checkpoint.jsonl"),
        ("nq", "Qwen3-32B-cot", "nq/.ipynb_checkpoints/Qwen3-32B_utility_passages_answer_cot-checkpoint.jsonl"),
    ]
    disputed, misses, summary = [], [], []
    for ds, model, rel in files:
        rows = []
        for r in read_jsonl(os.path.join(g, rel)):
            al = gold[ds][r["query_id"]]
            raw = r["answer_output"] or ""
            final = clean_for_em(raw)
            ftoks = tokens(final)
            matched = [a for a in info[ds][r["query_id"]] if a["n_tokens"] and contains(ftoks, tokens(a["alias"]))]
            rows.append({
                "query_id": r["query_id"], "output": final, "n_tok": len(ftoks),
                "em_raw": em(al, raw), "em": em(al, final),
                "has": int(bool(matched)),
                "has_whole": int(any(a["n_tokens"] and contains(tokens(raw), tokens(a["alias"])) for a in info[ds][r["query_id"]])),
                "matched": matched,
                "has_md": int(any(a["n_tokens"] and contains(tokens(strip_md(final)), tokens(a["alias"])) for a in info[ds][r["query_id"]])),
                "truncated": "<think>" in raw and "</think>" not in raw,
            })
        n = len(rows)
        lens = [x["n_tok"] for x in rows]
        dis = [x for x in rows if x["has"] and not x["em"]]
        only_loose = [x for x in dis if all(a["generic"] or a["numeric"] or a["short"] for a in x["matched"])]
        only_q = [x for x in dis if all(a["in_question"] for a in x["matched"])]
        print(f"== outputs {ds} {model}: {n}")
        print(f"   tokens median {statistics.median(lens):.0f}  p90 {sorted(lens)[int(0.9 * n)]}")
        print(f"   EM raw {sum(x['em_raw'] for x in rows) / n:.1%}  EM cleaned {sum(x['em'] for x in rows) / n:.1%}  "
              f"has_answer {sum(x['has'] for x in rows) / n:.1%}")
        print(f"   has=1 & EM=0: {len(dis)} ({len(dis) / n:.1%}); of these, matched only generic/numeric/short aliases: "
              f"{len(only_loose)} ({len(only_loose) / max(1, len(dis)):.1%})")
        print(f"   has=1 & EM=0 matched only aliases that occur in the question: {len(only_q)} ({len(only_q) / max(1, len(dis)):.1%})")
        md = sum(x["has_md"] and not x["has"] for x in rows)
        print(f"   has_answer after stripping Markdown: {sum(x['has_md'] for x in rows) / n:.1%} (+{md} outputs)")
        if model.endswith("cot"):
            t = sum(x["truncated"] for x in rows)
            print(f"   with reasoning: has_answer on whole text {sum(x['has_whole'] for x in rows) / n:.1%} "
                  f"vs final answer only {sum(x['has'] for x in rows) / n:.1%}; no </think> (cut off) {t} ({t / n:.1%})")
        by = collections.defaultdict(list)
        for x in rows:
            by[bucket(x["n_tok"])].append(x)
        for b in ("1-5", "6-15", "16-32", "33-100", ">100"):
            xs = by.get(b, [])
            if xs:
                print(f"   len {b:>6s}: {len(xs):5d} outputs  has {sum(x['has'] for x in xs) / len(xs):6.1%}  "
                      f"EM {sum(x['em'] for x in xs) / len(xs):6.1%}  has&!EM {sum(x['has'] and not x['em'] for x in xs) / len(xs):6.1%}")
        summary.append({"dataset": ds, "model": model, "n": n, "has": sum(x["has"] for x in rows),
                        "em": sum(x["em"] for x in rows), "disputed": len(dis), "only_loose": len(only_loose)})
        if not model.endswith("cot"):
            for x in dis:
                disputed.append((ds, model, x))
            for x in rows:
                if not x["has"] and x["n_tok"] <= 32 and x["output"]:
                    misses.append((ds, model, x))

    with open(os.path.join(out_dir, "answer_match_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    # ---- 3. review sample ----
    sample_path = os.path.join(out_dir, "answer_sample_for_review.tsv")
    if os.path.exists(sample_path):
        print(f"sample: {sample_path} exists, not rewritten")
        return
    rng = random.Random(SEED)
    sample = [("has=1,EM=0", r) for r in rng.sample(disputed, 150)] + [("has=0,short", r) for r in rng.sample(misses, 50)]
    with open(sample_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "group", "dataset", "model", "query", "gold_aliases", "output", "n_tokens",
                    "matched", "matched_loose_only", "claude_prelabel", "claude_note", "human_correct"])
        for i, (grp, (ds, model, x)) in enumerate(sample, 1):
            al = gold[ds][x["query_id"]]
            loose = bool(x["matched"]) and all(a["generic"] or a["numeric"] or a["short"] for a in x["matched"])
            w.writerow([i, grp, ds, model, queries[ds][x["query_id"]], " | ".join(al[:8])[:300],
                        x["output"][:400].replace("\n", " "), x["n_tok"],
                        " | ".join(a["alias"] for a in x["matched"]), int(loose), "", "", ""])
    print(f"sample: {len(sample)} rows")


if __name__ == "__main__":
    main()
