"""Compare Jev's passage ranking with BGE-M3's order on labels that already exist (no GPU, no API).

Usage:
    python3 -I scripts/analyze_jev_vs_labels.py --data data/specubench \
        --scores results/jev_scores/triviaqa_pilot500_v1

Labels for each of the top-k passages:
- has_answer: the passage contains a gold answer alias (official substring rule). Model-free.
- utility for each model in SpecUBench (Qwen3-8B/14B/32B, Llama-3.1-8B): the passage is in that model's
  golden utility qrels, i.e. answering with it beats answering without any passage.

Rankers over the same top-k passages:
- BGE-M3: the original retrieval order.
- Jev: p_useful from high to low; ties broken by BGE-M3 rank (Jev's probabilities come with 2 decimals).

Metrics (questions with all k Jev scores only):
- hit@n: share of questions with at least one positive passage in the first n (over questions that
  have any positive passage in the top-k); precision@n; MRR of the first positive.
- passage-level AUROC of p_useful (and of -BGE rank) for telling positives from negatives.
- paired hit@1: questions where only Jev's first passage is positive vs only BGE-M3's, exact sign test.
- for the threshold method: AUROC of the question's max p_useful for "the question has any positive
  passage", and precision / recall of passages at several thresholds.

These labels are proxies: utility was measured on 8B-32B models, not on the small models we target.
"""

import argparse
import json
import math
import os
from collections import defaultdict

MODELS = {"Qwen3-8B": "Qwen3-8B", "Qwen3-14B": "Qwen3-14B", "Qwen3-32B": "Qwen3-32B",
          "Llama-3.1-8B": "llama31-8b-instruct"}
NS = (1, 3, 5)
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def auroc(pos, neg):
    """Mann-Whitney AUROC with ties counted as 1/2."""
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks, i = {}, 0
    rank_sum = 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (i + 1 + j) / 2
        rank_sum += avg * sum(1 for t in allv[i:j] if t[1] == 1)
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def fmt_p(p):
    return "p<0.0001" if p < 0.0001 else f"p={p:.4f}"


def evaluate(qids, passages, label_of, jev_order):
    """passages[q] = list of rows in BGE order; label_of(q, row) -> bool."""
    res = {"n_questions": len(qids)}
    with_pos = [q for q in qids if any(label_of(q, r) for r in passages[q])]
    res["questions_with_any_positive"] = len(with_pos)
    res["positives_per_question"] = round(sum(sum(label_of(q, r) for r in passages[q]) for q in qids) / len(qids), 3)
    for name, order in (("bge", lambda q: passages[q]), ("jev", jev_order)):
        m = {}
        for n in NS:
            m[f"hit@{n}"] = round(sum(any(label_of(q, r) for r in order(q)[:n]) for q in with_pos) / len(with_pos), 4)
            m[f"precision@{n}"] = round(sum(sum(label_of(q, r) for r in order(q)[:n]) / n for q in qids) / len(qids), 4)
        rr = []
        for q in with_pos:
            first = next(i for i, r in enumerate(order(q), 1) if label_of(q, r))
            rr.append(1 / first)
        m["mrr"] = round(sum(rr) / len(rr), 4)
        res[name] = m
    wins = sum(label_of(q, jev_order(q)[0]) and not label_of(q, passages[q][0]) for q in qids)
    losses = sum(label_of(q, passages[q][0]) and not label_of(q, jev_order(q)[0]) for q in qids)
    res["hit@1_paired"] = {"jev_only": wins, "bge_only": losses, "sign_test_p": float(f"{sign_test(wins, losses):.3g}")}
    pos = [r["p_useful"] for q in qids for r in passages[q] if label_of(q, r)]
    neg = [r["p_useful"] for q in qids for r in passages[q] if not label_of(q, r)]
    posb = [-r["rank"] for q in qids for r in passages[q] if label_of(q, r)]
    negb = [-r["rank"] for q in qids for r in passages[q] if not label_of(q, r)]
    res["passage_auroc"] = {"jev_p_useful": round(auroc(pos, neg), 4), "bge_rank": round(auroc(posb, negb), 4)}
    qmax_pos = [max(r["p_useful"] for r in passages[q]) for q in with_pos]
    qmax_neg = [max(r["p_useful"] for r in passages[q]) for q in qids if q not in set(with_pos)]
    a = auroc(qmax_pos, qmax_neg)
    res["question_any_positive_auroc_of_max_p"] = round(a, 4) if a is not None else None
    th = {}
    for t in THRESHOLDS:
        sel = [(q, r) for q in qids for r in passages[q] if r["p_useful"] >= t]
        tp = sum(label_of(q, r) for q, r in sel)
        th[str(t)] = {"selected": len(sel), "precision": round(tp / len(sel), 4) if sel else None,
                      "recall": round(tp / max(1, len(pos)), 4),
                      "questions_with_none_selected": sum(all(r["p_useful"] < t for r in passages[q]) for q in qids)}
    res["thresholds"] = th
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--scores", required=True, help="output dir of jev_score_passages.py (after `report`)")
    args = ap.parse_args()
    manifest = json.load(open(os.path.join(args.scores, "manifest.json"), encoding="utf-8"))
    ds, k = manifest["dataset"], manifest["k"]

    passages = defaultdict(list)
    for r in read_jsonl(os.path.join(args.scores, "scores.jsonl")):
        passages[r["query_id"]].append(r)
    for q in passages:
        passages[q].sort(key=lambda r: r["rank"])
    qids = sorted(q for q, rows in passages.items() if len(rows) == k and all("p_useful" in r for r in rows))
    jev_cache = {q: sorted(passages[q], key=lambda r: (-r["p_useful"], r["rank"])) for q in qids}
    jev_order = jev_cache.__getitem__

    results = {"dataset": ds, "k": k, "prompt_version": manifest["prompt_version"],
               "questions_scored": len(qids), "labels": {}}
    results["labels"]["has_answer"] = evaluate(qids, passages, lambda q, r: bool(r["has_answer"]), jev_order)

    gdir = os.path.join(args.data, "Golden_utility_passage", ds, "golden_utility_passages")
    for name, prefix in MODELS.items():
        path = os.path.join(gdir, f"{prefix}_utility_passages_qrel.txt")
        useful = defaultdict(set)
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 4 and parts[-1] != "0":
                    useful[" ".join(parts[:-3])].add(parts[-2])
        in_topk = sum(r["docid"] in useful[q] for q in qids for r in passages[q])
        total = sum(len(useful[q]) for q in qids)
        res = evaluate(qids, passages, lambda q, r, u=useful: r["docid"] in u[q], jev_order)
        res["labeled_useful_in_topk"] = f"{in_topk}/{total}"
        results["labels"][f"utility_{name}"] = res

    with open(os.path.join(args.scores, "analysis_vs_labels.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    lines = [f"# Jev 排序 vs BGE-M3 原始排序（现有标签，{len(qids)} 题 × 前 {k} 篇）", "",
             "标签是代理：has_answer = 文档含金标准答案（不依赖模型）；utility_* = 原论文对该模型的“有用”标签（8B–32B 模型，不是我们要测的小模型）。"
             "Jev 按 p_useful 从高到低排，同分按 BGE-M3 名次。", "",
             "| 标签 | 有正例的题 | hit@1 BGE → Jev | hit@3 BGE → Jev | P@5 BGE → Jev | MRR BGE → Jev | 只 Jev 第 1 篇对 / 只 BGE 对（符号检验 p） | 逐篇 AUROC Jev / BGE 名次 |",
             "|---|---|---|---|---|---|---|---|"]
    for lab, r in results["labels"].items():
        b, j = r["bge"], r["jev"]
        lines.append(f"| {lab} | {r['questions_with_any_positive']}/{r['n_questions']} | {b['hit@1']:.3f} → {j['hit@1']:.3f} | "
                     f"{b['hit@3']:.3f} → {j['hit@3']:.3f} | {b['precision@5']:.3f} → {j['precision@5']:.3f} | "
                     f"{b['mrr']:.3f} → {j['mrr']:.3f} | {r['hit@1_paired']['jev_only']} / {r['hit@1_paired']['bge_only']} "
                     f"({fmt_p(r['hit@1_paired']['sign_test_p'])}) | {r['passage_auroc']['jev_p_useful']} / {r['passage_auroc']['bge_rank']} |")
    lines += ["", "阈值法（逐篇按 p_useful ≥ t 选）在 has_answer 标签上的情况：", "",
              "| t | 选中篇数 | 精确率 | 召回率 | 一篇都没选中的题 |", "|---|---|---|---|---|"]
    for t, v in results["labels"]["has_answer"]["thresholds"].items():
        lines.append(f"| {t} | {v['selected']} | {v['precision']} | {v['recall']} | {v['questions_with_none_selected']} |")
    lines += ["", "用每题最高的 p_useful 判断“这题前 20 篇里有没有正例”的 AUROC："]
    for lab, r in results["labels"].items():
        lines.append(f"- {lab}: {r['question_any_positive_auroc_of_max_p']}"
                     + (f"（标签文档落在前 {k} 篇里的比例 {r['labeled_useful_in_topk']}）" if "labeled_useful_in_topk" in r else ""))
    with open(os.path.join(args.scores, "analysis_vs_labels.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
