"""Ranking comparison of BGE-M3, Jev and any rerankers on the pilot, and how explicit the chosen passages are.
No GPU, no API: reads the Jev scores, rerank_passages.py outputs and the dataset.

    python3 -I scripts/analyze_rankers.py --data data/specubench \
        --reranker-scores results/rerank/bge-reranker-v2-m3/scores.jsonl \
        --ranker q3r-0.6b=results/rerank/qwen3-reranker-0.6b/scores.jsonl ... --out results/analysis/rankers_pilot500

A. Stricter ranking metrics: hit@1, 2, 3, 5 and MRR on has_answer and on the paper's utility labels
   (Qwen3-8B/14B/32B, Llama-3.1-8B), and a paired hit@1 sign test of Jev against every other method.
B. How explicit each method's first passage is: share containing a gold alias, how many times the answer
   occurs, share with the answer in the title, where the first mention sits, passage length.
C. Passages that help without spelling out the answer: the paper marks them useful for a model, but no gold
   alias occurs in them. Where does each method rank them, compared with useful passages that do contain
   the answer? A method that only matches answer strings would push them down.
"""

import argparse
import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from answer_match import tokens  # noqa: E402
from rag_common import DEFAULT_SCORES, K_TOP, load_pilot, load_rankers, rankings, read_jsonl  # noqa: E402

QRELS = {"Qwen3-8B": "Qwen3-8B", "Qwen3-14B": "Qwen3-14B", "Qwen3-32B": "Qwen3-32B",
         "Llama-3.1-8B": "llama31-8b-instruct"}
NS = (1, 2, 3, 5)


def sign_test(w, l):
    n = w + l
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)


def p_fmt(p):
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def mentions(answers, title, text):
    """(count of answer occurrences in title + text, answer in title, relative position of the first
    mention in the text or None, text length in tokens). Count = max over aliases of non-overlapping hits."""
    tt, xt = tokens(title), tokens(text)
    best, in_title, first = 0, False, None
    for a in answers:
        at = tokens(a)
        if not at:
            continue
        n = len(at)
        for seq, is_title in ((tt, True), (xt, False)):
            i, c = 0, 0
            while i <= len(seq) - n:
                if seq[i:i + n] == at:
                    c += 1
                    if is_title:
                        in_title = True
                    elif first is None or i < first:
                        first = i
                    i += n
                else:
                    i += 1
            if is_title:
                title_c = c
            else:
                best = max(best, title_c + c)
    return best, in_title, (first / max(1, len(xt)) if first is not None else None), len(xt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/specubench")
    ap.add_argument("--scores", default=DEFAULT_SCORES)
    ap.add_argument("--reranker-scores", default="")
    ap.add_argument("--ranker", action="append", default=[])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pilot = load_pilot(args.data, args.scores, with_text=False)
    rankers = load_rankers(args.ranker, args.reranker_scores)
    order = {q: rankings(v, {n: sc[q] for n, sc in rankers.items()}) for q, v in pilot.items()}
    methods = list(next(iter(order.values())).keys())
    methods = ["bge"] + [m for m in methods if m not in ("bge", "jev")] + ["jev"]
    qids = list(pilot)

    # raw title / text of the top-20 passages
    raw, need = {}, set(qids)
    with open(os.path.join(args.data, "source_datasets", "triviaqa", "top_200_passages.jsonl"), encoding="utf-8") as f:
        for line in f:
            if not need:
                break
            js = json.loads(line)
            if js["query_id"] in need:
                need.discard(js["query_id"])
                for p in js["passages"][:K_TOP]:
                    raw[(js["query_id"], p["docid"])] = (p.get("title", ""), p.get("text", ""))
    has = {(q, p["docid"]): bool(p["has_answer"]) for q in qids for p in pilot[q]["passages"]}
    labels = {"has_answer": lambda q, d: has[(q, d)]}
    useful = {}
    for name, prefix in QRELS.items():
        u = defaultdict(set)
        path = os.path.join(args.data, "Golden_utility_passage", "triviaqa", "golden_utility_passages",
                            f"{prefix}_utility_passages_qrel.txt")
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 4 and parts[-1] != "0":
                    u[" ".join(parts[:-3])].add(parts[-2])
        useful[name] = u
        labels[f"utility_{name}"] = lambda q, d, u=u: d in u[q]

    res = {"methods": methods, "n_questions": len(qids), "ranking": {}, "first_passage": {}, "implicit_useful": {}}
    # A. ranking metrics
    for lab, f in labels.items():
        withpos = [q for q in qids if any(f(q, d) for d in order[q]["bge"])]
        R = {"questions_with_positive": len(withpos)}
        for m in methods:
            r = {f"hit@{n}": sum(any(f(q, d) for d in order[q][m][:n]) for q in withpos) / len(withpos) for n in NS}
            r["mrr"] = sum(1 / next(i for i, d in enumerate(order[q][m], 1) if f(q, d)) for q in withpos) / len(withpos)
            R[m] = {k: round(v, 4) for k, v in r.items()}
        R["hit1_jev_vs"] = {}
        for m in methods:
            if m == "jev":
                continue
            w = sum(f(q, order[q]["jev"][0]) and not f(q, order[q][m][0]) for q in withpos)
            l = sum(f(q, order[q][m][0]) and not f(q, order[q]["jev"][0]) for q in withpos)
            R["hit1_jev_vs"][m] = {"jev_only": w, "other_only": l, "p": float(f"{sign_test(w, l):.3g}")}
        res["ranking"][lab] = R

    # B. explicitness of the first passage of each method (and of all answer-bearing top-20 passages)
    cache = {}

    def M(q, d):
        if (q, d) not in cache:
            cache[(q, d)] = mentions(pilot[q]["answers"], *raw[(q, d)])
        return cache[(q, d)]

    def describe(pairs):
        st = [M(q, d) for q, d in pairs]
        withans = [s for s in st if s[0] > 0]
        pos = [s[2] for s in withans if s[2] is not None]
        return {"n": len(st), "share_with_answer": round(len(withans) / len(st), 4),
                "mean_mentions": round(sum(s[0] for s in st) / len(st), 3),
                "mean_mentions_if_any": round(sum(s[0] for s in withans) / len(withans), 3) if withans else None,
                "share_answer_in_title": round(sum(s[1] for s in st) / len(st), 4),
                "mean_first_position_in_text": round(sum(pos) / len(pos), 3) if pos else None,
                "mean_length_tokens": round(sum(s[3] for s in st) / len(st), 1)}

    for m in methods:
        res["first_passage"][m] = describe([(q, order[q][m][0]) for q in qids])
    res["first_passage"]["all_top20_with_answer"] = describe([(q, d) for q in qids for d in order[q]["bge"] if has[(q, d)]])

    # C. useful passages without the answer string vs with it: mean rank (1 = first) under each method
    for name, u in list(useful.items()) + [("any_of_4", None)]:
        def is_useful(q, d, u=u):
            return any(d in uu[q] for uu in useful.values()) if u is None else d in u[q]
        groups = {"useful_with_answer": [], "useful_without_answer": [], "not_useful_without_answer": []}
        for q in qids:
            for d in order[q]["bge"]:
                if is_useful(q, d):
                    groups["useful_with_answer" if has[(q, d)] else "useful_without_answer"].append((q, d))
                elif not has[(q, d)]:
                    groups["not_useful_without_answer"].append((q, d))
        C = {g: {"n": len(v)} for g, v in groups.items()}
        for g, v in groups.items():
            for m in methods:
                if v:
                    C[g][f"mean_rank_{m}"] = round(sum(order[q][m].index(d) + 1 for q, d in v) / len(v), 2)
            if v:
                C[g]["mean_p_useful_jev"] = round(sum(next(p["p_useful"] for p in pilot[q]["passages"] if p["docid"] == d)
                                                      for q, d in v) / len(v), 3)
        res["implicit_useful"][name] = C

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "analysis.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    L = [f"# 排序对照与“答案是否写得明显”（{len(qids)} 题 × 前 {K_TOP} 篇）", "",
         "方法：" + "、".join(methods) + "。同分一律按 BGE-M3 名次。", "", "## A. 更严格的排序指标", ""]
    for lab, R in res["ranking"].items():
        L += [f"### {lab}（前 20 篇里有正例的题：{R['questions_with_positive']}）", "",
              "| 方法 | hit@1 | hit@2 | hit@3 | hit@5 | MRR | 排第 1：只 Jev 对 / 只该方法对（p） |", "|---|---|---|---|---|---|---|"]
        for m in methods:
            x, t = R[m], R["hit1_jev_vs"].get(m)
            L.append(f"| {m} | {x['hit@1']:.3f} | {x['hit@2']:.3f} | {x['hit@3']:.3f} | {x['hit@5']:.3f} | {x['mrr']:.3f} | "
                     + (f"{t['jev_only']} / {t['other_only']}（{p_fmt(t['p'])}）" if t else "—") + " |")
        L.append("")
    L += ["## B. 各方法排第 1 的文档：答案写得有多明显", "",
          "| 方法 | 含答案 | 答案出现次数（平均） | 含答案时的出现次数 | 答案在标题里 | 正文里首次出现的相对位置 | 正文长度（token） |",
          "|---|---|---|---|---|---|---|"]
    for m, x in res["first_passage"].items():
        L.append(f"| {m} | {x['share_with_answer']:.3f} | {x['mean_mentions']} | {x['mean_mentions_if_any']} | "
                 f"{x['share_answer_in_title']:.3f} | {x['mean_first_position_in_text']} | {x['mean_length_tokens']} |")
    L += ["", "相对位置：0 = 正文开头，1 = 末尾。最后一行是前 20 篇里所有含答案的文档，作参照。", "",
          "## C. 有用但不含答案词的文档排在第几（平均名次，1 = 第一）", ""]
    for name, C in res["implicit_useful"].items():
        L += [f"### 有用标签：{name}", "", "| 文档类别 | 篇数 | " + " | ".join(methods) + " | Jev 平均 p_useful |",
              "|---|---|" + "---|" * len(methods) + "---|"]
        for g, x in C.items():
            L.append(f"| {g} | {x['n']} | " + " | ".join(str(x.get(f'mean_rank_{m}', '')) for m in methods)
                     + f" | {x.get('mean_p_useful_jev', '')} |")
        L.append("")
    with open(os.path.join(args.out, "analysis.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
