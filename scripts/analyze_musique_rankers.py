"""Ranking quality on MuSiQue: do the rankers find all the paragraphs a multi-hop question needs?

    python3 -I scripts/analyze_musique_rankers.py --data ../jev_doc_selection/data/musique \
        --questions results/jev_scores/musique_pilot500_mh_v1/questions.jsonl \
        --ranker jev=results/jev_scores/musique_pilot500_mh_v1/scores.jsonl \
        --ranker deepseek=results/deepseek_scores/musique_pilot500_flash_mh_v1/scores.jsonl \
        --out results/analysis/musique_rankers_pilot500

A score file has (query_id, docid, score or p_useful) rows. Higher is better; ties keep MuSiQue's order.
"original" is MuSiQue's own paragraph order (no ranking). Only questions every ranker fully scored are used.
Metrics per ranker:
  all@k     all supporting paragraphs are in the top k (k = 2, 3, 4, 5, 8)
  recall@k  share of supporting paragraphs in the top k
  rank of the paragraph that gives the final answer (last step) vs the bridge paragraphs (earlier steps)
  and vs the distractors (mean rank, 1-20)
Paired comparison of all@k between each ranker and the first --ranker uses an exact McNemar test.
"""

import argparse
import json
import math
import os
from collections import defaultdict


def read_jsonl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--ranker", action="append", default=[], help="name=scores.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = os.path.join(a.data, "source_datasets", "musique")
    qids = [r["query_id"] for r in read_jsonl(a.questions)]
    hops = {r["query_id"]: r["hops"] for r in read_jsonl(os.path.join(src, "musique-dev.jsonl"))}
    order, sup = defaultdict(list), {}
    for r in read_jsonl(os.path.join(src, "supporting.jsonl")):
        order[r["query_id"]].append(r["docid"])
        sup[r["docid"]] = r
    rankings = {"original": {q: order[q] for q in qids}}
    for spec in a.ranker:
        name, path = spec.split("=", 1)
        sc = defaultdict(dict)
        for r in read_jsonl(path):
            s = r.get("score", r.get("p_useful"))
            if s is not None:
                sc[r["query_id"]][r["docid"]] = s
        rankings[name] = {q: sorted(order[q], key=lambda d, q=q: (-sc[q][d], order[q].index(d)))
                          for q in qids if len(sc[q]) == len(order[q])}
    common = [q for q in qids if all(q in rk for rk in rankings.values())]
    ks = [2, 3, 4, 5, 8]
    res, hit = {}, {}
    for name, rk in rankings.items():
        allk = {k: [] for k in ks}
        rec = {k: [] for k in ks}
        rank_final, rank_bridge, rank_dis = [], [], []
        for q in common:
            r = rk[q]
            pos = {d: i + 1 for i, d in enumerate(r)}
            s = [d for d in r if sup[d]["is_supporting"]]
            last = max(sup[d]["step"] for d in s)
            for k in ks:
                n_in = sum(pos[d] <= k for d in s)
                allk[k].append(n_in == len(s))
                rec[k].append(n_in / len(s))
            for d in r:
                if not sup[d]["is_supporting"]:
                    rank_dis.append(pos[d])
                elif sup[d]["step"] == last:
                    rank_final.append(pos[d])
                else:
                    rank_bridge.append(pos[d])
        hit[name] = allk
        mean = lambda xs: round(sum(xs) / len(xs), 3)
        res[name] = {"n": len(common), **{f"all@{k}": mean(allk[k]) for k in ks},
                     **{f"recall@{k}": mean(rec[k]) for k in ks},
                     "rank_final": mean(rank_final), "rank_bridge": mean(rank_bridge), "rank_distractor": mean(rank_dis)}
    by_hops = {}
    for name, rk in rankings.items():
        for h in sorted({hops[q] for q in common}):
            idx = [i for i, q in enumerate(common) if hops[q] == h]
            by_hops.setdefault(name, {})[h] = {"n": len(idx), **{f"all@{k}": round(sum(hit[name][k][i] for i in idx) / len(idx), 3)
                                                              for k in ks}}
    ref = a.ranker[0].split("=", 1)[0] if a.ranker else None
    tests = {}
    if ref:
        for name in rankings:
            if name == ref:
                continue
            for k in ks:
                b = sum(x and not y for x, y in zip(hit[ref][k], hit[name][k]))
                c = sum(y and not x for x, y in zip(hit[ref][k], hit[name][k]))
                tests[f"{ref}_vs_{name}@{k}"] = {"only_ref": b, "only_other": c, "p": round(mcnemar(b, c), 4)}
    os.makedirs(a.out, exist_ok=True)
    json.dump({"metrics": res, "by_hops": by_hops, "mcnemar_all_at_k": tests}, open(os.path.join(a.out, "summary.json"), "w"),
              indent=1)
    names = list(rankings)
    lines = [f"# MuSiQue 排序对照（{len(common)} 题，每题 20 段）", "",
             "all@k = 推理需要的段落全部排进前 k 的题的比例；recall@k = 需要的段落排进前 k 的比例；",
             "名次 = 平均名次（1–20）。“最后一跳”是给出最终答案的段落，“中间跳”是前面步骤需要的段落。", "",
             "| 方法 | " + " | ".join(f"all@{k}" for k in ks) + " | " + " | ".join(f"recall@{k}" for k in ks)
             + " | 最后一跳名次 | 中间跳名次 | 干扰段名次 |",
             "|---" * (2 * len(ks) + 4) + "|"]
    for n in names:
        m = res[n]
        lines.append(f"| {n} | " + " | ".join(str(m[f'all@{k}']) for k in ks) + " | "
                     + " | ".join(str(m[f'recall@{k}']) for k in ks)
                     + f" | {m['rank_final']} | {m['rank_bridge']} | {m['rank_distractor']} |")
    lines += ["", "## 按跳数的 all@k", "", "| 方法 | 跳数 | 题数 | " + " | ".join(f"all@{k}" for k in ks) + " |",
              "|---" * (3 + len(ks)) + "|"]
    for n in names:
        for h, m in by_hops[n].items():
            lines.append(f"| {n} | {h} | {m['n']} | " + " | ".join(str(m[f'all@{k}']) for k in ks) + " |")
    if tests:
        lines += ["", f"## all@k 配对检验（{ref} 对其他方法，精确 McNemar）", "", "| 对比 | 只有前者全中 | 只有后者全中 | p |",
                  "|---|---|---|---|"]
        lines += [f"| {t} | {v['only_ref']} | {v['only_other']} | {v['p']} |" for t, v in tests.items()]
    open(os.path.join(a.out, "report.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
