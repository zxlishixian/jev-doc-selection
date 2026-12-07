"""Evaluate generate_answers.py output: accuracy of each document-selection method, paired tests,
threshold cross-validation, the pass check of the plan, and (step 0) agreement with the paper's labels.

    # step 0: Qwen3-8B singles vs the paper's Qwen3-8B utility labels
    python3 -I scripts/evaluate_rag.py --gen results/generations/qwen3-8b --data data/specubench \
        --labels-model Qwen3-8B
    # step 1
    python3 -I scripts/evaluate_rag.py --gen results/generations/qwen3-1.7b --data data/specubench \
        --reranker-scores results/rerank/bge-reranker-v2-m3/scores.jsonl

Correctness ("ok", the main metric): gold alias found (has_answer, official token rule) in the first
32 generated tokens. Also reported: ok_full = has_answer on the whole output (the paper's way) and EM on
the first 32 tokens. Settled 2026-12-07 (docs/实验方案_第0步和第1步_2026-12-07.md):
- main k = 3; pass = Jev top-3 beats BGE-M3 top-3 (exact McNemar p < 0.05) and is no more than
  1 point below the reranker top-3 without being significantly worse;
- Jev threshold t chosen by two-fold cross-validation over t = 0.1 ... 0.9 (folds by hash of query_id).
"""

import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import (DEFAULT_SCORES, KS, THRESHOLDS, fold_of, jev_threshold_set, job_id, judge,  # noqa: E402
                        load_pilot, load_rankers, rankings, read_jsonl)

QREL_PREFIX = {"Qwen3-8B": "Qwen3-8B", "Qwen3-14B": "Qwen3-14B", "Qwen3-32B": "Qwen3-32B",
               "Llama-3.1-8B": "llama31-8b-instruct"}
PAPER_NO_RETRIEVAL_TQ = {"Qwen3-8B": 59.19}   # paper Table 2, TriviaQA, full dev set
MAIN_K = 3
MARGIN = 0.01


def mcnemar(a, b, qids):
    wins = sum(a[q] and not b[q] for q in qids)
    losses = sum(b[q] and not a[q] for q in qids)
    n = wins + losses
    if n == 0:
        return wins, losses, 1.0
    k = min(wins, losses)
    return wins, losses, min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot_ci(a, b, qids, n=2000, seed=0):
    rng = random.Random(seed)
    d = [a[q] - b[q] for q in qids]
    m = len(d)
    stats = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return stats[int(0.025 * n)], stats[int(0.975 * n) - 1]


def acc(v, qids):
    return sum(v[q] for q in qids) / len(qids)


def fmt_p(p):
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, help="output dir of generate_answers.py")
    ap.add_argument("--data", default="data/specubench")
    ap.add_argument("--scores", default=DEFAULT_SCORES)
    ap.add_argument("--reranker-scores", default="", help="bge-reranker-v2-m3 scores (the ranker named rerank)")
    ap.add_argument("--ranker", action="append", default=[], help="NAME=PATH of more rerank_passages.py outputs")
    ap.add_argument("--labels-model", default="", choices=[""] + sorted(QREL_PREFIX),
                    help="step 0: compare our utility labels with the paper's labels for this model")
    args = ap.parse_args()

    pilot = load_pilot(args.data, args.scores, with_text=False)
    rankers = load_rankers(args.ranker, args.reranker_scores)
    gens = {r["id"]: r for r in read_jsonl(os.path.join(args.gen, "generations.jsonl"))}
    info = read_jsonl(os.path.join(args.gen, "run_info.jsonl"))
    model_name = info[-1]["model_name"] if info else os.path.basename(os.path.normpath(args.gen))

    # per-question judgements of every condition; None where a generation is missing
    J = {}
    for gid, g in gens.items():
        J[gid] = judge(pilot[g["query_id"]]["answers"], g) if g["query_id"] in pilot else None
    conds = defaultdict(dict)        # name -> metric -> {qid: 0/1}
    missing = defaultdict(int)
    curve = defaultdict(dict)        # k -> t -> {qid: ok}

    def put(name, qid, jid):
        j = J.get(jid)
        if j is None:
            missing[name] += 1
            return
        for m in ("ok", "ok_full", "em"):
            conds[name].setdefault(m, {})[qid] = j[m]

    for qid, q in pilot.items():
        put("no_passage", qid, job_id(qid, []))
        singles = [J.get(job_id(qid, [p["docid"]])) for p in q["passages"]]
        if all(s is not None for s in singles):
            for m in ("ok", "ok_full", "em"):
                conds["oracle_20_singles"].setdefault(m, {})[qid] = int(any(s[m] for s in singles))
        else:
            missing["oracle_20_singles"] += 1
        r = rankings(q, {name: sc[qid] for name, sc in rankers.items()})
        for method, order in r.items():
            for k in KS:
                put(f"{method}@{k}", qid, job_id(qid, order[:k]))
        for k in KS:
            for t in THRESHOLDS:
                j = J.get(job_id(qid, jev_threshold_set(q, t, k)))
                if j is not None:
                    curve[k].setdefault(t, {})[qid] = j
    qids_all = [q for q in pilot if q in conds["no_passage"].get("ok", {})]

    # two-fold cross-validation of the Jev threshold, per k
    cv_choice = {}
    for k in KS:
        if not curve[k] or any(len(curve[k][t]) != len(pilot) for t in THRESHOLDS):
            missing[f"jev_thr_cv@{k}"] += 1
            continue
        chosen = {}
        for f in (0, 1):
            train = [q for q in pilot if fold_of(q) != f]
            best = max(THRESHOLDS, key=lambda t: (sum(curve[k][t][q]["ok"] for q in train), -t))
            chosen[f] = best
            for q in pilot:
                if fold_of(q) == f:
                    for m in ("ok", "ok_full", "em"):
                        conds[f"jev_thr_cv@{k}"].setdefault(m, {})[q] = curve[k][best][q][m]
        cv_choice[k] = chosen

    subsets = {"all": qids_all, "no_alias_in_question": [q for q in qids_all if not pilot[q]["alias_in_question"]]}
    complete = {n: c for n, c in conds.items() if len(c.get("ok", {})) == len(qids_all)}
    res = {"model": model_name, "n_questions": len(qids_all), "n_generations": len(gens),
           "missing": dict(missing), "threshold_cv_choice": cv_choice, "subsets": {}}
    nod = complete.get("no_passage", {}).get("ok")
    orc = complete.get("oracle_20_singles", {}).get("ok")
    for sname, qids in subsets.items():
        S = {"n": len(qids), "accuracy": {}, "harmful": {}, "pairs": {}}
        for name, c in sorted(complete.items()):
            S["accuracy"][name] = {m: round(acc(c[m], qids), 4) for m in ("ok", "ok_full", "em")}
            if nod and name != "no_passage":
                known = [q for q in qids if nod[q]]
                S["harmful"][name] = round(sum(not c["ok"][q] for q in known) / len(known), 4) if known else None
        for k in KS:
            comps = [("jev", "bge")] + [("jev", n) for n in rankers] + [(n, "bge") for n in rankers] \
                + [("jev_thr_cv", "bge"), ("jev_thr_cv", "jev")]
            for a, b in comps:
                na, nb = f"{a}@{k}", f"{b}@{k}"
                if na in complete and nb in complete:
                    va, vb = complete[na]["ok"], complete[nb]["ok"]
                    w, l, p = mcnemar(va, vb, qids)
                    lo, hi = boot_ci(va, vb, qids)
                    d = acc(va, qids) - acc(vb, qids)
                    gap = None
                    if orc and b == "bge":
                        room = acc(orc, qids) - acc(vb, qids)
                        gap = round(d / room, 4) if room > 0 else None
                    S["pairs"][f"{na} vs {nb}"] = {"diff": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)],
                                                   "only_a": w, "only_b": l, "mcnemar_p": float(f"{p:.3g}"),
                                                   "gap_closed": gap}
        res["subsets"][sname] = S

    # pass check (main metric, all questions, k = MAIN_K)
    P = res["subsets"]["all"]["pairs"]
    jb, jr = P.get(f"jev@{MAIN_K} vs bge@{MAIN_K}"), P.get(f"jev@{MAIN_K} vs rerank@{MAIN_K}")
    check = {}
    if jb:
        check["jev_beats_bge"] = jb["diff"] > 0 and jb["mcnemar_p"] < 0.05
    if jr:
        check["jev_not_worse_than_reranker"] = jr["diff"] >= -MARGIN and not (jr["diff"] < 0 and jr["mcnemar_p"] < 0.05)
    if len(check) == 2:
        check["pass"] = check["jev_beats_bge"] and check["jev_not_worse_than_reranker"]
    res["pass_check_k3"] = check

    # step 0: utility labels vs the paper's
    if args.labels_model:
        prefix = QREL_PREFIX[args.labels_model]
        path = os.path.join(args.data, "Golden_utility_passage", "triviaqa", "golden_utility_passages",
                            f"{prefix}_utility_passages_qrel.txt")
        paper = defaultdict(set)
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 4 and parts[-1] != "0":
                    paper[" ".join(parts[:-3])].add(parts[-2])
        L = {}
        for metric in ("ok_full", "ok"):
            tp = fp = fn = tn = 0
            for qid in qids_all:
                n0 = J[job_id(qid, [])][metric]
                for p in pilot[qid]["passages"]:
                    j = J.get(job_id(qid, [p["docid"]]))
                    if j is None:
                        continue
                    ours, theirs = j[metric] - n0 > 0, p["docid"] in paper[qid]
                    tp += ours and theirs
                    fp += ours and not theirs
                    fn += theirs and not ours
                    tn += not ours and not theirs
            n = tp + fp + fn + tn
            po = (tp + tn) / n
            pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
            prec = tp / (tp + fp) if tp + fp else 0
            rec = tp / (tp + fn) if tp + fn else 0
            L[metric] = {"passages": n, "ours_pos": tp + fp, "paper_pos": tp + fn, "agree": round(po, 4),
                         "kappa": round((po - pe) / (1 - pe), 4) if pe < 1 else None,
                         "precision": round(prec, 4), "recall": round(rec, 4),
                         "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0}
        qpos = [q for q in qids_all if paper[q]]
        L["no_passage_ok_full_on_questions_with_paper_positives"] = round(
            sum(J[job_id(q, [])]["ok_full"] for q in qpos) / len(qpos), 4) if qpos else None
        L["paper_no_retrieval_accuracy_full_dev"] = PAPER_NO_RETRIEVAL_TQ.get(args.labels_model)
        res["labels_vs_paper"] = {"model": args.labels_model, **L}

    with open(os.path.join(args.gen, "eval.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    # markdown report
    out = [f"# 小规模测试评估：{model_name}", "",
           f"- 题数 {len(qids_all)}，生成 {len(gens)} 条；缺生成的条件：{dict(missing) or '无'}",
           "- 主指标 ok：前 32 个生成 token 里出现金标准别名（官方 has_answer 规则）；ok_full：整段输出（原论文的判法）；EM：前 32 个 token。",
           ""]
    for sname, S in res["subsets"].items():
        out += [f"## 准确率（{'全部题' if sname == 'all' else '去掉别名出现在题目里的题'}，n = {S['n']}）", "",
                "| 条件 | ok | ok_full | EM | 有害率 |", "|---|---|---|---|---|"]
        for name, a in S["accuracy"].items():
            h = S["harmful"].get(name)
            out.append(f"| {name} | {a['ok']:.3f} | {a['ok_full']:.3f} | {a['em']:.3f} | "
                       f"{'' if h is None else f'{h:.3f}'} |")
        out += ["", "有害率 = 不给文档时答对的题里，这个条件答错的比例。", "",
                "| 比较（ok） | 差 | 95% 置信区间 | 只 A 对 / 只 B 对 | McNemar p | 补上的差距 |", "|---|---|---|---|---|---|"]
        for pname, v in S["pairs"].items():
            out.append(f"| {pname} | {v['diff']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | "
                       f"{v['only_a']} / {v['only_b']} | {fmt_p(v['mcnemar_p'])} | "
                       f"{'' if v['gap_closed'] is None else v['gap_closed']} |")
        out.append("")
    if cv_choice:
        out += ["## Jev 阈值", "", f"两折交叉选出的 t（第 0 折 / 第 1 折）：{cv_choice}", "",
                "| t | " + " | ".join(f"k={k}" for k in KS) + " |", "|---|" + "---|" * len(KS)]
        for t in THRESHOLDS:
            row = []
            for k in KS:
                v = curve[k].get(t, {})
                # only when every question has this threshold set (singles-only runs lack k = 3, 5)
                row.append(f"{sum(x['ok'] for x in v.values()) / len(v):.3f}" if len(v) == len(pilot) else "")
            out.append(f"| {t} | " + " | ".join(row) + " |")
        out.append("")
    if check:
        out += [f"## 过关判断（k = {MAIN_K}，主指标，全部题）", "",
                f"- Jev 前 3 明显好于 BGE-M3 前 3：{check.get('jev_beats_bge')}",
                f"- Jev 前 3 不输给重排模型前 3（低不超过 1 个百分点且不显著更差）：{check.get('jev_not_worse_than_reranker')}",
                f"- **结论：{'过关' if check.get('pass') else ('未过关' if 'pass' in check else '缺条件，无法判断')}**", ""]
    if "labels_vs_paper" in res:
        L = res["labels_vs_paper"]
        out += [f"## 第 0 步：和原论文 {L['model']} 有用标签的一致性", "",
                f"- 不给文档的准确率（ok_full，原论文判法）：{res['subsets']['all']['accuracy']['no_passage']['ok_full']:.3f}；"
                f"原论文全部 dev 集为 {L['paper_no_retrieval_accuracy_full_dev']}%",
                f"- 原论文有有用文档的题，按原论文的规则不给文档时应全答错；我们在这些题上不给文档答对的比例："
                f"{L['no_passage_ok_full_on_questions_with_paper_positives']}", "",
                "| 判法 | 逐篇数 | 我们的正例 | 原论文正例 | 一致率 | kappa | 精确率 | 召回率 | F1 |",
                "|---|---|---|---|---|---|---|---|---|"]
        for m in ("ok_full", "ok"):
            v = L[m]
            out.append(f"| {m} | {v['passages']} | {v['ours_pos']} | {v['paper_pos']} | {v['agree']} | {v['kappa']} | "
                       f"{v['precision']} | {v['recall']} | {v['f1']} |")
        out += ["", "参考线：ok_full 的 kappa ≥ 0.8 算流程复现成功；低于它先看对不上的题再决定。"]
    with open(os.path.join(args.gen, "eval.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
