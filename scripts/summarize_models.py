"""Tables across models from the eval.json files written by evaluate_rag.py.

For each k: every method's own accuracy (not only the gains), then Jev's gain over each other method with
the McNemar p. Also the harmful rate at k = 1. Writes the markdown to stdout and, with --json, the numbers.

    python3 -I scripts/summarize_models.py results/generations/Qwen3-0.6B results/generations/qwen3-1.7b ... \
        --json results/generations/summary_all_models.json
"""

import argparse
import json
import os

LABEL = {"no_passage": "不检索", "bge": "BGE-M3", "rerank": "bge-reranker-v2-m3（0.57B）",
         "q3r-0.6b": "Qwen3-Reranker-0.6B", "q3r-4b": "Qwen3-Reranker-4B", "q3r-8b": "Qwen3-Reranker-8B",
         "deepseek": "DeepSeek-Flash", "jev": "Jev", "jev_thr_cv": "Jev 阈值过滤", "oracle_20_singles": "理想上限",
         # MuSiQue: "bge" is MuSiQue's own paragraph order there (no retrieval); BGE-M3 is the ranker "bgem3"
         "bgem3": "BGE-M3（稠密）", "q3r-4b-mh": "Qwen3-Reranker-4B（多跳指令）", "q3r-8b-mh": "Qwen3-Reranker-8B（多跳指令）"}


def p_fmt(p):
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def methods_of(evs, k):
    """Methods present at this k in every model, in display order."""
    names = set.intersection(*[{c.split("@")[0] for c in e["subsets"]["all"]["accuracy"] if c.endswith(f"@{k}")}
                               for e in evs])
    pref = ["bgem3", "rerank", "q3r-0.6b", "q3r-4b", "q3r-8b", "q3r-4b-mh", "q3r-8b-mh", "deepseek"]
    rankers = sorted((n for n in names if n not in ("bge", "jev", "jev_thr_cv")),
                     key=lambda n: (pref.index(n) if n in pref else len(pref), n))
    return [n for n in ["bge"] + rankers + ["jev", "jev_thr_cv"] if n in names]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--json", default="")
    ap.add_argument("--subset", default="all", choices=["all", "no_alias_in_question"])
    args = ap.parse_args()
    evs = []
    for d in args.dirs:
        with open(os.path.join(d, "eval.json"), encoding="utf-8") as f:
            evs.append(json.load(f))
    ks = sorted({int(c.split("@")[1]) for e in evs for c in e["subsets"][args.subset]["accuracy"] if "@" in c})
    out, dump = [], {"subset": args.subset, "models": [e["model"] for e in evs], "by_k": {}}
    for k in ks:
        ms = methods_of(evs, k)
        cols = ["no_passage"] + [f"{m}@{k}" for m in ms] + ["oracle_20_singles"]
        out += [f"## 给 {k} 篇文档：各方法的准确率（{args.subset}，主指标 ok）", "",
                "| 模型 | " + " | ".join(LABEL.get(c.split("@")[0], c) for c in cols) + " |",
                "|---" * (len(cols) + 1) + "|"]
        dump["by_k"][k] = {}
        for e in evs:
            a = e["subsets"][args.subset]["accuracy"]
            row = {c: a[c]["ok"] for c in cols if c in a}
            dump["by_k"][k][e["model"]] = row
            best = max(v for c, v in row.items() if c not in ("no_passage", "oracle_20_singles"))
            cells = []
            for c in cols:
                v = row.get(c)
                s = "" if v is None else f"{100 * v:.1f}"
                cells.append(f"**{s}**" if v == best and c not in ("no_passage", "oracle_20_singles") else s)
            out.append(f"| {e['model']} | " + " | ".join(cells) + " |")
        others = [m for m in ms if m not in ("jev", "jev_thr_cv")]
        out += ["", f"Jev 前 {k} 篇比其他方法多答对的百分点（只 Jev 对 / 只对方对，McNemar p）：", "",
                "| 模型 | " + " | ".join(f"Jev − {LABEL.get(m, m)}" for m in others) + " |",
                "|---" * (len(others) + 1) + "|"]
        for e in evs:
            P = e["subsets"][args.subset]["pairs"]
            cells = []
            for m in others:
                x = P.get(f"jev@{k} vs {m}@{k}")
                cells.append(f"{100 * x['diff']:+.1f}（{x['only_a']}/{x['only_b']}，p {p_fmt(x['mcnemar_p'])}）" if x else "")
            out.append(f"| {e['model']} | " + " | ".join(cells) + " |")
        out.append("")
    h1 = methods_of(evs, 1)
    out += ["## 给了文档反而答错的比例（不给文档能答对的题里，给 1 篇后答错的占比）", "",
            "| 模型 | " + " | ".join(LABEL.get(m, m) for m in h1) + " |", "|---" * (len(h1) + 1) + "|"]
    for e in evs:
        h = e["subsets"][args.subset]["harmful"]
        out.append(f"| {e['model']} | " + " | ".join(f"{100 * h[f'{m}@1']:.1f}" if h.get(f"{m}@1") is not None else ""
                                                     for m in h1) + " |")
    out += ["", "过关判断（k = 3，对 bge-reranker-v2-m3）：" +
            "；".join(f"{e['model']} {e.get('pass_check_k3', {}).get('pass')}" for e in evs)]
    print("\n".join(out))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(dump, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
