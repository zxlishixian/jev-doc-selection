"""One compact table across models from the eval.json files written by evaluate_rag.py.

    python3 -I scripts/summarize_models.py results/generations/qwen3-0.6b results/generations/qwen3-1.7b ...
"""

import json
import os
import sys

CONDS = ["no_passage", "bge@1", "rerank@1", "jev@1", "bge@3", "rerank@3", "jev@3", "jev_thr_cv@3",
         "bge@5", "rerank@5", "jev@5", "jev_thr_cv@5", "oracle_20_singles"]
PAIRS = ["jev@1 vs bge@1", "jev@1 vs rerank@1", "jev@3 vs bge@3", "jev@3 vs rerank@3",
         "jev@5 vs rerank@5", "jev_thr_cv@5 vs jev@5"]


def p_fmt(p):
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def main() -> None:
    evs = []
    for d in sys.argv[1:]:
        with open(os.path.join(d, "eval.json"), encoding="utf-8") as f:
            evs.append(json.load(f))
    for sub in ("all", "no_alias_in_question"):
        print(f"\n## {sub}（主指标 ok）\n")
        print("| 模型 | " + " | ".join(CONDS) + " |")
        print("|---" * (len(CONDS) + 1) + "|")
        for e in evs:
            a = e["subsets"][sub]["accuracy"]
            print(f"| {e['model']} | " + " | ".join(f"{a[c]['ok']:.3f}" if c in a else "" for c in CONDS) + " |")
        print("\n| 模型 | " + " | ".join(PAIRS) + " |")
        print("|---" * (len(PAIRS) + 1) + "|")
        for e in evs:
            P = e["subsets"][sub]["pairs"]
            cells = [f"{P[x]['diff']:+.3f} ({P[x]['only_a']}/{P[x]['only_b']}, p={p_fmt(P[x]['mcnemar_p'])})" if x in P else ""
                     for x in PAIRS]
            print(f"| {e['model']} | " + " | ".join(cells) + " |")
        print("\n| 模型 | 有害率 bge@1 | rerank@1 | jev@1 | jev_thr_cv@3 |")
        print("|---|---|---|---|---|")
        for e in evs:
            h = e["subsets"][sub]["harmful"]
            print(f"| {e['model']} | " + " | ".join(f"{h[c]:.3f}" if h.get(c) is not None else ""
                                                    for c in ("bge@1", "rerank@1", "jev@1", "jev_thr_cv@3")) + " |")
    print("\n过关判断（k = 3）：" + "；".join(f"{e['model']} {e.get('pass_check_k3', {}).get('pass')}" for e in evs))


if __name__ == "__main__":
    main()
