"""Summarise a golden utility-passage JSONL file: utility set sizes, empty answers, passage keys."""
import collections
import json
import sys

for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    sizes = collections.Counter(len(r.get("utility_passages", [])) for r in rows)
    empty_ans = sum(1 for r in rows if not r.get("gt_answer"))
    pkeys = collections.Counter()
    for r in rows:
        for p in r.get("utility_passages", []):
            pkeys.update(p.keys())
    ids = [r.get("query_id") for r in rows]
    n = len(rows)
    if n == 0:
        print("==", path, "\n   EMPTY FILE")
        continue
    mean = sum(k * v for k, v in sizes.items()) / n if n else 0
    print("==", path)
    print(f"   rows {n}, unique ids {len(set(ids))}, empty gt_answer {empty_ans}")
    print(f"   utility set size: mean {mean:.2f}, zero {sizes.get(0, 0)} ({sizes.get(0, 0) / n:.1%})")
    print("   size histogram:", dict(sorted(sizes.items())[:12]))
    print("   passage keys:", dict(pkeys))
