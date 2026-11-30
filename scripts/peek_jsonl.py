"""Print the keys and a truncated first record of each JSONL file given as an argument."""
import json
import sys


def short(v, n=160):
    s = json.dumps(v, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + f"... ({len(s)} chars)"


for path in sys.argv[1:]:
    print("==", path)
    with open(path, encoding="utf-8") as f:
        lines = 0
        first = None
        for line in f:
            if line.strip():
                lines += 1
                if first is None:
                    first = json.loads(line)
    print("   lines:", lines)
    if isinstance(first, dict):
        for k, v in first.items():
            print(f"   {k}: {short(v)}")
    else:
        print("  ", short(first))
