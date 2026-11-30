"""Answer matching rules copied from SpecUBench's evaluation/em_f1.py, without the `regex` package.

- has_answer: the official label rule. Text and each gold alias are NFD-normalised and split by
  SimpleTokenizer (runs of letters/digits/marks, or any other single non-space, non-control char),
  lowercased; returns 1 if some alias's token sequence occurs contiguously in the text.
- em: SQuAD-style exact match (lowercase, drop punctuation and articles, squeeze spaces).

`python3 -I scripts/answer_match.py <checkpoint.jsonl> ...` recomputes has_answer and EM on the
answer checkpoints that carry the official `gt_has_weight` / `EM` fields, as a self-check.
"""

import json
import re
import string
import sys
import unicodedata


def tokens(text: str) -> list:
    """SimpleTokenizer: ([\\p{L}\\p{N}\\p{M}]+)|([^\\p{Z}\\p{C}]), lowercased."""
    out, cur = [], []
    for ch in unicodedata.normalize("NFD", text):
        cat = unicodedata.category(ch)
        if cat[0] in "LNM":
            cur.append(ch)
            continue
        if cur:
            out.append("".join(cur).lower())
            cur = []
        if cat[0] not in "ZC":
            out.append(ch.lower())
    if cur:
        out.append("".join(cur).lower())
    return out


def contains(text_toks: list, ans_toks: list) -> bool:
    n = len(ans_toks)
    return any(text_toks[i:i + n] == ans_toks for i in range(len(text_toks) - n + 1))


def matched_aliases(answers, text: str) -> list:
    """Aliases whose token sequence occurs in text (empty aliases never match, as in the original)."""
    t = tokens(text)
    hits = []
    for a in answers:
        at = tokens(a)
        if at and contains(t, at):
            hits.append(a)
    return hits


def has_answer(answers, text: str) -> int:
    return int(bool(matched_aliases(answers, text)))


def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em(answers, pred: str) -> int:
    return max((int(normalize(pred) == normalize(a)) for a in answers), default=0)


def as_list(v):
    """gt_answer is a list in most files but a str(list) in some checkpoints."""
    if isinstance(v, list):
        return v
    import ast
    return ast.literal_eval(v)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        n = ha_agree = em_agree = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                js = json.loads(line)
                if "gt_has_weight" not in js:
                    continue
                answers = as_list(js["gt_answer"])
                pred = js["answer_output"] or ""
                n += 1
                ha_agree += has_answer(answers, pred) == js["gt_has_weight"]
                em_agree += em(answers, pred) == js["EM"]
        print(f"{path}\n  rows {n}  has_answer agrees {ha_agree}/{n}  EM agrees {em_agree}/{n}")
