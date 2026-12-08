"""Convert MuSiQue-Ans dev into the SpecUBench layout the other scripts read.

    python3 -I scripts/musique_to_specubench.py --src ../jev_doc_selection/data/musique/musique_ans_v1.0_dev.jsonl \
        --data ../jev_doc_selection/data/musique

Writes into <data>/source_datasets/musique/:
    musique-dev.jsonl        (query_id, query, hops)
    gt_answer.jsonl          (query_id, gt_answer = [answer] + answer_aliases)
    top_200_passages.jsonl   (query_id, passages = the question's own 20 paragraphs in MuSiQue's order,
                              each with docid, title, text); questions with fewer than 20 paragraphs are dropped
    supporting.jsonl         (query_id, docid, is_supporting, step): gold supporting paragraphs; step is the
                              1-based decomposition step the paragraph supports (the last step gives the answer)
MuSiQue gives every question its own candidate set, so there is no retrieval here: "rank" is MuSiQue's order.
"""

import argparse
import hashlib
import json
import os


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=20)
    a = ap.parse_args()
    out = os.path.join(a.data, "source_datasets", "musique")
    os.makedirs(out, exist_ok=True)
    rows = [json.loads(line) for line in open(a.src, encoding="utf-8") if line.strip()]
    kept = dropped = 0
    with open(os.path.join(out, "musique-dev.jsonl"), "w", encoding="utf-8") as fq, \
         open(os.path.join(out, "gt_answer.jsonl"), "w", encoding="utf-8") as fa, \
         open(os.path.join(out, "top_200_passages.jsonl"), "w", encoding="utf-8") as fp, \
         open(os.path.join(out, "supporting.jsonl"), "w", encoding="utf-8") as fs:
        for r in rows:
            paras = r["paragraphs"]
            if len(paras) < a.k or not r["answerable"]:
                dropped += 1
                continue
            q = r["id"]
            step = {d["paragraph_support_idx"]: i for i, d in enumerate(r["question_decomposition"], 1)}
            fq.write(json.dumps({"query_id": q, "query": r["question"], "hops": len(r["question_decomposition"])},
                                ensure_ascii=False) + "\n")
            fa.write(json.dumps({"query_id": q, "gt_answer": [r["answer"]] + r["answer_aliases"]},
                                ensure_ascii=False) + "\n")
            ps = [{"docid": f"{q}::p{p['idx']:02d}", "title": p["title"], "text": p["paragraph_text"]} for p in paras]
            fp.write(json.dumps({"query_id": q, "passages": ps}, ensure_ascii=False) + "\n")
            for p in paras:
                fs.write(json.dumps({"query_id": q, "docid": f"{q}::p{p['idx']:02d}", "is_supporting": p["is_supporting"],
                                     "step": step.get(p["idx"])}, ensure_ascii=False) + "\n")
            kept += 1
    sha = hashlib.sha256(open(a.src, "rb").read()).hexdigest()
    json.dump({"src": os.path.basename(a.src), "src_sha256": sha, "kept": kept, "dropped": dropped, "k": a.k},
              open(os.path.join(out, "convert_info.json"), "w"), indent=1)
    print(f"kept {kept}, dropped {dropped} (fewer than {a.k} paragraphs or unanswerable) -> {out}")


if __name__ == "__main__":
    main()
