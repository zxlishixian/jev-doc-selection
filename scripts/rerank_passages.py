"""Score the pilot's 500 x top-20 passages with a cross-encoder reranker (default bge-reranker-v2-m3). GPU.

Same input as Jev saw: the question and one passage ("title text"). Usage as in the model card of
BAAI/bge-reranker-v2-m3: (query, passage) pairs, max_length 512, the logit is the score.

    python scripts/rerank_passages.py --model ~/models/bge-reranker-v2-m3 \
        --out results/rerank/bge-reranker-v2-m3
"""

import argparse
import datetime
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import DEFAULT_SCORES, load_pilot  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/specubench")
    ap.add_argument("--scores", default=DEFAULT_SCORES)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-length", type=int, default=512)
    args = ap.parse_args()
    args.model = os.path.expanduser(args.model)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    pilot = load_pilot(args.data, args.scores)
    pairs = [(qid, p["rank"], p["docid"], q["query"], p["text"]) for qid, q in pilot.items() for p in q["passages"]]
    tok = AutoTokenizer.from_pretrained(args.model)
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    kw = {"dtype" if (major, minor) >= (4, 56) else "torch_dtype": torch.float16}
    if (major, minor) >= (4, 54):
        kw["use_kernels"] = False   # hub kernels need huggingface.co, which the server cannot reach
    model = AutoModelForSequenceClassification.from_pretrained(args.model, **kw).cuda().eval()
    t0 = time.time()
    scores = []
    with torch.no_grad():
        for i in range(0, len(pairs), args.batch):
            b = pairs[i:i + args.batch]
            enc = tok([[x[3], x[4]] for x in b], padding=True, truncation=True, max_length=args.max_length,
                      return_tensors="pt").to("cuda")
            scores += model(**enc).logits.view(-1).float().tolist()
    secs = time.time() - t0
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "scores.jsonl"), "w", encoding="utf-8") as f:
        for (qid, rank, docid, _, _), s in zip(pairs, scores):
            f.write(json.dumps({"query_id": qid, "rank": rank, "docid": docid, "score": round(s, 5)}) + "\n")
    info = {"model": args.model, "n_pairs": len(pairs), "seconds": round(secs, 1),
            "ms_per_pair": round(1000 * secs / len(pairs), 3), "max_length": args.max_length, "dtype": "float16",
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "transformers": transformers.__version__, "time": datetime.datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(args.out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
