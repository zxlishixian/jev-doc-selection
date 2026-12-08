"""Score the pilot's 500 x top-20 passages with a reranker. GPU.

Two kinds, chosen by --kind:
- cross-encoder (default): e.g. BAAI/bge-reranker-v2-m3, as in its model card: (query, passage) pairs,
  max_length 512, the logit is the score.
- qwen3: the Qwen3-Reranker family (0.6B / 4B / 8B), as in its model card: a causal LM asked whether the
  document meets the instruction for the query; the score is P("yes") over {"yes", "no"} at the last
  position. The instruction (--instruction) is recorded in run_info.json.

Same input as Jev saw: the question and one passage ("title text").

    python scripts/rerank_passages.py --model ~/models/bge-reranker-v2-m3 --out results/rerank/bge-reranker-v2-m3
    python scripts/rerank_passages.py --kind qwen3 --model ~/models/Qwen3-Reranker-4B --out results/rerank/qwen3-reranker-4b
"""

import argparse
import datetime
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import DEFAULT_SCORES, load_pilot  # noqa: E402

QWEN3_SYSTEM = ('Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
                'Note that the answer can only be "yes" or "no".')
QWEN3_PREFIX = "<|im_start|>system\n" + QWEN3_SYSTEM + "<|im_end|>\n<|im_start|>user\n"
QWEN3_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
DEFAULT_INSTRUCTION = "Given a question, retrieve passages that contain the answer to the question"
# for MuSiQue, matching Jev's passage_helps_multihop_v1 criterion
MULTIHOP_INSTRUCTION = ("Given a multi-step question, retrieve passages that give the final answer or a fact needed "
                        "for one of the intermediate steps")


def model_kwargs(transformers, torch, dtype):
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    kw = {"dtype" if (major, minor) >= (4, 56) else "torch_dtype": dtype}
    if (major, minor) >= (4, 54):
        kw["use_kernels"] = False   # hub kernels need huggingface.co, which the server cannot reach
    return kw


def score_cross_encoder(args, pairs, torch, transformers):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, **model_kwargs(transformers, torch, torch.float16)).cuda().eval()
    scores = []
    with torch.no_grad():
        for i in range(0, len(pairs), args.batch):
            b = pairs[i:i + args.batch]
            enc = tok([[x[3], x[4]] for x in b], padding=True, truncation=True, max_length=args.max_length,
                      return_tensors="pt").to("cuda")
            scores += model(**enc).logits.view(-1).float().tolist()
    return scores, {"dtype": "float16", "max_length": args.max_length}


def score_bi_encoder(args, pairs, torch, transformers):
    """BGE-M3 dense retrieval score, as in its model card: CLS vector, L2-normalised, dot product.
    Used for MuSiQue, whose candidate paragraphs come in no retrieval order."""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, **model_kwargs(transformers, torch, torch.float16)).cuda().eval()

    def embed(texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), args.batch):
                enc = tok(texts[i:i + args.batch], padding=True, truncation=True, max_length=args.max_length,
                          return_tensors="pt").to("cuda")
                v = model(**enc).last_hidden_state[:, 0].float()
                out.append(torch.nn.functional.normalize(v, dim=-1))
        return torch.cat(out)
    queries = sorted({x[3] for x in pairs})
    qv = dict(zip(queries, embed(queries)))
    pv = embed([x[4] for x in pairs])
    scores = [float(qv[x[3]] @ pv[i]) for i, x in enumerate(pairs)]
    return scores, {"dtype": "float16", "max_length": args.max_length, "pooling": "cls, normalised"}


def score_qwen3(args, pairs, torch, transformers):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, **model_kwargs(transformers, torch, torch.bfloat16)).cuda().eval()
    yes, no = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    pre = tok.encode(QWEN3_PREFIX, add_special_tokens=False)
    suf = tok.encode(QWEN3_SUFFIX, add_special_tokens=False)
    max_len = 8192
    texts = [f"<Instruct>: {args.instruction}\n<Query>: {x[3]}\n<Document>: {x[4]}" for x in pairs]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # similar lengths per batch, less padding
    scores = [None] * len(texts)
    with torch.no_grad():
        for s in range(0, len(order), args.batch):
            idx = order[s:s + args.batch]
            enc = tok([texts[i] for i in idx], padding=False, truncation="longest_first",
                      return_attention_mask=False, max_length=max_len - len(pre) - len(suf))
            enc["input_ids"] = [pre + ids + suf for ids in enc["input_ids"]]
            enc = tok.pad(enc, padding=True, return_tensors="pt", max_length=max_len).to("cuda")
            # Only the last position is needed: run the decoder without a KV cache and apply lm_head to the
            # last hidden state, instead of full-sequence logits (batch x length x 151k vocab), which ran out of
            # GPU memory on MuSiQue's longer paragraphs. Same numbers as model(**enc).logits[:, -1, :].
            h = model.model(**enc, use_cache=False).last_hidden_state[:, -1, :]
            logits = model.lm_head(h)
            two = torch.stack([logits[:, no], logits[:, yes]], dim=1).float()
            p_yes = torch.nn.functional.log_softmax(two, dim=1)[:, 1].exp().tolist()
            for i, p in zip(idx, p_yes):
                scores[i] = p
    return scores, {"dtype": "bfloat16", "instruction": args.instruction, "yes_id": yes, "no_id": no}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kind", choices=["cross-encoder", "qwen3", "bi-encoder"], default="cross-encoder")
    ap.add_argument("--instruction", default=DEFAULT_INSTRUCTION, help="qwen3 only; 'multihop' = MULTIHOP_INSTRUCTION")
    ap.add_argument("--data", default="data/specubench")
    ap.add_argument("--scores", default=DEFAULT_SCORES)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=512, help="cross-encoder and bi-encoder")
    args = ap.parse_args()
    args.model = os.path.expanduser(args.model)
    if args.instruction == "multihop":
        args.instruction = MULTIHOP_INSTRUCTION
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    import transformers

    pilot = load_pilot(args.data, args.scores)
    pairs = [(qid, p["rank"], p["docid"], q["query"], p["text"]) for qid, q in pilot.items() for p in q["passages"]]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    fn = {"qwen3": score_qwen3, "bi-encoder": score_bi_encoder}.get(args.kind, score_cross_encoder)
    scores, extra = fn(args, pairs, torch, transformers)
    secs = time.time() - t0
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "scores.jsonl"), "w", encoding="utf-8") as f:
        for (qid, rank, docid, _, _), s in zip(pairs, scores):
            f.write(json.dumps({"query_id": qid, "rank": rank, "docid": docid, "score": round(s, 6)}) + "\n")
    # quick sanity check: how well the score separates passages that contain the answer
    pos = [s for p, s in zip([pp for q in pilot.values() for pp in q["passages"]], scores) if p["has_answer"]]
    neg = [s for p, s in zip([pp for q in pilot.values() for pp in q["passages"]], scores) if not p["has_answer"]]
    wins = sum((a > b) + 0.5 * (a == b) for a in pos[:3000] for b in neg[:3000])
    info = {"model": args.model, "kind": args.kind, "n_pairs": len(pairs), "seconds_incl_load": round(secs, 1),
            "ms_per_pair": round(1000 * secs / len(pairs), 3), "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "transformers": transformers.__version__, "batch": args.batch,
            "auroc_has_answer_first3000": round(wins / (min(len(pos), 3000) * min(len(neg), 3000)), 4),
            "time": datetime.datetime.now().isoformat(timespec="seconds"), **extra}
    with open(os.path.join(args.out, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
