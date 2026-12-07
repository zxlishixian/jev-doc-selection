"""Generate a small model's answers for the TriviaQA pilot (500 questions x BGE-M3 top-20). GPU.

Two job sets (deduplicated by the exact ordered passage list):
- singles: no passage, and each of the top-20 passages alone (21 per question). Step 0 (Qwen3-8B,
  checked against the paper's labels) and the oracle / all k=1 conditions of step 1 come from these.
- sets:    multi-passage prefixes for k = 2, 3, 5 of the BGE-M3 order and of each ranker's order, and prefixes
  of length 2..5 of the Jev order (these also cover every Jev threshold condition, which is always a
  prefix of the Jev order). Rankers come from --reranker-scores (named "rerank") and --ranker NAME=PATH.

Prompts and settings follow the paper's code (see rag_common.py): one user message, enable_thinking=False,
temperature 0, max_tokens 4096. Each output also keeps `text_short`, the first 32 generated tokens.

Resumable: results are appended to <out>/generations.jsonl in chunks; finished jobs are skipped on rerun.

    # step 0
    python scripts/generate_answers.py --model ~/models/Qwen3-8B --jobs singles --out results/generations/qwen3-8b
    # step 1 (after rerank_passages.py)
    python scripts/generate_answers.py --model ~/models/Qwen3-1.7B --jobs singles,sets \
        --reranker-scores results/rerank/bge-reranker-v2-m3/scores.jsonl --out results/generations/qwen3-1.7b
    # check prompts without a GPU
    python scripts/generate_answers.py --model none --jobs singles,sets --out /tmp/x --dry-run
"""

import argparse
import datetime
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rag_common import (DEFAULT_SCORES, SHORT_TOKENS, job_id, load_pilot, load_rankers, messages,  # noqa: E402
                        rankings, read_jsonl)


def build_jobs(pilot, kinds, rankers):
    jobs, seen = [], set()

    def add(qid, docids, why):
        jid = job_id(qid, docids)
        if jid in seen:
            return
        seen.add(jid)
        q = pilot[qid]
        text = {p["docid"]: p["text"] for p in q["passages"]}
        jobs.append({"id": jid, "query_id": qid, "docids": list(docids), "why": why,
                     "messages": messages(q["query"], [text[d] for d in docids])})

    for qid, q in pilot.items():
        if "singles" in kinds:
            add(qid, [], "no_passage")
            for p in q["passages"]:
                add(qid, [p["docid"]], f"single_rank{p['rank']}")
        if "sets" in kinds:
            r = rankings(q, {name: sc[qid] for name, sc in rankers.items()})
            for method, order in r.items():
                for n in ((2, 3, 4, 5) if method == "jev" else (2, 3, 5)):
                    add(qid, order[:n], f"{method}_top{n}")
    return jobs


def gen_vllm(args, jobs):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")   # the model is local; the server cannot reach huggingface.co
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype=args.dtype, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, seed=0)
    tok = llm.get_tokenizer()
    stop = ["<|eot_id|>"] if "llama" in args.model.lower() else None   # as in the paper's code
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, stop=stop)

    def run(batch):
        texts = [tok.apply_chat_template(j["messages"], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False) for j in batch]
        outs = llm.generate(texts, sp, use_tqdm=False)
        res = []
        for o in outs:
            c = o.outputs[0]
            ids = list(c.token_ids)
            res.append({"text": c.text, "text_short": tok.decode(ids[:SHORT_TOKENS], skip_special_tokens=True),
                        "n_tokens": len(ids), "finish": c.finish_reason})
        return res, texts

    import vllm
    return run, {"backend": "vllm", "vllm": vllm.__version__}


def gen_transformers(args, jobs):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    kw = {"dtype" if (major, minor) >= (4, 56) else "torch_dtype": getattr(torch, args.dtype)}
    if (major, minor) >= (4, 54):
        kw["use_kernels"] = False
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map="cuda", **kw).eval()

    def run(batch):
        texts = [tok.apply_chat_template(j["messages"], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False) for j in batch]
        res = []
        for i in range(0, len(texts), args.hf_batch):
            enc = tok(texts[i:i + args.hf_batch], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=args.max_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            for row in out[:, enc["input_ids"].shape[1]:]:
                ids = [t for t in row.tolist() if t != tok.pad_token_id]
                if tok.eos_token_id in ids:
                    ids = ids[:ids.index(tok.eos_token_id)]
                res.append({"text": tok.decode(ids, skip_special_tokens=True),
                            "text_short": tok.decode(ids[:SHORT_TOKENS], skip_special_tokens=True),
                            "n_tokens": len(ids), "finish": "length" if len(ids) >= args.max_tokens else "stop"})
        return res, texts

    return run, {"backend": "transformers", "transformers": transformers.__version__, "torch": torch.__version__}


def gen_fake(args, jobs, pilot):
    """Test only (no GPU): answers correctly when a given passage has the answer, else 'unknown';
    without passages, correctly for about a third of the questions."""
    import hashlib

    def run(batch):
        res = []
        for j in batch:
            q = pilot[j["query_id"]]
            has = {p["docid"]: p["has_answer"] for p in q["passages"]}
            h = int(hashlib.sha256(j["id"].encode()).hexdigest(), 16)
            hq = int(hashlib.sha256(j["query_id"].encode()).hexdigest(), 16)
            if j["docids"]:
                good = any(has[d] for d in j["docids"]) and h % 10 < 8
            else:
                good = hq % 3 == 0
            ans = q["answers"][0] if good else "unknown"
            res.append({"text": ans, "text_short": ans, "n_tokens": 3, "finish": "stop"})
        return res, ["" for _ in batch]

    return run, {"backend": "fake (test only)"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local model directory")
    ap.add_argument("--jobs", default="singles", help="singles, sets or singles,sets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/specubench")
    ap.add_argument("--scores", default=DEFAULT_SCORES, help="Jev scores dir (questions + p_useful)")
    ap.add_argument("--reranker-scores", default="", help="bge-reranker-v2-m3 scores (the ranker named rerank)")
    ap.add_argument("--ranker", action="append", default=[], help="NAME=PATH of more rerank_passages.py outputs")
    ap.add_argument("--backend", choices=["vllm", "transformers", "fake"], default="vllm")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-tokens", type=int, default=4096, help="paper: 4096")
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.9)
    ap.add_argument("--chunk", type=int, default=1000, help="jobs per write to disk")
    ap.add_argument("--hf-batch", type=int, default=32)
    ap.add_argument("--limit-questions", type=int, default=0, help="first N pilot questions only (quick tries)")
    ap.add_argument("--dry-run", action="store_true", help="build jobs, print counts and two prompts, no model")
    args = ap.parse_args()
    args.model = os.path.expanduser(args.model)
    kinds = set(args.jobs.split(","))
    if not kinds <= {"singles", "sets"}:
        raise SystemExit("--jobs takes singles, sets or both")

    pilot = load_pilot(args.data, args.scores)
    if args.limit_questions:
        pilot = dict(list(pilot.items())[:args.limit_questions])
    rankers = load_rankers(args.ranker, args.reranker_scores)
    if "sets" in kinds and not rankers:
        print("WARNING: no rankers given; only BGE-M3 and Jev sets are built.", flush=True)
    for name, sc in rankers.items():
        if any(q not in sc or len(sc[q]) != 20 for q in pilot):
            raise SystemExit(f"ranker {name}: scores are missing for some questions")
    jobs = build_jobs(pilot, kinds, rankers)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "generations.jsonl")
    done = {r["id"] for r in read_jsonl(path)}
    todo = [j for j in jobs if j["id"] not in done]
    counts = {}
    for j in jobs:
        w = j["why"].split("_rank")[0]
        counts[w] = counts.get(w, 0) + 1
    print(f"{len(pilot)} questions, {len(jobs)} jobs ({counts}); {len(done)} done before, {len(todo)} to run",
          flush=True)
    if args.dry_run:
        for j in (jobs[0], jobs[-1]):
            print(f"--- {j['id'][:80]} ({j['why']})\n{j['messages'][0]['content'][:1200]}")
        return
    if not todo:
        return

    if args.backend == "vllm":
        run, info = gen_vllm(args, jobs)
    elif args.backend == "transformers":
        run, info = gen_transformers(args, jobs)
    else:
        run, info = gen_fake(args, jobs, pilot)
    info.update(model=args.model, model_name=os.path.basename(os.path.normpath(args.model)), dtype=args.dtype,
                temperature=0.0, max_tokens=args.max_tokens, short_tokens=SHORT_TOKENS, enable_thinking=False,
                jobs=sorted(kinds), python=platform.python_version(),
                started=datetime.datetime.now().isoformat(timespec="seconds"))
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass

    t0 = time.time()
    first_prompt = None
    with open(path, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), args.chunk):
            batch = todo[i:i + args.chunk]
            res, texts = run(batch)
            first_prompt = first_prompt or texts[0]
            for j, r in zip(batch, res):
                f.write(json.dumps({"id": j["id"], "query_id": j["query_id"], "docids": j["docids"],
                                    "why": j["why"], **r}, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            print(f"  {datetime.datetime.now():%H:%M:%S} {min(i + args.chunk, len(todo))}/{len(todo)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    info.update(seconds=round(time.time() - t0, 1), n_generated=len(todo), n_jobs=len(jobs),
                example_prompt=first_prompt)
    runs = os.path.join(args.out, "run_info.jsonl")
    with open(runs, "a", encoding="utf-8") as f:
        f.write(json.dumps(info, ensure_ascii=False) + "\n")
    print(f"done: {len(todo)} generations in {info['seconds']}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
