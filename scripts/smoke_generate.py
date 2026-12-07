"""Smoke test: can this machine generate answers with a small Qwen3 model and score them?

Takes the first N TriviaQA questions, asks the model each question twice (no passage, and with
the top-1 BGE-M3 passage), thinking off, greedy, at most 32 new tokens, and scores the answers
with the official has_answer rule and EM (scripts/answer_match.py).

The prompt here is provisional, only to check the pipeline; step 0 of the plan settles the real
prompt against the original paper.

Usage:
    python scripts/smoke_generate.py --data data/specubench --model ~/models/Qwen3-1.7B \
        --n 5 --backend transformers --out results/smoke
    python scripts/smoke_generate.py --data data/specubench --n 5 --dry-run   # prompts only
"""

import argparse
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from answer_match import em, has_answer  # noqa: E402

MAX_NEW_TOKENS = 32
INSTRUCTION = ("Answer the question with a short answer of a few words. "
               "Do not explain.")


def load_items(data_dir: str, n: int):
    src = os.path.join(data_dir, "source_datasets", "triviaqa")
    answers = {}
    with open(os.path.join(src, "gt_answer.jsonl"), encoding="utf-8") as f:
        for line in f:
            js = json.loads(line)
            answers[js["query_id"]] = js["gt_answer"]
    items = []
    with open(os.path.join(src, "top_200_passages.jsonl"), encoding="utf-8") as f:
        for line in f:
            js = json.loads(line)
            p = js["passages"][0]
            # the passage text usually starts with its title already
            text = p["text"] if p["text"].startswith(p["title"]) else f"{p['title']}\n{p['text']}"
            items.append({"query_id": js["query_id"], "query": js["query"],
                          "answers": answers[js["query_id"]],
                          "passage": text, "passage_docid": p["docid"]})
            if len(items) == n:
                break
    return items


def build_messages(item, with_passage: bool):
    if with_passage:
        content = f"{INSTRUCTION}\n\nPassage:\n{item['passage']}\n\nQuestion: {item['query']}\nAnswer:"
    else:
        content = f"{INSTRUCTION}\n\nQuestion: {item['query']}\nAnswer:"
    return [{"role": "user", "content": content}]


def strip_output(text: str) -> str:
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def generate_transformers(model_path, prompts):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the model is local; never reach the hub
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dtype_arg = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"  # renamed in 4.56
    kw = {dtype_arg: torch.bfloat16}
    if (major, minor) >= (4, 54):
        kw["use_kernels"] = False  # hub kernels need huggingface.co, which the server cannot reach
    model = AutoModelForCausalLM.from_pretrained(model_path, device_map="cuda", **kw)
    model.eval()
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for m in prompts]
    batch = tok(texts, return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    new = out[:, batch["input_ids"].shape[1]:]
    info = {"torch": torch.__version__, "transformers": __import__("transformers").__version__,
            "gpu": torch.cuda.get_device_name(0),
            "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
    return [tok.decode(x, skip_special_tokens=True) for x in new], texts, info


def generate_vllm(model_path, prompts):
    from vllm import LLM, SamplingParams
    llm = LLM(model=model_path, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85)
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for m in prompts]
    outs = llm.generate(texts, SamplingParams(temperature=0, max_tokens=MAX_NEW_TOKENS))
    import torch
    info = {"vllm": __import__("vllm").__version__, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0)}
    return [o.outputs[0].text for o in outs], texts, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--backend", choices=["transformers", "vllm"], default="transformers")
    ap.add_argument("--out", default="results/smoke")
    ap.add_argument("--dry-run", action="store_true", help="print prompts, do not load a model")
    args = ap.parse_args()

    items = load_items(args.data, args.n)
    jobs = [(it, cond) for it in items for cond in ("no_passage", "top1_passage")]
    prompts = [build_messages(it, cond == "top1_passage") for it, cond in jobs]

    if args.dry_run:
        for (it, cond), m in zip(jobs, prompts):
            print(f"--- {cond} | gold: {it['answers'][:3]}")
            print(m[0]["content"][:600])
        print(f"DRY RUN OK: {len(items)} questions, {len(prompts)} prompts")
        return
    if not args.model:
        ap.error("--model is required unless --dry-run")

    t0 = time.time()
    gen = generate_transformers if args.backend == "transformers" else generate_vllm
    outputs, texts, info = gen(os.path.expanduser(args.model), prompts)
    elapsed = time.time() - t0

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"smoke_{args.backend}.jsonl")
    rows = []
    with open(path, "w", encoding="utf-8") as f:
        for (it, cond), raw, text in zip(jobs, outputs, texts):
            ans = strip_output(raw)
            row = {"query_id": it["query_id"], "condition": cond, "query": it["query"],
                   "output": ans, "has_answer": has_answer(it["answers"], ans), "em": em(it["answers"], ans),
                   "gold_first3": it["answers"][:3], "prompt_chars": len(text)}
            rows.append(row)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    for r in rows:
        print(f"[{r['condition']:12s}] has={r['has_answer']} em={r['em']} | {r['query'][:60]} -> {r['output'][:60]!r}")
    for cond in ("no_passage", "top1_passage"):
        rs = [r for r in rows if r["condition"] == cond]
        print(f"{cond}: has_answer {sum(r['has_answer'] for r in rs)}/{len(rs)}, EM {sum(r['em'] for r in rs)}/{len(rs)}")
    info.update({"python": platform.python_version(), "backend": args.backend, "n_prompts": len(prompts),
                 "seconds_incl_model_load": round(elapsed, 1), "output_file": path})
    print("INFO", json.dumps(info, ensure_ascii=False))
    print("SMOKE TEST OK")


if __name__ == "__main__":
    main()
