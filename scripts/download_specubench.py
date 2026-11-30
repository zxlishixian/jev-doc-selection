"""Download the single-hop parts of SpecUBench (Hugging Face or the hf-mirror.com mirror).

Usage:
    python3 -I scripts/download_specubench.py <tree.json> <out_dir> [--mirror]

<tree.json> is the file listing from the Hugging Face API
(api/datasets/Trustworthy-Information-Access/SpecUBench/tree/main?recursive=true).
Every file is checked against the official checksum in that listing (sha256 for LFS files,
git blob sha1 otherwise), so files fetched from the mirror are verified against Hugging Face.
Files already on disk with the right size are skipped, so the script can be re-run.

Order: small files first, then TriviaQA, NQ, MS MARCO; secondary files (rankings, unions,
KILT copies) last. Large files are fetched as 8 byte ranges in parallel, because this
network gives about 0.1 MB/s per connection but more in total with several connections.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import urllib.parse

REPO = "datasets/Trustworthy-Information-Access/SpecUBench/resolve/main/"
HF = "https://huggingface.co/" + REPO
MIRROR = "https://hf-mirror.com/" + REPO
DATASETS = ("triviaqa", "nq", "msmarco")  # also the download priority
BIG = 20_000_000
CHUNKS = 8
SECONDARY = ("dev_rank", "union", "multikilt", "kilt")


def wanted(path: str) -> bool:
    parts = path.split("/")
    if "logs" in parts:
        return False
    if path == "README.md":
        return True
    if parts[0] == "evaluation":
        return ".ipynb_checkpoints" not in parts
    if parts[0] == "Golden_utility_passage":
        # small files; keep checkpoints too, they may hold generated answers
        return len(parts) > 2 and parts[1] in DATASETS
    if parts[0] == "source_datasets":
        return len(parts) > 2 and parts[1] in DATASETS and ".ipynb_checkpoints" not in parts
    return False


def entry_size(e: dict) -> int:
    return e.get("lfs", {}).get("size", e.get("size", 0))


def priority(e: dict):
    path, size = e["path"], entry_size(e)
    parts = path.split("/")
    ds = DATASETS.index(parts[1]) if len(parts) > 1 and parts[1] in DATASETS else -1
    name = parts[-1]
    secondary = size >= BIG and any(s in name for s in SECONDARY)
    return (size >= BIG, secondary, ds, size)


def safe_target(out_dir: str, path: str) -> str:
    if path.startswith("/") or ".." in path.split("/"):
        raise ValueError(f"unsafe path in listing: {path!r}")
    target = os.path.normpath(os.path.join(out_dir, path))
    if not target.startswith(os.path.normpath(out_dir) + os.sep):
        raise ValueError(f"path escapes out_dir: {path!r}")
    return target


def checksum_ok(path: str, e: dict) -> bool:
    """LFS files: sha256 of the content. Plain git files: git blob sha1."""
    if os.path.getsize(path) != entry_size(e):
        return False
    if "lfs" in e:
        h = hashlib.sha256()
    else:
        h = hashlib.sha1()
        h.update(f"blob {entry_size(e)}\0".encode())
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    want = e["lfs"]["oid"] if "lfs" in e else e["oid"]
    return h.hexdigest() == want


def curl(url: str, out: str, byte_range: str = "", noproxy: bool = False) -> str:
    """Run curl (system certificate store); return '' on success, else the error text."""
    cmd = ["curl", "-L", "--fail", "-sS", "--retry", "8", "--retry-delay", "5",
           "--retry-all-errors", "--connect-timeout", "30", "-o", out]
    if noproxy:
        cmd += ["--noproxy", "*"]
    if byte_range:
        cmd += ["-r", byte_range]
    proc = subprocess.run(cmd + [url], capture_output=True, text=True)
    return "" if proc.returncode == 0 else (proc.stderr.strip() or f"exit {proc.returncode}")


def fetch(url: str, tmp: str, size: int, noproxy: bool) -> str:
    if size < BIG:
        return curl(url, tmp, noproxy=noproxy)
    step = -(-size // CHUNKS)
    ranges = [(i, i * step, min(size, (i + 1) * step) - 1) for i in range(CHUNKS)]

    def one(r):
        i, lo, hi = r
        part = f"{tmp}.{i}"
        if os.path.exists(part) and os.path.getsize(part) == hi - lo + 1:
            return ""  # chunk kept from an earlier run
        err = curl(url, part, f"{lo}-{hi}", noproxy)
        if not err and os.path.getsize(part) != hi - lo + 1:
            err = f"chunk {i} has wrong size"
        return err

    with concurrent.futures.ThreadPoolExecutor(CHUNKS) as pool:
        errors = [err for err in pool.map(one, ranges) if err]
    if errors:
        return errors[0]
    with open(tmp, "wb") as out:
        for i, _, _ in ranges:
            with open(f"{tmp}.{i}", "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    out.write(chunk)
    for i, _, _ in ranges:
        os.remove(f"{tmp}.{i}")
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tree")
    ap.add_argument("out_dir")
    ap.add_argument("--mirror", action="store_true", help="download from hf-mirror.com (direct, no proxy)")
    args = ap.parse_args()
    base = MIRROR if args.mirror else HF

    entries = [e for e in json.load(open(args.tree)) if e.get("type") == "file"]
    todo = sorted((e for e in entries if wanted(e["path"])), key=priority)
    total = sum(entry_size(e) for e in todo)
    print(f"{len(todo)} files, {total / 1e9:.2f} GB, from {base}", flush=True)

    for attempt in range(1, 6):
        failed = []
        for e in todo:
            path, size = e["path"], entry_size(e)
            target = safe_target(args.out_dir, path)
            if os.path.exists(target) and os.path.getsize(target) == size:
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            tmp = target + ".part"
            err = fetch(base + urllib.parse.quote(path), tmp, size, args.mirror)
            if err or os.path.getsize(tmp) != size:
                print(f"  pass {attempt} failed: {path}: {err}", flush=True)
                failed.append(path)
                continue
            if not checksum_ok(tmp, e):
                print(f"  pass {attempt} CHECKSUM MISMATCH: {path}", flush=True)
                os.remove(tmp)
                failed.append(path)
                continue
            os.replace(tmp, target)
            print(f"ok {size / 1e6:8.1f} MB  {path}", flush=True)
        print(f"pass {attempt}: {len(failed)} failed", flush=True)
        if not failed:
            break

    bad = [e["path"] for e in todo
           if not os.path.exists(safe_target(args.out_dir, e["path"]))
           or not checksum_ok(safe_target(args.out_dir, e["path"]), e)]
    print(f"VERIFIED {len(todo) - len(bad)}/{len(todo)} files", flush=True)
    for p in bad:
        print(f"MISSING OR BAD {p}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
